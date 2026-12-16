"""Test whether a reasoning VLM's image and affect representations improve ST2."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from zipfile import ZipFile
import base64
import gc
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from refine import GradedTranslation, image_residual
from st2 import align_data, bit_loss, score_triples, simulate, source_rows, visual_offset, write_submission

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "8831380c4ea73e39d7b31ea08d453b55072b8e61"
PROMPT = (
    "Look at this artwork and consider its subject, facial expressions, atmosphere, lighting, "
    "color and composition. Which emotion is most plausible for a human observer viewing this "
    "artwork? A. amusement B. awe C. contentment D. excitement E. anger F. disgust G. fear "
    "H. sadness I. mixed or neutral. Answer with one letter."
)


def artwork_repository(work):
    path = work / f"artemotion-28-{REVISION}"
    if (path / "images").is_dir():
        return path
    archive = work / "dataset.zip"
    url = f"https://codeload.github.com/artemotion-28/artemotion-28/zip/{REVISION}"
    subprocess.run(["curl","--fail","--location","--retry","2","-o",str(archive),url],check=True)
    with ZipFile(archive) as z:
        z.extractall(work)
    archive.unlink()
    return path


def model_features(data, files, cache, batch):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if cache.is_file():
        with np.load(cache,allow_pickle=False) as saved:
            if np.array_equal(saved["files"],files):
                return {key:saved[key].astype(np.float32) for key in ("vision","affect","choices")}
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU accelerator is needed for Qwen.")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL,dtype=torch.float16,attn_implementation="sdpa",
    ).eval().to("cuda")
    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"
    tokens = [processor.tokenizer.encode(label,add_special_tokens=False) for label in "ABCDEFGHI"]
    if any(len(t)!=1 for t in tokens):
        raise ValueError(f"Expected one tokenizer token for each answer option: {tokens}")
    picked = [entry[0] for entry in tokens]
    vision_id = model.config.image_token_id
    results = {"vision":[], "affect":[], "choices":[]}
    with torch.inference_mode():
        for start in range(0,len(files),batch):
            images = []
            for name in files[start:start+batch]:
                with Image.open(data/"images"/name) as source:
                    image = source.convert("RGB")
                    image.thumbnail((352,352),Image.Resampling.LANCZOS)
                    if min(image.size)<56:
                        image = image.resize(tuple(max(56,p) for p in image.size),Image.Resampling.BICUBIC)
                    images.append(image)
            messages = [[{"role":"user","content":[{"type":"image","image":image},
                                                     {"type":"text","text":PROMPT}]}] for image in images]
            inputs = processor.apply_chat_template(
                messages,tokenize=True,add_generation_prompt=True,return_dict=True,
                return_tensors="pt",padding=True,
            ).to("cuda")
            result = model(**inputs,output_hidden_states=True,use_cache=False,logits_to_keep=1)
            hidden = result.hidden_states
            mask = inputs["input_ids"].eq(vision_id)
            if not bool(mask.any(1).all()):
                raise ValueError("A Qwen image was not inserted into its prompt")
            middle = hidden[len(hidden)//2].float()
            pooled = (middle*mask[...,None]).sum(1)/mask.sum(1,keepdim=True)
            final = hidden[-1][:,-1].float()
            answers = result.logits[:,-1,picked].float()
            answers = (answers-answers.mean(-1,keepdim=True)).clamp(-18.,18.)
            for name,value in (("vision",pooled),("affect",final),("choices",answers)):
                results[name].append(value.cpu().numpy().astype(np.float16))
            if start%(batch*20)==0 or start+len(images)==len(files):
                print(f"QWEN_ENCODED {start+len(images)}/{len(files)}",flush=True)
    blocks = {key:np.concatenate(values) for key,values in results.items()}
    if not all(np.isfinite(matrix).all() for matrix in blocks.values()):
        raise ValueError("Qwen returned non-finite representations.")
    np.savez_compressed(cache,files=files,**blocks)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {key:value.astype(np.float32) for key,value in blocks.items()}


def visual_kernel(block,fit,mode):
    def gram(x):
        z = x-x[fit].mean(0)
        z /= np.linalg.norm(z,axis=1,keepdims=True).clip(1e-6)
        return (z@z.T).clip(-1.,1.)
    vision=gram(block["vision"])
    affect=gram(block["affect"])
    choices=gram(block["choices"])
    sim = {"image":vision,"affect":.45*vision+.55*affect,
           "choices":.47*vision+.32*affect+.21*choices}[mode]
    return np.exp(.70*(sim-1.))


def posterior_effect(k,n,fit,query,blocks):
    model = GradedTranslation(k,n,fit)
    older = model.posterior(query,width_multiplier=.90,reliability=.65)
    older = logit(older.clip(.01,.99))
    kinds={}
    for mode in ("image","affect","choices"):
        gram = visual_kernel(blocks,fit,mode)
        mood = visual_offset(gram,fit,model,ridge=6.)
        spread = image_residual(gram,k,n,fit,model,6.)
        for name,shift,contrast in (("joint",mood,spread),("contrast",None,spread),("level",mood,None)):
            probability=model.posterior(query,shift,width_multiplier=.90,reliability=.65,residual=contrast)
            kinds[mode,name]=logit(probability.clip(.01,.99))-older
    return kinds


def guesses(effects,query,reference):
    base=logit(reference.clip(.01,.99))
    group=query.context
    count=np.bincount(group)
    spread=np.nanstd(query.source,axis=1)[group]
    gated=np.clip((spread-.12)/.15,0.,1.)
    models={"Reference":reference}
    for (mode,head),difference in effects.items():
        delta=difference.clip(-.95,.95)
        if head=="contrast":
            delta-=(np.bincount(group,weights=delta)/count)[group]
        for label,weight in product(("all","dispute"),(.18,.40,.70,1.)):
            h=1. if label=="all" else gated
            models[f"{mode} / {head} / {label} / {weight:.2f}"]=expit(base+weight*h*delta)
    return models


def official_weights(painting,source,target,num_lang):
    pair=target*num_lang+source
    freq=np.bincount(pair,minlength=num_lang**2).reshape(num_lang,num_lang)
    n=int(painting.max())+1
    groups=np.bincount(np.unique(n*target+painting)//n,minlength=num_lang)
    partners=(freq>0).sum(1)
    eligible=(groups>=3)&(partners>=5)
    weights=eligible[target]/(freq[target,source]*partners[target])
    return weights


def small_panels(keys,train,trial,num_lang):
    y,p,s,t=keys
    weights=np.zeros(len(y))
    for seed in (641,642):
        order=np.random.default_rng(seed).permutation(train)
        for group in np.array_split(order,round(len(train)/83)):
            allowed=np.isin(p,group)
            for j in range(3):
                idx=allowed&(trial==j)
                if not idx.any():
                    continue
                part=official_weights(p[idx],s[idx],t[idx],num_lang)
                if part.sum()>0:
                    weights[idx]+=part/part.sum()
    return weights/weights.sum()


def inversions(query,p):
    wrong=total=0
    for group in np.unique(query.context):
        i=np.flatnonzero(query.context==group)
        gap=query.truth[i,None]-query.truth[i]
        strong=gap>=.4-1e-9
        delta=p[i,None]-p[i]
        wrong+=np.sum(delta[strong]<0)+.5*np.sum(delta[strong]==0)
        total+=int(strong.sum())
    return float(wrong),total


def run():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--batch",type=int,default=10)
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    work=args.work
    repository=artwork_repository(work)
    inputs,k,n,train,_,langs,images,dev,mapping=align_data(
        repository/"annotations/artelingo28_train_val.csv",work/"st2_dev_inputs.csv","dev"
    )
    names=images.to_numpy(dtype=str)
    if args.smoke:
        model_features(repository,names[:4],work/"smoke.npz",4)
        print("QWEN_SMOKE_SUCCEEDED",flush=True)
        return
    features=model_features(repository,names,work/"qwen_art_features.npz",args.batch)
    with np.load(work/"reference.npz",allow_pickle=False) as r:
        cv_base=r["cv"]; reference=r["dev"]
    scores=[]
    pos=0
    with threadpool_limits(limits=2):
        for split,seed in ((42,1000),(173,2300)):
            order=np.random.default_rng(split).permutation(train)
            recorded=[]
            timings=[]
            metrics=[]
            for fold in range(5):
                held=order[fold::5]
                q=simulate(k,n,held,3,seed+fold)
                index,source=source_rows(q)
                p=cv_base[pos:pos+len(q.language)]
                pos+=len(q.language)
                result=guesses(posterior_effect(k,n,np.setdiff1d(train,held),q,features),q,p)
                recorded.append({name:p[index] for name,p in result.items()})
                metrics.append((q.truth[index],q.positions[index],source,q.language[index]))
                timings.append(q.trial[index])
                print(f"QWEN_CV {split} {fold+1}/5",flush=True)
            obs=[np.concatenate(col) for col in zip(*metrics)]
            panel=small_panels(obs,train,np.concatenate(timings),len(langs))
            summary={}
            for name in result:
                p=np.concatenate([row[name] for row in recorded])
                summary[name]=(score_triples(p,*obs,len(langs))[0],np.dot(panel,bit_loss(p,obs[0])))
            scores.append(summary)
        if pos!=len(cv_base):
            raise ValueError("Mask and out-of-fold predictions are not aligned.")
        table=pd.DataFrame([(name,*np.mean([s[name] for s in scores],axis=0)) for name in result],
                           columns=["model","cv","panel"])
        table["criterion"]=(table.cv+table.panel)/2
        table=table.sort_values("criterion")
        table.to_csv(work/"qwen_cv.csv",index=False)
        print("QWEN_TRAINING",table.head(8).to_string(index=False,float_format="{:.8f}".format),flush=True)
        variants={"reference":"Reference","selected":table.iloc[0].model,
                  "qwen":table.loc[table.model.ne("Reference")].iloc[0].model}
        for mode in ("affect","choices","image"):
            variants[mode]=table.loc[table.model.str.startswith(mode)].iloc[0].model
        p=guesses(posterior_effect(k,n,train,dev,features),dev,reference)

    truth=(dev.truth[mapping],dev.positions[mapping],langs.get_indexer(inputs.source_language),dev.language[mapping])
    baseline=bit_loss(reference[mapping],truth[0])
    hard=np.nanstd(dev.source,axis=1)[dev.context[mapping]]>=.25
    w=official_weights(truth[1],truth[2],truth[3],len(langs))
    w/=w.sum()
    reports={}
    for family,name in variants.items():
        z=p[name]
        rate,count=inversions(dev,z)
        loss=score_triples(z[mapping],*truth,len(langs))[0]
        hard_loss=score_triples(z[mapping][hard],*(x[hard] for x in truth),len(langs))[0]
        delta=w*(baseline-bit_loss(z[mapping],truth[0]))
        paint=np.bincount(truth[1],weights=delta)[np.unique(truth[1])]
        draws=np.random.default_rng(349).choice(paint,(20000,len(paint)),replace=True).sum(1)
        lo,hi=np.quantile(draws,[.025,.975])
        reports[family]=dict(model=name,dev=loss,hard=hard_loss,inversions=rate,pairs=count,
                             gain=float(paint.sum()),lower=float(lo),upper=float(hi))
    print("QWEN_DEV",json.dumps(reports),flush=True)
    pd.DataFrame.from_dict(reports,orient="index").to_csv(work/"qwen_development.csv")
    for family in ("selected","qwen"):
        candidate=p[variants[family]]
        write_submission(inputs,candidate[mapping],work/f"Qwen_ST2_{family}.zip")
        payload=candidate.astype("<f4").tobytes()
        print(f"QWEN_SHA_{family.upper()}",hashlib.sha256(payload).hexdigest(),flush=True)
        encoded=base64.b64encode(payload).decode()
        print("\n".join(encoded[i:i+112] for i in range(0,len(encoded),112)),flush=True)
    print("QWEN_ST2_COMPLETE",flush=True)


if __name__=="__main__":
    run()
