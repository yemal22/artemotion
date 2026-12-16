"""Adapt Qwen3-VL to ArtEmis rationale generation and masked language votes."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from refine import GradedTranslation
from st2 import POSITIVE, NEGATIVE, align_data, bit_loss, score_triples, simulate, source_rows
from st2_artemis_pairs import artist_split, pairs, path_index, ranked_sample
from st2_qwen_transfer import artwork_repository, inversions

IMAGE_PROMPT = ("Study the composition, subjects, colors and visual details of this painting. "
                "Consider what may lead different audiences to feel amusement, awe, contentment, "
                "excitement, anger, disgust, fear or sadness.")
RATING_SOURCES = 3


@dataclass
class Dataset:
    inputs: pd.DataFrame
    successes: np.ndarray
    totals: np.ndarray
    train: np.ndarray
    paintings: pd.Index
    languages: pd.Index
    files: list
    names: pd.Series
    dev: object
    index: np.ndarray
    annotation: Path


def get_data(work):
    repo = artwork_repository(work)
    annotation = repo / "annotations/artelingo28_train_val.csv"
    df, k, n, tr, pictures, roles, names, dev, idx = align_data(
        annotation, work / "st2_dev_inputs.csv", "dev"
    )
    files = [repo / "images" / name for name in names]
    if not all(file.is_file() for file in files):
        raise FileNotFoundError("An official painting image is missing.")
    return Dataset(df, k, n, tr, pictures, roles, files, names, dev, idx, annotation)


def external_examples(work, dataset, seed, limit):
    labels = Path("/tmp/artemis_v2_research_labels.csv")
    if labels.stat().st_size != 49285155:
        raise ValueError("Unexpected ArtEmis v2 release")
    official = pd.read_csv(dataset.annotation, usecols=["painting"]).painting.unique()
    catalogue, edge = pairs(labels, official)
    path_lookup = path_index("/kaggle/input")
    _, items, files = ranked_sample(catalogue, edge, path_lookup, 18000)
    with np.load(work / "artemis_v2/artemis_encoded.npz", allow_pickle=False) as stored:
        good_images = stored["valid"][len(dataset.names):]
    assert len(good_images) == len(items)
    index_to_path = dict(zip(items[good_images], (file for file, ok in zip(files, good_images) if ok)))
    captions = pd.read_csv(labels, usecols=["painting", "anchor_painting", "emotion", "utterance"])
    painting = catalogue.index.get_indexer(captions.painting)
    anchor = catalogue.index.get_indexer(captions.anchor_painting)
    artists = artist_split(catalogue, 417)
    accept = (
        np.isin(painting, items[good_images]) & np.isin(anchor, items[good_images])
        & captions.emotion.isin(POSITIVE | NEGATIVE).to_numpy() & captions.utterance.notna().to_numpy()
        & captions.utterance.str.len().ge(24).fillna(False).to_numpy()
    )
    scenes = np.flatnonzero(accept)
    train = scenes[~(artists[painting[scenes]] | artists[anchor[scenes]])]
    held = scenes[artists[painting[scenes]] & artists[anchor[scenes]]]
    rng = np.random.default_rng(seed)
    seen = captions.iloc[train].emotion.value_counts()
    freq = np.bincount(painting[train], minlength=len(catalogue))
    w = 1. / np.sqrt(captions.iloc[train].emotion.map(seen).to_numpy() * freq[painting[train]])
    draw = rng.choice(train, min(limit, len(train)), p=w/w.sum(), replace=False)
    test = rng.choice(held, min(80, len(held)), replace=False)
    def make(ix):
        return [(index_to_path[painting[i]], str(captions.emotion.iat[i]), str(captions.utterance.iat[i])) for i in ix]
    print("QWEN_QLORA_ARTEMIS", len(draw), len(test), flush=True)
    return make(draw), make(test)


class Processor:
    def __init__(self, directory, side):
        self.processor = AutoProcessor.from_pretrained(directory)
        self.processor.tokenizer.padding_side = "left"
        self.side = side

    def image(self, path):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((self.side, self.side), Image.Resampling.BICUBIC)
            if min(im.size) < 64:
                im = im.resize(tuple(max(64, cut) for cut in im.size), Image.Resampling.BICUBIC)
            return im

    def pack(self, files, prompt, captions=None, pool=None):
        if pool is None:
            images = [self.image(f) for f in files]
        else:
            images = list(pool.map(self.image, files))
        messages = [
            [{"role":"user","content":[{"type":"image","image":im},{"type":"text","text":content}]}]
            for im, content in zip(images, prompt)
        ]
        pack = self.processor.apply_chat_template(
            messages, tokenize=True, padding=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt"
        )
        if captions is None:
            return pack, None
        tok = self.processor.tokenizer
        if "mm_token_type_ids" in pack:
            source_types = pack.mm_token_type_ids
        else:
            source_types = None
        labels, batch_id, positions, sequences, types = [], [], [], [], []
        for j, description in enumerate(captions):
            visible = pack.attention_mask[j].bool()
            prefix = pack.input_ids[j][visible].tolist()
            answer = tok.encode(description.strip()[:420], add_special_tokens=False)[:42]
            if len(answer) < 3:
                raise ValueError("Caption truncated to fewer than three tokens")
            sequences.append(prefix + answer)
            if source_types is not None:
                types.append(source_types[j][visible].tolist() + [0]*len(answer))
            labels.extend(answer)
            batch_id.extend([j]*len(answer))
            positions.append(np.arange(len(prefix)-1,len(prefix)-1+len(answer)))
        width = max(map(len,sequences))
        input_ids = torch.full((len(files),width),tok.pad_token_id,dtype=torch.long)
        attn = torch.zeros_like(input_ids)
        mm = torch.zeros_like(input_ids)
        all_pos = []
        for j,row in enumerate(sequences):
            start = width-len(row)
            input_ids[j,start:] = torch.tensor(row)
            attn[j,start:] = 1
            if source_types is not None:
                mm[j,start:] = torch.tensor(types[j])
            all_pos.extend(positions[j]+start)
        pack["input_ids"] = input_ids
        pack["attention_mask"] = attn
        if source_types is not None:
            pack["mm_token_type_ids"] = mm
        return pack, tuple(torch.tensor(x,device="cuda") for x in (batch_id,all_pos,labels))


def load_qwen(checkpoint, rank):
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16
    )
    body = Qwen3VLForConditionalGeneration.from_pretrained(
        checkpoint, quantization_config=quant, dtype=torch.float16,
        device_map={"":0}, attn_implementation="sdpa", local_files_only=True
    )
    body.requires_grad_(False)
    body.config.use_cache = False
    top = len(body.model.language_model.layers)
    selected = "|".join(map(str,range(top-6,top)))
    modules = re.compile(
        rf".*language_model\.layers\.({selected})\.(self_attn\.(q_proj|v_proj|o_proj)|mlp\.(gate_proj|down_proj))"
    )
    targets = [name for name,_ in body.named_modules() if modules.fullmatch(name)]
    if len(targets) != 30:
        raise ValueError(f"Expected 30 language decoder projections, found {targets}")
    options = LoraConfig(
        r=rank, lora_alpha=rank*2, lora_dropout=.05, bias="none", target_modules=targets
    )
    peft = get_peft_model(body, options)
    core = peft.get_base_model().model
    print("QWEN_QLORA_TARGETS",top,len(targets),sum(p.numel() for p in peft.parameters() if p.requires_grad),flush=True)
    return peft, core


def last_hidden(pack, core):
    result = core(**pack.to("cuda"), use_cache=False, return_dict=True)
    return result.last_hidden_state


def caption_loss(current, packer, model, core, pool):
    files, emotions, captions = zip(*current)
    prompts = [f"An art viewer described feeling {emotion}. Give a short explanation grounded in one detail of this painting."
               for emotion in emotions]
    data, (batch_idx, position, label) = packer.pack(files,prompts,captions,pool)
    with torch.autocast(device_type="cuda",dtype=torch.float16):
        hidden = last_hidden(data,core)
        vector = hidden[batch_idx,position]
        logits = model.get_base_model().get_output_embeddings()(vector)
        loss = F.cross_entropy(logits.float(),label)
    return loss


def fit_captions(model,core,processor,examples,held,rng,args,pool):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.caption_lr)
    scaler = torch.amp.GradScaler("cuda",init_scale=128)
    start=time.monotonic()
    model.train()
    for step, offsets in enumerate(batch_indices(rng.permutation(len(examples)),args.caption_batch),1):
        loss=caption_loss([examples[j] for j in offsets],processor,model,core,pool)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite caption loss at train step {step}")
        update(loss,opt,scaler)
        if step==1 or step%20==0:
            print("QWEN_QLORA_CAPTION_STEP",step,float(loss.detach()),round(time.monotonic()-start,1),flush=True)
    model.eval()
    with torch.inference_mode():
        metrics=[float(caption_loss([held[i] for i in offsets],processor,model,core,pool))
                 for offsets in batch_indices(np.arange(len(held)),args.caption_batch)]
    print("QWEN_QLORA_ARTEMIS_HELD_NLL",float(np.mean(metrics)),flush=True)


def batch_indices(rows, size):
    return [rows[i:i+size] for i in range(0,len(rows),size)]


def update(loss,opt,scaler):
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group["params"]],1.)
    scaler.step(opt)
    scaler.update()


class VotePanel(nn.Module):
    """A binomial anchor plus an image-conditioned multi-language correction."""
    def __init__(self, width, grade):
        super().__init__()
        self.languages=len(grade.bias)
        self.register_buffer("bias",torch.tensor(grade.bias,dtype=torch.float32))
        self.register_buffer("slope",torch.tensor(grade.slope,dtype=torch.float32))
        self.reader=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Dropout(.22))
        self.tokens=nn.Sequential(nn.Linear(2*self.languages,64),nn.GELU(),nn.Dropout(.12))
        self.common=nn.Sequential(nn.Linear(197,80),nn.GELU(),nn.Linear(80,1))
        self.relative=nn.Sequential(nn.Linear(197,96),nn.GELU(),nn.Dropout(.18),nn.Linear(96,self.languages))
        for final in (self.common[-1],self.relative[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, image, revealed, seen):
        image=self.reader(image.float())
        z=self.bias.broadcast_to(revealed.shape)
        location=torch.zeros_like(revealed[...,0,None])
        mass=5.*seen
        for _ in range(6):
            p=torch.sigmoid(z+self.slope*location)
            numerator=((revealed-p)*mass*self.slope).sum(-1,keepdim=True)-1.45*location
            curvature=(mass*p*(1.-p)*self.slope.square()).sum(-1,keepdim=True)+1.45
            location=location+(numerator/curvature).clamp(-.8,.8)
        center=z+location*self.slope
        residual=(revealed-torch.sigmoid(center))*seen
        source=self.tokens(torch.cat((seen,residual*2.5),dim=-1))
        n=seen.sum(-1,keepdim=True).clamp_min(1.)
        mean=(seen*revealed).sum(-1,keepdim=True)/n
        spread=((seen*(revealed-mean).square()).sum(-1,keepdim=True)/n+1e-6).sqrt()
        pooled=(seen*(revealed-torch.sigmoid(z))).sum(-1,keepdim=True)/n
        facts=torch.cat((n/5.,mean,spread*3.,location,pooled),dim=-1)
        scene=image[:,None,:].expand(-1,revealed.shape[1],-1)
        x=torch.cat((scene,source,facts),dim=-1)
        offset=self.common(x)
        style=self.relative(x)
        style=style-style.mean(-1,keepdim=True)
        return center+offset+.70*style


def masks(k,n,rng):
    eligible=n>=5
    count=eligible.sum(1).clip(1)
    raw=rng.random((len(n),RATING_SOURCES,n.shape[1]))
    ranking=np.argsort(np.argsort(raw+2.*(~eligible)[:,None,:],axis=-1),axis=-1)
    seen=(ranking<(count//2)[:,None,None])&eligible[:,None,:]
    y=k/n.clip(1)
    return y,seen,np.where(seen,y[:,None,:],0.)


def vote_loss(logits,y,seen,n,language_weight):
    missing=(n[:,None,:]>=5)&(~seen)
    y=y[:,None,:].expand_as(logits)
    weight=missing*language_weight
    loss=F.binary_cross_entropy_with_logits(logits,y,reduction="none")
    logloss=(weight*loss).sum()/weight.sum().clamp_min(1.)
    gap=y[...,None]-y[...,None,:]
    difference=logits[...,None]-logits[...,None,:]
    sensible=(gap>=.40-1e-6)&missing[...,None]&missing[...,None,:]
    strength=sensible*(gap-.23).clamp_min(0.)
    pair=(strength*F.softplus(-difference)).sum()/strength.sum().clamp_min(1.)
    return logloss+.14*pair,logloss,pair


def image_vectors(core,processor,files,pool):
    pack,_=processor.pack(files,[IMAGE_PROMPT]*len(files),pool=pool)
    with torch.autocast(device_type="cuda",dtype=torch.float16):
        h=last_hidden(pack,core)
    return h[:,-1].float()


def fit_votes(model,core,head,processor,ds,fit,args,rng,pool):
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([{"params":params,"lr":args.vote_lr},
                           {"params":head.parameters(),"lr":args.head_lr}])
    scaler=torch.amp.GradScaler("cuda",init_scale=128)
    activity=(ds.totals[fit]>=5).sum(0)
    strength=(np.median(activity[activity>0])/activity.clip(55.))**.42
    weight=torch.as_tensor(strength.clip(.57,2.),dtype=torch.float32,device="cuda")
    start=time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        head.train()
        totals=[]
        for step,ids in enumerate(batch_indices(rng.permutation(fit),args.vote_batch),1):
            y,seen,reveal=masks(ds.successes[ids],ds.totals[ids],rng)
            success=torch.as_tensor(y,dtype=torch.float32,device="cuda")
            seen=torch.as_tensor(seen,device="cuda")
            reveal=torch.as_tensor(reveal,dtype=torch.float32,device="cuda")
            n=torch.as_tensor(ds.totals[ids],dtype=torch.float32,device="cuda")
            h=image_vectors(core,processor,[ds.files[i] for i in ids],pool)
            z=head(h,reveal,seen.float())
            loss,main,pair=vote_loss(z,success,seen,n,weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite vote loss at epoch {epoch+1}, train step {step}")
            update(loss,opt,scaler)
            totals.append((float(main.detach()),float(pair.detach())))
            if step==1 or step%25==0:
                print("QWEN_QLORA_VOTE_STEP",epoch+1,step,*np.mean(totals[-25:],axis=0),round(time.monotonic()-start,1),flush=True)
        print("QWEN_QLORA_VOTE_EPOCH",epoch+1,len(totals),*np.mean(totals,axis=0),flush=True)


def encode(core,processor,ds,args,pool,ids):
    values=[]
    with torch.inference_mode():
        for j,offset in enumerate(batch_indices(ids,args.encode_batch),1):
            h=image_vectors(core,processor,[ds.files[i] for i in offset],pool)
            values.append(h.half().cpu().numpy())
            if j%25==0 or j*args.encode_batch>=len(ids):
                print("QWEN_QLORA_ST2_EMBEDDED",min(j*args.encode_batch,len(ids)),len(ids),flush=True)
    return np.concatenate(values)


def head_forecast(head,query,features):
    reveal=np.nan_to_num(query.source)
    availability=np.isfinite(query.source)
    with torch.inference_mode():
        pred=[]
        for ctx in batch_indices(np.arange(len(query.painting)),120):
            x=torch.tensor(features[query.painting[ctx]],dtype=torch.float32,device="cuda")
            y=torch.tensor(reveal[ctx,None,:],dtype=torch.float32,device="cuda")
            seen=torch.tensor(availability[ctx,None,:],dtype=torch.float32,device="cuda")
            p=torch.sigmoid(head(x,y,seen)[:,0,:]).cpu().numpy()
            pred.append(p)
    return np.concatenate(pred)[query.context,query.language].clip(.01,.99)


def cli():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--fold",type=int,choices=range(5),required=True)
    p.add_argument("--captions",type=int,default=720)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--caption-batch",type=int,default=3)
    p.add_argument("--vote-batch",type=int,default=6)
    p.add_argument("--encode-batch",type=int,default=10)
    p.add_argument("--side",type=int,default=224)
    p.add_argument("--rank",type=int,default=12)
    p.add_argument("--caption-lr",type=float,default=8e-5)
    p.add_argument("--vote-lr",type=float,default=3e-5)
    p.add_argument("--head-lr",type=float,default=.00075)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--reuse-caption",action="store_true")
    return p.parse_args()


def main():
    args=cli()
    torch.manual_seed(761+args.fold)
    rng=np.random.default_rng(920+args.fold)
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires a Kaggle GPU.")
    snapshot=(args.work/"qwen8_checkpoint_path.txt").read_text().strip()
    ds=get_data(args.work)
    order=np.random.default_rng(42).permutation(ds.train)
    held=order[args.fold::5]
    fit=np.setdiff1d(ds.train,held)
    fit=fit[(ds.totals[fit]>=5).sum(1)>=3]
    assert not set(fit).intersection(ds.dev.painting)
    validation=simulate(ds.successes,ds.totals,held,3,1000+args.fold)
    m,core=load_qwen(snapshot,args.rank)
    processor=Processor(snapshot,args.side)
    out=args.work/"qwen8_qlora"
    out.mkdir(exist_ok=True)
    cap_dir=out/f"caption_adapter_fold{args.fold}"
    voting_dir=out/f"joint_adapter_fold{args.fold}"
    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.reuse_caption and cap_dir.exists() and not args.smoke:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(m,load_file(str(cap_dir/"adapter_model.safetensors")))
            print("QWEN_QLORA_CAPTION_RESUMED",args.fold,flush=True)
        else:
            examples, val_examples=external_examples(args.work,ds,931+args.fold,12 if args.smoke else args.captions)
            if args.smoke:
                val_examples=val_examples[:4]
            fit_captions(m,core,processor,examples,val_examples,rng,args,pool)
            if not args.smoke:
                m.save_pretrained(cap_dir,safe_serialization=True)
        grade=GradedTranslation(ds.successes,ds.totals,fit)
        head=VotePanel(m.get_base_model().config.text_config.hidden_size,grade).to("cuda")
        images=fit[:args.vote_batch*4] if args.smoke else fit
        fit_votes(m,core,head,processor,ds,images,args,rng,pool)
        m.eval()
        head.eval()
        if args.smoke:
            tiny=encode(core,processor,ds,args,pool,np.arange(6))
            assert tiny.shape==(6,m.get_base_model().config.text_config.hidden_size)
            print("QWEN_QLORA_SMOKE_OK",str(tiny.shape),torch.cuda.max_memory_allocated()/2**30,flush=True)
            return
        m.save_pretrained(voting_dir,safe_serialization=True)
        torch.save(head.state_dict(),voting_dir/"vote_head.pt")
        uv=encode(core,processor,ds,args,pool,np.arange(len(ds.files)))
        validated=head_forecast(head,validation,uv)
        predicted=head_forecast(head,ds.dev,uv)
        r,src=source_rows(validation)
        cv=score_triples(validated[r],validation.truth[r],validation.positions[r],src,validation.language[r],len(ds.languages))[0]
        vals=(ds.dev.truth[ds.index],ds.dev.positions[ds.index],
              ds.languages.get_indexer(ds.inputs.source_language),ds.dev.language[ds.index])
        main=score_triples(predicted[ds.index],*vals,len(ds.languages))[0]
        inv,total=inversions(ds.dev,predicted)
        np.savez_compressed(out/f"qwen8_fold{args.fold}_result.npz",names=ds.names.to_numpy(dtype=str),
                            features=uv,cv=validated,dev=predicted,paint=validation.positions,
                            lang=validation.language,validating=held,fitting=fit,cv_truth=validation.truth)
        report={"official_dev_raw":main,"masked_held_cv":cv,"inversions":inv,"pairs":total,
                "training_paintings":len(fit),"held_out_paintings":len(held),"peak_gpu_gib":torch.cuda.max_memory_allocated()/2**30}
        (out/f"qwen8_fold{args.fold}_metrics.json").write_text(json.dumps(report)+"\n")
        print("QWEN_QLORA_COMPLETE",args.fold,json.dumps(report),flush=True)


if __name__=="__main__":
    main()
