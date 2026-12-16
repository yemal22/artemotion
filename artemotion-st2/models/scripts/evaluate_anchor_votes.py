"""Use externally rated anchors to interpret new ArtEmis 2 comparisons on ST2 train."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import evaluate_votes as experiment
from audit_dev import read_predictions
from audit_sources import ALIGNED, caption_key, make_index, slug
from refine import GradedTranslation, image_residual
from st2 import NEGATIVE, POSITIVE, align_data, score_triples, visual_offset
from st2_artelingo_transfer import reject_paintings
from st2_local_covariance import load_bank
from st2_panel_calibration import data
from st2_qwen_qlora_eval import incumbent_oof
from st2_qwen_transfer import inversions

WORK = Path(".st2-work")
OUT = WORK/"independent_votes/anchor_model"


def collect(paints, train):
    metadata=pd.read_csv(ALIGNED,usecols=["painting","image_name","caption","language","split"])
    exact=make_index(paints,train,metadata[["painting","image_name"]].drop_duplicates())
    edges=pd.read_csv(WORK/"artemis_v2/Contrastive.csv",usecols=["painting","anchor_painting","emotion","utterance"])
    edges.painting=edges.painting.map(exact)
    edges=edges.loc[edges.painting.notna() & edges.emotion.isin(POSITIVE|NEGATIVE)].copy()
    edges=edges[edges.anchor_painting.notna()]
    edges.anchor_painting=edges.anchor_painting.map(slug)
    official=metadata.painting.unique()
    outside=reject_paintings(edges.anchor_painting.unique(), official)
    edges=edges[edges.anchor_painting.isin(outside)].copy()
    original=pd.read_csv(WORK/"rethink/artelingo_release_lite.csv",usecols=["painting","language","emotion","utterance"])
    original.painting=original.painting.map(slug)
    english=original.loc[original.language.eq("english")]
    target=english[english.painting.isin(exact)]
    stored={(exact[p],caption_key(text,"english")) for p,text in zip(target.painting,target.utterance)}
    aligned=metadata.loc[metadata.split.eq("train") & metadata.language.str.casefold().eq("english")]
    stored.update((p,caption_key(text,"english")) for p,text in zip(aligned.painting,aligned.caption))
    edges["text"]=edges.utterance.map(lambda text:caption_key(text,"english"))
    edges=edges[edges.text.ne("")].drop_duplicates(["painting","anchor_painting","text"],keep=False)
    edges=edges.loc[[(p,t) not in stored for p,t in zip(edges.painting,edges.text)]]
    rated=english[english.painting.isin(outside)&english.emotion.isin(POSITIVE|NEGATIVE)].copy()
    rated["positive"]=rated.emotion.isin(POSITIVE)
    counts=rated.groupby("painting").positive.agg(["sum","size"])
    edges=edges.join(counts,on="anchor_painting",how="inner")
    edges["sign"]=np.where(edges.emotion.isin(POSITIVE),1.,-1.)
    edges["anchor_mean"]=(edges["sum"]+.5)/(edges["size"]+1.)
    edges=edges[edges["size"].ge(3)&(edges.sign*(edges.anchor_mean-.5)<-.15)].copy()
    consensus=(edges["sign"]*-(edges.anchor_mean-.5)).clip(.15,.45)
    edges["reliability"]=(consensus/.30).clip(.50,1.)
    edges["artwork_id"]=paints.get_indexer(edges.painting)
    assert np.isin(edges.artwork_id,train).all()
    assert set(edges.anchor_painting).isdisjoint(map(slug,official))
    stats={"comparative_responses":len(edges),"training_paintings":edges.painting.nunique(),
           "external_anchors":edges.anchor_painting.nunique(),
           "positive":int((edges.sign==1).sum()),"negative":int((edges.sign==-1).sum())}
    print(json.dumps(stats,indent=2),flush=True)
    (OUT/"sources.json").write_text(json.dumps(stats,indent=2)+"\n")
    return edges


def relative_forecasts(k,n,fit,q,kernel,edges,english):
    model=GradedTranslation(k,n,fit)
    use=edges[edges.artwork_id.isin(fit)]
    assert not use.artwork_id.isin(q.painting).any()
    ids,position=np.unique(use.artwork_id,return_inverse=True)
    loc=np.searchsorted(fit,ids)
    logits=model.locations[loc].copy()
    control_level=visual_offset(kernel,fit,model,5.)
    control_residual=image_residual(kernel,k,n,fit,model,5.)
    base=logit(model.posterior(q,control_level,.90,.65,control_residual).clip(.01,.99))
    p=expit(model.bias+logits[:,None]*model.slope)
    penalty=(n[ids]*p*(1.-p)*model.slope**2).sum(1)+.65
    shift=logit(use.anchor_mean.to_numpy())-model.bias[english]
    shift/=model.slope[english]
    sign=use.sign.to_numpy()
    total=np.bincount(position)
    weights=use.reliability.to_numpy()/(1.+total[position]/7.)
    mean_sign=np.average(sign,weights=weights)
    bias=logit((mean_sign+1.)*.50)
    results={}
    for strength in (.3,1.,2.):
        def objective(delta):
            score=logits[position]+delta[position]-shift+bias
            margin=sign*score
            loss=.5*np.sum(penalty*delta**2)+strength*np.sum(weights*np.logaddexp(0.,-margin))
            grad=penalty*delta
            np.add.at(grad,position,strength*weights*sign*(expit(margin)-1.))
            return loss,grad
        add=minimize(objective,np.zeros_like(logits),jac=True,method="L-BFGS-B").x
        model.locations[loc]=logits+add
        level=visual_offset(kernel,fit,model,5.)
        residue=image_residual(kernel,k,n,fit,model,5.)
        new=logit(model.posterior(q,level,.90,.65,residue).clip(.01,.99))
        results[f"ArtEmis comparisons with independently rated anchors / {strength:g}"]=new-base
    return results


def main():
    OUT.mkdir(exist_ok=True)
    inputs,k,n,train,paints,lang,paths,dev,row=align_data(
        ALIGNED,WORK/"st2_dev_inputs.csv","dev")
    _,_,_,_,_,_,_,keys,records=data()
    reference=np.empty(len(dev.truth))
    reference[row]=read_predictions(experiment.REFERENCE,inputs)
    edges=collect(paints,train)
    experiment.OUT=OUT
    with threadpool_limits(limits=3):
        kernel=load_bank(paths)["Global pair rank"]
        old=incumbent_oof(train,[r[2] for r in records],lang)
        held={}
        english=lang.get_loc("English")
        for i,(seed,fold,q,*_) in enumerate(records):
            hold=np.random.default_rng(seed).permutation(train)[fold::5]
            fit=np.setdiff1d(train,hold)
            assert set(q.painting).issubset(hold)
            effects=relative_forecasts(k,n,fit,q,kernel,edges,english)
            held[i]=q,experiment.candidates(q,old[i],effects)
            print(f"Completed external anchor fold {i+1}/{len(records)}.",flush=True)
        _,selected=experiment.heldout_summary(held,lang,train)
        p=experiment.candidates(dev,reference,relative_forecasts(k,n,train,dev,kernel,edges,english))
    rows=[]
    for name, pred in p.items():
        loss=score_triples(pred[row],*keys,len(lang))[0]
        wrong,total=inversions(dev,pred)
        rows.append((name,loss,wrong,total,name==selected))
    report=pd.DataFrame(rows,columns=["model","dev","inversions","strong_pairs","preselected"]).sort_values("dev")
    report.to_csv(OUT/"dev.csv",index=False)
    np.savez_compressed(OUT/"predictions.npz",**p)
    print(report.head(12).to_string(index=False))
    print(report.loc[report.preselected].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
