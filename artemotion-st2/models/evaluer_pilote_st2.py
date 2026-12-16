"""Evaluate returned pilot counts with the current ST2 model in its workspace."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import evaluate_votes as helpers
from audit_dev import read_predictions
from st2 import align_data,score_triples
from st2_local_covariance import load_bank
from st2_panel_calibration import data
from st2_qwen_qlora_eval import incumbent_oof
from st2_qwen_transfer import inversions

WORK=Path(".st2-work")
LANGUAGES={"Korean","Tagalog","Kyrgyz"}
WEIGHTS=(.25,.5,1.)


def predict(k,n,idx,q,anchor,kernel,added_k,added_n):
    assert set(idx).isdisjoint(q.painting)
    old=helpers.forecast(k,n,idx,q,kernel)
    fit_k=np.zeros_like(k)
    fit_n=np.zeros_like(n)
    fit_k[idx]=added_k[idx]
    fit_n[idx]=added_n[idx]
    origin=logit(anchor)
    result={"Reference":anchor}
    for w in WEIGHTS:
        estimate=helpers.forecast(k+w*fit_k,n+w*fit_n,idx,q,kernel)
        result[f"Pilot / weight {w:g}"]=expit(origin+estimate-old)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("counts",type=Path)
    p.add_argument("--output",type=Path,default=WORK/"pilote_votes/evaluation")
    args=p.parse_args()
    counts=pd.read_csv(args.counts)
    if counts.empty:
        p.error("there are no returned pilot counts to evaluate")
    allowed=pd.read_csv(Path(__file__).parent/"tableaux.csv")
    if not set(counts.language)<=LANGUAGES or not set(counts.painting)<=set(allowed.painting):
        raise ValueError("Unexpected cohort or artwork in the pilot counts.")
    assert counts["sum"].between(0,counts["size"]).all() and counts["size"].between(5,36).all()
    assert not counts.duplicated(["painting","language"]).any()
    inputs,k,n,train,paintings,langs,paths,dev,row=align_data(
        ".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    rid=paintings.get_indexer(counts.painting)
    lid=langs.get_indexer(counts.language)
    assert np.isin(rid,train).all() and not np.isin(rid,dev.painting).any() and (lid>=0).all()
    added_n=np.zeros_like(n)
    added_k=np.zeros_like(k)
    added_k[rid,lid]=counts["sum"]
    added_n[rid,lid]=counts["size"]
    reference=np.empty(len(dev.truth))
    reference[row]=read_predictions(helpers.REFERENCE,inputs)
    _,_,_,_,_,_,_,keys,folds=data()
    queries=[record[2] for record in folds]
    helpers.OUT=args.output
    helpers.OUT.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=3):
        kernel=load_bank(paths)["Global pair rank"]
        old=incumbent_oof(train,queries,langs)
        held={}
        for i,(seed,fold,q,*_) in enumerate(folds):
            hold=np.random.default_rng(seed).permutation(train)[fold::5]
            fit=np.setdiff1d(train,hold)
            assert set(q.painting).issubset(hold)
            held[i]=q,predict(k,n,fit,q,old[i],kernel,added_k,added_n)
        cv,_=helpers.heldout_summary(held,langs,train)
        cv_eligible=cv[cv.improves_both&cv.both_partitions]
        selected=cv_eligible.iloc[0].model if len(cv_eligible) else "Reference"
        predictions=predict(k,n,train,dev,reference,kernel,added_k,added_n)
    report=[]
    for label,value in predictions.items():
        score=score_triples(value[row],*keys,len(langs))[0]
        wrong,total=inversions(dev,value)
        report.append((label,score,wrong,total,label==selected))
    result=pd.DataFrame(report,columns=["model","dev_bits","inversions","strong_pairs","selected_on_cv"])
    result.to_csv(args.output/"dev.csv",index=False)
    np.savez_compressed(args.output/"predictions.npz",**predictions)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
