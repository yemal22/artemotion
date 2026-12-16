"""Recreate the 0.6911 paired-explanations model on the same training-fold queries."""

from pathlib import Path

import numpy as np
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS
from st2 import align_data, simulate, visual_similarity
from st2_direct import basis, training_panels
from st2_paired_rationales import (build_features, caption_bags, fit_head, paired_teacher,
                                   pair_labels, predict)


WORK=Path(".st2-work")
HERE=WORK/"source_checks"


def previous_fold(k,n,fit,q,kernel,bags,counts,reference):
    image=basis(kernel,fit,72)
    paired,merged=paired_teacher(bags,counts,fit,image)
    train,w=training_panels(k,n,fit,.40,repeats=5)
    eligible=n[fit]>=5
    rate=((k[fit]*eligible).sum(0)+6.)/((n[fit]*eligible).sum(0)+10.)
    support=eligible.sum(0).clip(1)
    w*= (np.median(support)/support[train.language]).clip(.30,5.)**.55
    labels=pair_labels(train,k,n)
    logits=[]
    for cues in (paired,merged):
        training=build_features(train,image,rate,n[fit],cues)
        tested=build_features(q,image,rate,n[fit],cues)
        coefficient=fit_head(training,train,w,labels,.30,.0022,n.shape[1])
        logits.append(logit(predict(tested,coefficient).clip(.01,.99)))
    adjustment=(logits[0]-logits[1]).clip(-.9,.9)
    spread=np.nanstd(q.source,axis=1)[q.context]
    eta=logit(reference.clip(.01,.99))+.30*((spread-.12)/.18).clip(0,1)*adjustment
    target=np.bincount(q.context,weights=reference)
    offset=np.zeros_like(target)
    for _ in range(8):
        p=expit(eta+offset[q.context])
        difference=target-np.bincount(q.context,weights=p)
        slope=np.bincount(q.context,weights=p*(1.-p)).clip(1e-6)
        offset+=(difference/slope).clip(-.9,.9)
    prediction=expit(eta+offset[q.context])
    np.testing.assert_allclose(np.bincount(q.context,weights=prediction),target,atol=2e-7)
    return prediction


def run():
    inputs,k,n,train,names,lang,paths,dev,m=align_data(
        ".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev"
    )
    with np.load(WORK/"target_0600/reference.npz",allow_pickle=False) as old:
        old_cv=old["cv"]
    done=[]
    cursor=0
    with threadpool_limits(limits=3):
        bags,counts=caption_bags(names,lang)
        kernel=visual_similarity(Path(".st3-grid/advanced"),paths)
        for fold_seed, mask_seed in CV_SEEDS:
            order=np.random.default_rng(fold_seed).permutation(train)
            for fold in range(5):
                split=order[fold::5]
                q=simulate(k,n,split,3,mask_seed+fold)
                stop=cursor+len(q.language)
                p=previous_fold(k,n,np.setdiff1d(train,split),q,kernel,bags,counts,old_cv[cursor:stop])
                done.append(p)
                cursor=stop
                print(f"PREVIOUS {fold_seed} {fold+1}/5",flush=True)
    assert cursor==len(old_cv)
    base=np.empty(len(dev.truth))
    base[m]=read_predictions("deliverables/ST2_Development_0.6911.zip",inputs)
    np.savez_compressed(HERE/"previous.npz",cv=np.concatenate(done),dev=base)


if __name__=="__main__":
    run()
