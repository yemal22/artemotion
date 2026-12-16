"""Test strongly supported swaps between near-tied languages after calibration."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, bit_loss, score_triples, simulate, write_submission
from st2_disagreement_calibration import official_weights
from st2_monotone_checks import affine
from st2_source_checks import HERE, WORK


def selected_calibration(p,old,group):
    proposal=.80*old+.20*p.mean(1)
    return .15*old+.85*affine(proposal,old,group)


def pair_gaps(y,c):
    starts=np.r_[0,np.flatnonzero(np.diff(c))+1,len(c)]
    pairs=[]
    for a,b in zip(starts[:-1],starts[1:]):
        i,j=np.where(y[a:b,None]-y[a:b]>=.40-1e-9)
        pairs.append((i+a,j+a))
    return tuple(np.concatenate(x) for x in zip(*pairs))


def inversions(p,left,right):
    margin=p[left]-p[right]
    return np.mean((margin<0)+.5*(margin==0))


def prepare(base,experts,stance,group):
    ordered=np.lexsort((base,group))
    left,right=ordered[:-1],ordered[1:]
    same=group[left]==group[right]
    left,right=left[same],right[same]
    distance=base[right]-base[left]
    dif=experts[left]-experts[right]
    per_panel=stance[left,:experts.shape[1]]
    evidence=softmax(-8.*per_panel,axis=1)
    votes=np.sum(evidence*(dif>0),axis=1)
    mean=np.sum(evidence*dif,axis=1)
    checks=stance[left,-2]*5.
    return left,right,distance,votes,mean,checks


SETTINGS=[(distance,consensus,margin)
          for distance in (.018,.035,.065) for consensus in (.65,.78,.90)
          for margin in (.006,.020)]


def variants(base,p,details):
    left,right,distance,votes,mean,checks=details
    ranking=np.argsort(-(mean*votes))
    result={"No swaps":base}
    for distance_cap, consensus, margin in SETTINGS:
        selected=(distance>0)&(distance<=distance_cap)&(votes>=consensus)&(mean>=margin)&(checks>=2)
        used=np.zeros(len(base),dtype=bool)
        candidate=base.copy()
        for location in ranking[selected[ranking]]:
            i,j=left[location],right[location]
            if used[i] or used[j]:
                continue
            candidate[i],candidate[j]=base[j],base[i]
            used[i]=True
            used[j]=True
        result[distance_cap,consensus,margin]=candidate
    return result


def run():
    inputs,k,n,tr,paint,languages,_,q,m=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    prior=np.load(HERE/"previous.npz")
    dev=np.load(HERE/"panel_dev.npz")
    dev_base=selected_calibration(dev["p"],prior["dev"],q.context)
    verified=read_predictions(HERE/"monotone_positive-slope_calibration.zip",inputs)
    np.testing.assert_allclose(dev_base[m],verified,atol=1e-12)
    options=variants(dev_base,dev["p"],prepare(dev_base,dev["p"],dev["f"],q.context))
    records={}
    cursor=0
    with threadpool_limits(limits=3):
        for seed, mask in CV_SEEDS:
            panel=np.load(HERE/f"panel_{seed}.npz")
            order=np.random.default_rng(seed).permutation(tr)
            indices=[]
            shift=0
            for fold in range(5):
                hold=simulate(k,n,order[fold::5],3,mask+fold)
                indices.append(hold.context+shift)
                shift+=len(hold.painting)
            group=np.concatenate(indices)
            old=prior["cv"][cursor:cursor+len(group)]
            cursor+=len(group)
            p=panel["p"]
            base=selected_calibration(p,old,group)
            result=variants(base,p,prepare(base,p,panel["f"],group))
            y,idx,pid,lan=panel["y"],panel["obs"],panel["paint"],panel["lang"]
            keys=y[idx],pid[idx],panel["source"],lan[idx]
            left,right=pair_gaps(y,group)
            records[seed]={tag:(score_triples(p[idx],*keys,len(languages))[0],inversions(p,left,right))
                           for tag,p in result.items()}
    assert cursor==len(prior["cv"])
    cv=pd.DataFrame([(str(label),*np.mean([items[label] for items in records.values()],axis=0))
                     for label in options],columns=["variant","cv","inversions"])
    baseline=cv.loc[cv.variant.eq("No swaps"),"cv"].iloc[0]
    eligible=cv[cv.cv.le(baseline+.0007)].sort_values(["inversions","cv"])
    selected=eligible.iloc[0].variant
    trial=eligible.loc[eligible.variant.ne("No swaps")].iloc[0].variant
    look={str(k):p for k,p in options.items()}
    keys=(q.truth[m],q.positions[m],languages.get_indexer(inputs.source_language),q.language[m])
    w=official_weights(*keys[1:],len(languages))
    w/=w.sum()
    old_loss=bit_loss(prior["dev"][m],keys[0])
    report=[]
    for name,label in (("ranked baseline","No swaps"),("selected",selected),("best nonzero swap",trial)):
        p=look[label]
        loss=score_triples(p[m],*keys,len(languages))[0]
        err,size=inversion_rate(q,p)
        delta=w*(old_loss-bit_loss(p[m],keys[0]))
        paint_gain=np.bincount(keys[1],weights=delta)[np.unique(keys[1])]
        draw=np.random.default_rng(2089).choice(paint_gain,(17000,len(paint_gain)),replace=True).sum(1)
        lo,hi=np.quantile(draw,[.025,.975])
        report.append((name,label,loss,err*size,size,int(np.sum(p!=dev_base)),delta.sum(),lo,hi))
        if name!="ranked baseline":
            path=HERE/f"swaps_{name.replace(' ','_')}.zip"
            write_submission(inputs,p[m],path)
            np.testing.assert_allclose(read_predictions(path,inputs),p[m],atol=1e-12)
    cv.sort_values(["inversions","cv"]).to_csv(HERE/"swap_cv.csv",index=False)
    result=pd.DataFrame(report,columns=["model","setting","dev","inversions","pairs","changed","gain","lower","upper"])
    result.to_csv(HERE/"swap_dev.csv",index=False)
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
