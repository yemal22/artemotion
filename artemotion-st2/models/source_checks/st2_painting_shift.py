"""Use revealed-vote checks to improve calibration while preserving language rankings."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, bit_loss, score_triples, simulate, write_submission
from st2_disagreement_calibration import official_weights
from st2_source_checks import HERE, WORK, average_experts, optimize


def reduce_group(value, group):
    """Repeat each painting's group mean for all of its target languages."""
    if value.ndim==1:
        return (np.bincount(group,weights=value)/np.bincount(group))[group]
    return np.column_stack([reduce_group(value[:,j],group) for j in range(value.shape[1])])


def recenter(own, target_mean, group):
    """Use a common shift on the logit scale so the ordering is exactly preserved."""
    anchor=logit(own.clip(.01,.99))
    desired=reduce_group(target_mean, group)
    by=np.bincount(group,weights=desired)
    offset=np.zeros(len(by))
    for _ in range(8):
        p=expit(anchor+offset[group])
        delta=by-np.bincount(group,weights=p)
        trust=np.bincount(group,weights=p*(1.-p)).clip(1e-8)
        offset+=(delta/trust).clip(-.85,.85)
    p=expit(anchor+offset[group])
    np.testing.assert_allclose(np.bincount(group,weights=p),by,atol=1e-8)
    return p


def simple_shifts(p,f,old,group):
    variants=average_experts(p,f,old)
    result={"Previous model":old}
    for kind in ("Bias-corrected observed-vote gate 4","Bias-corrected observed-vote gate 12",
                 "Bias-corrected observed-vote gate 26","Observed-vote gate 4 / weight 0.2",
                 "Observed-vote gate 0 / weight 0.2","visual Bayes","vote Bayes"):
        shift=(logit(variants[kind])-logit(old)).clip(-.65,.65)
        center=reduce_group(shift,group)
        for strength in (.35,.75,1.):
            result[f"{kind} / common shift {strength:g}"]=expit(logit(old)+strength*center)
        if kind.startswith("Bias-corrected"):
            result[f"{kind} / matched mean"]=recenter(old,variants[kind],group)
    return result


def design(p,f,old,group):
    center_logit=reduce_group(logit(old),group)
    disagreement=f[:,-1]
    differences=reduce_group(logit(p)-logit(old)[:,None],group).clip(-.75,.75)
    risk=f[:,:p.shape[1]]
    source_bias=f[:,p.shape[1]:2*p.shape[1]]
    counts=f[:,-2]
    panel=np.column_stack((np.ones(len(old)),center_logit*.45,disagreement*2.,
                           (counts-1.)*.7,center_logit*disagreement,
                           3.5*source_bias,4.*risk))
    return differences,np.column_stack((differences,panel,differences*risk*4.))


def run():
    inputs,k,n,tr,_,langs,_,dev,index=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    reference=np.load(HERE/"previous.npz",allow_pickle=False)
    cv=reference["cv"]
    previous=reference["dev"]
    forecast_dev=np.load(HERE/"panel_dev.npz",allow_pickle=False)
    finalized=simple_shifts(forecast_dev["p"],forecast_dev["f"],previous,dev.context)
    dx=design(forecast_dev["p"],forecast_dev["f"],previous,dev.context)
    all_data=[]
    global_cursor=0
    selection_data=[]
    for partition, mask in CV_SEEDS:
        output=np.load(HERE/f"panel_{partition}.npz",allow_pickle=False)
        order=np.random.default_rng(partition).permutation(tr)
        p=output["p"]
        raw=output["f"]
        cursor=0
        painting=[]
        group_list=[]
        group_offset=0
        for fold in range(5):
            q=simulate(k,n,order[fold::5],3,mask+fold)
            painting.append(q.positions)
            group_list.append(q.context+group_offset)
            group_offset+=len(q.painting)
            cursor+=len(q.language)
        c=np.concatenate(group_list)
        positions=np.concatenate(painting)
        np.testing.assert_array_equal(positions,output["paint"])
        y=output["y"]
        row=output["obs"]
        old=cv[global_cursor:global_cursor+cursor]
        global_cursor+=cursor
        keys=(y[row],positions[row],output["source"],output["target_obs"])
        weight=official_weights(*keys[1:],len(langs))
        w=np.bincount(row,weights=weight,minlength=len(y))
        w*=len(y)/w.sum()
        all_data.append((p,raw,old,y,positions,w,c,keys,row))
        selection_data.append(simple_shifts(p,raw,old,c))
    assert global_cursor==len(cv)
    score={label:np.concatenate([s[label] for s in selection_data]) for label in finalized}
    pos,y,w,old=(np.concatenate([x[i] for x in all_data]) for i in (4,3,5,2))
    z=logit(old)
    dev_z=logit(previous)
    da=[design(x[0],x[1],x[2],x[6]) for x in all_data]
    cv_features=[np.concatenate([x[i] for x in da]) for i in range(2)]
    paintings=np.random.default_rng(6515).permutation(np.unique(pos))
    with threadpool_limits(limits=3):
        for label,x,test_x in zip(("Mean-expert evidence","Revealed-vote calibration"),cv_features,dx):
            for ridge in (230.,950.,3800.):
                out=np.zeros(len(y))
                for f in range(5):
                    hold=np.isin(pos,paintings[f::5])
                    beta=optimize(x[~hold],z[~hold],y[~hold],w[~hold],ridge)
                    out[hold]=expit(z[hold]+(x[hold]@beta).clip(-.45,.45))
                name=f"{label} / ridge {ridge:g}"
                score[name]=out
                coeff=optimize(x,z,y,w,ridge)
                finalized[name]=expit(dev_z+(test_x@coeff).clip(-.45,.45))
    records=[]
    for label,value in score.items():
        position=0
        results=[]
        for a in all_data:
            n=len(a[3])
            q=value[position:position+n][a[-1]]
            position+=n
            results.append(score_triples(q,*a[-2],len(langs))[0])
        records.append((label,np.mean(results),*results))
    ranked=pd.DataFrame(records,columns=["mode","cv","cv_first","cv_second"]).sort_values("cv")
    ranked.to_csv(HERE/"shift_cv.csv",index=False)
    names={"previous":"Previous model","selected":ranked.iloc[0]["mode"],
           "revealed-vote calibration":next(x for x in ranked["mode"] if x.startswith("Revealed-vote calibration")),
           "bias-checked source votes":next(x for x in ranked["mode"] if x.startswith("Bias-corrected")),
           "consensus with a source check":next(x for x in ranked["mode"] if x.startswith("Observed-vote gate 4"))}
    keys=(dev.truth[index],dev.positions[index],langs.get_indexer(inputs.source_language),dev.language[index])
    weights=official_weights(*keys[1:],len(langs))
    weights/=weights.sum()
    orig=bit_loss(previous[index],keys[0])
    dev_table=[]
    for label,key in names.items():
        candidate=finalized[key]
        p=candidate[index]
        loss=score_triples(p,*keys,len(langs))[0]
        a,b=inversion_rate(dev,candidate)
        prev_a,prev_b=inversion_rate(dev,previous)
        assert a==prev_a and b==prev_b
        delta=weights*(orig-bit_loss(p,keys[0]))
        cluster=np.bincount(keys[1],weights=delta)[np.unique(keys[1])]
        draw=np.random.default_rng(669).choice(cluster,(15000,len(cluster)),replace=True).sum(1)
        lo,hi=np.quantile(draw,[.025,.975])
        dev_table.append((label,key,loss,a*b,b,delta.sum(),lo,hi))
        if label!="previous":
            output=HERE/f"shift_{label.replace(' ','_')}.zip"
            write_submission(inputs,p,output)
            np.testing.assert_allclose(read_predictions(output,inputs),p,atol=1e-12)
    report=pd.DataFrame(dev_table,columns=["variant","model","dev","inversions","pairs","gain","lower","upper"])
    report.to_csv(HERE/"shift_dev.csv",index=False)
    np.savez_compressed(HERE/"shift_dev_probabilities.npz",**finalized)
    print(ranked.head(12).to_string(index=False),flush=True)
    print(report.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
