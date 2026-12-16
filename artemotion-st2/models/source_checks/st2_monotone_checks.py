"""Calibrate revealed-vote forecasts without changing the previous ordering of languages."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics.pairwise import euclidean_distances
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, bit_loss, score_triples, simulate, write_submission
from st2_disagreement_calibration import official_weights
from st2_source_checks import HERE, WORK, average_experts
from st2_painting_shift import reduce_group


def isotonic(p,base,group):
    output=np.empty_like(base)
    for gid in range(group.max()+1):
        use=np.flatnonzero(group==gid)
        if not len(use):
            raise ValueError("An empty painting group is present")
        truth=IsotonicRegression().fit_transform(base[use],p[use])
        output[use]=truth
    return output


def affine(p,base,group):
    x=logit(base)
    y=logit(p)
    x0=reduce_group(x,group)
    y0=reduce_group(y,group)
    dx=x-x0
    dy=y-y0
    stretch=(.018+reduce_group(dx*dy,group))/(.018+reduce_group(dx*dx,group))
    return expit(y0+dx*stretch.clip(.20,2.50))


FAMILIES=("Bias-corrected observed-vote gate 4","Bias-corrected observed-vote gate 12",
          "Bias-corrected observed-vote gate 26","Observed-vote gate 0 / weight 0.2",
          "Observed-vote gate 4 / weight 0.2")


def structural(p,f,original,group):
    answers=average_experts(p,f,original)
    found={}
    for label in FAMILIES:
        for transform in (affine,isotonic):
            calibrated=transform(answers[label],original,group)
            for weight in (.20,.55,.85):
                found[f"{label} / {transform.__name__} / {weight:g}"]=(1.-weight)*original+weight*calibrated
    return found


def context(p,f,base,g,paint,genre):
    stack=reduce_group(p,g)
    b=reduce_group(base,g)
    dims=p.shape[1]
    risk=reduce_group(f[:,:dims],g)
    bias=reduce_group(f[:,dims:2*dims],g)
    grab=np.unique(g,return_index=True)[1]
    styles=pd.get_dummies(pd.Series(genre,dtype="category"),dtype=float).to_numpy()
    visual=stack[:,0]
    votes=stack[:,1]
    report=np.column_stack((b,visual,votes,(visual-votes)*2.,f[:,-2],f[:,-1]*3.,
                            bias[:,0],bias[:,1],bias[:,2],bias[:,3],risk[:,0],risk[:,1],risk[:,2],
                            styles[paint]*.55))
    return report[grab],paint[grab]


def neighbors(feature,label,weight,query,bandwidth,penalty):
    mean=feature.mean(0)
    sd=feature.std(0).clip(.045)
    x=((feature-mean)/sd).clip(-4.,4.).astype(np.float32)
    z=((query-mean)/sd).clip(-4.,4.).astype(np.float32)
    x[:,13:]*=.45
    z[:,13:]*=.45
    p=np.empty(len(z))
    for start in range(0,len(z),384):
        end=min(start+384,len(z))
        square=euclidean_distances(z[start:end],x,squared=True)
        squared_lo=np.partition(square,kth=61,axis=1)[:,61].clip(.05)
        scale=squared_lo*bandwidth
        kernel=np.exp(-square/scale[:,None])
        # Empirical-Bayes shrinkage keeps sparse neighborhoods near the previous system.
        p[start:end]=(kernel@(weight*label))/(kernel@weight+penalty)
    return p


def main():
    inputs,k,n,tr,paint,langs,_,q,index=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    genre=pd.Categorical(pd.read_csv(".st3-grid/annotations.csv",usecols=["painting","genre"])
                        .drop_duplicates("painting").set_index("painting").genre.reindex(paint)).codes
    base=np.load(HERE/"previous.npz")
    saved=np.load(HERE/"panel_dev.npz")
    final=structural(saved["p"],saved["f"],base["dev"],q.context)
    before=base["dev"]
    final["Previous model"]=before
    dev_x,_=context(saved["p"],saved["f"],before,q.context,q.positions,genre)
    blocks=[]
    context_start=0
    row_start=0
    for part,seed in CV_SEEDS:
        source=np.load(HERE/f"panel_{part}.npz")
        order=np.random.default_rng(part).permutation(tr)
        paint_groups=[]
        counter=0
        for fold in range(5):
            a=simulate(k,n,order[fold::5],3,seed+fold)
            paint_groups.append(a.context+counter)
            counter+=len(a.painting)
        group=np.concatenate(paint_groups)
        size=len(group)
        reference=base["cv"][row_start:row_start+size]
        row_start+=size
        rows=source["obs"]
        y=source["y"]
        pid=source["paint"]
        truth=(y[rows],pid[rows],source["source"],source["target_obs"])
        weight=official_weights(*truth[1:],len(langs))
        w=np.bincount(rows,weights=weight,minlength=len(y))
        w*=len(w)/w.sum()
        x, context_pid=context(source["p"],source["f"],reference,group,pid,genre)
        residual=np.bincount(group,weights=w*(y-reference))
        curvature=np.bincount(group,weights=w*reference*(1.-reference))
        delta=(residual/(curvature+.20)).clip(-1.25,1.25)
        options=structural(source["p"],source["f"],reference,group)
        blocks.append((options,rows,truth,reference,x,context_pid,delta,curvature,group+context_start))
        context_start+=len(x)
    assert row_start==len(base["cv"])
    x,pid,adjust,weight,g=map(np.concatenate,zip(*(item[4:] for item in blocks)))
    reference=np.concatenate([b[3] for b in blocks])
    out={label:np.concatenate([b[0][label] for b in blocks]) for label in blocks[0][0]}
    out["Previous model"]=reference
    train_paint=np.random.default_rng(8191).permutation(np.unique(pid))
    with threadpool_limits(limits=3):
        for bandwidth in (.65,1.3,2.6):
            # Only a training context's target votes determine its fitted residual.
            for penalty in (45.,160.):
                p=np.empty(len(x))
                for fold in range(5):
                    hold=np.isin(pid,train_paint[fold::5])
                    p[hold]=neighbors(x[~hold],adjust[~hold],weight[~hold],x[hold],bandwidth,penalty)
                at_dev=neighbors(x,adjust,weight,dev_x,bandwidth,penalty)
                label=f"Local revealed-vote check {bandwidth:g} / shrinkage {penalty:g}"
                out[label]=expit(logit(reference)+p[g])
                final[label]=expit(logit(before)+at_dev[q.context])
    compare=[]
    for label,p in out.items():
        cursor=0
        loss=[]
        for c,rows,truth,reference,*_ in blocks:
            values=p[cursor:cursor+len(reference)][rows]
            loss.append(score_triples(values,*truth,len(langs))[0])
            cursor+=len(reference)
        compare.append((label,np.mean(loss),*loss))
    table=pd.DataFrame(compare,columns=["model","cv","first","second"]).sort_values("cv")
    table.to_csv(HERE/"monotone_cv.csv",index=False)
    options={"previous":"Previous model","selected":table.iloc[0].model,
             "monotone expert projection":next(i for i in table.model if " / isotonic / " in i),
             "positive-slope calibration":next(i for i in table.model if " / affine / " in i),
             "local revealed-vote calibration":next(i for i in table.model if i.startswith("Local revealed-vote"))}
    key=(q.truth[index],q.positions[index],langs.get_indexer(inputs.source_language),q.language[index])
    w=official_weights(*key[1:],len(langs))
    w/=w.sum()
    reports=[]
    for variant,label in options.items():
        p=final[label]
        rank,total=inversion_rate(q,p)
        assert inversion_rate(q,before)==(rank,total)
        loss=score_triples(p[index],*key,len(langs))[0]
        diff=w*(bit_loss(before[index],key[0])-bit_loss(p[index],key[0]))
        per_paint=np.bincount(key[1],weights=diff)[np.unique(key[1])]
        sample=np.random.default_rng(775).choice(per_paint,(16000,len(per_paint)),replace=True).sum(1)
        lo,hi=np.quantile(sample,[.025,.975])
        reports.append((variant,label,loss,total*rank,total,diff.sum(),lo,hi))
        if variant!="previous":
            export=HERE/f"monotone_{variant.replace(' ','_')}.zip"
            write_submission(inputs,p[index],export)
            np.testing.assert_allclose(read_predictions(export,inputs),p[index],atol=1e-12)
    result=pd.DataFrame(reports,columns=["variant","model","dev","inversions","pairs","gain","lower","upper"])
    result.to_csv(HERE/"monotone_dev.csv",index=False)
    print(table.head(10).to_string(index=False),flush=True)
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
