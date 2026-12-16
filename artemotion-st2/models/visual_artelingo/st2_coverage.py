"""Test whether the set of eligible languages predicts hidden vote shares."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import inversion_rate
from st2 import bit_loss, score_triples, source_rows, write_submission
from st2_panel_calibration import OUT, data, fit
from st2_qwen_transfer import official_weights, small_panels


def coverage(q):
    observed = np.isfinite(q.source)
    available = observed.copy()
    available[q.context,q.language] = True
    return available


def signals(q,anchor):
    mask=coverage(q)[q.context].astype(float)
    observed=np.isfinite(q.source)
    source_mean=np.nanmean(q.source,axis=1)[q.context]
    source_sd=np.nanstd(q.source,axis=1)[q.context]
    mood=logit(anchor)
    sizes=mask.sum(1)
    coords=np.column_stack((np.ones(len(anchor)),source_mean-.68,source_sd-.18,(sizes-10.)/5.,
                            mood*.5,observed.sum(1)[q.context]/5.-1.))
    return mask,coords,q.language


def project(mask,center,directions):
    return ((mask-center)@directions).clip(-3.5,3.5)


def design(q,center,directions):
    mask,stats,target=q
    style=project(mask,center,directions)
    n_lang=len(center)
    roles=np.eye(n_lang)[target]
    cohort=np.column_stack((stats,style,style*stats[:,1,None],style*stats[:,2,None]))
    interaction=(roles[:,:,None]*np.column_stack((np.ones(len(mask)),style[:,:6]))[:,None,:]).reshape(len(mask),-1)
    return {"Coverage shift":cohort,"Language and coverage":np.column_stack((cohort,.75*interaction)),
            "Coverage interactions only":interaction}


def main():
    inputs,langs,train,qdev,row,anchor,_,keys,queries=data()
    raw=[signals(q,base) for _,_,q,base,_ in queries]
    xdev=signals(qdev,anchor)
    features=tuple(np.concatenate(col) for col in zip(*raw))
    y=np.concatenate([q.truth for _,_,q,_,_ in queries])
    p=np.concatenate([base for _,_,_,base,_ in queries])
    paint=np.concatenate([q.positions for _,_,q,_,_ in queries])
    trial=np.concatenate([q.trial for _,_,q,_,_ in queries])
    w=np.zeros(len(y))
    groups=[]
    cursor=0
    for j in range(2):
        tt=[]
        indices=[]
        for _,_,q,_,_ in queries[j*5:(j+1)*5]:
            i,s=source_rows(q)
            tt.append((q.truth[i],q.positions[i],s,q.language[i]))
            indices.append(cursor+i)
            cursor+=len(q.truth)
        truth=tuple(np.concatenate(a) for a in zip(*tt))
        idx=np.concatenate(indices)
        ow=official_weights(*truth[1:],len(langs))
        ow/=ow.sum()
        small=small_panels(truth,train,trial[idx],len(langs))
        np.add.at(w,idx,.5*(ow+small))
        groups.append((idx,truth,small))
    assert cursor==len(y)

    def matrices(fit_rows, x):
        _,first=np.unique(paint[fit_rows],return_index=True)
        panels=features[0][fit_rows][first]
        center=panels.mean(0)
        cover=panels-center
        value,vector=eigh((cover.T@cover)/len(cover),subset_by_index=(len(langs)-10,len(langs)-1))
        directions=vector[:,::-1]/value[::-1].clip(.08)**.5
        train_data=tuple(col[fit_rows] for col in features)
        return design(train_data,center,directions),design(x,center,directions)
 
    unique=np.random.default_rng(3155).permutation(np.unique(paint))
    settings=(180.,780.,3200.)
    validation={}
    with threadpool_limits(limits=4):
        for j in range(5):
            held=np.isin(paint,unique[j::5])
            live=~held
            tr,va=matrices(live,tuple(col[held] for col in features))
            for label in tr:
                for penalty in settings:
                    coeff=fit(tr[label],y[live],p[live],w[live],penalty)
                    entry=validation.setdefault((label,penalty),np.empty(len(y)))
                    entry[held]=va[label]@coeff
            print(f"Coverage validation {j+1}/5",flush=True)
        candidates={("Current submission",0.,0.):p}
        for (label,penalty),z in validation.items():
            for amount in (.35,.7,1.):
                candidates[label,penalty,amount]=expit(logit(p)+amount*z)
        stats=[]
        for configuration,values in candidates.items():
            risk=[]
            for idx,t,weights in groups:
                risk.append((score_triples(values[idx],*t,len(langs))[0],np.dot(weights,bit_loss(values[idx],t[0]))))
            a,b=np.mean(risk,axis=0)
            stats.append((*configuration,a,b,(a+b)/2.))
        cv=pd.DataFrame(stats,columns=["model","penalty","weight","cv","small_panels","criterion"]).sort_values("criterion")
        cv.to_csv(OUT/"coverage_cv.csv",index=False)
        print(cv.head(8).to_string(index=False),flush=True)
        tr,te=matrices(np.ones(len(y),bool),xdev)
        finalists=cv.groupby("model",sort=False).first().reset_index()
        diagnostics=[]
        saved={}
        reference=score_triples(anchor[row],*keys,len(langs))[0]
        np.testing.assert_allclose(reference,.689196242326315,atol=1e-10)
        before=bit_loss(anchor[row],keys[0])
        weight=official_weights(*keys[1:],len(langs))
        weight/=weight.sum()
        for model,penalty,strength,cv_score,_,_ in finalists.itertuples(index=False,name=None):
            pdev=anchor if model=="Current submission" else expit(logit(anchor)+strength*(te[model]@fit(tr[model],y,p,w,penalty)))
            saved[model]=pdev
            loss=score_triples(pdev[row],*keys,len(langs))[0]
            wrong,total=inversion_rate(qdev,pdev)
            delta=weight*(before-bit_loss(pdev[row],keys[0]))
            paint_score=np.bincount(keys[1],weights=delta)[np.unique(keys[1])]
            draw=np.random.default_rng(11193).choice(paint_score,(15000,len(paint_score)),replace=True).sum(1)
            low,high=np.quantile(draw,[.025,.975])
            diagnostics.append((model,penalty,strength,cv_score,loss,wrong*total,total,low,high))
            if loss<reference-1e-7:
                export=OUT/f"coverage_{model.lower().replace(' ','_')}.zip"
                write_submission(inputs,pdev[row],export)
                np.testing.assert_allclose(read_predictions(export,inputs),pdev[row],atol=1e-12)
        table=pd.DataFrame(diagnostics,columns=["model","penalty","weight","cv","dev","inversions","pairs","ci_low","ci_high"])
        table.to_csv(OUT/"coverage_dev.csv",index=False)
        np.savez_compressed(OUT/"coverage_forecasts.npz",**saved)
        print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
