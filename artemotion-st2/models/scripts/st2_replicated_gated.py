"""Predict replicated cross-language gaps from masked panels with a three-way pair loss."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, logsumexp
from scipy.stats import betabinom
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import crossfit_chart, fixed_chart, visual_features
from st2 import align_data, score_triples, simulate
from st2_local_covariance import group_mean, load_bank
from st2_panel_calibration import data
from st2_qwen_qlora_eval import compare_cv, incumbent_oof
from st2_qwen_transfer import inversions
from st2_visual_disagreement_only import lock_mean

WORK=Path(".st2-work")
OUTPUT=WORK/"replicated_gaps/gated"
REFERENCE=Path("deliverables/ST2_Development_0.6860.zip")


def pair_index(query, num_lang):
    groups=np.split(np.arange(len(query.language)),np.flatnonzero(np.diff(query.context))+1)
    pairs=[np.asarray(np.triu_indices(len(g),1)).T for g in groups]
    left=np.concatenate([g[t[:,0]] for g,t in zip(groups,pairs)])
    right=np.concatenate([g[t[:,1]] for g,t in zip(groups,pairs)])
    swap=query.language[left] > query.language[right]
    a=np.where(swap,right,left)
    b=np.where(swap,left,right)
    assert np.all(query.language[a]<query.language[b])
    category=query.language[a]*num_lang+query.language[b]
    return a,b,query.context[a],category


def context(query, chart, visual, location):
    raw=query.source
    visible=np.isfinite(raw)
    number=visible.sum(1)
    base=chart[location]
    forecast=expit(base)
    deviation=np.where(visible,raw-forecast,0.)
    consensus=deviation.sum(1)/number.clip(1)
    observed=np.nanmean(raw,axis=1)
    residual=np.where(visible,deviation-consensus[:,None],0.)
    spread=np.sqrt(np.sum(residual**2,axis=1)/number.clip(1))
    summary=np.column_stack((np.ones(len(raw)),3.*(observed-.65),
                             5.*(spread-.20),4.*consensus,
                             (number-6.)/4.,2.*(np.mean(forecast,axis=1)-.65)))
    design=np.column_stack((summary,residual*2.4, .20*visual[query.painting,1:21]))
    adjusted=base+.68*consensus[:,None]/(forecast*(1.-forecast)).clip(.12)
    return design, summary, adjusted


def labels(query, a, b, k, n, p0, repeat, threshold):
    pid=query.positions
    lang=query.language
    count=n[pid,lang]
    success=k[pid,lang]
    prior=expit(p0)
    population=np.arange(repeat+1)
    mass=betabinom.pmf(population[None,:],repeat,
                     (success+.5+1.8*prior)[:,None],(count-success+.5+1.8*(1.-prior))[:,None])
    relation=population[:,None]-population[None,:]
    positive=np.einsum("pi,ij,pj->p",mass[a],relation>=threshold,mass[b],optimize=True)
    negative=np.einsum("pi,ij,pj->p",mass[a],relation<=-threshold,mass[b],optimize=True)
    return np.column_stack((positive,negative,(1.-positive-negative).clip(0.,1.)))


class GapModel:
    """A conditional language profile plus pair effects for large, reproducible gaps."""
    def __init__(self, query, k, n, chart, visual, locations, repeat, threshold):
        num_lang=n.shape[1]
        x,summary,level=context(query,chart,visual,locations)
        a,b,c,category=pair_index(query,num_lang)
        left=query.language[a]
        right=query.language[b]
        base=level[c,left]-level[c,right]
        hit_a=c*num_lang+left
        hit_b=c*num_lang+right
        nt=len(x)*num_lang
        pair_array=summary[c,:4]
        y=labels(query,a,b,k,n,chart[locations[query.context],query.language],repeat,threshold)
        rich=np.column_stack((pair_array,np.abs(base)))
        counts=np.bincount(category,minlength=num_lang**2)
        sample=1./np.sqrt(np.bincount(c,minlength=len(x))[c]*counts[category])
        sample /= sample.sum()
        endpoint_shape=(x.shape[1],num_lang)
        pair_shape=(num_lang**2,pair_array.shape[1])
        endpoint_size=np.prod(endpoint_shape)
        pair_size=np.prod(pair_shape)
        reg_endpoint=.0007*np.ones(endpoint_shape)
        reg_endpoint[6:]=.0015
        reg_pair=.0015
        regularizer=np.r_[reg_endpoint.ravel(),np.full(pair_size,reg_pair),
                          np.full(rich.shape[1],.00018)]

        def unpack(theta):
            endpoint=theta[:endpoint_size].reshape(endpoint_shape)
            pair=theta[endpoint_size:endpoint_size+pair_size].reshape(pair_shape)
            intercept=theta[-rich.shape[1]:]
            return endpoint,pair,intercept

        def objective(theta):
            endpoint,pair,intercept=unpack(theta)
            levels=x@endpoint
            d=.72*base+levels[c,left]-levels[c,right]+np.sum(pair[category]*pair_array,axis=1)
            h=rich@intercept
            logits=np.column_stack((h+d,h-d,np.zeros(len(base))))
            p=log_softmax(logits,axis=1)
            loss=-np.sum(sample[:,None]*y*p)+.5*np.sum(regularizer*theta**2)
            err=sample[:,None]*(np.exp(p)-y)
            contrast=err[:,0]-err[:,1]
            end=(np.bincount(hit_a,weights=contrast,minlength=nt)-
                 np.bincount(hit_b,weights=contrast,minlength=nt)).reshape(levels.shape)
            pgrad=np.stack([np.bincount(category,weights=contrast*column,minlength=num_lang**2)
                            for column in pair_array.T],axis=1)
            out=np.r_[(x.T@end).ravel(),pgrad.ravel(),rich.T@(err[:,0]+err[:,1])]
            return loss,out+regularizer*theta

        start=np.zeros(len(regularizer))
        start[-rich.shape[1]]=-.6
        model=minimize(objective,start,jac=True,method="L-BFGS-B",
                       options={"maxiter":70,"ftol":1e-9})
        if not np.isfinite(model.fun):
            raise ValueError("Gap optimization failed.")
        self.endpoint,self.pair,self.intercept=unpack(model.x)

    def edges(self, query, chart, visual):
        num_lang=self.endpoint.shape[1]
        x,summary,level=context(query,chart,visual,np.arange(len(query.painting)))
        a,b,c,category=pair_index(query,num_lang)
        left=query.language[a]
        right=query.language[b]
        baseline=level[c,left]-level[c,right]
        centers=x@self.endpoint
        d=.72*baseline+centers[c,left]-centers[c,right]
        pair_array=summary[c,:4]
        d+=np.sum(self.pair[category]*pair_array,axis=1)
        h=np.column_stack((pair_array,np.abs(baseline)))@self.intercept
        logits=np.column_stack((h+d,h-d,np.zeros(len(d))))
        mass=np.exp(logsumexp(logits[:,:2],axis=1)-logsumexp(logits,axis=1))
        return a,b,c,d,mass


def project(q,anchor,edges,edge_trust=None):
    a,b,c,d,mass=edges
    output=np.zeros(len(anchor))
    neutral=logit(anchor)
    if edge_trust is None:
        edge_trust=np.ones(len(a))
    by_context=np.split(np.arange(len(anchor)),np.flatnonzero(np.diff(q.context))+1)
    begin=0
    for members in by_context:
        size=len(members)
        m=size*(size-1)//2
        if not m:
            continue
        sl=slice(begin,begin+m)
        i=a[sl]-members[0]
        j=b[sl]-members[0]
        weight=np.maximum(.15,mass[sl])*edge_trust[sl]
        desired=d[sl]-(neutral[a[sl]]-neutral[b[sl]])
        M=np.zeros((size,size))
        M[i,j]=M[j,i]=-weight
        np.fill_diagonal(M,.23-M.sum(1))
        rhs=np.bincount(i,weights=weight*desired,minlength=size)-np.bincount(j,weights=weight*desired,minlength=size)
        output[members]=np.linalg.solve(M,rhs)
        begin+=m
    assert begin==len(a)
    return output


def train_candidates(k,n,fit,q,p,vis,kernel,seed):
    assert set(fit).isdisjoint(q.painting)
    training=simulate(k,n,fit,3,seed)
    chart,_=crossfit_chart(k,n,fit,kernel)
    lookup=np.searchsorted(fit,training.painting)
    assert np.array_equal(fit[lookup],training.painting)
    held,*_=fixed_chart(k,n,fit,q.painting,kernel)
    candidates={"Reference":p}
    z=logit(p)
    estimates=[]
    for threshold in (1,2):
        model=GapModel(training,k,n,chart,vis,lookup,5,threshold)
        estimates.append(model.edges(q,held,vis))
    first,hard=estimates
    a,b,c,d,mass=hard
    assert all(np.array_equal(x,y) for x,y in zip(first[:3],hard[:3]))
    old_gap=z[a]-z[b]
    unanimous=np.sign(d)==np.sign(first[3])
    uncertain=np.exp(-(old_gap/.32)**2)
    spread=np.nanstd(q.source,axis=1)[c]
    trust={
        "Agreed near-ties":unanimous*uncertain,
        "Agreed near-ties with disagreement":unanimous*uncertain*np.clip((spread-.115)/.17,0.,1.),
        "Agreed reversal of near-ties":(unanimous & (d*old_gap < 0.))*uncertain,
        "Very small correction":np.ones(len(a)),
    }
    for mode,scale in trust.items():
        delta=project(q,p,hard,scale)
        for amount in (.07,.15,.25):
            candidates[f"{mode} / {amount:g}"]=lock_mean(z+amount*delta,p,q.context)
            if mode=="Very small correction":
                candidates[f"{mode} with level / {amount:g}"]=expit(z+amount*delta)
    return candidates


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    inputs,k,n,train,paints,lang,names,dev,row=align_data(
        ".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    _,_,_,_,_,_,_,keys,records=data()
    p=np.empty(len(dev.truth))
    p[row]=read_predictions(REFERENCE,inputs)
    with threadpool_limits(limits=3):
        kernel=load_bank(names)["Global pair rank"]
        anchor=incumbent_oof(train,[e[2] for e in records],lang)
        held={}
        for i,(seed,fold,q,*_) in enumerate(records):
            hold=np.random.default_rng(seed).permutation(train)[fold::5]
            fit=np.setdiff1d(train,hold)
            assert set(q.painting).issubset(hold)
            visual=visual_features(kernel,fit)
            held[i]=q,train_candidates(k,n,fit,q,anchor[i],visual,kernel,17301+i)
            print(f"Fold {i+1}/{len(records)} complete.",flush=True)
        folds,cv=compare_cv(held,lang,train)
        ref=cv[cv.model.eq("Reference")].iloc[0]
        cv["joint_gain"]=(cv.cv<ref.cv)&(cv.inversions<ref.inversions)
        cv["both_partitions"]=True
        for phase in (0,1):
            _,part=compare_cv({i:held[i] for i in range(phase*5,(phase+1)*5)},lang,train)
            control=part[part.model.eq("Reference")].iloc[0]
            valid=part.set_index("model")
            parity=(valid.cv<=control.cv)&(valid.inversions<=control.inversions)
            cv["both_partitions"] &= cv.model.map(parity)
            part.to_csv(OUTPUT/f"cv_partition_{phase}.csv",index=False)
        winner=cv[cv.joint_gain&cv.both_partitions].head(1)
        name=winner.model.item() if len(winner) else cv[cv.model.ne("Reference")].iloc[0].model
        cv["preselected"]=cv.model.eq(name)
        cv.to_csv(OUTPUT/"cv.csv",index=False)
        folds.to_csv(OUTPUT/"folds.csv",index=False)
        print(cv.to_string(index=False),flush=True)
        final=train_candidates(k,n,train,dev,p,visual_features(kernel,train),kernel,17455)
    result=[]
    for key,v in final.items():
        b=score_triples(v[row],*keys,len(lang))[0]
        wrong,pairs=inversions(dev,v)
        result.append((key,b,wrong,pairs,key==name))
    report=pd.DataFrame(result,columns=["model","dev","inversions","comparisons","preselected"])
    report=report.sort_values("dev")
    report.to_csv(OUTPUT/"dev.csv",index=False)
    np.savez_compressed(OUTPUT/"forecasts.npz",**final)
    print(report.to_string(index=False),flush=True)


if __name__=="__main__":
    run()
