"""Adapt ST2 forecasts using errors on the votes already revealed for each painting."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from refine import GradedTranslation, image_residual
from st2 import (MaskedPaintings, align_data, bit_loss, infer_source_counts, score_triples, simulate,
                 source_rows, visual_offset, visual_similarity, write_submission)
from st2_direct import basis, features, logistic_fit, training_panels
from st2_disagreement_calibration import official_weights


WORK=Path(".st2-work")
HERE=WORK/"source_checks"
ANNOTATION=Path(".st3-grid/annotations.csv")
PREVIOUS=Path("deliverables/ST2_Development_0.6911.zip")
MODELS=("visual Bayes","vote Bayes","contamination Bayes","global covariance",
        "genre covariance","direct visual","direct sources")


def leave_revealed_out(q):
    mask=np.isfinite(q.source)
    group,hold=np.nonzero(mask & (mask.sum(1)>1)[:,None])
    observed=q.source[group,hold]
    reduced=q.source[group].copy()
    reduced[np.arange(len(group)),hold]=np.nan
    return MaskedPaintings(q.painting[group],reduced,np.arange(len(group)),hold,None),group,observed


def covariance_chart(k,n,fit,image_prior,genre,regularization=60.):
    enabled=(n[fit]>=5).astype(float)
    votes=k[fit]/n[fit].clip(1.)
    residual=(votes-image_prior[fit])*enabled
    count=enabled.sum(0).clip(1.)
    means=residual.sum(0)/count
    residual-=means*enabled
    bernoulli=image_prior[fit]*(1.-image_prior[fit])/n[fit].clip(1.)

    def estimate(mask,anchor):
        e=enabled[mask]
        r=residual[mask]
        evidence=e.T@e
        raw=r.T@r
        correction=np.sum(bernoulli[mask]*e,axis=0)
        raw.flat[::len(raw)+1]-=correction
        raw=(raw+regularization*anchor)/(evidence+regularization)
        values,vectors=np.linalg.eigh(raw)
        return (vectors*values.clip(.006,.15))@vectors.T

    global_cov=estimate(np.ones(len(fit),bool),.020*np.eye(n.shape[1]))
    cases=np.unique(genre)
    local={c:estimate(genre[fit]==c,global_cov) if (genre[fit]==c).sum()>=45 else global_cov
           for c in cases}
    return global_cov,local


class Experts:
    def __init__(self,k,n,fit,kernel,genre,genre_design):
        self.g=GradedTranslation(k,n,fit)
        self.visual=visual_offset(kernel,fit,self.g,5.)
        self.shift=image_residual(kernel,k,n,fit,self.g,5.)
        self.image_prior=expit(self.g.bias+self.g.slope*self.visual[:,None]+self.shift)
        # Remove the fitted painting's own common vote component when estimating cross-language covariance.
        gram=kernel[np.ix_(fit,fit)].copy()
        gram.flat[::len(fit)+1]+=5.
        factor=cho_factor(gram)
        beta=cho_solve(factor,self.g.locations)
        influence=np.diag(cho_solve(factor,np.eye(len(fit))))
        mood=self.g.locations-beta/influence
        prior=self.image_prior.copy()
        prior[fit]=expit(self.g.bias+self.g.slope*mood[:,None]+.70*self.shift[fit])
        self.covariance,self.by_genre=covariance_chart(k,n,fit,prior,genre)
        self.genre=genre
        self.genre_design=genre_design
        self.features=basis(kernel,fit,55)
        train,w=training_panels(k,n,fit,.45,repeats=5)
        supported=n[fit]>=5
        self.rates=((k[fit]*supported).sum(0)+6.)/((n[fit]*supported).sum(0)+10.)
        self.fit_counts=n[fit]
        self.regression={}
        for evidence,penalty in (("vision",40.),("panel",55.)):
            d=features(train,self.features,genre_design,self.rates,self.fit_counts,evidence,None)
            self.regression[evidence]=logistic_fit(d,train,w,penalty)

    def all_bayes(self,q,contamination,visual):
        k,n=infer_source_counts(q.source)
        m=self.g
        offset=np.sqrt(2.)*m.width*.90*m.nodes
        locations=offset[None,:]+(self.visual[q.painting,None] if visual else np.zeros((len(n),1)))
        logits=m.bias[None,None,:]+locations[...,None]*m.slope
        if visual:
            logits+=self.shift[q.painting,None,:]
        prob=expit(logits)
        evidence=k[:,None]*logits-n[:,None]*np.logaddexp(0,logits)
        if contamination:
            # This constant is the beta-binomial probability relative to the omitted binomial coefficient.
            from scipy.special import betaln
            uniform=betaln(k+1.,n-k+1.)
            evidence=np.logaddexp(np.log1p(-contamination)+evidence,np.log(contamination)+uniform[:,None])
        posterior=.65*evidence.sum(2)+m.log_weight
        mass=np.exp(posterior-logsumexp(posterior,axis=1,keepdims=True))
        return np.einsum('nh,nhl->nl',mass,prob)

    def forecast(self,q):
        k,n=infer_source_counts(q.source)
        visual=self.all_bayes(q,0.,True)
        vote=self.all_bayes(q,0.,False)
        contamination=self.all_bayes(q,.16,True)
        estimates=[a[q.context,q.language] for a in (visual,vote,contamination)]
        global_cov,genre_cov=np.empty_like(visual),np.empty_like(visual)
        for j,(pid,proportion) in enumerate(zip(q.painting,q.source)):
            observed=np.flatnonzero(np.isfinite(proportion))
            initial=self.image_prior[pid]
            deviation=proportion[observed]-initial[observed]
            noise=(initial*(1.-initial))[observed]/n[j,observed]+.012
            for c,result in ((self.covariance,global_cov),(self.by_genre[self.genre[pid]],genre_cov)):
                matrix=c[np.ix_(observed,observed)]+np.diag(noise)
                result[j]=initial+c[:,observed]@np.linalg.solve(matrix,deviation)
        estimates.extend(a[q.context,q.language] for a in (global_cov,genre_cov))
        for evidence,beta in self.regression.items():
            x=features(q,self.features,self.genre_design,self.rates,self.fit_counts,evidence,None)
            estimates.append(expit(np.einsum("ij,ij->i",x[q.context],beta[q.language])))
        return np.column_stack(estimates).clip(.015,.985)

    def encode(self,q):
        predictions=self.forecast(q)
        cavity,group,y=leave_revealed_out(q)
        p=self.forecast(cavity)
        loss=bit_loss(p,y[:,None])
        # Center within each withheld revealed vote, then shrink panels with weak evidence.
        risk=loss-loss.mean(1,keepdims=True)
        counts=np.bincount(group,minlength=len(q.painting))
        expanded=np.zeros((len(q.painting),len(MODELS)))
        np.add.at(expanded,group,risk)
        expanded/=counts[:,None]+3.
        error=y[:,None]-p
        bias=np.zeros_like(expanded)
        np.add.at(bias,group,error)
        bias/=counts[:,None]+3.
        source_spread=np.nanstd(q.source,axis=1)
        dispersion=(np.nan_to_num(source_spread)-.16).clip(-.16,.25)
        diagnostics=np.column_stack((expanded,bias,counts/5,dispersion))
        return predictions,diagnostics[q.context]


def inversion_keys(q):
    groups=np.split(np.arange(len(q.truth)),np.flatnonzero(np.diff(q.context))+1)
    a,b=[],[]
    for ids in groups:
        left,right=np.where(q.truth[ids,None]-q.truth[ids]>=.40-1e-9)
        a.extend(ids[left])
        b.extend(ids[right])
    return np.asarray(a,dtype=int),np.asarray(b,dtype=int)


def collect():
    inputs,k,n,tr,paint,langs,paths,dev,index=align_data(ANNOTATION,WORK/"st2_dev_inputs.csv","dev")
    genres=pd.read_csv(ANNOTATION,usecols=["painting","genre"]).drop_duplicates("painting").set_index("painting").genre
    genre=pd.Categorical(genres.reindex(paint)).codes
    design=pd.get_dummies(genre,dtype=float).to_numpy()
    fold_files=[]
    with threadpool_limits(limits=3):
        kernel=visual_similarity(Path(".st3-grid/advanced"),paths)
        for partition,seed in CV_SEEDS:
            name=HERE/f"panel_{partition}.npz"
            fold_files.append(name)
            if name.is_file():
                continue
            order=np.random.default_rng(partition).permutation(tr)
            outputs=defaultdict(list)
            count=0
            for fold in range(5):
                held=order[fold::5]
                q=simulate(k,n,held,3,seed+fold)
                fit=Experts(k,n,np.setdiff1d(tr,held),kernel,genre,design)
                p,f=fit.encode(q)
                row,s=source_rows(q)
                a,b=inversion_keys(q)
                for key,value in (
                    ("p",p),("f",f),("y",q.truth),("obs",row+count),("target_obs",q.language[row]),
                    ("source",s),("paint",q.positions),("lang",q.language),("left",a+count),("right",b+count),
                ):
                    outputs[key].append(value)
                count+=len(q.truth)
                print(f"EXPERTS {partition} {fold+1}/5",flush=True)
            np.savez_compressed(name,**{k:np.concatenate(v) for k,v in outputs.items()})
        final=HERE/"panel_dev.npz"
        if not final.is_file():
            fit=Experts(k,n,tr,kernel,genre,design)
            prediction,diagnostic=fit.encode(dev)
            np.savez_compressed(final,p=prediction,f=diagnostic)
    return fold_files,final,(inputs,langs,dev,index)


def probability_features(p,f,reference):
    """Represent how far expert votes and their local accuracy move the previous forecast."""
    count=p.shape[1]
    g=logit(p)-logit(reference.clip(.01,.99))[:,None]
    ordinary=g.clip(-1.,1.)
    errors=f[:,:count]
    residual=f[:,count:2*count]
    shift=np.column_stack((2.4*errors, 3.*residual, f[:,-1]*3.))
    core=np.column_stack((ordinary, 6.*errors*ordinary, 8.*residual*ordinary,
                           2.2*f[:,-1,None]*ordinary))
    return ordinary,core,shift


def optimize(x,start,y,w,penalty):
    size=x.shape[1]
    normal=np.full(size,penalty)
    normal[len(MODELS):]*=1.8

    def objective(parameter):
        eta=start+x@parameter
        error=w*(expit(eta)-y)
        loss=w@(np.logaddexp(0.,eta)-y*eta)
        return loss+.5*normal@(parameter**2),x.T@error+normal*parameter

    result=minimize(objective,np.zeros(size),jac=True,method="L-BFGS-B",
                    options={"maxiter":85,"ftol":1e-11})
    if not np.isfinite(result.x).all():
        raise ValueError("Nonfinite parameters")
    return result.x


def average_experts(p,f,old):
    answers={"Previous model":old}
    for ID,name in enumerate(MODELS):
        answers[name]=p[:,ID]
    p_risk=f[:,:len(MODELS)]
    p_bias=f[:,len(MODELS):2*len(MODELS)]
    for strength in (0.,4.,12.,26.):
        raw=-strength*p_risk
        weight=np.exp(raw-logsumexp(raw,axis=1,keepdims=True))
        q=(p*weight).sum(1)
        for frac in (.20,.55,1.):
            answers[f"Observed-vote gate {strength:g} / weight {frac:g}"]=(1.-frac)*old+frac*q
        if strength:
            # Modify the previous predictor only by the part attributable to revealed-vote checks.
            shift=(logit(q)-logit(p.mean(1))).clip(-.6,.6)
            for amount in (.50,1.25):
                answers[f"Observed-vote correction {strength:g} / weight {amount:g}"]=expit(logit(old.clip(.01,.99))+amount*shift)
            after=q+(p_bias*weight).sum(1)
            after=after.clip(.015,.985)
            answers[f"Bias-corrected observed-vote gate {strength:g}"]=.75*old+.25*after
    return answers


def inspect():
    fold_paths,dev_file,(inputs,langs,q,m)=collect()
    cache=HERE/"previous.npz"
    if not cache.is_file():
        print("EXPERT_CACHE_COMPLETE",flush=True)
        return
    previous=np.load(cache,allow_pickle=False)
    dev=np.load(dev_file,allow_pickle=False)
    summary=[np.load(file,allow_pickle=False) for file in fold_paths]
    cursor=0
    datasets=[]
    for r in summary:
        obs=r["obs"]
        painting=r["paint"]
        y=r["y"]
        old=previous["cv"][cursor:cursor+len(y)]
        cursor+=len(y)
        keys=(y[obs],painting[obs],r["source"],r["target_obs"])
        weight=official_weights(*keys[1:],len(langs))
        w=np.bincount(obs,weights=weight,minlength=len(y))
        w*=len(w)/w.sum()
        datasets.append((r["p"],r["f"],old,y,painting,w,keys,obs,r["left"],r["right"]))
    assert cursor==len(previous["cv"])
    p,f,old,y,pid,weights=map(np.concatenate,zip(*(x[:6] for x in datasets)))
    best=previous["dev"]
    scores=average_experts(p,f,old)
    dev_scores=average_experts(dev["p"],dev["f"],best)
    tx=probability_features(p,f,old)
    dx=probability_features(dev["p"],dev["f"],best)
    z,dz=logit(old.clip(.01,.99)),logit(best.clip(.01,.99))
    groups=np.random.default_rng(8173).permutation(np.unique(pid))
    with threadpool_limits(limits=3):
        for index,name in enumerate(("Global stack","Learned vote-check gate","Observed-vote bias check")):
            x,eval_x=tx[index],dx[index]
            for penalty in (140.,650.,2400.):
                probability=np.empty(len(y))
                for fold in range(5):
                    held=np.isin(pid,groups[fold::5])
                    coeff=optimize(x[~held],z[~held],y[~held],weights[~held],penalty)
                    probability[held]=expit(z[held]+(x[held]@coeff).clip(-.55,.55))
                coeff=optimize(x,z,y,weights,penalty)
                label=f"{name} / ridge {penalty:g}"
                scores[label]=probability
                dev_scores[label]=expit(dz+(eval_x@coeff).clip(-.55,.55))
    by_candidate=[]
    for label,predictions in scores.items():
        control,mis,cursor=[],[],0
        for chunk in datasets:
            y_chunk,keys,idx,left,right=chunk[3],*chunk[6:]
            part=predictions[cursor:cursor+len(y_chunk)]
            cursor+=len(y_chunk)
            control.append(score_triples(part[idx],*keys,len(langs))[0])
            mis.append(np.mean((part[left]<part[right])+.50*(part[left]==part[right])))
        by_candidate.append((label,np.mean(control),np.mean(mis)))
    selection=pd.DataFrame(by_candidate,columns=["model","cv","inversions"]).sort_values("cv")
    selection.to_csv(HERE/"cv.csv",index=False)
    choices={"previous":"Previous model","selected":selection.iloc[0].model,
             "static pool":next(x for x in selection.model if x.startswith(("Global stack","Observed-vote gate 0"))),
             "gated by revealed votes":next(x for x in selection.model if x.startswith(("Learned vote-check","Observed-vote correction","Observed-vote bias",
                                                                                           "Observed-vote gate 4","Observed-vote gate 12","Observed-vote gate 26",
                                                                                           "Bias-corrected"))),
             "gated by revealed votes, ranking":next(x for x in selection.sort_values("inversions").model
                                                        if x.startswith(("Learned vote-check","Observed-vote correction","Observed-vote bias",
                                                                         "Observed-vote gate 4","Observed-vote gate 12","Observed-vote gate 26",
                                                                         "Bias-corrected")))}
    keys=(q.truth[m],q.positions[m],langs.get_indexer(inputs.source_language),q.language[m])
    official=official_weights(*keys[1:],len(langs))
    official/=official.sum()
    results=[]
    for name,label in choices.items():
        full=dev_scores[label]
        prob=full[m]
        n,den=inversion_rate(q,full)
        loss=score_triples(prob,*keys,len(langs))[0]
        gain=official*(bit_loss(best[m],keys[0])-bit_loss(prob,keys[0]))
        painting=np.bincount(keys[1],weights=gain)[np.unique(keys[1])]
        draws=np.random.default_rng(361).choice(painting,(16000,len(painting)),replace=True).sum(1)
        lo,hi=np.quantile(draws,[.025,.975])
        result=(name,label,loss,n*den,den,float(gain.sum()),lo,hi)
        results.append(result)
        if name!="previous":
            target=HERE/(name.split(",")[0].replace(" ","_")+("_rank" if name.endswith("ranking") else "")+".zip")
            write_submission(inputs,prob,target)
            np.testing.assert_allclose(read_predictions(target,inputs),prob,atol=1e-12)
    table=pd.DataFrame(results,columns=["variant","model","dev","inversions","pairs","gain","lower","upper"])
    table.to_csv(HERE/"dev.csv",index=False)
    np.savez_compressed(HERE/"dev_probabilities.npz",**dev_scores)
    print(selection.head(12).to_string(index=False),flush=True)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    inspect()
