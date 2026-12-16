"""Learn between-language visual differences with a fixed per-painting mean."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS
from refine import GradedTranslation
from st2 import align_data, bit_loss, score_triples, simulate, source_rows, write_submission
from st2_qwen_transfer import official_weights, small_panels
from st2_small_swaps import selected_calibration
from st2_source_checks import HERE, WORK, inversion_keys

OUT = WORK / "visual_artelingo"
INCUMBENT = Path("deliverables/ST2_Development_0.6892.zip")


def group_mean(value, group):
    return (np.bincount(group,weights=value)/np.bincount(group))[group]


def normalize(data, train):
    centered = data-data[train].mean(0)
    return centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(1e-5)


def contrasts(block):
    shaped = block.reshape(len(block), 3, -1)
    return (shaped-shaped.mean(1, keepdims=True)).reshape(len(block), -1)


def feature_bank(bank, train):
    frozen = normalize(bank["f"], train)
    adapted = normalize(bank["g"], train)
    score = normalize(contrasts(bank["a"]), train)
    attention = normalize(contrasts(bank["s"]), train)
    spatial = np.column_stack((.8*score,.60*attention))
    x = frozen[train]
    gram = x.T @ x
    gram.flat[::len(gram)+1] += 1.50
    untouched = normalize(spatial-frozen@cho_solve(cho_factor(gram),x.T@spatial[train]),train)
    return {
        "Frozen backbone":frozen,
        "Fine-tuned global":adapted,
        "Emotion contrasts":spatial,
        "Emotion contrasts beyond frozen visual features":untouched,
    }


def components(features, train, dim=48):
    f = features[train]
    covariance = f.T@f
    take = min(dim, len(covariance))
    value,vec = eigh(covariance,subset_by_index=(len(covariance)-take,len(covariance)-1))
    return (features@vec)/(value.clip(.8)/len(train))**.32


def learn_differences(features,k,n,model,penalty):
    mass = n * np.where(n>=5,1.,.32)
    p = expit(model.bias+model.slope*model.locations[:, None])
    w = mass*p*(1.-p)
    target = (k-n*p)*np.where(n>=5,1.,.32)/w.clip(.06)
    target = target.clip(-2.8,2.8)
    total = w.sum(1,keepdims=True).clip(1e-8)
    target -= (w*target).sum(1,keepdims=True)/total
    reg = np.sqrt(w.sum(0).max()/w.sum(0).clip(1.))
    shape=(features.shape[1], n.shape[1])

    def objective(theta):
        coeff = theta.reshape(shape)
        error = features@coeff-target
        error -= (w*error).sum(1,keepdims=True)/total
        loss = .5*(w*error**2).sum()+.5*penalty*(reg*coeff**2).sum()
        gradient = features.T@(w*error)+penalty*coeff*reg
        return loss,gradient.ravel()

    fit=minimize(objective,np.zeros(np.prod(shape)),jac=True,method="L-BFGS-B",
                 options={"maxiter":80,"ftol":1e-9})
    if not np.isfinite(fit.fun):
        raise RuntimeError("Nonfinite paired contrast fit.")
    return fit.x.reshape(shape)


def lock_mean(log_odds,anchor,g):
    goal=group_mean(anchor,g)
    z=log_odds.copy()
    for _ in range(12):
        p=expit(z)
        delta=(group_mean(p,g)-goal)/group_mean(p*(1.-p),g).clip(1e-5)
        z-=delta.clip(-1.,1.)
    p=expit(z)
    np.testing.assert_allclose(group_mean(p,g),goal,atol=1e-8)
    return p


def predict(k,n,training,q,bank,anchor):
    model=GradedTranslation(k,n,training)
    old=model.posterior(q,width_multiplier=.90,reliability=.65)
    candidates={"Current submission":anchor}
    base=logit(anchor.clip(.01,.99))
    for family,features in feature_bank(bank,training).items():
        x=components(features,training)
        for ridge in (90.,400.):
            fitted=learn_differences(x[training],k[training],n[training],model,ridge)
            delta=(x@fitted).clip(-1.,1.)
            for method in ("Direct contrasts","Conditioned on source votes"):
                if method=="Direct contrasts":
                    perturb=delta[q.positions,q.language]
                else:
                    after=model.posterior(q,width_multiplier=.90,reliability=.65,residual=delta)
                    perturb=logit(after.clip(.01,.99))-logit(old.clip(.01,.99))
                perturb=(perturb-group_mean(perturb,q.context)).clip(-.75,.75)
                for mix in (.18,.45,.85):
                    name=f"{family} / {method} / penalty {ridge:g} / weight {mix:g}"
                    candidates[name]=lock_mean(base+mix*perturb,anchor,q.context)
    return candidates


def inversion_count(p,left,right):
    gap=p[left]-p[right]
    return ((gap<0)+.5*(gap==0)).sum()


def main():
    inputs,k,n,train,_,langs,path,dev,rows=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    with np.load(OUT/"adapted.npz",allow_pickle=False) as buf:
        bank={name:buf[name].astype(np.float64) for name in "agsf"}
        np.testing.assert_array_equal(buf["names"],path.to_numpy(dtype=str))
    previous=np.load(HERE/"previous.npz")
    source_dev=np.load(HERE/"panel_dev.npz")
    incumbent=selected_calibration(source_dev["p"],previous["dev"],dev.context)
    np.testing.assert_allclose(incumbent[rows],read_predictions(INCUMBENT,inputs),atol=1e-12)
    cv_results=[]
    cursor=0
    with threadpool_limits(limits=4):
        for seed,mask_seed in CV_SEEDS:
            order=np.random.default_rng(seed).permutation(train)
            cache=np.load(HERE/f"panel_{seed}.npz")
            start=0
            data,times=[],[]
            probabilities=defaultdict(list)
            errors=defaultdict(float)
            total=0
            for fold in range(5):
                held=order[fold::5]
                q=simulate(k,n,held,3,mask_seed+fold)
                num=len(q.truth)
                span=slice(start,start+num)
                np.testing.assert_allclose(q.truth,cache["y"][span],atol=1e-12)
                anchor=selected_calibration(cache["p"][span],previous["cv"][cursor:cursor+num],q.context)
                values=predict(k,n,np.setdiff1d(train,held),q,bank,anchor)
                i,s=source_rows(q)
                left,right=inversion_keys(q)
                data.append((q.truth[i],q.positions[i],s,q.language[i]))
                times.append(q.trial[i])
                total+=len(left)
                for name,p in values.items():
                    probabilities[name].append(p[i])
                    errors[name]+=inversion_count(p,left,right)
                start+=num
                cursor+=num
                print(f"Disagreement experiment fold {seed} {fold+1}/5",flush=True)
            truth=[np.concatenate(col) for col in zip(*data)]
            small=small_panels(truth,train,np.concatenate(times),len(langs))
            cv={}
            for name,pieces in probabilities.items():
                pred=np.concatenate(pieces)
                cv[name]=score_triples(pred,*truth,len(langs))[0],np.dot(small,bit_loss(pred,truth[0])),errors[name]/total
            cv_results.append(cv)
        assert cursor==len(previous["cv"])
        result=pd.DataFrame([(name,*np.mean([a[name] for a in cv_results],axis=0)) for name in cv_results[0]],
                            columns=["model","cv","small_panels","inversions"])
        result["criterion"]=(result.cv+result.small_panels)/2.
        result=result.sort_values("criterion")
        result.to_csv(OUT/"disagreement_cv.csv",index=False)
        print(result.head(10).to_string(index=False),flush=True)
        limit=result.loc[result.model.eq("Current submission"),"criterion"].iat[0]+.00035
        rank=result[result.criterion.le(limit)].sort_values(["inversions","criterion"])
        finalists={"Baseline":"Current submission","CV selected":result.iloc[0].model,"Rank selected":rank.iloc[0].model}
        for family in feature_bank(bank,train):
            finalists[family]=next(name for name in result.model if name.startswith(family+" /"))
        estimates=predict(k,n,train,dev,bank,incumbent)
    check=(dev.truth[rows],dev.positions[rows],langs.get_indexer(inputs.source_language),dev.language[rows])
    w=official_weights(*check[1:],len(langs))
    w/=w.sum()
    left,right=inversion_keys(dev)
    before=bit_loss(incumbent[rows],check[0])
    records=[]
    saved={}
    for label,setting in finalists.items():
        p=estimates[setting]
        saved[label]=p
        score=score_triples(p[rows],*check,len(langs))[0]
        gain=w*(before-bit_loss(p[rows],check[0]))
        per_paint=np.bincount(check[1],weights=gain)[np.unique(check[1])]
        draw=np.random.default_rng(9023).choice(per_paint,(12000,len(per_paint)),replace=True).sum(1)
        low,high=np.quantile(draw,[.025,.975])
        records.append((label,setting,score,inversion_count(p,left,right),len(left),gain.sum(),low,high))
        if label!="Baseline" and score<records[0][2]-1e-7:
            destination=OUT/f"disagreement_{label.lower().replace(' ','_')}.zip"
            write_submission(inputs,p[rows],destination)
            np.testing.assert_allclose(read_predictions(destination,inputs),p[rows],atol=1e-12)
    table=pd.DataFrame(records,columns=["variant","model","dev","inversions","pairs","gain","ci_low","ci_high"])
    table.to_csv(OUT/"disagreement_dev.csv",index=False)
    np.savez_compressed(OUT/"disagreement_forecasts.npz",**saved)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
