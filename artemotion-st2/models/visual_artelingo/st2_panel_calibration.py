"""Calibrate the shared reaction and the cultural differences separately."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, bit_loss, prior, score_triples, simulate, source_rows, write_submission
from st2_disagreement_calibration import official_weights
from st2_painting_shift import reduce_group
from st2_qwen_transfer import small_panels
from st2_small_swaps import selected_calibration
from st2_source_checks import HERE, WORK

OUT = WORK / "visual_artelingo"
REFERENCE = Path("deliverables/ST2_Development_0.6892.zip")


def design(q, baseline, experts, hints, expected):
    g = q.context
    z = logit(baseline)
    center = reduce_group(z, g)
    deviation = z-center
    visual = reduce_group(logit(experts[:, 0].clip(.01, .99)), g)
    consensus = logit(experts.mean(1).clip(.01, .99))
    offset = consensus-z
    spread = np.nanstd(q.source, axis=1)[g]
    count = np.isfinite(q.source).sum(1)[g]
    adjusted = q.source - expected
    # A vote above a source language's usual level has a different meaning from
    # the same fraction in a language whose votes tend to be more positive.
    below = np.nanmean(np.minimum(adjusted, 0.), axis=1)[g]
    above = np.nanmean(np.maximum(adjusted, 0.), axis=1)[g]
    skew = np.nanmean(adjusted**3, axis=1)[g]
    range_forecast = np.sqrt(reduce_group(deviation**2, g))
    density = (count-5.)/4.
    level = np.column_stack((
        np.ones(len(g)), center, np.maximum(center-.75, 0.), np.minimum(center+.1, 0.),
        (spread-.2)*4., density, visual-center, reduce_group(offset, g),
        above*2., below*2., skew*10., center*density, center*(spread-.20)*4.,
        hints[:, experts.shape[1]]*5.,
        range_forecast*3.,
    ))
    ordinal = np.column_stack((
        deviation, deviation*center, deviation*(spread-.20)*4.,
        deviation*density, deviation*(visual-center), deviation*range_forecast,
        offset-reduce_group(offset, g), np.sign(deviation)*deviation**2,
    ))
    eligible = np.eye(len(expected))[q.language]
    both = np.column_stack((level, ordinal, .55*eligible, .55*eligible*deviation[:, None]))
    return {"Painting reaction":level, "Language differences":ordinal, "Both":both}


def fit(design, truth, baseline, weights, shrinkage):
    shift = logit(baseline)
    weights = weights/weights.mean()

    def objective(theta):
        score = shift+design@theta
        loss = np.dot(weights, np.logaddexp(0., score)-truth*score)
        grad = design.T@(weights*(expit(score)-truth))
        return loss+.5*shrinkage*(theta@theta), grad+shrinkage*theta

    model = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                     options={"maxiter":100,"ftol":1.e-11})
    if not np.isfinite(model.fun):
        raise ValueError("Failed to fit the calibration.")
    return model.x


def data():
    inputs,k,n,train,_,languages,_,dev,row=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    old=np.load(HERE/"previous.npz")
    report=np.load(HERE/"panel_dev.npz")
    anchor=selected_calibration(report["p"],old["dev"],dev.context)
    np.testing.assert_allclose(anchor[row],read_predictions(REFERENCE,inputs),atol=1e-12)
    queries=[]
    cursor=0
    for seed, mask_seed in CV_SEEDS:
        order=np.random.default_rng(seed).permutation(train)
        report_cv=np.load(HERE/f"panel_{seed}.npz")
        offset=0
        for fold in range(5):
            hold=order[fold::5]
            q=simulate(k,n,hold,3,mask_seed+fold)
            end=offset+len(q.truth)
            span=slice(offset,end)
            experts,hints=report_cv["p"][span],report_cv["f"][span]
            base=selected_calibration(experts,old["cv"][cursor:cursor+len(q.truth)],q.context)
            np.testing.assert_allclose(q.truth,report_cv["y"][span],atol=1e-12)
            queries.append((seed,fold,q,base,design(q,base,experts,hints,prior(k,n,np.setdiff1d(train,hold)))))
            offset=end
            cursor+=len(q.truth)
    assert cursor==len(old["cv"])
    keys=(dev.truth[row],dev.positions[row],languages.get_indexer(inputs.source_language),dev.language[row])
    return inputs,languages,train,dev,row,anchor,design(dev,anchor,report["p"],report["f"],prior(k,n,train)),keys,queries


def main():
    inputs,languages,train,dev,row,anchor,test,keys,queries=data()
    y=np.concatenate([q.truth for _,_,q,_,_ in queries])
    base=np.concatenate([p for _,_,_,p,_ in queries])
    where=np.concatenate([np.full(len(q.truth),i) for i,(_,_,q,_,_) in enumerate(queries)])
    paint=np.concatenate([q.positions for _,_,q,_,_ in queries])
    x={name:np.concatenate([features[name] for _,_,_,_,features in queries]) for name in test}
    folds=[]
    wt=np.zeros(len(y))
    for i in range(2):
        triples=[]
        trials=[]
        indices=[]
        for j,(_,_,q,_,_) in enumerate(queries[i*5:(i+1)*5],i*5):
            r,s=source_rows(q)
            triples.append((q.truth[r],q.positions[r],s,q.language[r]))
            indices.append(np.flatnonzero(where==j)[r])
            trials.append(q.trial[r])
        truth=[np.concatenate(part) for part in zip(*triples)]
        idx=np.concatenate(indices)
        w1=official_weights(*truth[1:],len(languages))
        w2=small_panels(truth,train,np.concatenate(trials),len(languages))
        w1/=w1.sum()
        w2/=w2.sum()
        weight=.50*(w1+w2)
        np.add.at(wt,idx,weight)
        folds.append((idx,truth,w1,w2))
    grid={}
    choices={}
    stage=np.empty(len(y),int)
    unique=np.random.default_rng(2083).permutation(np.unique(paint))
    for f in range(5):
        stage[np.isin(paint,unique[f::5])]=f
    with threadpool_limits(limits=3):
        for kind,features in x.items():
            for shrinkage in (80.,350.,1500.):
                candidate=np.empty(len(y))
                for f in range(5):
                    held=stage==f
                    live=~held
                    params=fit(features[live],y[live],base[live],wt[live],shrinkage)
                    candidate[held]=features[held]@params
                coeff=fit(features,y,base,wt,shrinkage)
                for mix in (.35,.7,1.):
                    name=f"{kind} / penalty {shrinkage:g} / weight {mix:g}"
                    grid[name]=expit(logit(base)+mix*candidate)
                    choices[name]=expit(logit(anchor)+mix*(test[kind]@coeff))
    grid["Current submission"]=base
    choices["Current submission"]=anchor
    cv=[]
    for name,p in grid.items():
        values=[(score_triples(p[i],*t,len(languages))[0],np.dot(w,bit_loss(p[i],t[0]))) for i,t,_,w in folds]
        macro,small=np.mean(values,axis=0)
        cv.append((name,macro,small,(macro+small)/2.))
    ranking=pd.DataFrame(cv,columns=["model","cv","small","criterion"]).sort_values("criterion")
    ranking.to_csv(OUT/"calibration_cv.csv",index=False)
    print(ranking.head(7).to_string(index=False),flush=True)
    outcome=[]
    names=dict.fromkeys(["Current submission",ranking.iloc[0].model,
                         *[next(a for a in ranking.model if a.startswith(b)) for b in test]])
    for label in names:
        p=choices[label]
        loss=score_triples(p[row],*keys,len(languages))[0]
        inv,total=inversion_rate(dev,p)
        outcome.append((label,loss,inv*total,total))
        if label==ranking.iloc[0].model and label!="Current submission":
            write_submission(inputs,p[row],OUT/"calibration_selected.zip")
    table=pd.DataFrame(outcome,columns=["model","dev","inversions","total"])
    table.to_csv(OUT/"calibration_dev.csv",index=False)
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
