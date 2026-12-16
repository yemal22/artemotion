"""Test same-painting vote additions with a regularized language-to-language predictor."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import evaluate_votes as experiment
from audit_dev import read_predictions
from refine import GradedTranslation
from st2 import align_data, infer_source_counts, score_triples, visual_offset
from st2_local_covariance import group_mean, load_bank
from st2_panel_calibration import data
from st2_qwen_qlora_eval import incumbent_oof
from st2_qwen_transfer import inversions

WORK = Path(".st2-work")


def conditionals(k, n, fit, query, kernel, model, local):
    center = visual_offset(kernel, fit, model, 6.)
    base = model.bias[None, :] + center[:, None]*model.slope
    mean = expit(base[fit])
    residual = logit((k[fit] + 5.*mean)/(n[fit]+5.))-base[fit]
    weight = np.minimum(np.sqrt(n[fit]/5.), 1.)*(n[fit]>=2)
    observed_k, observed_n = infer_source_counts(query.source)
    obs_mean = expit(base[query.painting])
    obs_dev = logit((observed_k+5.*obs_mean)/(observed_n+5.))-base[query.painting]
    present = np.isfinite(query.source)
    count = present.sum(1).clip(1)
    if local:
        similarity = np.exp(4.*(kernel[np.ix_(query.painting,fit)]-1.))
        similarity /= similarity.mean(1, keepdims=True)
        similarity = .35+.65*similarity
    else:
        similarity = np.ones((len(query.painting),len(fit)))
    residual *= weight
    estimates = np.zeros_like(obs_dev)
    for j in range(n.shape[1]):
        left = similarity*weight[None, :, j]
        left_mean = similarity*residual[None, :, j]
        xx = (similarity*(residual[:, j]**2/weight[:,j].clip(.1))[None,:])@weight
        mass = left@weight
        mx = left_mean@weight
        my = left@residual
        xy = left_mean@residual
        mx_mean = mx/(mass+22.)
        my_mean = my/(mass+22.)
        slope = (xy-mx_mean*my)/(xx-mx_mean*mx+18.)
        shift = my_mean-mx_mean*slope
        estimate = shift + slope*obs_dev[:,j,None]
        estimates += present[:,j,None]*estimate
    position = base[query.painting] + 1.20*estimates/count[:, None]
    return position[query.context,query.language]


def corrections(k, n, fit, query, kernel, sources):
    assert set(fit).isdisjoint(query.painting)
    successes,votes,wiki,_ = sources
    c = np.divide(successes,votes,out=np.zeros_like(k),where=votes>0.)
    priors = GradedTranslation(k,n,fit)
    ref = {local:conditionals(k,n,fit,query,kernel,priors,local) for local in (False,True)}
    result = {}
    for name, cap in (("Panel pairs / balanced additions", 8.),("Panel pairs / all additions",np.inf)):
        amount = np.zeros_like(votes)
        amount[fit] = np.minimum(votes[fit],cap)
        k_new, n_new = k+c*amount, n+amount
        grader = GradedTranslation(k_new,n_new,fit)
        for local in (False,True):
            tag = name+(" / visual weighting" if local else " / global weighting")
            result[tag] = conditionals(k_new,n_new,fit,query,kernel,grader,local)-ref[local]
    return result


def candidates(query, reference, delta):
    predictions = {"Reference": reference}
    origin = logit(reference.clip(.01,.99))
    for name, move in delta.items():
        relative = move-group_mean(move, query.context)
        for factor in (.5, 1., 2.):
            for mode, correction in (("joint",move),("relative",relative)):
                predictions[f"{name} | {mode} | {factor:g}"] = expit(origin+factor*correction)
    return predictions


def main():
    inputs,k,n,train,paints,langs,paths,dev,row = align_data(
        ".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    _,_,_,_,_,_,_,keys,records = data()
    reference = np.empty(len(dev.truth))
    reference[row] = read_predictions(experiment.REFERENCE,inputs)
    experiment.OUT = WORK/"independent_votes/full_release"
    sources = experiment.read_sources(paints,langs,train,dev.painting)
    experiment.OUT = WORK/"independent_votes/pair_model"
    experiment.OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=3):
        kernel = load_bank(paths)["Global pair rank"]
        anchor = incumbent_oof(train,[x[2] for x in records],langs)
        held = {}
        for i,(seed,fold,query,*_) in enumerate(records):
            hold = np.random.default_rng(seed).permutation(train)[fold::5]
            fit = np.setdiff1d(train,hold)
            assert set(query.painting).issubset(hold)
            delta = corrections(k,n,fit,query,kernel,sources)
            held[i] = query,candidates(query,anchor[i],delta)
            print(f"Completed pair fold {i+1}/{len(records)}.",flush=True)
        cv,best = experiment.heldout_summary(held,langs,train)
        p = candidates(dev,reference,corrections(k,n,train,dev,kernel,sources))

    result = []
    for label,pred in p.items():
        loss=score_triples(pred[row],*keys,len(langs))[0]
        wrong,total=inversions(dev,pred)
        result.append((label,loss,wrong,total,label==best))
    dev_report = (pd.DataFrame(result,columns=["model","dev","inversions","strong_pairs","preselected"])
                   .sort_values("dev"))
    dev_report.to_csv(experiment.OUT/"dev.csv",index=False)
    np.savez_compressed(experiment.OUT/"predictions.npz",**p)
    print(dev_report.head(12).to_string(index=False))
    print(dev_report.loc[dev_report.preselected].to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
