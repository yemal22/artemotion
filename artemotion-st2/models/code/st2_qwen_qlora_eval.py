"""Score Qwen3-VL adapters against the current ST2 incumbent on masked folds and dev."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from refine import GradedTranslation, image_residual
from st2 import align_data, bit_loss, score_triples, source_rows, visual_offset
from st2_artemis_metric import gram
from st2_fuse_levels import features, load, solution, weather
from st2_local_covariance import group_mean, load_bank
from st2_pair_likelihood import metrics
from st2_panel_calibration import data
from st2_qwen_transfer import inversions, small_panels
from st2_source_checks import inversion_keys
from st2_qwen_rank_decoder import pair_residual
from st2_visual_disagreement_only import lock_mean

ROOT=Path(".st2-work")
OUT=ROOT/"qwen_qlora"
REFERENCE=Path("deliverables/ST2_Development_0.6860.zip")
VALIDATOR=(0,1)


def incumbent_oof(train,scopes,languages):
    prior,delta=load("oof")
    y=np.concatenate([q.truth for q in scopes])
    painting=np.concatenate([q.positions for q in scopes])
    weights,_,bounds=metrics(scopes,train,languages)
    assert len(prior)==len(y)
    x=np.concatenate([features(q,prior[bounds[j]:bounds[j+1]],delta[bounds[j]:bounds[j+1]])
                      for j,q in enumerate(scopes)])
    order=np.random.default_rng(435).permutation(train)
    adapted=np.empty(len(prior))
    for i in range(5):
        target=np.isin(painting,order[i::5])
        fit=~target
        coef=weather(x[fit],delta[fit],logit(prior[fit]),y[fit],weights[fit],.00035,"Independent weights")
        adapted[target]=solution(x[target],delta[target],prior[target],coef)
    return [adapted[a:b] for a,b in zip(bounds[:-1],bounds[1:])]


def qwen_bank(path,fold,scope,names,train):
    with np.load(path/f"qwen8_fold{fold}_result.npz",allow_pickle=False) as f:
        bank={name:f[name] for name in f.files}
    np.testing.assert_array_equal(bank["names"],names.to_numpy(dtype=str))
    np.testing.assert_array_equal(bank["paint"],scope.positions)
    np.testing.assert_array_equal(bank["lang"],scope.language)
    np.testing.assert_allclose(bank["cv_truth"],scope.truth,atol=1e-12)
    assert set(bank["fitting"]).issubset(set(train))
    assert not set(bank["fitting"]).intersection(bank["validating"])
    assert set(scope.positions).issubset(set(bank["validating"]))
    assert np.isfinite(bank["features"]).all() and bank["features"].shape[0]==len(names)
    assert np.isfinite(bank["cv"]).all() and np.isfinite(bank["dev"]).all()
    return bank


def grades(model,k,n,fit,scope,kernel):
    p=visual_offset(kernel,fit,model,5.)
    r=image_residual(kernel,k,n,fit,model,5.)
    v=model.posterior(scope,p,.90,.65,r)
    return logit(v.clip(.01,.99))


def comparison(k,n,fit,scope,anchor,raw,feature,kernel,pair_delta=None):
    model=GradedTranslation(k,n,fit)
    art=kernel["Global pair rank"]
    cue=gram(feature.astype(np.float64))
    base=grades(model,k,n,fit,scope,art)
    new=grades(model,k,n,fit,scope,.55*art+.45*cue)
    delta=new-base
    direct=logit(raw.clip(.01,.99))-logit(anchor)
    if pair_delta is None:
        pair_delta=pair_residual(feature,k,n,fit,model)
    ref_level=visual_offset(art,fit,model,5.)
    ref_ranking=image_residual(art,k,n,fit,model,5.)
    q=logit(model.posterior(scope,ref_level,.90,.65,ref_ranking+pair_delta).clip(.01,.99))
    contrast_delta=q-base
    contrast_delta-=group_mean(contrast_delta,scope.context)
    voted_contrast=direct-group_mean(direct,scope.context)
    visual_contrast=delta-group_mean(delta,scope.context)
    agreement=np.where(voted_contrast*visual_contrast>0.,
                       .5*(voted_contrast+visual_contrast),0.)
    agreement-=group_mean(agreement,scope.context)
    return {
        "Agreed Qwen contrasts":agreement,
        "Pairwise Qwen decoder":contrast_delta,
        "Vote head":direct,
        "Adapted image similarity":delta,
        "Joint Qwen transfer":.35*direct+.65*delta,
    }


def candidate(query,anchor,effects):
    final={"Incumbent":anchor}
    z=logit(anchor.clip(.01,.99))
    for model,change in effects.items():
        if model=="Agreed Qwen contrasts":
            for amount in (.25,.45,.75):
                final[f"{model} / Fixed painting mean / {amount:g}"]=lock_mean(
                    z+amount*change.clip(-1.,1.),anchor,query.context)
            continue
        center=group_mean(change,query.context)
        for role,d in (("Shared reaction",center),("Language differences",change-center),("Joint",change)):
            for amount in (.10,.25,.45,.75):
                final[f"{model} / {role} / {amount:g}"]=expit(z+amount*d.clip(-1.,1.))
    return final


def compare_cv(held,languages,train):
    truth=[]
    trials=[]
    merged=defaultdict(list)
    wrong=defaultdict(float)
    pairs=0
    fold_rows=[]
    for _,(query,candidates) in held.items():
        take,origin=source_rows(query)
        truth.append((query.truth[take],query.positions[take],origin,query.language[take]))
        trials.append(query.trial[take])
        a,b=inversion_keys(query)
        pairs+=len(a)
        for label,p in candidates.items():
            merged[label].append(p[take])
            val=p[a]-p[b]
            wrong[label]+=(val<0).sum()+.5*(val==0).sum()
            score=score_triples(p[take],*truth[-1],len(languages))[0]
            fold_rows.append((_,label,score,(val<0).sum()+.5*(val==0).sum(),len(a)))
    table=pd.DataFrame(fold_rows,columns=["fold","model","macro_bits","inversions","strong_pairs"])
    values=tuple(np.concatenate(parts) for parts in zip(*truth))
    weights=small_panels(values,train,np.concatenate(trials),len(languages))
    rows=[]
    for label,pieces in merged.items():
        p=np.concatenate(pieces)
        cv=score_triples(p,*values,len(languages))[0]
        sm=weights@bit_loss(p,values[0])
        rows.append((label,cv,sm,.4*cv+.6*sm,wrong[label],pairs))
    return table,pd.DataFrame(rows,columns=["model","cv","matched","criterion","inversions","pairs"]).sort_values("criterion")


def run(folder, higher_resolution=False, residual=False):
    inputs,k,n,train,_,langs,names,q,row=align_data(".st3-grid/annotations.csv",ROOT/"st2_dev_inputs.csv","dev")
    _,_,_,_,_,_,_,keys,records=data()
    scope=[record[2] for record in records]
    anchor=np.empty(len(q.truth))
    anchor[row]=read_predictions(REFERENCE,inputs)
    old_cv=incumbent_oof(train,scope,langs)
    eval_sets={}
    test_effects=defaultdict(list)
    raw_models=[]
    raw_high=[]
    residual_models=[]
    with threadpool_limits(limits=3):
        kernel=load_bank(names)
        for fold in VALIDATOR:
            p=scope[fold]
            bank=qwen_bank(folder,fold,p,names,train)
            trained=bank["fitting"]
            assert not set(trained).intersection(q.painting)
            pair_delta=pair_residual(bank["features"],k,n,trained,GradedTranslation(k,n,trained))
            hold=comparison(k,n,trained,p,old_cv[fold],bank["cv"],bank["features"],kernel,pair_delta)
            dev=comparison(k,n,trained,q,anchor,bank["dev"],bank["features"],kernel,pair_delta)
            if higher_resolution:
                with np.load(folder/f"qwen8_fold{fold}_highres.npz",allow_pickle=False) as high:
                    np.testing.assert_array_equal(high["paint"],p.positions)
                    np.testing.assert_array_equal(high["lang"],p.language)
                    np.testing.assert_allclose(high["cv_truth"],p.truth,atol=1e-12)
                    cv_high=high["cv"].copy()
                    dev_high=high["dev"].copy()
                for label,ratio in (("Higher-resolution vote head",1.),("Two-resolution vote head",.5)):
                    hold[label]=logit((1.-ratio)*bank["cv"]+ratio*cv_high)-logit(old_cv[fold])
                    dev[label]=logit((1.-ratio)*bank["dev"]+ratio*dev_high)-logit(anchor)
                raw_high.append(dev_high)
            if residual:
                with np.load(folder/f"qwen8_fold{fold}_residual.npz",allow_pickle=False) as mod:
                    np.testing.assert_array_equal(mod["paint"],p.positions)
                    np.testing.assert_array_equal(mod["lang"],p.language)
                    np.testing.assert_allclose(mod["cv_truth"],p.truth,atol=1e-12)
                    rcv=mod["cv"].copy()
                    rdev=mod["dev"].copy()
                    dcv=mod["cv_delta"].copy()
                    ddev=mod["dev_delta"].copy()
                hold["Residual QLoRA"]=dcv-group_mean(dcv,p.context)
                dev["Residual QLoRA"]=ddev-group_mean(ddev,q.context)
                for candidate_map,scope_query in ((hold,p),(dev,q)):
                    a=candidate_map["Residual QLoRA"]
                    b=candidate_map["Pairwise Qwen decoder"]
                    same=np.where(a*b>0.,.5*(a+b),0.)
                    candidate_map["Agreed residual and Qwen pair decoder"]=same-group_mean(same,scope_query.context)
                residual_models.append(rdev)
            p0=candidate(p,old_cv[fold],hold)
            if higher_resolution:
                p0["Direct higher-resolution vote head"]=cv_high
            if residual:
                p0["Direct residual model"]=rcv
            p0["Direct unblended vote head"]=bank["cv"]
            eval_sets[fold]=p,p0
            raw_models.append(bank["dev"])
            for name,effect in dev.items():
                test_effects[name].append(effect)
        groups,ranking=compare_cv(eval_sets,langs,train)
        groups.to_csv(OUT/"qwen_qlora_cv_by_fold.csv",index=False)
        ranking.to_csv(OUT/"qwen_qlora_cv.csv",index=False)
        forecasts=candidate(q,anchor,{key:np.mean(values,axis=0) for key,values in test_effects.items()})
        forecasts["Direct unblended vote head"]=np.mean(raw_models,axis=0)
        if higher_resolution:
            forecasts["Direct higher-resolution vote head"]=np.mean(raw_high,axis=0)
        if residual:
            forecasts["Direct residual model"]=np.mean(residual_models,axis=0)
        rows=[]
        left,right=inversion_keys(q)
        base_sign=np.sign(anchor[left]-anchor[right])
        for label,p in forecasts.items():
            cv=ranking.loc[ranking.model.eq(label)].iloc[0]
            score=score_triples(p[row],*keys,len(langs))[0]
            inv,total=inversions(q,p)
            sign=np.sign(p[left]-p[right])
            fixed=int(np.sum((base_sign<0)&(sign>0)))
            introduced=int(np.sum((base_sign>0)&(sign<0)))
            rows.append((label,score,inv,total,cv.criterion,cv.inversions,fixed,introduced))
        report=pd.DataFrame(rows,columns=["model","dev","inversions","pairs","criterion","cv_inversions","fixed","introduced"]).sort_values("criterion")
        report.to_csv(OUT/"qwen_qlora_dev.csv",index=False)
        np.savez_compressed(OUT/"qwen_qlora_forecasts.npz",**forecasts)
        reference=ranking.loc[ranking.model.eq("Incumbent")].iloc[0]
        improved=ranking.loc[ranking.criterion.lt(reference.criterion)&ranking.inversions.lt(reference.inversions)]
        print("Masked training-fold reference",reference[["criterion","inversions","pairs"]].to_dict())
        print("Best configurations selected by training validation")
        print(report.head(9).to_string(index=False))
        if len(improved):
            print("Best improvement on both training-fold tests")
            print(report.loc[report.model.eq(improved.iloc[0].model)].to_string(index=False))
        print("Raw Qwen3-VL")
        print(report.loc[report.model.eq("Direct unblended vote head")].to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=OUT)
    parser.add_argument("--higher-resolution",action="store_true")
    parser.add_argument("--residual",action="store_true")
    args=parser.parse_args()
    run(args.data,args.higher_resolution,args.residual)
