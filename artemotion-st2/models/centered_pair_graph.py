"""Transfer the graph's within-painting disagreements while preserving mean sentiment."""
from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS,inversion_rate
from st2 import align_data,score_triples,simulate,source_rows,write_submission


ROOT=Path(".st2-work")
PARENT=ROOT/"cpu_profiles"
OUTPUT=PARENT/"centered"
FILES=("mixture_4","signed_graph","edge_transfer","stack")
CONFIG = list(product(FILES,(.25,.45,.70),("centered","rank","high_disagreement")))
CONFIG.extend((model,weight,"centered") for model,weight in product(FILES,(.90,1.10,1.35)))


def by_group(y,row,size):
    return np.bincount(row,weights=y,minlength=len(size))/size


def centered(previous,delta,row,attenuation):
    shape=np.bincount(row)
    base=logit(previous.clip(.01,.99))
    delta=np.clip(delta,-.70,.70)
    delta-=by_group(delta,row,shape)[row]
    z=base+attenuation*delta
    target=by_group(previous,row,shape)
    # Each group keeps its original mean probability through a common intercept shift.
    shift=np.zeros(len(shape))
    for _ in range(8):
        q=expit(z+shift[row])
        gradient=by_group(q,row,shape)-target
        derivative=by_group(q*(1.-q),row,shape)
        shift-=(gradient/derivative.clip(.005)).clip(-.8,.8)
    return expit(z+shift[row])


def replace_ranking(previous,adjusted,row,weight):
    order=np.argsort(row,kind="stable")
    boundaries=np.r_[0,np.flatnonzero(np.diff(row[order]))+1,len(row)]
    result=np.empty(len(row))
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        members=order[a:b]
        ranked=members[np.argsort(adjusted[members],kind="stable")]
        result[ranked]=np.sort(previous[members])
    return (1.-weight)*previous+weight*result


def collect(k,n,tr,seed,mask,all_predictions):
    shuffled=np.random.default_rng(seed).permutation(tr)
    edge=0
    for fold in range(5):
        dev=simulate(k,n,shuffled[fold::5],3,mask+fold)
        r,s=source_rows(dev)
        _,idx=np.unique(r,return_index=True)
        block=all_predictions[:,edge:edge+len(r)][:,idx]
        yield block,dev,r,s
        edge+=len(r)


def catalog(seed):
    p=[]
    for name in FILES[:-1]:
        with np.load(PARENT/name/"oof.npz",allow_pickle=False) as npz:
            p.append(npz[f"{seed}/Conditional reaction profiles"])
            baseline=npz[f"{seed}/Comparative older visual model"]
    # A fixed prior ensemble across estimators, distinct from the supervised stack.
    p.append(.46*p[0]+.13*p[1]+.41*p[2])
    return np.vstack((baseline,*p))


def dev_forecast(previous,architecture,baseline,row,std,entry):
    name,rate,mode=entry
    delta=logit(architecture[FILES.index(name)].clip(.01,.99))-logit(baseline.clip(.01,.99))
    if mode=="rank":
        latent=logit(previous.clip(.01,.99))+delta
        return replace_ranking(previous,latent,row,rate)
    if mode=="high_disagreement":
        rate=rate*np.clip((std-.16)/.15,0,1)
    return centered(previous,delta,row,rate)


def named(entry):
    return f"{entry[0]} {entry[2]} {entry[1]:.2f}"


def main():
    OUTPUT.mkdir(exist_ok=True)
    inputs,k,n,tr,_,langs,_,dev,m=align_data(".st3-grid/annotations.csv",ROOT/"st2_dev_inputs.csv","dev")
    cv={}
    with threadpool_limits(limits=2):
        for seed,mask in CV_SEEDS:
            output={named(entry):[] for entry in CONFIG}
            obs=[]
            for vectors,q,r,s in collect(k,n,tr,seed,mask,catalog(seed)):
                base=vectors[0]
                std=np.nanstd(q.source,axis=1)[q.context]
                for entry in CONFIG:
                    output[named(entry)].append(
                        dev_forecast(base,vectors[1:],base,q.context,std,entry)[r])
                obs.append((q.truth[r],q.positions[r],s,q.language[r]))
            labels=[np.concatenate(v) for v in zip(*obs)]
            cv[seed]={key:score_triples(np.concatenate(p),*labels,len(langs))[0]
                      for key,p in output.items()}
    ranking={key:np.mean([record[key] for record in cv.values()]) for key in cv[42]}
    old=read_predictions(Path("deliverables/ST2_Development_0.7007.zip"),inputs)
    previous=np.zeros(len(dev.truth))
    previous[m]=old
    arch=[]
    for name in FILES[:-1]:
        with np.load(PARENT/name/"dev.npz",allow_pickle=False) as npz:
            arch.append(npz["Conditional reaction profiles"])
            baseline=npz["Comparative older visual model"]
    arch.append(.46*arch[0]+.13*arch[1]+.41*arch[2])
    std=np.nanstd(dev.source,axis=1)[dev.context]
    forecasts={named(entry):dev_forecast(previous,arch,baseline,dev.context,std,entry)
               for entry in CONFIG}
    previous_means=by_group(previous,dev.context,np.bincount(dev.context))
    for key,p in forecasts.items():
        np.testing.assert_allclose(by_group(p,dev.context,np.bincount(dev.context)),
                                   previous_means,atol=2e-5)
    forecasts["Ref 0.7007"]=previous
    ranking["Ref 0.7007"]=.6410665751239366
    metrics=(dev.truth[m],dev.positions[m],langs.get_indexer(inputs.source_language),dev.language[m])
    high=std[m]>=.25
    outcome=[]
    for name,p in forecasts.items():
        loss=score_triples(p[m],*metrics,len(langs))[0]
        disagreement=score_triples(p[m][high],*(v[high] for v in metrics),len(langs))[0]
        inversions,num=inversion_rate(dev,p)
        outcome.append((name,ranking[name],loss,disagreement,inversions,num))
    table=pd.DataFrame(outcome,columns=["model","cv_proxy","dev","hard","inversions","pairs"])
    table.sort_values("cv_proxy",inplace=True)
    print("Chosen ranking using training paintings")
    print(table.head(12).to_string(index=False,float_format=lambda x:f"{x:.9f}"))
    print("Exploratory development minimum")
    print(table.sort_values("dev").head(9).to_string(index=False,float_format=lambda x:f"{x:.9f}"))
    table.to_csv(OUTPUT/"comparison.csv",index=False)
    np.savez(OUTPUT/"dev.npz",**forecasts)
    record=table.iloc[0].to_dict()
    print(json.dumps(record),flush=True)
    write_submission(inputs,forecasts[record["model"]][m],OUTPUT/"predictions.zip")


if __name__=="__main__":
    main()
