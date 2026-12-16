"""Calibrate ST2 sentiment levels and contrasts using held-out training paintings."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from centered_pair_graph import by_group, catalog, collect, dev_forecast
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, score_triples, write_submission

WORK = Path(".st2-work")
OUTPUT = WORK / "disagreement_calibration"
REFERENCE = Path("deliverables/ST2_Development_0.6965.zip")
TRIALS = WORK / "cpu_profiles"
GRAPH = ("stack", 1.10, "centered")


def features(query, p, control):
    visible = np.isfinite(query.source)
    raw = np.nan_to_num(query.source)
    n = visible.sum(axis=1)
    avg = raw.sum(axis=1) / n
    std = np.sqrt(((raw - avg[:, None]) ** 2 * visible).sum(1) / n)
    minimum = np.where(visible, raw, 1.).min(1)
    maximum = np.where(visible, raw, 0.).max(1)
    extreme = ((raw > .95) & visible).sum(1) / n
    negative = ((raw < .05) & visible).sum(1) / n
    disagreement = np.clip((std - .17) / .14, -.9, 1.7)
    group = query.context
    counts = np.bincount(group)
    mean = by_group(p, group, counts)
    scale = np.sqrt(by_group((p-mean[group]) ** 2, group, counts))
    centered = (logit(p.clip(.01, .99)) - logit(mean[group].clip(.01, .99)))
    signal = logit(mean.clip(.01, .99)) * .60
    addition = logit(p.clip(.01, .99)) - logit(control.clip(.01, .99))

    location = np.column_stack((
        np.ones(len(n)), signal, disagreement, signal * disagreement,
        (n-5.)/2., 3*(avg-mean), 3*(avg-mean)*disagreement,
        2*(maximum-minimum-.45), extreme, negative, 6*(scale-.06),
        signal*np.clip((std-.24)/.11,0.,1.),
    ))[group]
    language = np.eye(visible.shape[1])[query.language]
    contrast = np.column_stack((
        centered, centered*disagreement[group], centered*(n[group]-5.)*.5,
        addition, addition*disagreement[group],
        (p-mean[group])*10,
    ))
    core = np.column_stack((location, contrast, language,
                            language * disagreement[group,None],
                            language * centered[:,None]))
    place = np.zeros_like(visible, dtype=float)
    place[group, query.language] = 1.
    coverage = np.column_stack((visible, place))[group] - .25
    source_reaction = (raw - avg[:,None]) * visible * 2.
    width = visible.shape[1]
    groups = {
        "location": 12,
        "shared": 18,
        "language": 18+width*3,
        "full": 18+width*6,
    }
    return np.column_stack((core,coverage,source_reaction[group])),groups,std[group]


def official_weights(painting, source, target, num_lang):
    pair = target * num_lang + source
    freq = np.bincount(pair,minlength=num_lang**2).reshape(num_lang,num_lang)
    nc = int(painting.max())+1
    groups = np.bincount(np.unique(nc*target+painting)//nc,minlength=num_lang)
    partners = (freq>0).sum(1)
    eligible = (groups>=3)&(partners>=5)
    w = eligible[target]/(freq[target,source]*partners[target])
    return w / w.mean()


def fit(x, y, offset, weights, ridge):
    penalty = np.full(x.shape[1],ridge)
    penalty[0] = ridge * .6
    penalty[12:18] = ridge * .85
    penalty[18:] = ridge * 2.5

    def loss(theta):
        z = offset + x @ theta
        err = weights * (expit(z)-y)
        value = np.dot(weights,np.logaddexp(0.,z)-z*y)
        return value + .5*np.dot(theta,penalty*theta), x.T @ err + penalty*theta

    return minimize(loss,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                    options={"maxiter":65,"ftol":1e-10}).x


def build_cv(k,n,train,seed,mask):
    records = []
    keys = []
    triple_ids = []
    cursor = 0
    for predictions,q,rows,src in collect(k,n,train,seed,mask,catalog(seed)):
        control, *candidates = predictions
        stdev = np.nanstd(q.source,axis=1)[q.context]
        baseline = dev_forecast(control,candidates,control,q.context,stdev,GRAPH)
        X,groups,spread = features(q,baseline,control)
        keys.append((q.truth[rows],q.positions[rows],src,q.language[rows]))
        triple_ids.append(rows+cursor)
        records.append((q.truth,q.positions,baseline,X,spread))
        cursor += len(baseline)
    truth,pid,src,lang = [np.concatenate(x) for x in zip(*keys)]
    rows = np.concatenate(triple_ids)
    weights = np.bincount(rows,weights=official_weights(pid,src,lang,n.shape[1]),minlength=cursor)
    return [np.concatenate(x) for x in zip(*records)],(truth,pid,src,lang),groups,rows,weights


def old_architectures():
    variants = []
    for name in ("mixture_4","signed_graph","edge_transfer"):
        with np.load(TRIALS/name/"dev.npz",allow_pickle=False) as file:
            variants.append(file["Conditional reaction profiles"])
            control = file["Comparative older visual model"]
    a,b,c = variants
    return control,[a,b,c,.46*a+.13*b+.41*c]


def run():
    OUTPUT.mkdir(exist_ok=True)
    inp,k,n,train,_,langs,_,dev,mapping = align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    configs = list(product(("location","shared","language","full"),(300.,1000.,3500.),(.40,.75)))
    with threadpool_limits(limits=3):
        packages = [build_cv(k,n,train,*seeds) for seeds in CV_SEEDS]
        y,painting,baseline,X,spread = [np.concatenate(x) for x in zip(*(a[0] for a in packages))]
        w = np.concatenate([a[-1] for a in packages])
        groups = packages[0][2]
        offset = logit(baseline.clip(.01,.99))
        fold_order = np.random.default_rng(841).permutation(train)
        prior = np.zeros(len(dev.truth))
        prior[mapping] = read_predictions(REFERENCE,inp)
        proxy,arches = old_architectures()
        dev_std = np.nanstd(dev.source,axis=1)[dev.context]
        dev_proxy = dev_forecast(proxy,arches,proxy,dev.context,dev_std,GRAPH)
        dev_X,_,_=features(dev,dev_proxy,proxy)

        controls = {"Reference":baseline}
        official = {"Reference":prior}
        for family,ridge in dict.fromkeys(conf[:2] for conf in configs):
            cols = groups[family]
            x = X[:,:cols]
            delta = np.zeros(len(y))
            for fold in range(5):
                hidden = np.isin(painting,fold_order[fold::5])
                coef = fit(x[~hidden],y[~hidden],offset[~hidden],w[~hidden],ridge)
                delta[hidden] = x[hidden] @ coef
            coef = fit(x,y,offset,w,ridge)
            final_delta = dev_X[:,:cols] @ coef
            for rate in (.40,.75):
                tag=f"{family} / {ridge:g} / {rate:.2f}"
                controls[tag]=expit(offset+rate*delta.clip(-.5,.5))
                official[tag]=expit(logit(prior.clip(.01,.99))+rate*final_delta.clip(-.5,.5))
                if family in ("location","shared"):
                    tag=f"{tag} high-source-disagreement"
                    weight=np.clip((spread-.14)/.18,0.,1.)
                    controls[tag]=expit(offset+rate*weight*delta.clip(-.5,.5))
                    weight=np.clip((dev_std-.14)/.18,0.,1.)
                    official[tag]=expit(logit(prior.clip(.01,.99))+rate*weight*final_delta.clip(-.5,.5))
    proxy_scores={}
    for tag,result in controls.items():
        at=0
        metrics=[]
        for data,key,_,rows,_ in packages:
            length=len(data[0])
            metrics.append(score_triples(result[at:at+length][rows],*key,len(langs))[0])
            at+=length
        proxy_scores[tag]=np.mean(metrics)
    rows = []
    lang = langs.get_indexer(inp.source_language)
    official_args=(dev.truth[mapping],dev.positions[mapping],lang,dev.language[mapping])
    hard=dev_std[mapping]>=.25
    for tag in sorted(proxy_scores,key=proxy_scores.get):
        pred=official[tag]
        official_loss=score_triples(pred[mapping],*official_args,len(langs))[0]
        hard_loss=score_triples(pred[mapping][hard],*(a[hard] for a in official_args),len(langs))[0]
        inversions,total=inversion_rate(dev,pred)
        rows.append((tag,proxy_scores[tag],official_loss,hard_loss,inversions,total))
    report=pd.DataFrame(rows,columns=["model","cv_proxy","dev","hard","inversion_rate","pairs"])
    print(report.to_string(index=False,float_format=lambda x:f"{x:.9f}"),flush=True)
    selected=rows[0][0]
    print("Selected on held-out training paintings:",selected,flush=True)
    report.to_csv(OUTPUT/"comparison.csv",index=False)
    np.savez(OUTPUT/"dev.npz",**official)
    np.savez(OUTPUT/"cv.npz",**controls)
    write_submission(inp,official[selected][mapping],OUTPUT/"predictions.zip")


if __name__=="__main__":
    run()
