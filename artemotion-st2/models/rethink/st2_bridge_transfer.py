"""Learn where the three ArtELingo bridge languages help under ST2's masked-panel protocol."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from refine import GradedTranslation, image_residual
from st2 import align_data, bit_loss, score_triples, simulate, source_rows, visual_offset, visual_similarity, write_submission
from st2_artelingo_transfer import ANNOTATION, HERE, WORK
from st2_disagreement_calibration import official_weights


def evidence(k,n,train,q,base_kernel,feature_kernel,block,anchor,bridge):
    model = GradedTranslation(k,n,train)
    visual = visual_offset(base_kernel,train,model,5.)
    by_language = 1.15 * image_residual(base_kernel,k,n,train,model,4.)
    control = logit(model.posterior(q,visual,.90,.65,by_language).clip(.01,.99))
    feature_pl = visual_offset(feature_kernel,train,model,5.)
    feature_lang = 1.15 * image_residual(feature_kernel,k,n,train,model,4.)
    label = logit(model.posterior(q,feature_pl,.90,.65,by_language).clip(.01,.99))
    combined = logit(model.posterior(q,feature_pl,.90,.65,feature_lang).clip(.01,.99))
    shared = label - control
    specific = combined - label
    # At inference this uses only bridge-language votes already revealed for this artwork.
    partial = q.source[:,bridge]
    seen = np.isfinite(partial)
    total = seen.sum(1)
    r = block[q.painting]
    external_bridge = expit(r[:,27,None] + r[:,28:31])
    gap = np.where(seen,partial-external_bridge,0.)
    alignment = 1.-np.sqrt(np.sum(gap**2,axis=1)/total.clip(1.)) * 3.
    alignment = np.where(total > 0, alignment, 0.)
    t = q.context
    seen_any = (total[t] > 0).astype(float)
    bridge_target = np.isin(q.language,bridge).astype(float)
    dis = np.clip((np.nanstd(q.source,axis=1)[t]-.17)*5.,-1.,1.)
    return np.column_stack((shared, specific, shared*seen_any, specific*bridge_target,
                            specific*bridge_target*seen_any, shared*alignment[t], specific*dis,
                            shared*dis)), logit(anchor.clip(.01,.99))


def fit_model(x, initial, y, weight, step):
    penalty = np.asarray([.75,.75,1.5,1.5,2.2,2.,2.,2.]) * step

    def loss(coef):
        eta = initial + x@coef
        d = weight * (expit(eta)-y)
        score = weight @ (np.logaddexp(0.,eta) - y*eta)
        return score + .5 * penalty @ (coef**2), x.T @ d + penalty * coef

    estimated = minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",
                         options={"maxiter":65,"ftol":1e-12})
    if not np.isfinite(estimated.x).all():
        raise ValueError("Invalid estimate")
    return estimated.x


def run():
    inputs,k,n,train,paint,languages,paths,dev,mapping=align_data(ANNOTATION,WORK/"st2_dev_inputs.csv","dev")
    bridge = languages.get_indexer(["English","Arabic","Chinese"])
    block = np.load(HERE/"artelingo_external_features.npz")["reaction-13"]
    ref = np.load(WORK/"target_0600/reference.npz")
    saved_cv = ref["cv"]
    final = np.zeros(len(dev.language))
    final[mapping] = read_predictions("deliverables/ST2_Development_0.6915.zip",inputs)
    cursor = 0
    records = []
    with threadpool_limits(limits=3):
        base = visual_similarity(Path(".st3-grid/advanced"),paths)
        combo = block-block[train].mean(0)
        combo /= np.linalg.norm(combo,axis=1,keepdims=True).clip(.005)
        fused = .75*base + .25*np.exp(.70*((combo@combo.T).clip(-1.,1.)-1.))
        for partition,mask in CV_SEEDS:
            order = np.random.default_rng(partition).permutation(train)
            fold_data, ids, keys = [], [], []
            position = 0
            for fold in range(5):
                held = order[fold::5]
                q = simulate(k,n,held,3,mask+fold)
                right = cursor+len(q.truth)
                used = evidence(k,n,np.setdiff1d(train,held),q,base,fused,block,saved_cv[cursor:right],bridge)
                r,s = source_rows(q)
                fold_data.append((used[0],used[1],q.truth,q.positions,q.language))
                ids.append(position+r)
                keys.append((q.truth[r],q.positions[r],s,q.language[r]))
                cursor=right
                position+=len(q.truth)
                print(f"Bridge evaluation partition {partition}, fold {fold+1}/5",flush=True)
            x,eta,y,painting,lang=[np.concatenate(s) for s in zip(*fold_data)]
            idx=np.concatenate(ids)
            key=tuple(np.concatenate(s) for s in zip(*keys))
            w=np.bincount(idx,weights=official_weights(*key[1:],len(languages)),minlength=len(y))
            w *= len(y)/w.sum()
            records.append((x,eta,y,painting,lang,w,idx,key))
        assert cursor==len(saved_cv)
        x,eta,y,painting,lang,w=(np.concatenate([record[i] for record in records]) for i in range(6))
        order=np.random.default_rng(1221).permutation(train)
        dev_x,dev_eta=evidence(k,n,train,dev,base,fused,block,final,bridge)
        modes={"Reference":expit(eta)}
        predictors={"Reference":final}
        for steps in (80.,320.,1300.):
            p=np.empty(len(y))
            for f in range(5):
                val=np.isin(painting,order[f::5])
                beta=fit_model(x[~val],eta[~val],y[~val],w[~val],steps)
                p[val]=expit(eta[val]+(x[val]@beta).clip(-.5,.5))
            beta=fit_model(x,eta,y,w,steps)
            predictors[steps]=expit(dev_eta+(dev_x@beta).clip(-.5,.5))
            modes[steps]=p
    score_rows=[]
    for label,p in modes.items():
        cur=0
        all_macro=[]
        overlap=[]
        for x,eta,y,painting,lang,w,idx,key in records:
            value=p[cur:cur+len(y)][idx]
            all_macro.append(score_triples(value,*key,len(languages))[0])
            subset=np.isin(key[-1],bridge)
            overlap.append(np.mean(bit_loss(value[subset],key[0][subset])))
            cur+=len(y)
        score_rows.append((label,np.mean(all_macro),np.mean(overlap)))
    selection=pd.DataFrame(score_rows,columns=["variant","cv_macro","cv_bridge_rows"]).sort_values("cv_macro")
    selection.to_csv(HERE/"artelingo_bridge_cv.csv",index=False)
    print(selection.to_string(index=False),flush=True)
    choice=selection.iloc[0].variant
    key=(dev.truth[mapping],dev.positions[mapping],languages.get_indexer(inputs.source_language),dev.language[mapping])
    for label in dict.fromkeys(("Reference",choice,next(label for label in selection.variant if label!="Reference"))):
        p=predictors[label]
        rate,count=inversion_rate(dev,p)
        loss=score_triples(p[mapping],*key,len(languages))[0]
        print(f"Bridge {label}: dev {loss:.9f}, inversions {rate*count:g}/{count}",flush=True)
        if label == choice and label != "Reference":
            target = HERE/"artelingo_bridge_selected.zip"
            write_submission(inputs,p[mapping],target)
            np.testing.assert_allclose(read_predictions(target,inputs),p[mapping],atol=1e-12)


if __name__=="__main__":
    run()
