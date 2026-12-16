"""Learn from paired positive and negative explanations with a joint ranking objective."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import NEGATIVE, POSITIVE, align_data, bit_loss, score_triples, simulate, source_rows, visual_similarity, write_submission
from st2_direct import basis, get_panel, training_panels
from st2_disagreement_calibration import official_weights


WORK = Path(".st2-work")
HERE = WORK / "paired_rationales"
ANNOTATION = Path(".st3-grid/annotations.csv")
PRIOR = Path("deliverables/ST2_Development_0.6915.zip")
QWEN = WORK / "strong_backbones/Qwen3_VL_2B_Development_0.6913.zip"
TOKEN = re.compile(r"[^\W\d_]+",re.UNICODE)
CJK = re.compile(r"[\u3400-\u9fff]+")
LEXICAL_WIDTH = 2**15
CONCEPT_WIDTH = 12


def caption_bags(paintings, languages):
    """Count words separately by response polarity, using the official training explanations."""
    raw = pd.read_csv(ANNOTATION,usecols=["painting","language","caption","emotion","split"])
    keep = raw.split.eq("train") & raw.emotion.isin(POSITIVE|NEGATIVE) & raw.caption.notna()
    raw = raw.loc[keep].copy()
    raw.language = raw.language.replace({"chinese":"Chinese","english":"English","arabic":"Arabic"})
    raw = raw.drop_duplicates(["painting","language","emotion","caption"])
    raw = raw.loc[raw.painting.isin(paintings)&raw.language.isin(languages)]
    s = languages.get_indexer(raw.language)
    a = paintings.get_indexer(raw.painting)
    v = raw.emotion.isin(NEGATIVE).astype(int).to_numpy()
    hasher = FeatureHasher(n_features=LEXICAL_WIDTH,input_type="string",alternate_sign=False,dtype=np.float32)
    bags,counts = [],np.zeros((len(paintings),len(languages),2),dtype=np.float32)

    def terms(text):
        for value in text:
            value = unicodedata.normalize("NFC",value.casefold())
            words = {word for word in TOKEN.findall(value) if 2 <= len(word) <= 24}
            for block in CJK.findall(value):
                words.update(block[i:i+2] for i in range(len(block)-1))
            yield sorted(words)

    for lang in range(len(languages)):
        pick=np.flatnonzero(s==lang)
        key=2*a[pick]+v[pick]
        cap=hasher.transform(terms(raw.caption.iloc[pick]))
        incidence=sparse.csr_matrix((np.ones(len(pick),dtype=np.float32),(key,np.arange(len(pick)))),
                                    shape=(2*len(paintings),len(pick)))
        bag = (incidence @ cap).tocsr()
        denom=np.bincount(key,minlength=2*len(paintings)).astype(np.float32)
        counts[:,lang]=denom.reshape(-1,2)
        bags.append(bag.multiply(1./denom.clip(1.)[:,None]).tocsr())
    print(f"PAIRED_CAPTIONS {len(raw)} unique explanations across {len(languages)} languages",flush=True)
    return bags,counts


def least_squares_loo(x_fit, y_fit, w, x_all, fit, penalty):
    """Return ordinary evaluation predictions and the exact training leave-one-out fits."""
    center = np.average(y_fit,axis=0,weights=w)
    scale = np.sqrt(np.average((y_fit-center)**2,axis=0,weights=w)).clip(.025)
    y = ((y_fit-center)/scale).clip(-5.,5.)
    gram = x_fit.T@(w[:,None]*x_fit)
    regularizer = np.full(x_fit.shape[1],penalty)
    regularizer[0]=penalty*.10
    gram.flat[::len(gram)+1]+=regularizer
    factor=cho_factor(gram)
    coeff=cho_solve(factor,x_fit.T@(w[:,None]*y))
    prediction=x_all@coeff
    leverage=w*np.sum(x_fit*cho_solve(factor,x_fit.T).T,axis=1)
    prediction[fit]=y-(y-prediction[fit])/(1.-leverage).clip(.05)[:,None]
    return prediction


def paired_teacher(bags, counts, fit, image):
    """Use within-painting text contrasts to choose the topics the image must predict."""
    actors=len(bags)
    width=4*CONCEPT_WIDTH+3
    prediction=np.zeros((len(image),actors,width),dtype=np.float32)
    control=np.zeros_like(prediction)
    visual=np.column_stack((np.ones(len(image)),image))
    x=visual[fit]
    for lang,bag in enumerate(bags):
        count=counts[fit,lang]
        train_bag=bag[(2*fit[:,None]+np.array([0,1])).reshape(-1)]
        freq=np.asarray((train_bag>0).sum(0)).ravel()
        enough=freq>=10
        if enough.sum()<CONCEPT_WIDTH:
            continue
        pair=np.sqrt(count[:,0]*count[:,1])
        difference=train_bag[0::2]-train_bag[1::2]
        scale=pair/(pair+2.)
        signed=np.asarray(difference.T@scale).ravel()/(freq+12.)**.55
        activity=np.asarray(abs(difference).T@scale).ravel()/(freq+12.)**.50
        # A term can be discriminative through a consistent direction or a context-dependent difference.
        rank=np.where(enough,np.abs(signed)+.22*activity,-np.inf)
        pick=np.argsort(rank)[-min(650,int(enough.sum())):]
        weighting=np.log1p(train_bag.shape[0]/freq[pick]).astype(np.float32)**.57
        rationale=train_bag[:,pick].multiply(weighting).tocsr()
        lengths=np.sqrt(np.asarray(rationale.power(2).sum(1)).ravel())
        rationale=rationale.multiply(1./lengths.clip(.035)[:,None]).tocsr()
        paired=rationale[0::2]-rationale[1::2]
        corpus=sparse.vstack((rationale,paired.multiply((.55*scale)[:,None])),format="csr")
        basis=TruncatedSVD(CONCEPT_WIDTH,n_iter=4,random_state=161).fit(corpus)
        concept=basis.transform(rationale).astype(np.float32)
        directional=signed[pick]
        direction_scale=np.sum(np.abs(directional)).clip(.001)
        directional=directional/direction_scale * 12.
        tone=np.asarray(rationale@directional).ravel()
        pos,neg=concept[::2],concept[1::2]
        labels_pos=np.column_stack((pos,tone[::2]))
        labels_neg=np.column_stack((neg,tone[1::2]))
        ph=np.asarray(rationale[::2].multiply(rationale[1::2]).sum(1)).ravel()
        both=(count.min(1)>0)
        if both.sum()>12:
            overlap=least_squares_loo(x[both],ph[both,None],scale[both],visual,fit[both],170.)[:,0]
        else:
            overlap=np.zeros(len(visual))
        projected=[]
        for role,labels in enumerate((labels_pos,labels_neg)):
            present=count[:,role]>0
            if present.sum()>18:
                confidence=count[present,role]/(2.+count[present,role])
                f=least_squares_loo(x[present],labels[present],confidence,visual,fit[present],90.)
            else:
                f=np.zeros((len(visual),CONCEPT_WIDTH+1))
            projected.append(f)
        p,m=projected
        prediction[:,lang]=np.column_stack((p,m,p[:,:-1]+m[:,:-1],p[:,:-1]-m[:,:-1],overlap))
        # The ablation gives the head the rationale concepts averaged across polarities.
        mean=(p+m)*.50
        control[:,lang]=np.column_stack((mean,mean,p[:,:-1]+m[:,:-1],np.zeros_like(p[:,:-1]),overlap))
    return prediction, control


@dataclass
class Features:
    shared: np.ndarray
    local: np.ndarray
    language: np.ndarray


def build_features(q,visual,rate,n,teacher):
    panel,slots,mean=get_panel(q,rate,n)
    use=q.context
    picture=q.positions
    image=visual[picture,:28]
    category=teacher[picture,q.language].clip(-3.,3.)
    shared=np.column_stack((panel[use],slots[use]*.70,.32*image,
                            .50*image[:,:8]*mean[use,None])).astype(np.float64)
    local=np.column_stack((panel[use,:10],slots[use]*.46,.20*image,
                           .85*category,.45*category*mean[use,None])).astype(np.float64)
    return Features(shared,local,q.language)


def pair_labels(q,k,n):
    successes=k[q.positions,q.language]
    masses=n[q.positions,q.language]
    post=(successes+1)/(masses+2)
    variance=post*(1.-post)/(masses+3.)
    batches=np.split(np.arange(len(q.truth)),np.flatnonzero(np.diff(q.context))+1)
    left,right=[],[]
    for batch in batches:
        good=batch[masses[batch]>=5]
        i,j=np.triu_indices(len(good),1)
        left.append(good[i])
        right.append(good[j])
    left,right=np.concatenate(left),np.concatenate(right)
    diff=np.abs(q.truth[left]-q.truth[right])
    passed=diff>=.20-1e-9
    left,right,diff=left[passed],right[passed],diff[passed]
    probability=ndtr((post[left]-post[right])/np.sqrt(variance[left]+variance[right]))
    strength=.35+1.65*(diff-.20).clip(0.)
    return left,right,probability,strength/strength.mean()


def fit_head(f,q,weights,rank,amount,ridge,languages):
    y=q.truth
    b=f.shared.shape[1]
    d=f.local.shape[1]
    indices=[np.flatnonzero(f.language==x) for x in range(languages)]
    local=[np.ascontiguousarray(f.local[i]) for i in indices]
    left,right,outcome,coverage=rank
    W=weights/weights.sum()
    V=coverage*amount/max(len(coverage),1)
    precision=np.r_[np.full(b,ridge*.38),np.full(d*languages,ridge)]
    precision[0]=ridge*.06
    precision[b::d]=ridge*.34
    center=np.zeros_like(precision)
    center[0]=logit(np.average(y,weights=weights))

    def objective(delta):
        coefficients=center+delta
        logits=f.shared@coefficients[:b]
        chart=coefficients[b:].reshape(languages,d)
        for rows,design,beta in zip(indices,local,chart):
            logits[rows]+=design@beta
        direction=logits[left]-logits[right]
        residual=V*(expit(direction)-outcome)
        grad=W*(expit(logits)-y)
        grad+=np.bincount(left,weights=residual,minlength=len(y))
        grad-=np.bincount(right,weights=residual,minlength=len(y))
        loss=W@(np.logaddexp(0.,logits)-y*logits)+V@(np.logaddexp(0.,direction)-outcome*direction)
        derivatives=np.concatenate((f.shared.T@grad,*(design.T@grad[idx] for idx,design in zip(indices,local))))
        return loss+.5*precision@(delta*delta),derivatives+precision*delta

    solver=minimize(objective,np.zeros_like(center),jac=True,method="L-BFGS-B",
                    options={"maxiter":78,"ftol":7e-9})
    if not np.isfinite(solver.x).all():
        raise ValueError("Paired rationale head did not converge to finite parameters.")
    z=center+solver.x
    return z[:b],z[b:].reshape(languages,d)


def predict(features,coefficient):
    s,l=coefficient
    return expit(features.shared@s+np.einsum("ij,ij->i",features.local,l[features.language]))


def run_fold(k,n,tr,q,kernel,bags,counts):
    image=basis(kernel,tr,72)
    paired,merged=paired_teacher(bags,counts,tr,image)
    train,w=training_panels(k,n,tr,.40,repeats=5)
    eligible=n[tr]>=5
    rate=((k[tr]*eligible).sum(0)+6.)/((n[tr]*eligible).sum(0)+10.)
    support=eligible.sum(0).clip(1)
    w=w*(np.median(support)/support[train.language]).clip(.30,5.)**.55
    labels=pair_labels(train,k,n)
    candidates={}
    for case,cues in (("visual control",np.zeros_like(paired)),("pooled rationales",merged),
                      ("separate positive and negative rationales",paired)):
        a=build_features(train,image,rate,n[tr],cues)
        b=build_features(q,image,rate,n[tr],cues)
        for strength in (0.,.30):
            for ridge in (.00065,.0022):
                coeff=fit_head(a,train,w,labels,strength,ridge,n.shape[1])
                name=f"{case} / ranking {strength:g} / ridge {ridge:g}"
                candidates[name]=predict(b,coeff)
    return candidates


def transfer_order(q, options, reference):
    """Transfer learned differences while preserving each painting's mean probability."""
    group=q.context
    size=np.bincount(group)
    target=np.bincount(group,weights=reference)
    anchor=logit(reference.clip(.01,.99))
    for ridge in (.00065,.0022):
        for amount in (0.,.30):
            suffix=f" / ranking {amount:g} / ridge {ridge:g}"
            separate=options["separate positive and negative rationales"+suffix]
            pooled=options["pooled rationales"+suffix]
            ratio=(logit(separate.clip(.01,.99))-logit(pooled.clip(.01,.99))).clip(-.9,.9)
            strength=np.nanstd(q.source,axis=1)[group]
            for scale in (.30,.85):
                for gate in ("all","disagreement"):
                    enabled=(1. if gate=="all" else ((strength-.12)/.18).clip(0,1))
                    logits=anchor+scale*enabled*ratio
                    offset=np.zeros(len(size))
                    for _ in range(8):
                        p=expit(logits+offset[group])
                        numerator=target-np.bincount(group,weights=p)
                        curvature=np.bincount(group,weights=p*(1.-p)).clip(1e-6)
                        offset+=(numerator/curvature).clip(-.9,.9)
                    result=expit(logits+offset[group])
                    np.testing.assert_allclose(np.bincount(group,weights=result),target,atol=2e-7)
                    label=f"transfer order / {gate} / {scale:g}"+suffix
                    yield label,result


def rank_pairs(q):
    groups=np.split(np.arange(len(q.truth)),np.flatnonzero(np.diff(q.context))+1)
    a,b=[],[]
    for u in groups:
        keep=q.truth[u,None]-q.truth[u]>=.40-1e-9
        left,right=np.where(keep)
        a.extend(u[left])
        b.extend(u[right])
    return np.array(a,dtype=int),np.array(b,dtype=int)


def main():
    inputs,k,n,train,paintings,langs,paths,dev,mapping=align_data(ANNOTATION,WORK/"st2_dev_inputs.csv","dev")
    bags,counts=caption_bags(paintings,langs)
    all_cv=np.load(WORK/"target_0600/reference.npz")["cv"]
    cursor=0
    scored=[]
    with threadpool_limits(limits=3):
        kernel=visual_similarity(Path(".st3-grid/advanced"),paths)
        for partition,seed in CV_SEEDS:
            fold_forecasts, fold_truth, fold_inversions=[],[],defaultdict(list)
            order=np.random.default_rng(partition).permutation(train)
            for fold in range(5):
                held=order[fold::5]
                q=simulate(k,n,held,3,seed+fold)
                train_fold=np.setdiff1d(train,held)
                options=run_fold(k,n,train_fold,q,kernel,bags,counts)
                end=cursor+len(q.truth)
                options["Reference"]=all_cv[cursor:end].astype(float)
                options.update(transfer_order(q, options, options["Reference"]))
                cursor=end
                rows, src=source_rows(q)
                fold_truth.append((q.truth[rows],q.positions[rows],src,q.language[rows]))
                fold_forecasts.append({label:p[rows] for label,p in options.items()})
                a,b=rank_pairs(q)
                for key,p in options.items():
                    fold_inversions[key].append((np.sum(p[a]<p[b])+.5*np.sum(p[a]==p[b]),len(a)))
                print(f"PAIRED_CV {partition} fold {fold+1}/5",flush=True)
            keys=tuple(np.concatenate(value) for value in zip(*fold_truth))
            by_split=[]
            for label in options:
                result=np.concatenate([row[label] for row in fold_forecasts])
                numerator,denom=np.sum(fold_inversions[label],axis=0)
                by_split.append((label,score_triples(result,*keys,len(langs))[0],numerator/denom))
            scored.extend(by_split)
        assert cursor==len(all_cv)
        table=pd.DataFrame(scored,columns=["model","cv","inversion_rate"]).groupby("model").mean()
        table=table.sort_values("cv")
        table.to_csv(HERE/"cv.csv")
        print(table.to_string(),flush=True)
        chosen={kind:next(label for label in table.index if label.startswith(kind)) for kind in
                ("visual control","pooled rationales","separate positive and negative rationales")}
        ranked=table.loc[table.index.str.startswith("separate positive and negative rationales") &
                         table.index.str.contains("ranking 0.3")].index[0]
        chosen["paired & ranked"]=ranked
        chosen["paired rationale transfer"]=next(label for label in table.index if label.startswith("transfer order"))
        forecasts=run_fold(k,n,train,dev,kernel,bags,counts)
    for label,path in (("Qwen 2B",QWEN),("Reference",PRIOR)):
        p=np.empty(len(dev.truth))
        p[mapping]=read_predictions(path,inputs)
        forecasts[label]=p
    forecasts.update(transfer_order(dev, forecasts, forecasts["Reference"]))
    keys=(dev.truth[mapping],dev.positions[mapping],langs.get_indexer(inputs.source_language),dev.language[mapping])
    w=official_weights(*keys[1:],len(langs))
    w/=w.sum()
    paired_rows=[]
    for alias,name in {"Qwen 2B":"Qwen 2B","Reference":"Reference",**chosen}.items():
        p=forecasts[name]
        a,b=inversion_rate(dev,p)
        value=score_triples(p[mapping],*keys,len(langs))[0]
        diff=w*(bit_loss(forecasts["Qwen 2B"][mapping],keys[0])-bit_loss(p[mapping],keys[0]))
        level=np.bincount(keys[1],weights=diff)[np.unique(keys[1])]
        boot=np.random.default_rng(832).choice(level,(12000,len(level)),replace=True).sum(1)
        lo,hi=np.quantile(boot,[.025,.975])
        paired_rows.append((alias,name,value,a*b,b,lo,hi))
        if alias in ("paired & ranked","separate positive and negative rationales","paired rationale transfer"):
            labels={"paired & ranked":"ranked.zip","separate positive and negative rationales":"paired.zip",
                    "paired rationale transfer":"transfer.zip"}
            where=HERE/labels[alias]
            write_submission(inputs,p[mapping],where)
            np.testing.assert_allclose(read_predictions(where,inputs),p[mapping],atol=1e-12)
    results=pd.DataFrame(paired_rows,columns=["variant","model","dev","inversions","pairs","gain_lo","gain_hi"])
    results.to_csv(HERE/"dev.csv",index=False)
    np.savez_compressed(HERE/"dev_probabilities.npz",**forecasts)
    print(results.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
