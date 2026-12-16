"""Conditional latent profiles for ST2, with a NumPy-only optimizer."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit, logit, logsumexp
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from refine import GradedTranslation, image_residual
from st2 import align_data, infer_source_counts, score_triples, simulate, source_rows, visual_offset, visual_similarity, write_submission


WORK=Path(".st2-work")
OUTPUT=WORK/"cpu_profiles"
CV_SEEDS=((42,1000),(173,2300))
COMPETITIVE=Path("deliverables/ST2_Development_0.7007.zip")


def fixed_chart(k,n,ids,subset,kernel):
    model=GradedTranslation(k,n,ids)
    visual=visual_offset(kernel,ids,model,ridge=5.)
    residual=1.15*image_residual(kernel,k,n,ids,model,penalty=4.)
    base=model.bias + residual[subset] + visual[subset,None]*model.slope
    style=np.broadcast_to(model.slope * model.width,(len(subset),n.shape[1]))
    return base.astype(np.float32),style.astype(np.float32),model,visual,residual


def crossfit_chart(k,n,ids,kernel):
    order=np.random.default_rng(810).permutation(len(ids))
    base,scale=np.zeros((2,len(ids),n.shape[1]),dtype=np.float32)
    for fold in range(3):
        held=order[fold::3]
        train=np.setdiff1d(ids,ids[held])
        base[held],scale[held],*_ = fixed_chart(k,n,train,ids[held],kernel)
    return base,scale


def visual_features(kernel,ids):
    landmark=np.random.default_rng(1921).choice(ids,min(224,len(ids)),replace=False)
    cov=kernel[np.ix_(landmark,landmark)]
    val,vec=eigh(cov,subset_by_index=(len(landmark)-58,len(landmark)-1))
    feature=kernel[:,landmark] @ (vec / val.clip(1e-6)**.5)
    mean=feature[ids].mean(0)
    scale=feature[ids].std(0).clip(.03)
    return np.column_stack((np.ones(len(kernel)),.65*(feature-mean)/scale)).astype(np.float32)


def softmax(a,axis=-1):
    return np.exp(a-logsumexp(a,axis=axis,keepdims=True))


class Profiles:
    """A learned low-rank image prior and discrete disagreement patterns."""
    def __init__(self,features,languages,groups,seed,width=1.):
        rng=np.random.default_rng(seed)
        self.n_group=groups
        self.nodes=np.array([-.91,0.,.91],np.float32)*width
        self.node_mass=np.log(np.array([.25,.50,.25],np.float32))
        self.shape=(groups,3,languages)
        self.params=[
            np.zeros((features,languages),np.float32),
            (rng.normal(size=(features,groups))*.023).astype(np.float32),
            (rng.normal(size=(groups,languages))*.32).astype(np.float32),
            np.zeros(languages,np.float32),
        ]

    def forward(self,x,base,style,k_src,n_src):
        coef,gating,profile,trust=self.params
        adjust=x@coef
        shape=self.shape
        profile=profile-profile.mean(-1,keepdims=True)
        z=base[:,None,None,:]+adjust[:,None,None,:]+profile[None,:,None,:]
        z=z+self.nodes[None,None,:,None]*style[:,None,None,:]
        z=z.reshape(len(x),-1,shape[-1])
        p=expit(z)
        strength=.30+.63*expit(trust)
        source_ll=(k_src[:,None]*z-n_src[:,None]*np.logaddexp(0,z))
        prior=(x@gating)[:,:,None]+self.node_mass
        q=softmax(prior.reshape(len(x),-1)+(source_ll*strength).sum(-1),axis=1)
        m=(q[:,:,None]*p).sum(1).clip(5e-5,1.-5e-5)
        return m,p,q,z,source_ll,strength

    def objective(self,x,base,style,k_src,n_src,k,n,target_weight,joint_weight=.11,need_gradient=True):
        m,p,q,z,source_ll,strength=self.forward(x,base,style,k_src,n_src)
        y=k/n.clip(1.)
        normalizer=max(float(target_weight.sum()),1.)
        ce=-(y*np.log(m)+(1.-y)*np.log1p(-m))
        loss=float((ce*target_weight).sum()/normalizer)
        outcome_grad=target_weight*(m-y)/(m*(1.-m)*normalizer)
        q_grad=(p*outcome_grad[:,None]).sum(-1)
        log_q_grad=q*(q_grad-(q*q_grad).sum(-1,keepdims=True))
        pz=p*(1.-p)
        gradient=z*0.
        gradient+=q[:,:,None]*outcome_grad[:,None]*pz

        # Optimize the joint predictive likelihood of the withheld vote profiles as well.
        hidden=(n>=5)&(n_src==0)&(target_weight>0)
        gate=hidden*(.65/n.clip(1.)+.27)
        kh=k*gate
        nh=n*gate
        h_ll=(kh[:,None]*z-nh[:,None]*np.logaddexp(0,z)).sum(-1)
        log_pred=np.log(q.clip(1e-30))+h_ll
        other=softmax(log_pred,axis=1)
        link=joint_weight/(hidden.sum(-1)+2.)/len(x)
        loss-=float(np.dot(logsumexp(log_pred,axis=1),link))
        log_q_grad+=(q-other)*link[:,None]
        gradient-=link[:,None,None]*other[:,:,None]*(kh[:,None]-nh[:,None]*p)
        gradient+=log_q_grad[:,:,None]*(k_src[:,None]-n_src[:,None]*p)*strength
        coef,gating,profile,trust=self.params
        penalties=(.00145,.006,.0034,.005)
        loss+=sum(penalty*float((a*a).sum())/2 for penalty,a in zip(penalties,self.params))
        if not need_gradient:
            return loss
        source_grad=(log_q_grad[:,:,None]*source_ll).sum((0,1))
        strength_prime=(strength-.30)*(1-(strength-.30)/.63)
        shape=(len(x),*self.shape)
        grad_coef=x.T@gradient.sum(1)
        grad_gate=x.T@log_q_grad.reshape(*shape[:3]).sum(2)
        grad_profile=gradient.reshape(shape).sum((0,2))
        grad_profile-=grad_profile.mean(-1,keepdims=True)
        grad_trust=source_grad*strength_prime
        return loss,[d+penalty*a for d,penalty,a in zip(
            (grad_coef,grad_gate,grad_profile,grad_trust),penalties,self.params)]

    def predict(self,x,base,style,query):
        k_src,n_src=infer_source_counts(query.source)
        p,*_=self.forward(x,base,style,k_src.astype(np.float32),n_src.astype(np.float32))
        return p[query.context,query.language]


def gradients_check():
    rng=np.random.default_rng(79)
    x=rng.normal(0,.3,(3,4)).astype(np.float32)
    chart=rng.normal(.3,.3,(3,5)).astype(np.float32)
    scale=np.full((3,5),.75,np.float32)
    n=np.full((3,5),5.,np.float32)
    k=rng.integers(0,6,(3,5)).astype(np.float32)
    known=np.tri(3,5,k=0,dtype=bool)
    model=Profiles(4,5,3,1)
    args=(x,chart,scale,k*known,n*known,k,n,(~known).astype(np.float32))
    _,analytic=model.objective(*args)
    for parameter,gradient in zip(model.params,analytic):
        for index in list(np.ndindex(*parameter.shape))[:4]:
            original=parameter[index].copy()
            eps=.005
            parameter[index]=original+eps
            plus=model.objective(*args,need_gradient=False)
            parameter[index]=original-eps
            minus=model.objective(*args,need_gradient=False)
            parameter[index]=original
            difference=(plus-minus)/(2*eps)
            np.testing.assert_allclose(difference,gradient[index],rtol=.04,atol=7e-5)


def train_mode(k,n,ids,query,kernel,groups=4,steps=26):
    train_base,train_style=crossfit_chart(k,n,ids,kernel)
    eval_base,eval_style,_fit,_visual,_residual=fixed_chart(k,n,ids,query.painting,kernel)
    feature=visual_features(kernel,ids)
    x=feature[ids]
    train_k,train_n=k[ids].astype(np.float32),n[ids].astype(np.float32)
    ok=train_n>=5
    available=ok.sum(-1)>=3
    train_base,train_style,x,train_k,train_n,ok=[a[available] for a in
                                                (train_base,train_style,x,train_k,train_n,ok)]
    raw=np.where(ok,np.round(train_k/train_n.clip(1.),6),np.nan)
    corrected_k,corrected_n=infer_source_counts(raw)
    corrected_k,corrected_n=corrected_k.astype(np.float32),corrected_n.astype(np.float32)
    labels=ok.sum(0).clip(1)
    macro=(np.median(labels)/labels).clip(.36,4.5).astype(np.float32)**.50
    weights=(train_n>0)*(train_n<5)*.37*(train_n/4.).clip(0.,1.)**1.36
    ensemble=[]
    for seed in (1001,2452):
        rng=np.random.default_rng(seed)
        model=Profiles(x.shape[1],n.shape[1],groups,seed)
        momentum=[np.zeros_like(a) for a in model.params]
        accumulated=[np.zeros_like(a) for a in model.params]
        iterations=0
        snapshots=[]
        for epoch in range(steps):
            order=rng.permutation(len(x))
            for lo in range(0,len(order),144):
                r=order[lo:lo+144]
                scores=np.where(ok[r],rng.random(ok[r].shape),2.)
                ranks=scores.argsort(1).argsort(1)
                seen=(ranks<ok[r].sum(-1,keepdims=True)//2)
                hidden=(ok[r]&~seen)
                importance=(hidden+weights[r])*macro
                _,grads=model.objective(x[r],train_base[r],train_style[r],corrected_k[r]*seen,
                                        corrected_n[r]*seen,train_k[r],train_n[r],importance)
                iterations+=1
                amplitude=.0085*(1.-.60*epoch/steps)
                for a,grad,avg,square in zip(model.params,grads,momentum,accumulated):
                    avg *= .9
                    avg += .1*grad
                    square *= .995
                    square += .005*grad*grad
                    updated=amplitude*avg/(1.-.9**iterations)
                    a -= updated/(np.sqrt(square/(1.-.995**iterations)) + 1e-6)
            if epoch+1 in (steps-12,steps-6,steps):
                snapshots.append(model.predict(feature[query.painting],eval_base,eval_style,query))
        ensemble.append(np.mean(snapshots,axis=0))
    estimate=np.mean(ensemble,axis=0)
    control=_fit.posterior(query,_visual,width_multiplier=.90,reliability=.65,residual=_residual)
    return estimate,control


def reference_by_target(inputs,dev,mapping):
    triple=read_predictions(COMPETITIVE,inputs)
    values=np.zeros(len(dev.truth))
    values[mapping]=triple
    np.testing.assert_allclose(values[mapping],triple,atol=1e-12)
    return values


def hypothesis(p,ref,spread):
    result={"Comparative older visual model":ref,"Conditional reaction profiles":p}
    for alpha in (.20,.40,.65):
        result[f"Profile transfer {alpha:.2f}"]= (1.-alpha)*ref+alpha*p
    for threshold in (.18,.25):
        amount=.16+.44*np.clip((spread-threshold)/.11,0,1)
        result[f"Profile transfer in disagreement {threshold:.2f}"]=(1.-amount)*ref+amount*p
    return result


def inversion_rate(query,p):
    total=mistakes=0
    for case in np.unique(query.context):
        ids=np.flatnonzero(query.context==case)
        observed=query.truth[ids]
        selected=observed[:,None]-observed>=.4-1e-9
        margins=p[ids,None]-p[ids]
        total+=selected.sum()
        mistakes+=(margins[selected]<0).sum()+.5*(margins[selected]==0).sum()
    return mistakes/total,total


def evaluate(mode,train,quick=False):
    folder=OUTPUT/mode
    folder.mkdir(parents=True,exist_ok=True)
    inputs,k,n,tr,pids,langs,images,query,mapping=align_data(
        ".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    scores,out={},{ }
    with threadpool_limits(limits=2):
        K=visual_similarity(Path(".st3-grid/advanced"),images)
        for split,seed in CV_SEEDS[:1] if quick else CV_SEEDS:
            ids=np.random.default_rng(split).permutation(tr)
            observations,looks=[],{}
            for fold in range(5):
                held=ids[fold::5]
                val=simulate(k,n,held,3,seed+fold)
                prediction,control=train(k,n,np.setdiff1d(tr,held),val,K)
                r,s=source_rows(val)
                obs=np.nanstd(val.source,axis=1)[val.context]
                pair=hypothesis(prediction,control,obs)
                for key,p in pair.items():
                    looks.setdefault(key,[]).append(p[r])
                observations.append((val.truth[r],val.positions[r],s,val.language[r]))
                print(f"{mode} partition {split}, fold {fold+1}/5",flush=True)
            actual=[np.concatenate(a) for a in zip(*observations)]
            out[split]={lab:np.concatenate(p) for lab,p in looks.items()}
            scores[split]={lab:score_triples(p,*actual,len(langs))[0] for lab,p in out[split].items()}
        cv={name:float(np.mean([r[name] for r in scores.values()])) for name in scores[42]}
        order=sorted(cv,key=cv.get)
        print("OOF",[(name,cv[name]) for name in order],flush=True)
        new,control=train(k,n,tr,query,K)
    previous=reference_by_target(inputs,query,mapping)
    std=np.nanstd(query.source,axis=1)[query.context]
    pred=hypothesis(new,control,std)
    fixed={}
    for name,p in pred.items():
        if name.startswith("Profile transfer"):
            fixed[name]=expit(logit(previous.clip(.01,.99))+logit(p.clip(.01,.99))-logit(control.clip(.01,.99)))
    chosen=next(name for name in order if name.startswith("Profile transfer"))
    pred["Reference 0.7007"]=previous
    pred.update({f"Against 0.7007: {name}":p for name,p in fixed.items()})
    truth=query.truth[mapping]
    painting=query.positions[mapping]
    source=langs.get_indexer(inputs.source_language)
    target=query.language[mapping]
    hard=std[mapping]>=.25
    rows=[]
    for label,p in pred.items():
        pp=p[mapping]
        loss=score_triples(pp,truth,painting,source,target,len(langs))[0]
        conflict=score_triples(pp[hard],truth[hard],painting[hard],source[hard],target[hard],len(langs))[0]
        inversions,count=inversion_rate(query,p)
        rows.append(dict(model=label,cv=cv.get(label.replace("Against 0.7007: ","")),
                         dev=loss,disagreement=conflict, inversions=inversions,pairs=count))
    stats=pd.DataFrame(rows).sort_values("dev")
    print(stats.to_string(index=False,float_format=lambda x:f"{x:.9f}"),flush=True)
    if not quick:
        stats.to_csv(folder/"results.csv",index=False)
        np.savez(folder/"dev.npz",**pred)
        np.savez(folder/"oof.npz",**{f"{s}/{name}":p for s,ps in out.items() for name,p in ps.items()})
        write_submission(inputs,fixed[chosen][mapping],folder/"prediction.zip")
        result=dict(selected=chosen, dev=float(stats[stats.model.eq("Against 0.7007: "+chosen)].iloc[0].dev),
                    cv_proxy=cv[chosen],sha256=hashlib.sha256(fixed[chosen].astype("<f4").tobytes()).hexdigest())
        print(json.dumps(result),flush=True)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--groups",type=int,default=4)
    a.add_argument("--steps",type=int,default=26)
    a.add_argument("--quick",action="store_true")
    args=a.parse_args()
    gradients_check()
    evaluate(f"mixture_{args.groups}",lambda *values:train_mode(*values,groups=args.groups,steps=args.steps),args.quick)
