from pathlib import Path
import zipfile
import json
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logit, expit
from scipy.optimize import minimize
from sklearn.model_selection import KFold
import argparse
HERE=Path(__file__).resolve().parent
KEY=['painting','source_language','target_language']
EMOS=['amusement','awe','contentment','excitement','anger','disgust','fear','sadness']
CLAMP=(.01,.99)

def read_data(repo, features):
    anno=pd.read_csv(repo/'annotations/artelingo28_train_val.csv')
    inputs=pd.read_csv(repo/'phase_inputs/dev/st2_test.csv')
    anno.language=anno.language.replace({'english':'English','arabic':'Arabic','chinese':'Chinese'})
    idx=pd.Index(sorted(set(anno.painting)|set(inputs.painting)))
    langs=pd.Index(sorted(set(anno.language)|set(inputs.source_language)|set(inputs.target_language)))
    paint=idx.get_indexer(anno.painting); lang=langs.get_indexer(anno.language)
    emotion=pd.Index(EMOS).get_indexer(anno.emotion)
    shape=(len(idx),len(langs),8)
    k_train=np.zeros(shape); k_val=np.zeros(shape)
    for name,m in [('train',k_train),('val',k_val)]:
        take=(anno.split.to_numpy()==name)&(emotion>=0)
        np.add.at(m,(paint[take],lang[take],emotion[take]),1)
    kernel=0
    image_features=[]
    for file,gamma in [('clip_b32.npz',2.),('siglip_base.npz',2.),('dinov2_s.npz',2.)]:
        f=np.load(features/file)
        x=np.zeros((len(idx),len(f['features'][0])),dtype=np.float32)
        x[idx.get_indexer(f['painting'])]=f['features']
        x-=x.mean(axis=0)
        x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1e-6)
        kernel+=np.exp(gamma*(x@x.T-1))/3
        image_features.append(x)
    return anno,inputs,idx,langs,k_train,k_val,kernel.astype(float),np.hstack(image_features)

def bits(p,y):
    p=np.clip(p,*CLAMP)
    return -(y*np.log2(p)+(1-y)*np.log2(1-p))

def proto(inputs,idx,langs,k):
    i=idx.get_indexer(inputs.painting); j=langs.get_indexer(inputs.source_language); l=langs.get_indexer(inputs.target_language)
    data=pd.DataFrame(dict(i=i,j=j,l=l,p=inputs.source_p_positive))
    ctx=data[['i','l']].drop_duplicates().reset_index(drop=True)
    unique=ctx.to_records(index=False).tolist()
    ind={tuple(t):u for u,t in enumerate(unique)}
    pr=np.full((len(idx),len(langs)),np.nan)
    pr[i,j]=inputs.source_p_positive
    g=ctx.i.to_numpy(); a=ctx.l.to_numpy(); n=k.sum(axis=-1)
    assert np.all(n[g,a]>=5) and not np.isfinite(pr[g,a]).any()
    y=k[g,a,:4].sum(axis=-1)/n[g,a]
    row=np.array([ind[(ii,ll)] for ii,ll in zip(i,l)])
    return (pr[g],g,a,y), data.assign(row=row)

def block_cv(k,ii,seed,reps=7):
    rng=np.random.default_rng(seed); n=k.sum(axis=2)
    result=[]; metadata=[]; offset=0
    for r in range(reps):
        sources=[]; gi=[]; a=[]; y=[]; ri=[]; rj=[]; rl=[]; rr=[]
        for i in ii:
            eligible=np.flatnonzero(n[i]>=5)
            if len(eligible)<3: continue
            mask=rng.permutation(eligible); vis,hid=np.split(mask,[len(mask)//2])
            p=np.full(k.shape[1],np.nan); p[vis]=k[i,vis,:4].sum(axis=1)/n[i,vis]
            for j in hid:
                sources.append(p); gi.append(i); a.append(j); y.append(k[i,j,:4].sum()/n[i,j])
                ri.extend([i]*len(vis)); rj.extend(vis); rl.extend([j]*len(vis)); rr.extend([offset+len(y)-1]*len(vis))
        metadata.append(pd.DataFrame(dict(i=ri,j=rj,l=rl,row=rr)))
        result.append((np.array(sources),np.array(gi),np.array(a),np.array(y))); offset+=len(y)
    return tuple(np.concatenate(parts) for parts in zip(*result)),pd.concat(metadata,ignore_index=True)

def official_weights(data):
    da=data[['i','j','l','row']].copy()
    pair=da.groupby(['j','l'],sort=False).i.transform('size')
    ntargets=da.groupby('l').i.transform('nunique')
    npartners=da.groupby('l').j.transform('nunique')
    eligible=(ntargets>=3)&(npartners>=5)
    w=eligible.to_numpy()/(pair.to_numpy()*npartners.to_numpy())
    w=w/w.sum()
    return np.bincount(da.row,weights=w,minlength=int(da.row.max())+1), da

def official(q,y,da,boot=False):
    if not boot:
        w,_=official_weights(da); return np.dot(w,bits(q,y))
    d=da.assign(loss=bits(q,y)[da.row]); return d

def ranks(g,a,y,reps=1):
    # contexts repeat across masks: preserve order of id and begin new context at i changes.
    row=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
    A=[]; B=[]
    for u,v in zip(row[:-1],row[1:]):
        i,j=np.where((y[u:v,None]-y[None,u:v])>=.40-1e-12)
        A.extend(i+u); B.extend(j+u)
    return np.array(A,int),np.array(B,int)

def inverted(p,A,B):
    diff=p[A]-p[B]
    return float((diff<0).sum()+.5*(diff==0).sum())

def lang_prior(k,tr):
    n=k.sum(axis=-1)
    nsel=n[tr]; pos=k[tr,:,:4].sum(axis=-1)
    # Learn on eligible data, partially pool with non-eligible observations.
    tot=nsel.sum(axis=0); nfac=np.where(nsel>=5,1,.25); pooled=pos.sum()/max(1,tot.sum())
    return ((nfac*pos).sum(axis=0)+20*pooled)/((nfac*nsel).sum(axis=0)+20)

def krr_fit(K,it,y,w,penalty):
    C=K[np.ix_(it,it)].copy()
    C.flat[::len(it)+1]+=penalty/np.clip(w,1e-3,None)
    fac=cho_factor(C,lower=True,check_finite=False)
    d=cho_solve(fac,y,check_finite=False)
    return K[:,it]@d

def visuals(K,k,tr,pr,reg):
    # Learn common image response across languages from counts after language baselines.
    n=k.sum(axis=-1); kk=k[:,:,:4].sum(axis=-1)
    good=n[tr].sum(axis=1)>0; tr=tr[good]
    prevalence=(n[tr]*pr).sum(axis=1)
    d=(kk[tr].sum(axis=1)-prevalence)/(n[tr].sum(axis=1)+4.)
    cnt=n[tr].sum(axis=1)
    common=krr_fit(K,tr,d,cnt/80,reg)
    # ST1-transfer concept: use intermediate eight class distribution as visual auxiliary features.
    e=k[tr].sum(axis=1)
    base=(e.sum(axis=0)+.5)/(e.sum()+4)
    aux=krr_fit(K,tr,(e-e.sum(axis=1,keepdims=True)*base)/(cnt[:,None]+4),cnt/80,reg)
    # image-language residual fits after subtracting common prediction; targeted transfer uses emotion heads.
    visual=[]
    for l in range(k.shape[1]):
        good=n[tr,l]>0; it=tr[good]
        nl=n[it,l]; yl=kk[it,l]/nl
        y=yl-pr[l]-common[it]
        w=nl/4.
        if len(it)<5:
            visual.append(pr[l]+common); continue
        rem=krr_fit(K,it,y,w,reg*4)
        visual.append(pr[l]+common+.55*rem)
    return np.clip(np.array(visual).T,.04,.96), common, aux

def moments(k,tr,mu,shrink,globalcov):
    n=k[tr].sum(axis=-1); kk=k[tr,:,:4].sum(axis=-1)
    # Use residuals in probability units. Missingness masks vary, so normalize each entry by overlap.
    nn=np.minimum(n/5,1)
    raw=kk/np.maximum(n,1)-mu[tr]
    obs=nn>0
    co=(raw*nn).T@(raw*nn)/(nn.T@nn+shrink)
    # Separate aggregate covariance from vote shot noise.
    binv=(mu[tr]*(1-mu[tr])/np.maximum(n,1)*nn).sum(axis=0)/np.maximum(nn.sum(axis=0),1)
    s=(nn.T@nn)/(nn.T@nn+shrink)
    co+=globalcov*(1-s)
    co-=np.diag(binv)
    values,U=np.linalg.eigh(co)
    return (U*np.maximum(values,.0007))@U.T

def constrained_rank(param):
    return param

def covar_predict(q,mu,C,pr):
    p,g,l,_=q; qi=[]
    out=np.full_like(mu,0.)
    for z in np.unique(g):
        idx=np.flatnonzero(g==z)
        # each painting can occur in several masked contexts in CV: split by actual revealed vector.
        src_p=np.nan_to_num(p[idx],nan=-1)
        unique,inv=np.unique(src_p,axis=0,return_inverse=True)
        for j,sp in enumerate(unique):
            ids=idx[inv==j]; a=l[ids]
            s=np.flatnonzero(sp>=0)
            if len(s)==0:
                qi.append((ids,mu[z,a])); continue
            svec=sp[s]
            obs_n=np.argmin(np.where(np.abs(svec[:,None]*np.arange(5,12)-np.rint(svec[:,None]*np.arange(5,12)))<1e-5,
                                            np.arange(5,12),100),axis=1)+5
            obs_n=np.where((svec==0)|(svec==1),5.3,obs_n)
            diagonal=(.6*mu[z,s]*(1-mu[z,s])+.4*((svec*5+.5)/6)*(1-(svec*5+.5)/6))/obs_n
            H=C[np.ix_(s,s)]+np.diag(diagonal)
            resid=svec-mu[z,s]
            val=mu[z,a]+C[np.ix_(a,s)]@np.linalg.solve(H,resid)
            qi.append((ids,val))
    yhat=np.empty(len(g))
    for ids,vals in qi: yhat[ids]=vals
    return np.clip(yhat,*CLAMP)

def model_features(q,mu,aux,cov,pr):
    p,g,l,y=q
    m=(np.isfinite(p))
    ns=m.sum(axis=1)
    avg=np.nanmean(p,axis=1)
    disagreement=np.nanstd(p,axis=1)
    min_p=np.nanmin(p,axis=1); max_p=np.nanmax(p,axis=1)
    mean_mu=(mu[g]*m).sum(axis=1)/ns
    mean_prior=(pr[None,:]*m).sum(axis=1)/ns
    anchor=mu[g,l]
    zcov=covar_predict(q,mu,cov,pr)
    effect=np.divide(np.nansum(p-pr,axis=1),ns)
    sx=np.where(m,p-pr,0)
    lx=np.eye(len(pr))[l]
    global_pred=avg-mean_prior+pr[l]
    shared=logit(np.clip(avg,.03,.97))
    signed=2*(pr[l]-.5)
    X=np.column_stack([np.ones(len(g)),shared,logit(pr[l]),(logit(anchor)-logit(pr[l])),
                    logit(zcov)-logit(anchor), (avg-mean_mu), signed*shared,
                    np.log(ns), (avg-.5)*ns/4, disagreement, (avg-.5)*disagreement*6,
                    min_p,max_p, pr[l]*disagreement, avg*avg, aux[g]*9, (aux[g]*9)*(avg[:,None]-.5),
                    lx*4, lx*shared[:,None]*2, lx*(logit(anchor)-logit(pr[l]))[:,None]*2,
                    sx*2, (m.astype(float)-.25)*.65])
    return X,zcov

def fit_logistic(x,y,w,reg):
    w=w/w.sum()
    def fg(b):
        z=x@b
        return w@ (np.logaddexp(0,z)-y*z)+.5*reg*np.sum(b[1:]**2), x.T@(w*(expit(z)-y))+reg*np.r_[0,b[1:]]
    init=np.zeros(x.shape[1])
    return minimize(fg,init,jac=True,method='L-BFGS-B',options=dict(maxiter=170,ftol=1e-10)).x

def oof(tr,k,K,seed,params,evalq=None):
    # Split inside outer fold: calibrator only ever sees image priors built by disjoint fits.
    pred=[]; feat=[]; coeff=[]
    assembled={}
    for sub,te in KFold(n_splits=4,shuffle=True,random_state=seed).split(tr):
        it,va=tr[sub],tr[te]
        pr=lang_prior(k,it)
        mu,_,aux=visuals(K,k,it,pr,params['reg'])
        cov=moments(k,it,mu,params['shrink'],params['globalcov'])
        sc,_=block_cv(k,va,seed=seed+int(te[0]),reps=7)
        X,z=model_features(sc,mu,aux,cov,pr)
        feat.append(X); pred.append(sc[-1])
    X=np.concatenate(feat); y=np.concatenate(pred)
    # Equal weight per simulated target example; no official dev distributions in any fit.
    w=np.ones(len(X))
    coefs={r:fit_logistic(X,y,w,r) for r in [.0008,.003,.01,.025]}
    pr=lang_prior(k,tr)
    mu,_,aux=visuals(K,k,tr,pr,params['reg'])
    cov=moments(k,tr,mu,params['shrink'],params['globalcov'])
    return pr, mu, aux, cov, coefs

def outputs(q, state):
    pr,mu,aux,cov,coefs=state
    x,z=model_features(q,mu,aux,cov,pr)
    p,g,l,y=q
    result={'Covariance':z, 'Source-average':.80*np.nanmean(p,axis=1)+.20*pr[l]}
    for r,b in coefs.items():
        qhat=expit(x@b)
        result[f'Logistic-{r:g}']=qhat
        result[f'Mix-{r:g}']=.7*qhat+.3*z
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    parser.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--folds',type=int,default=4)
    parser.add_argument('--configurations',type=int,default=2)
    ar=parser.parse_args(); out=ar.out; out.mkdir(parents=True,exist_ok=True)
    _,inputs,imgs,langs,ktr,kdev,K,x=read_data(ar.repo,ar.features)
    tr=np.flatnonzero(ktr.sum(axis=(1,2))>0)
    q,md=proto(inputs,imgs,langs,kdev)
    assert not set(q[1])&set(tr)
    configs=[dict(reg=.18,shrink=100,globalcov=.030),dict(reg=.55,shrink=240,globalcov=.055),
             dict(reg=.06,shrink=75,globalcov=.030)]
    all_results=[]; states=[]
    for ci,cfg in enumerate(configs[:ar.configurations]):
        for fold,(fit,va) in enumerate(KFold(n_splits=ar.folds,shuffle=True,random_state=934).split(tr)):
            it,te=tr[fit],tr[va]
            sc,data=block_cv(ktr,te,5540+fold)
            state=oof(it,ktr,K,914+fold,cfg)
            A,B=ranks(sc[1],sc[2],sc[3])
            scores=[]
            for name,est in outputs(sc,state).items():
                rec={'config':ci,'fold':fold,'name':name,'bits':official(est,sc[3],data),'inversions':inverted(est,A,B),'large_gaps':len(A)}
                scores.append(rec); all_results.append(rec)
            winner=min(scores,key=lambda d:d['bits'])
            print('CV',ci,fold,winner,flush=True)
        pd.DataFrame(all_results).to_csv(out/'st2_cv.csv',index=False)
    df=pd.DataFrame(all_results)
    aggregate=df.groupby(['config','name'],as_index=False).agg(bits=('bits','mean'),inversions=('inversions','sum'),large_gaps=('large_gaps','sum')).sort_values('bits')
    print('Training-only selection:',aggregate.head(10).to_string(index=False),flush=True)
    # Rank candidate solely by grouped training validation. Dev is scored only after this cohort is fixed.
    aggregate.to_csv(out/'st2_cv_mean.csv',index=False)
    rec=aggregate.iloc[0]; ci=int(rec.config); chosen=rec['name']
    cv=oof(tr,ktr,K,914,configs[ci])
    models=outputs(q,cv)
    A,B=ranks(q[1],q[2],q[3]); y=q[3]
    print('Dev selection:',chosen,official(models[chosen],y,md),inverted(models[chosen],A,B),len(A),flush=True)
    baselines={}
    for nm,path in [('Incumbent',HERE/'ST2_Development_0.6860.zip'),('Reference',HERE/'ST2_Development_0.6869.zip')]:
        if path.exists():
            with zipfile.ZipFile(path) as za: base=pd.read_csv(za.open('predictions.csv'))
            pp=inputs[KEY].merge(base,on=KEY,validate='one_to_one').p_positive
            check=pd.DataFrame({'row':md.row,'p':pp})
            if check.groupby('row').p.nunique().max()!=1:
                raise ValueError('Expected consistent predictions per target row')
            baselines[nm]=check.groupby('row').p.first().to_numpy()
    dev_metrics=[]
    for nm,qhat in {**models,**baselines}.items():
        d=dict(model=nm,bits=official(qhat,y,md),inversions=inverted(qhat,A,B),large_gaps=len(A))
        dev_metrics.append(d)
    if 'Incumbent' in baselines:
        # Compare fixed equal mixtures as an exploratory diagnostic; not strict replacement recommendations.
        for ratio in [.10,.25,.50]:
            mix=(1-ratio)*baselines['Incumbent']+ratio*models[chosen]
            dev_metrics.append(dict(model=f'Exploratory blend {ratio:.2f}',bits=official(mix,y,md),inversions=inverted(mix,A,B),large_gaps=len(A)))
    pd.DataFrame(dev_metrics).to_csv(out/'st2_dev.csv',index=False)
    print(pd.DataFrame(dev_metrics).to_string(index=False),flush=True)
    row_preds=models[chosen][md.row]
    sub=inputs[KEY].copy(); sub['p_positive']=row_preds
    assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
    with zipfile.ZipFile(out/'ST2_groupedCV_candidate.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
        za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
    np.savez_compressed(out/'st2_targets.npz',y=y,i=q[1],language=q[2],candidate=models[chosen],incumbent=baselines.get('Incumbent'))
if __name__=='__main__':
    main()
