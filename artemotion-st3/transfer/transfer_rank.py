"""Cross-fit image-only emotion profiles and learn cross-language ranking.
Requires cached organizer-train/dev embeddings. No captions are used.
Config selection occurs only on painting-disjoint organizer-training folds.
"""
from pathlib import Path
import argparse, json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np, pandas as pd
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

KEY = ['painting','language']
EMO = ["amusement","awe","contentment","excitement","anger","disgust","fear","sadness"]

def norm(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)

def load(args):
    files = [Path(args.features)/f'{n}.npz' for n in ['clip_b32','siglip_base','dinov2_s']]
    archive = [np.load(f) for f in files]
    ids = pd.Index(archive[0]["painting"])
    feats = [a['features'][pd.Index(a['painting']).get_indexer(ids)].astype(float) for a in archive]
    assert all(not a['painting'].size < len(ids) and ids.isin(a['painting']).all() for a in archive)
    raw = pd.read_csv(Path(args.repo)/'annotations/artelingo28_train_val.csv',
                      usecols=['painting','language','emotion','split','genre','art_style'])
    raw['language'] = raw.language.replace({'arabic':'Arabic','english':'English','chinese':'Chinese'})
    raw = raw[raw.emotion.isin(EMO)].copy()
    lang = pd.Index(sorted(raw.language.unique()))
    train = raw[raw.split.eq('train')].copy()
    train_ids = np.unique(ids.get_indexer(train.painting))
    assert np.all(train_ids >= 0)
    labels = pd.read_csv(Path(args.repo)/'phase_inputs/dev/st3_test.csv')[KEY]
    dev = raw[raw.split.eq('val')].assign(pos=lambda x:x.emotion.isin(EMO[:4])).groupby(KEY).pos.agg(k='sum',n='size').reset_index()
    dev = labels.merge(dev,on=KEY,how='left',validate='one_to_one',sort=False)
    dev_ids = ids.get_indexer(dev.painting)
    assert (dev_ids>=0).all() and len(dev)==849 and dev.n.min()>=5
    assert not np.intersect1d(train_ids,dev_ids).size
    count = np.zeros((len(ids),len(lang),len(EMO)))
    np.add.at(count,(ids.get_indexer(train.painting),lang.get_indexer(train.language),
                    pd.Index(EMO).get_indexer(train.emotion)),1.0)
    train_meta = train.drop_duplicates('painting').set_index('painting').reindex(ids)
    meta = pd.get_dummies(train_meta[['genre','art_style']], dtype=float).to_numpy()
    # Side tasks are labels used to learn visual profiles from training images only.
    return ids,lang,feats,train_ids,np.unique(dev_ids),count,meta,dev

def image_kernels(features,fit):
    cs=[]
    for f in features:
        u = norm(f - np.mean(f[fit],axis=0))
        cs.append(np.clip(u@u.T,-1,1))
    return 0.45*np.exp(1.4*(cs[0]-1)) + 0.4*np.exp(1.4*(cs[1]-1)) + 0.15*np.exp(1.4*(cs[2]-1))

def image_basis(K, fit):
    n = min(len(fit),450)
    ref = np.random.default_rng(197).choice(fit,n,replace=False)
    v,u=eigh(K[np.ix_(ref,ref)])
    z=(K[:,ref]@u)/np.sqrt(v.clip(1e-6))
    return z-z[fit].mean(0)

def profile_predict(K, count, meta, fit, target):
    # Shared emotion profile replaces true source-language votes (not available in ST3).
    agg=count[fit].sum(axis=1)
    prior=agg.sum(0); prior/=prior.sum()
    global_emotion=(agg+5*prior)/(agg.sum(1,keepdims=True)+5)
    groups=[np.arange(count.shape[1]),np.array_split(count[fit].sum((0,2)).argsort(),3)[-1]]
    group_emotions=[]
    for g in groups[1:]:
        c=count[fit][:,g].sum(1)
        group_emotions.append((c+15*global_emotion)/(c.sum(1,keepdims=True)+15))
    y=np.c_[global_emotion,*group_emotions,meta[fit]]
    mean=y.mean(0)
    x=K[np.ix_(fit,fit)].copy()
    x.flat[::len(fit)+1]+=0.45
    alpha=cho_solve(cho_factor(x,lower=True,check_finite=False), y-mean,check_finite=False)
    return K[np.ix_(target,fit)]@alpha+mean

def crossfit_profiles(K,count,meta,fit,to_predict):
    fit_prof=np.empty((len(fit),16+meta.shape[1]))
    for ft,ho in KFold(n_splits=4,shuffle=True,random_state=97).split(fit):
        fit_prof[ho]=profile_predict(K,count,meta,fit[ft],fit[ho])
    pred_prof=profile_predict(K,count,meta,fit,to_predict)
    center=fit_prof.mean(0); scale=fit_prof.std(0).clip(.05)
    ft=np.clip((fit_prof-center)/scale,-4,4)
    pr=np.clip((pred_prof-center)/scale,-4,4)
    # Explicit nonlinear interactions in a dozen predicted emotion directions.
    return np.c_[ft,.35*ft[:,:16]**2]/np.sqrt(ft.shape[1]), np.c_[pr,.35*pr[:,:16]**2]/np.sqrt(pr.shape[1])

def lang_precision(q,n):
    z=logit(np.clip((n*q+.5)/(n+1),1e-5,1-1e-5))
    support=(n>0).astype(float)
    mask=(n>0)
    weighted=np.sqrt(n)
    l=(weighted*z).sum(0)/weighted.sum(0).clip(1)
    for _ in range(10):
        p=(weighted*(z-l)).sum(1,keepdims=True)/weighted.sum(1,keepdims=True).clip(1)
        l=(weighted*(z-p)).sum(0)/weighted.sum(0).clip(1)
    res=(z-p-l)*mask
    c=(res.T@res)/(support.T@support+30)
    eig,b=eigh(c)
    c=(b*eig.clip(.02))@b.T
    c/=np.diag(c).mean()
    return np.linalg.inv(.25*np.eye(c.shape[0])+.75*c)

def fit_head(z,n,k,lam,hard,allvotes):
    if not allvotes:
        n=np.where(n>=5,n,0)
    w=np.minimum(n,20).astype(float)
    r=k/n.clip(1)
    q=np.clip(r,0,1)
    pc=lang_precision(q,n)
    i,a,b=np.where(np.triu((q[:,:,None]-q[:,None,:]>=.4-1e-9)
                & (n[:,:,None]>=5) & (n[:,None,:]>=5), 1) |
                np.tril((q[:,:,None]-q[:,None,:]>=.4-1e-9)
                & (n[:,:,None]>=5) & (n[:,None,:]>=5), -1))
    hard_w=np.minimum(n[i,a],n[i,b])**.5
    pair_count=np.bincount(i,minlength=len(n)).clip(1)
    hard_w/=pair_count[i]; hard_w/=max(hard_w.sum(),1e-9)
    W=w.sum()
    d,L=z.shape[1],n.shape[1]
    init=np.zeros((d+2,L))
    init[-1,:]=logit(((q*w).sum(0)+.5)/(w.sum(0)+1))
    # Optimize a plain local head; its image kernel and language precision are shared.
    def objective(vec):
        th=vec.reshape(d+1,L)
        loc,bias=th[:d],th[d]
        zz=z@loc+bias
        h=expit(zz)
        losses=(w*(np.logaddexp(0,zz)-q*zz)).sum()/W
        err=w*(h-q)/W
        if hard:
            margin=(zz[i,a]-zz[i,b])*2
            losses+=hard*np.dot(hard_w,np.logaddexp(0,-margin))
            g=-2*hard*hard_w*expit(-margin)
            err += np.bincount(i*L+a,g,minlength=len(n)*L).reshape(n.shape)
            err -= np.bincount(i*L+b,g,minlength=len(n)*L).reshape(n.shape)
        s=loc.mean(axis=1,keepdims=True)
        loc_common=loc-s
        # Regularize common sentiment less than language-specific differences.
        c=loc_common @ pc
        value=losses+.5*lam*((loc_common*c).sum()+.35*L*np.sum(s*s))
        grad=z.T@err+lam*(c-c.mean(1,keepdims=True)+.35*s)
        return value,np.r_[grad,err.sum(0,keepdims=True)].ravel()
    init=np.r_[np.zeros((d,L)), init[-1:]]
    opt=minimize(objective,init.ravel(),jac=True,method='L-BFGS-B',
                 options={'maxiter':110,'ftol':2e-9,'gtol':2e-6})
    return opt.x.reshape(d+1,L)

def eval_scores(p,q,n):
    mask=n>=5
    cnt=mask.sum(1,keepdims=True).clip(1)
    yp=(q-(q*mask).sum(1,keepdims=True)/cnt)*mask
    ym=(p-(p*mask).sum(1,keepdims=True)/cnt)*mask
    eligible=(cnt[:,0]>=3)&(np.linalg.norm(yp,axis=1)>1e-10)
    rr=(yp*ym).sum(1)/(np.linalg.norm(yp,axis=1)*np.linalg.norm(ym,axis=1)).clip(1e-20)
    prob=np.clip(p,.01,.99)
    ll=-(q*np.log2(prob)+(1-q)*np.log2(1-prob))*mask
    row=m=mask.sum(0)
    losses=ll.sum(0)/m.clip(1)
    big=(q[:,:,None]-q[:,None,:]>=.4-1e-9)&mask[:,:,None]&mask[:,None,:]
    rev=(p[:,:,None]-p[:,None,:]<0)&big
    return {'contrast':float(rr[eligible].mean()),'macro_bits':float(losses[m>=20].mean()),
            'reversals':int(rev.sum()),'big_pairs':int(big.sum()),'paintings':int(eligible.sum())}

def run(args):
    ids,lang,f,tr,dev_ids,c,meta,dev=load(args)
    n=c.sum(2); k=c[:,:,:4].sum(2)
    # Fixed, paired factorial candidates; no development labels are used for selection.
    cfg={'control':(0.,.0005,0.,True),
         'head_ge5':(0.,.0005,0.,False),
         'transfer':(.65,.0005,0.,True),
         'hard':(0.,.0005,.06,True),
         'hard_lighter':(0.,.00018,.04,True),
         'transfer_hard':(.65,.0005,.06,True),
         'transfer_hard_heavier':(.65,.0015,.12,True),
         'transfer_lighter':(.40,.00018,0.,True)}
    out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    all_oof={b:np.zeros((len(ids),len(lang))) for b in cfg}
    def predict(fit,tgt,variants):
        K=image_kernels(f,fit)
        zx=image_basis(K,fit)
        pf,pt=crossfit_profiles(K,c,meta,fit,tgt)
        ans={}
        for lab in variants:
            transfer,lam,hard,eligible=cfg[lab]
            x=np.c_[zx[fit],transfer*pf] if transfer else zx[fit]
            t=np.c_[zx[tgt],transfer*pt] if transfer else zx[tgt]
            theta=fit_head(x,n[fit],k[fit],lam,hard,eligible)
            ans[lab]=expit(t@theta[:-1]+theta[-1])
        return ans
    folds=[]
    for ft,ho in KFold(n_splits=5,shuffle=True,random_state=42).split(tr):
        a,b=tr[ft],tr[ho]
        preds=predict(a,b,list(cfg))
        for lab,p in preds.items():
            all_oof[lab][b]=p
        folds.append(b)
        print('completed official-train fold',len(folds),
              {lab:round(eval_scores(p,k[b]/n[b].clip(1),n[b])['contrast'],4) for lab,p in preds.items()},flush=True)
    all_oof.update({f'average_{a}':(all_oof['control']+p)/2
                    for a,p in list(all_oof.items()) if a not in {'control','head_ge5'}})
    scores={lab:eval_scores(p[tr],k[tr]/n[tr].clip(1),n[tr]) for lab,p in all_oof.items()}
    rank=sorted(scores,key=lambda v:scores[v]['contrast']-0.25*scores[v]['macro_bits']
                -.06*scores[v]['reversals']/scores[v]['big_pairs'],reverse=True)
    top=rank[0]
    print('train-only choice:',top, json.dumps(scores,indent=2),flush=True)
    labs=['control','head_ge5',top.removeprefix('average_')]
    dp=predict(tr,dev_ids,list(dict.fromkeys(labs)))
    if top.startswith('average_'):
        dp[top]=(dp['control']+dp[top.removeprefix('average_')])/2
    test_i,test_l=ids.get_indexer(dev.painting),lang.get_indexer(dev.language)
    row=np.searchsorted(dev_ids,test_i); col=test_l
    yn=np.zeros_like(dp['control']); dn=np.zeros_like(yn)
    yn[row,col]=dev.k/dev.n; dn[row,col]=dev.n
    metrics={lab:eval_scores(dp[lab],yn,dn) for lab in list(dict.fromkeys(['control','head_ge5',top]))}
    if args.incumbent:
        with ZipFile(args.incumbent) as zf:
            with zf.open('predictions.csv') as data:
                p=pd.read_csv(data)
        audit=dev[KEY].merge(p,on=KEY,how='left',sort=False,validate='one_to_one')
        assert len(audit)==849 and audit.p_positive.between(0,1).all()
        incumbent=np.zeros_like(yn);incumbent[row,col]=audit.p_positive
        metrics['incumbent']=eval_scores(incumbent,yn,dn)
    payload={'training_oof':scores,'selected_on_training':top,'dev':metrics}
    (out/'metrics.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload['dev'],indent=2),flush=True)
    pred=dev[KEY].assign(p_positive=dp[top][row,col].clip(0,1))
    text=pred.to_csv(index=False,float_format='%.10f')
    with ZipFile(out/'ST3_research_candidate_dev.zip','w',compression=ZIP_DEFLATED) as zf:
        zf.writestr("predictions.csv",text)
    verify=pd.read_csv(out/'ST3_research_candidate_dev.zip')
    assert verify[KEY].equals(dev[KEY]) and verify.p_positive.between(0,1).all()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo',required=True)
    cli.add_argument('--features',required=True)
    cli.add_argument('--out',required=True)
    cli.add_argument('--incumbent')
    with threadpool_limits(limits=2):
        run(cli.parse_args())

