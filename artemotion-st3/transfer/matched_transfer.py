"""Stronger ST3 CPU controlled replication: shared/local kernel head and cross-fit transfer."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from transfer_rank import load,image_kernels,image_basis,crossfit_profiles,lang_precision,eval_scores
import json
from zipfile import ZipFile,ZIP_DEFLATED

def fit_predict(a,b,c,q,hard,extra,standardized=True):
    n=c.sum(2); shares=c[:,:,:4].sum(2)/n.clip(1)
    w=np.minimum(np.where(n<5,n*extra,n),15)/5
    L=n.shape[1]; D=a.shape[1]
    precision=lang_precision(shares,n)
    i,x,y=np.where((shares[:,:,None]-shares[:,None,:]>=0.4-1e-12)&
                   (n[:,:,None]>=5)&(n[:,None,:]>=5))
    pw=np.minimum(n[i,x],n[i,y])**.5
    pw/=np.bincount(i,minlength=len(n)).clip(1)[i]
    pw*=w.sum()/max(pw.sum(),1e-9)
    def split(v):
        s=v[:D]; l=v[D:-L].reshape(D,L); bias=v[-L:]
        return s,l,bias
    def loss(v):
        s,l,bias=split(v)
        z=(a@s)[:,None]+a@l+bias
        err=w*(expit(z)-shares)
        v=(w*(np.logaddexp(0,z)-shares*z)).sum()
        if hard:
            gap=(z[i,x]-z[i,y])*2
            v+=hard*np.dot(pw,np.logaddexp(0,-gap))
            g=-2*hard*pw*expit(-gap)
            err+=np.bincount(i*L+x,g,minlength=len(n)*L).reshape(n.shape)
            err-=np.bincount(i*L+y,g,minlength=len(n)*L).reshape(n.shape)
        r=l@precision
        v+=.5*(.4*s@s+.25*(l*r).sum())
        return v,np.r_[a.T@err.sum(1)+.4*s,(a.T@err+.25*r).ravel(),err.sum(0)]
    prior=(np.sum(w*shares,axis=0)+.1)/(w.sum(0)+.2)
    init=np.r_[np.zeros(D*(L+1)),logit(prior)]
    opt=minimize(loss,init,method='L-BFGS-B',jac=True,options={'maxiter':115,'ftol':3e-9})
    s,l,bias=split(opt.x)
    z=(b@s)[:,None]+b@l+bias
    if standardized:
        mask=w>0; cnt=mask.sum(1,keepdims=True).clip(1)
        ctr=(shares-(shares*mask).sum(1,keepdims=True)/cnt)*mask
        sd=np.linalg.norm(ctr,axis=1,keepdims=True)
        tgt=ctr*np.sqrt(cnt)/sd.clip(1e-6)
        for h in range(L):
            rows=mask[:,h]&(cnt[:,0]>=3)&(sd[:,0]>1e-8)
            if rows.sum()<20: continue
            m=a[rows].mean(0); x=a[rows]-m
            yy=tgt[rows,h]; my=yy.mean()
            g=x.T@x
            g.flat[::len(g)+1]+=1
            s2=cho_solve(cho_factor(g),x.T@(yy-my))
            z[:,h]+=.25*(my+(b-m)@s2)
    return expit(z)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','features','out','incumbent'): cli.add_argument('--'+name,required=True)
    args=cli.parse_args()
    ids,lang,feats,tr,dev_ids,c,meta,dev=load(args)
    n=c.sum(2); k=c[:,:,:4].sum(2)
    configs=[('matched',0,0,.5),('profile',.4,0,.5),('profile_s',.16,0,.5),
             ('hard',0,.035,.5),('profile_hard',.16,.035,.5),
             ('profile_hard_all',.16,.035,1)]
    oof={spec[0]:np.zeros((len(ids),len(lang))) for spec in configs}
    def run(fit,tgt,names):
        kernel=image_kernels(feats,fit)
        z=image_basis(kernel,fit)
        pt,pv=crossfit_profiles(kernel,c,meta,fit,tgt)
        out={}
        for name,beta,gamma,w in configs:
            if name not in names:continue
            a,b=(np.c_[z[fit],beta*pt],np.c_[z[tgt],beta*pv]) if beta else (z[fit],z[tgt])
            out[name]=fit_predict(a,b,c[fit],None,gamma,w)
        return out
    fold=[]
    for a,b in KFold(n_splits=5,shuffle=True,random_state=42).split(tr):
        x=run(tr[a],tr[b],oof)
        for name,p in x.items():oof[name][tr[b]]=p
        fold.append({name:eval_scores(p,k[tr[b]]/n[tr[b]].clip(1),n[tr[b]]) for name,p in x.items()})
        print('Fold',len(fold),{a:round(v['contrast'],4) for a,v in fold[-1].items()},flush=True)
    scores={name:eval_scores(p[tr],k[tr]/n[tr].clip(1),n[tr]) for name,p in oof.items()}
    base=scores['matched']
    candidates=['matched']
    for name,x in scores.items():
        if (x['contrast']>base['contrast'] and x['macro_bits']<=base['macro_bits']+.002
            and x['reversals']<=base['reversals'] and
            sum(xfold[name]['contrast']>xfold['matched']['contrast'] for xfold in fold)>=3):
            candidates.append(name)
    best=max(candidates,key=lambda x:scores[x]['contrast'])
    print('Train-only choice:',best,'OOF:',scores,flush=True)
    pv=run(tr,dev_ids,{'matched',best})
    row=np.searchsorted(dev_ids,ids.get_indexer(dev.painting))
    col=lang.get_indexer(dev.language)
    yo,no=np.zeros_like(pv['matched']),np.zeros_like(pv['matched'])
    yo[row,col]=dev.k/dev.n; no[row,col]=dev.n
    with ZipFile(args.incumbent) as z:
        p=pd.read_csv(z.open('predictions.csv'))
    assert p[['painting','language']].equals(dev[['painting','language']])
    inc=np.zeros_like(yo);inc[row,col]=p.p_positive
    score_dev={name:eval_scores(p,yo,no) for name,p in {**pv,'retained':inc}.items()}
    print('DEV:',score_dev,flush=True)
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    (dest/'metrics.json').write_text(json.dumps({'TRAIN_OOF':scores,'FOLDS':fold,'SELECTED':best,'DEV':score_dev},indent=2))
    with ZipFile(dest/'ST3_research_replication_dev.zip','w',compression=ZIP_DEFLATED) as z:
        z.writestr('predictions.csv',dev[['painting','language']].assign(p_positive=pv[best][row,col]).to_csv(index=False))
    
if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

