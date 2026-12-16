"""Image-conditioned binomial factor model, selected without Development outcomes."""
from run import *
from itertools import product
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp, gammaln
from scipy.optimize import minimize

def img_oof(k,K,tr,pr,reg):
    M=np.full(k.shape[:2],.5)
    for fit,val in KFold(n_splits=5,shuffle=True,random_state=142).split(tr):
        t1,t2=tr[fit],tr[val]
        mu,_,_=visuals(K,k,t1,lang_prior(k,t1),reg)
        M[t2]=mu[t2]
    M[~np.isin(np.arange(len(k)),tr)]=visuals(K,k,tr,pr,reg)[0][~np.isin(np.arange(len(k)),tr)]
    return M

def nodes(dim,nz):
    nodes,weight=hermgauss(nz)
    Z=np.array(list(product(*(np.sqrt(2)*nodes for _ in range(dim)))))
    lw=np.log(np.array(list(product(*(weight/np.sqrt(np.pi) for _ in range(dim)))))).sum(axis=1)
    return Z,lw

def fit_factor(mu,k,tr,dim,reg,points=7):
    pr=lang_prior(k,tr)
    mu=logit(mu[tr])
    n=k[tr].sum(axis=-1); yes=k[tr,:,:4].sum(axis=-1)
    # Retain n=3-4 for higher coverage but let the model learn chiefly from eligible groups.
    fac=np.select([n>=5,n>=3,n>0],[1.,.6,.25],default=0)
    n=n*fac; yes=yes*fac
    z,lw=nodes(dim,points)
    f=mu-logit(pr)
    mu0=logit(pr)
    ll=len(pr)
    def loss(theta):
        U=theta.reshape(2+dim,ll)
        a,b=U[:2]
        t=U[2:]
        eta=(mu0+a+f*b)[:,None,:]+(z@t)[None,:,:]
        llh=(eta*yes[:,None,:]-np.logaddexp(0,eta)*n[:,None,:]).sum(axis=2)+lw
        mag=logsumexp(llh,axis=1,keepdims=True)
        P=expit(eta)
        error=(P*n[:,None,:]-yes[:,None,:])*np.exp(llh-mag)[:,:,None]
        err0=error.sum(axis=1)
        g=np.vstack([err0.sum(axis=0),(err0*f).sum(axis=0), z.T@error.sum(axis=0)])
        diff=U-prior
        objective=-mag.sum()+reg*np.sum(diff**2)*.5
        g=(g+reg*diff).ravel()
        return objective,g
    prior=np.vstack([np.zeros(ll),np.ones(ll),np.tile(.95,(1,ll)),np.zeros((dim-1,ll))])
    start=prior+np.random.default_rng(381).normal(scale=.13,size=prior.shape)
    out=minimize(loss,start.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':100,'ftol':1e-8})
    U=out.x.reshape(2+dim,ll)
    # Approximate observed likelihood of number of valid votes for an eligible group.
    ps=np.stack([((k[tr].sum(axis=-1)==j).sum(axis=0)+.003) for j in range(5,12)])
    ps/=ps.sum(axis=0)
    return pr,U,ps

def predict(q,mu,pl,dim,points=13):
    pr,U,ps=pl
    lpr=logit(pr)
    Z,lw=nodes(dim,points)
    no=np.arange(5,12); p,i,j,y=q
    assert np.isfinite(mu).all()
    qp=np.empty(len(i))
    for paint in np.unique(i):
        rid=np.flatnonzero(i==paint)
        unique,iv=np.unique(np.nan_to_num(p[rid],nan=-1),axis=0,return_inverse=True)
        eta=lpr+U[0]+(logit(mu[paint])-lpr)*U[1]+Z@U[2:]
        proba=expit(eta)
        for r,p_share in enumerate(unique):
            ids=rid[iv==r]; m=np.flatnonzero(p_share>=0); p0=p_share[m]
            K=p0[None,:]*no[:,None]
            votes=np.rint(K)
            valid=np.abs(votes-K)<1e-5
            logw=np.log(ps[:,m])+gammaln(no[:,None]+1)-gammaln(votes+1)-gammaln(no[:,None]-votes+1)
            logw=np.where(valid,logw,-np.inf)
            nlogp=eta[:,None,m]*votes[None,:,:]-np.logaddexp(0,eta[:,None,m])*no[None,:,None]
            lm=logsumexp(logw[None,:,:]+nlogp,axis=1).sum(axis=1)+lw
            post=np.exp(lm-logsumexp(lm))
            qp[ids]=post@proba[:,j[ids]]
    return qp

def experiment(k,K,inputs,imgs,langs,kdev,data,nfold=4):
    configs=[(1,65),(2,65),(2,240)]
    tr=np.flatnonzero(k.sum(axis=(1,2))>0); all_results=[]
    for ff,(fit,val) in enumerate(KFold(n_splits=nfold,shuffle=True,random_state=934).split(tr)):
        a,b=tr[fit],tr[val]
        mu=img_oof(k,K,a,lang_prior(k,a),.25)
        q,d=block_cv(k,b,5540+ff)
        L,R=ranks(q[1],q[2],q[3]); y=q[3]
        for dim,reg in configs:
            m=fit_factor(mu,k,a,dim,reg); p=predict(q,mu,m,dim)
            row={'rank':dim,'reg':reg,'fold':ff,'bits':official(p,y,d),'inversions':inverted(p,L,R),'large_gaps':len(L)}
            all_results.append(row); print('CV latent:',row,flush=True)
        pd.DataFrame(all_results).to_csv(HERE/'latent_cv_folds.csv',index=False)
    agg=pd.DataFrame(all_results).groupby(['rank','reg'],as_index=False).agg(bits=('bits','mean'),inversions=('inversions','sum'),large_gaps=('large_gaps','sum')).sort_values('bits')
    agg.to_csv(HERE/'latent_cv.csv',index=False)
    chosen=agg.iloc[0]
    print('Training-only latent selection:',chosen.to_dict(),flush=True)
    q,md=proto(inputs,imgs,langs,kdev); L,R=ranks(q[1],q[2],q[3]); y=q[3]
    mu=img_oof(k,K,tr,lang_prior(k,tr),.25)
    config=(int(chosen['rank']),int(chosen['reg']))
    model=fit_factor(mu,k,tr,*config)
    p=predict(q,mu,model,config[0])
    result={'name':'latent_'+str(config[0]),'bits':official(p,y,md),'inversions':inverted(p,L,R),'large_gaps':len(L)}
    print(result,flush=True)
    with zipfile.ZipFile(HERE/'ST2_Development_0.6860.zip') as za: base=pd.read_csv(za.open('predictions.csv'))
    pp=inputs[KEY].merge(base,on=KEY,validate='one_to_one').p_positive
    base=pd.DataFrame({'row':md.row,'p':pp}).groupby('row').p.first().to_numpy()
    rows=[result,dict(name='incumbent',bits=official(base,y,md),inversions=inverted(base,L,R),large_gaps=len(L))]
    for frac in [.10,.25,.50]:
        z=(1-frac)*base+frac*p
        rows.append(dict(name=f'exploratory_blend_{frac:.2f}',bits=official(z,y,md),inversions=inverted(z,L,R),large_gaps=len(L)))
    pd.DataFrame(rows).to_csv(HERE/'latent_dev.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    np.savez_compressed(HERE/'st2_latent_targets.npz',y=y,i=q[1],language=q[2],candidate=p,incumbent=base)
    sub=inputs[KEY].copy(); sub['p_positive']=p[md.row]
    assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
    with zipfile.ZipFile(HERE/'ST2_binomial_factor_candidate.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
        za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    parser.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    parser.add_argument('--folds',type=int,default=4)
    args=parser.parse_args(); _,inputs,imgs,langs,ktr,kdev,K,_=read_data(args.repo,args.features)
    experiment(ktr,K,inputs,imgs,langs,kdev,None,args.folds)
