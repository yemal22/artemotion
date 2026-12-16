"""Distill the second cross-language factor from training vote panels into visual features."""
from stack import *
from audit import audit,readzip

def distill(k,K,tr,mu,model,reg):
    pr,U,ps=model; b=logit(pr); z,lw=nodes(2,13)
    n=k[tr].sum(axis=-1); yes=k[tr,:,:4].sum(axis=-1)
    eta=(b+U[0]+(logit(mu[tr])-b)*U[1])[:,None,:]+(z@U[2:])[None,:,:]
    likelihood=(eta*yes[:,None,:]-np.logaddexp(0.,eta)*n[:,None,:]).sum(axis=2)+lw
    loc=np.exp(likelihood-logsumexp(likelihood,axis=1,keepdims=True))@z
    # Factor one largely carries global mood; transfer factor two to focus target-specific information.
    loading=U[3]
    diff=loading-loading.mean()
    residual=loc[:,1]
    conf=n.sum(axis=1)/80
    adjusted=krr_fit(K,tr,residual,conf,reg)
    return adjusted[:,None]*diff[None,:]

def compare(q,mu,model,delta,base,g):
    f=predict(q,mu,model,2)
    # Visual location update is separate from source-vote evidence.
    slope=model[1][1]
    corrected=predict(q,expit(logit(mu)+delta/np.where(np.abs(slope)<.15,.15,slope)),model,2)
    corr=logit(corrected.clip(.01,.99))-logit(f.clip(.01,.99))
    center=corr-groupmean(corr,g)
    z=logit(base)
    out={'Archived baseline':base}
    for frac in (.25,.55,1.):
        out[f'Distilled factors / rank only / {frac:g}']=lockmean(z+(frac*center).clip(-.4,.4),base,g)
        out[f'Distilled factors / uncentered / {frac:g}']=expit(z+(frac*corr).clip(-.4,.4))
    return out

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    cli.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    a=cli.parse_args()
    _,inputs,imgs,langs,k,kdev,K,_=read_data(a.repo,a.features)
    n=k.sum(-1); archive=load_np(ARCHIVE,'.st2-work/target_0600/reference.npz')
    train=np.flatnonzero((n>0).any(axis=1))
    viable=np.flatnonzero((n>=5).any(axis=1))
    runs=[]; cur=0
    for split,seed in [(42,1000),(173,2300)]:
        idx=np.random.default_rng(split).permutation(viable); batch=[]
        panel=load_np(ARCHIVE,f'.st2-work/source_checks/panel_{split}.npz')
        off=0
        for f in range(5):
            held=idx[f::5]
            q,d,g,t=gen_mask(k,n,held,3,seed+f)
            assert np.allclose(q[-1],panel['y'][off:off+len(t)],atol=1e-12)
            anchor=archive['cv'][cur:cur+len(t)]
            ft=np.setdiff1d(train,held)
            mu=img_oof(k,K,ft,lang_prior(k,ft),.25)
            model=fit_factor(mu,k,ft,2,65)
            delta=distill(k,K,ft,mu,model,.8)
            batch.append((q,d,g,t,compare(q,mu,model,delta,anchor,g)))
            cur+=len(t); off+=len(t)
            print(f'Distillation fold {split}/{f}: {len(t)}',flush=True)
        runs.append(batch)
    assert cur==len(archive['cv'])
    tbl=metric(runs,viable)
    tbl.to_csv(HERE/'distill_cv_folds.csv',index=False)
    rank=tbl.groupby('name',as_index=False).agg(criterion=('criterion','mean'),reversals=('reversals','sum')).sort_values('criterion')
    rank.to_csv(HERE/'distill_cv.csv',index=False);print(rank.to_string(index=False),flush=True)
    base=rank[rank.name.eq('Archived baseline')].iloc[0]
    cand=rank[(rank.criterion<base.criterion)&(rank.reversals<base.reversals)]
    chosen='Archived baseline' if cand.empty else cand.iloc[0]['name']; print('Selected',chosen,flush=True)
    q,d=proto(inputs,imgs,langs,kdev); g=pd.factorize(q[1])[0]; y=q[-1]; A,B=ranks(q[1],q[2],q[3])
    anchor=readzip(HERE/'ST2_Development_0.6860.zip',inputs,d)
    mu=img_oof(k,K,train,lang_prior(k,train),.25)
    model=fit_factor(mu,k,train,2,65)
    delta=distill(k,K,train,mu,model,.8)
    preds=compare(q,mu,model,delta,anchor,g)
    dev=[dict(model=key,bits=official(p,y,d),reversals=inverted(p,A,B),large_gaps=len(A),train_selected=key==chosen)
         for key,p in preds.items()]
    pd.DataFrame(dev).to_csv(HERE/'distill_dev.csv',index=False); print(pd.DataFrame(dev).to_string(index=False),flush=True)
    if chosen!='Archived baseline':
        p=preds[chosen]
        au=audit(p,anchor,y,d); au.update(model=chosen,reversals=inverted(p,A,B))
        (HERE/'distill_audit.json').write_text(json.dumps(au,indent=2)+'\n')
        if p is not anchor and au['gain']>0:
            sub=inputs[KEY].copy(); sub['p_positive']=p[d.row]
            assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
            with zipfile.ZipFile(HERE/'ST2_DistilledFactor_Locked_Dev.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
                za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
if __name__=='__main__':
    main()
