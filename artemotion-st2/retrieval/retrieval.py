"""Transfer local target reactions from visually and source-vote-matched training paintings."""
from stack import *
from audit import audit, readzip

SETTINGS=((.75, .0),(.75, 2.),(.75, 5.),(2., 2.))
def retrieve(k,K,fit,q,g):
    source,where,lang,_=q; first=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    fitk=k[fit]; n=fitk.sum(axis=-1); p0=fitk[:,:,:4].sum(axis=-1); base=lang_prior(k,fit)
    # Keep partially labelled paintings; posterior centers reduce influence of 1-2-vote outliers.
    rate=(p0+1.5*base)/(n+1.5)
    support=n/(n+2.)
    prior_log=logit(base)
    Ntrain=(n>=5).sum(axis=0)
    corrected=np.empty(shape=(len(SETTINGS),len(source)))
    certainty=np.empty_like(corrected)
    for offset,a in enumerate(first):
        end=first[offset+1] if offset+1<len(first) else len(g)
        idx=np.arange(a,end); p=source[a]; painting=where[a]; tgt=lang[idx]
        seen=np.isfinite(p)
        # Mahalanobis-style matchup scores; no rewards for a missing source opinion.
        observed=(p[seen]*5+.5)/6
        known=rate[:,seen]
        sq=(known-observed)**2/(known*(1-known)/(n[:,seen]+2.)+observed*(1-observed)/6.+.012)
        sq=np.where(n[:,seen]>0,sq,1.4).mean(axis=1)
        # Per-painting common expected reaction, gets projected out in the optional rank-only correction.
        vis=K[painting,fit]
        for r,(width,srcwt) in enumerate(SETTINGS):
            logits=(vis*11/width-srcwt*sq)
            keep=min(64,len(fit))
            sel=np.argpartition(-logits,keep-1)[:keep]
            W=np.exp(logits[sel]-np.max(logits[sel]))[:,None]*support[np.ix_(sel,tgt)]
            nn=np.square(W.sum(axis=0))/np.square(W).sum(axis=0).clip(1e-9)
            pred=(W*rate[np.ix_(sel,tgt)]).sum(axis=0)/W.sum(axis=0).clip(1e-9)
            score=(nn*pred+2.5*base[tgt])/(nn+2.5)
            corrected[r,idx]=score.clip(.01,.99)
            certainty[r,idx]=(nn/(nn+15.)) * (Ntrain[tgt]/(Ntrain[tgt]+40.)) 
    return corrected,certainty

def candidate(q,p,g,new,certainty):
    zp=logit(p)
    out={'Archived baseline':p}
    for ii,(width,src) in enumerate(SETTINGS):
        name=f'width {width:g}, source {src:g}'
        d=(logit(new[ii])-zp).clip(-.75,.75)*certainty[ii]
        order=d-groupmean(d,g)
        for t in (.15,.40):
            out[f'{name} / rank / {t:g}']=lockmean(zp+t*order,p,g)
            out[f'{name} / joint / {t:g}']=expit(zp+t*d)
    return out
def main():
    _,inputs,imgs,langs,k,kdev,K,_=read_data(HERE.parent/'artemotion_roadmap/upstream',HERE.parent/'st3_multilingual/features_cache')
    n=k.sum(axis=-1); train=np.flatnonzero(n.sum(1)>0); eligible=np.flatnonzero((n>=5).any(axis=1))
    old=load_np(ARCHIVE,'.st2-work/target_0600/reference.npz')
    groups=[]; cur=0
    for split,seed in [(42,1000),(173,2300)]:
        order=np.random.default_rng(split).permutation(eligible); checks=load_np(ARCHIVE,f'.st2-work/source_checks/panel_{split}.npz')
        ls=[]; pos=0
        for fold in range(5):
            ft=order[fold::5]; q,d,g,t=gen_mask(k,n,ft,3,seed+fold)
            N=len(g); val=old['cv'][cur:cur+N]
            np.testing.assert_allclose(q[3],checks['y'][pos:pos+N],atol=1e-12)
            ft=np.setdiff1d(train,ft)
            moves=candidate(q,val,g,*retrieve(k,K,ft,q,g))
            ls.append((q,d,g,t,moves)); cur+=N; pos+=N
            print(f'completed {split}/{fold}',flush=True)
        groups.append(ls)
    assert cur==len(old['cv'])
    cv=metric(groups,eligible)
    cv.to_csv(HERE/'retrieval_cv_by_split.csv',index=False)
    agg=cv.groupby('name',as_index=False).agg(criterion=('criterion','mean'),reversals=('reversals','sum')).sort_values('criterion')
    agg.to_csv(HERE/'retrieval_cv.csv',index=False); print(agg.to_string(index=False),flush=True)
    base=agg.loc[agg.name.eq('Archived baseline')].iloc[0]
    valid=agg[(agg.criterion<base.criterion)&(agg.reversals<=base.reversals)]
    winner='Archived baseline' if valid.empty else valid.iloc[0]['name']
    # Read ship/reference predictions only after choosing solely on archived masked train.
    print('Locked primary:',winner,flush=True)
    q,d=proto(inputs,imgs,langs,kdev); g=pd.factorize(q[1])[0]
    inc=readzip(HERE/'ST2_Development_0.6860.zip',inputs,d)
    moves=candidate(q,inc,g,*retrieve(k,K,train,q,g)); A,B=ranks(q[1],q[2],q[3])
    y=q[3]; new=moves[winner]; row=audit(new,inc,y,d)
    row.update(model=winner,inc_reversals=inverted(inc,A,B),new_reversals=inverted(new,A,B),large_gaps=len(A))
    (HERE/'retrieval_audit.json').write_text(json.dumps(row,indent=2)+'\n')
    results=pd.DataFrame([dict(name=key,bits=official(p,y,d),reversals=inverted(p,A,B),comparisons=len(A),selected=key==winner) for key,p in moves.items()])
    results.to_csv(HERE/'retrieval_dev.csv',index=False)
    print(results.to_string(index=False),flush=True); print(json.dumps(row),flush=True)
    if row['gain']>0 and row['new_reversals']<=row['inc_reversals']:
        sub=inputs[KEY].copy(); sub['p_positive']=new[d.row]
        assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
        with zipfile.ZipFile(HERE/'ST2_Retrieval_Trial.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
            za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
if __name__=='__main__':
    main()
