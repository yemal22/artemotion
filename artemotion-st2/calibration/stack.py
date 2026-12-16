"""Test transfer of the *incremental* effect of a second latent factor to the previous ST2 stack."""
from latent import *
from collections import defaultdict
from io import BytesIO

ARCHIVE=HERE/'ST2_Source_Checks_Experiment.zip'

def groupmean(x,g):
    return np.bincount(g,weights=x)[g]/np.bincount(g)[g]

def gen_mask(k,nvalid,pids,reps,seed):
    rng=np.random.default_rng(seed)
    sources=[]; gi=[]; li=[]; yy=[]; rr=[]; tt=[]
    for t in range(reps):
        for i in pids:
            elig=np.flatnonzero(nvalid[i]>=5)
            if len(elig)<3: continue
            s,h=np.split(rng.permutation(elig),[len(elig)//2])
            p=np.full(k.shape[1],np.nan); p[s]=np.round(k[i,s,:4].sum(axis=1)/nvalid[i,s],6)
            for a in h:
                sources.append(p); gi.append(i); li.append(a); yy.append(k[i,a,:4].sum()/nvalid[i,a]); rr.append(len(tt))
            tt.append(t)
    q=tuple(map(np.array,(sources,gi,li,yy)))
    context=np.array(rr)
    iy,ss=np.nonzero(np.isfinite(q[0]))
    data=pd.DataFrame(dict(i=q[1][iy],j=ss,l=q[2][iy],row=iy))
    return q, data, context, np.array(tt)[context]

def lockmean(z,p,g):
    target=groupmean(p,g)
    for _ in range(10):
        q=expit(z)
        z=z-(groupmean(q,g)-target)/groupmean(q*(1-q),g).clip(1e-5)
    return expit(z)

def shift(p,q1,q2,g):
    z=logit(p)
    a=logit(q2.clip(.01,.99))-logit(q1.clip(.01,.99))
    b=logit(q2.clip(.01,.99))-z
    dd=a-groupmean(a,g)
    bb=b-groupmean(b,g)
    results={'Archived baseline':p}
    for label,ds in [('Second factor order',dd),('Second factor common',groupmean(a,g)),
                     ('Second factor joint',a),('All latent order',bb),('All latent common',groupmean(b,g))]:
        for scale in [.12,.30,.55]:
            dz=(scale*ds).clip(-.45,.45)
            if label.endswith('order'):
                results[f'{label} {scale:.2f}']=lockmean(z+dz,p,g)
            else:
                results[f'{label} {scale:.2f}']=expit(z+dz)
    return results

def within_group_metric(frame,p,y,train):
    v=frame.copy()
    v['target']=y[v.row]
    v['trial']=v.trial.astype(int)
    v['loss']=bits(p,y)[v.row]
    wbig,_=official_weights(v)
    small=[]
    for seed in (641,642):
        order=np.random.default_rng(seed).permutation(train)
        for group in np.array_split(order,round(len(train)/83)):
            legal=np.isin(v.i,group)
            for j in range(3):
                part=v[legal&(v.trial==j)]
                if len(part) and ((part.groupby('l').i.nunique()>=3)&(part.groupby('l').j.nunique()>=5)).any():
                    w,_=official_weights(part)
                    small.append(w@bits(p,y)[:len(w)])
    return float(wbig@bits(p,y)),float(np.mean(small))

def metric(runs,tr):
    out=[]
    for blocks in runs:
        offset=0; stacks=[]; truth=[]; left=[];right=[]
        for q,d,g,t,bag in blocks:
            a,b=ranks(q[1],q[2],q[3])
            left.extend(a+offset); right.extend(b+offset)
            stacks.append(d.assign(row=d.row+offset,trial=t[d.row]))
            truth.append(q[3]); offset+=len(t)
        av=np.array(left);bv=np.array(right)
        y=np.concatenate(truth); data=pd.concat(stacks,ignore_index=True)
        wb,_=official_weights(data)
        ws=np.zeros(len(y))
        for n in (641,642):
            order=np.random.default_rng(n).permutation(tr)
            for group in np.array_split(order,round(len(tr)/83)):
                allowed=np.isin(data.i,group)
                for j in range(3):
                    part=data[allowed&(data.trial==j)]
                    if len(part) and ((part.groupby('l').i.nunique()>=3)&(part.groupby('l').j.nunique()>=5)).any():
                        w,_=official_weights(part); ws[:len(w)]+=w
        ws/=ws.sum()
        rr=[]
        for key in blocks[0][-1]:
            p=np.concatenate([bag[key] for _,_,_,_,bag in blocks]); losses=bits(p,y)
            rr.append(dict(name=key,bulk=wb@losses,small=ws@losses,criterion=(.4*wb+.6*ws)@losses,reversals=inverted(p,av,bv),comparisons=len(av)))
        out.append(pd.DataFrame(rr))
    result=pd.concat(out,keys=[42,173],names=['split']).reset_index()
    return result

def load_np(zip_archive,name):
    with zipfile.ZipFile(zip_archive) as z:
        with np.load(BytesIO(z.read(name)),allow_pickle=False) as raw:
            return {k:raw[k] for k in raw.files}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    cli.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    a=cli.parse_args()
    _,inputs,imgs,langs,k,kdev,K,_=read_data(a.repo,a.features)
    shape=k.sum(-1)
    old=load_np(ARCHIVE,'.st2-work/target_0600/reference.npz')
    photo_train=np.flatnonzero((shape>=5).any(axis=1))
    train=np.flatnonzero((shape>0).any(axis=1))
    groups=[]; cursor=0
    for split,seed in [(42,1000),(173,2300)]:
        panel=load_np(ARCHIVE,f'.st2-work/source_checks/panel_{split}.npz')
        context_cursor=0
        order=np.random.default_rng(split).permutation(photo_train); ls=[]
        for f in range(5):
            held=order[f::5]
            q,d,g,t=gen_mask(k,shape,held,3,seed+f)
            m=len(t); cv_before=old['cv'][cursor:cursor+m]
            np.testing.assert_allclose(q[3],panel['y'][context_cursor:context_cursor+m],atol=1e-12)
            # Archive language IDs include only train and phase-input languages.
            langs_old=np.array(sorted(set(langs[np.any(shape>0,axis=0)])|set(inputs.source_language)|set(inputs.target_language)))
            lang_old=pd.Index(langs_old).get_indexer(langs[q[2]])
            np.testing.assert_array_equal(lang_old,panel['lang'][context_cursor:context_cursor+m])
            ft=np.setdiff1d(train,held)
            mu=img_oof(k,K,ft,lang_prior(k,ft),.25)
            h=[predict(q,mu,fit_factor(mu,k,ft,dim,65),dim) for dim in (1,2)]
            ls.append((q,d,g,t,shift(cv_before,*h,g)))
            print('Stack fold:',split,f,'count',m,flush=True)
            cursor+=m; context_cursor+=m
        groups.append(ls)
    assert cursor==len(old['cv'])
    tbl=metric(groups,photo_train);tbl.to_csv(HERE/'stack_cv_folds.csv',index=False)
    ranked=tbl.groupby('name',as_index=False).agg(criterion=('criterion','mean'),reversals=('reversals','sum')).sort_values('criterion')
    ranked.to_csv(HERE/'stack_cv.csv',index=False); print(ranked.to_string(index=False),flush=True)
    b=ranked[ranked.name.eq('Archived baseline')].iloc[0]
    viable=ranked[(ranked.criterion<b.criterion)&(ranked.reversals<b.reversals)]
    chosen=None if viable.empty else viable.iloc[0]['name']
    print('Selected for both train criteria:',chosen,flush=True)
    q,d=proto(inputs,imgs,langs,kdev); g=pd.factorize(q[1])[0]; A,B=ranks(q[1],q[2],q[3])
    mu=img_oof(k,K,train,lang_prior(k,train),.25)
    est=[predict(q,mu,fit_factor(mu,k,train,dim,65),dim) for dim in (1,2)]
    with zipfile.ZipFile(HERE/'ST2_Development_0.6860.zip') as za: base=pd.read_csv(za.open('predictions.csv'))
    pp=inputs[KEY].merge(base,on=KEY,validate='one_to_one').p_positive
    base=pd.DataFrame({'row':d.row,'p':pp}).groupby('row').p.first().to_numpy()
    assert len(q[3])==len(base)
    outcome=shift(base,*est,g)
    reports=[]
    for name,p in outcome.items():
        reports.append(dict(model=name,bits=official(p,q[3],d),inversions=inverted(p,A,B),comparisons=len(A),train_selected=(name==chosen)))
    pd.DataFrame(reports).to_csv(HERE/'stack_dev.csv',index=False)
    print(pd.DataFrame(reports).to_string(index=False),flush=True)
    if chosen is not None:
        p=outcome[chosen]; sub=inputs[KEY].copy(); sub['p_positive']=p[d.row]
        assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
        with zipfile.ZipFile(HERE/'ST2_LatentFactor_Transfer_Dev.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
            za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
        np.savez_compressed(HERE/'st2_stack_targets.npz',y=q[3],i=q[1],candidate=p,incumbent=base)
if __name__=='__main__':
    main()
