"""Recompute the primary score and bootstrap painting-group differences."""
from run import *

def readzip(path,inputs,da):
    with zipfile.ZipFile(path) as z:
        p=pd.read_csv(z.open('predictions.csv'))
    a=inputs[KEY].merge(p,on=KEY,validate='one_to_one').p_positive.to_numpy()
    test=pd.DataFrame({'r':da.row,'p':a})
    assert len(a)==len(inputs) and len(a)==len(p) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
    assert test.groupby('r').p.nunique().max()==1
    return test.groupby('r').p.first().to_numpy()

def audit(estim,inc,y,da,rng=360,n=4000):
    ps=np.array(sorted(da.i.unique()))
    da=da.copy(); pid=pd.Index(ps).get_indexer(da.i)
    nl=max(int(da.l.max()),int(da.j.max()))+1
    effect=bits(inc,y)[da.row]-bits(estim,y)[da.row]
    truth=bits(inc,y)[da.row]
    pair=da.l.to_numpy()*nl+da.j.to_numpy()
    m=len(ps); k=nl*nl
    # We assign rank eligibility using the actual resampled sets of paintings, not their multiplicity.
    # Counts and numerators of each source/target pair do use multiplicity.
    presence=np.zeros((m,nl))
    presence[pid,da.l]=1
    count=np.zeros((m,k)); total=count.copy(); old=count.copy()
    np.add.at(count,(pid,pair),1); np.add.at(total,(pid,pair),effect); np.add.at(old,(pid,pair),truth)
    rng=np.random.default_rng(rng)
    boot=rng.multinomial(m,np.full(m,1/m),size=n)
    def reduce(weights,vals):
        pp=(weights@count).reshape(len(weights),nl,nl)
        value=(weights@vals).reshape(len(weights),nl,nl)
        partner=(pp>0).sum(axis=2)
        npart=(weights>0).astype(float)@presence
        use=(partner>=5)&(npart>=3)
        by_lang=(value/pp.clip(1)).sum(axis=2)/partner.clip(1)
        return np.sum(by_lang*use,axis=1)/np.sum(use,axis=1)
    return dict(incumbent=float(reduce(np.ones((1,m)),old)[0]),candidate=float(official(estim,y,da)),
                gain=float(reduce(np.ones((1,m)),total)[0]), ci95=np.quantile(reduce(boot,total),[.025,.975]).tolist())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    parser.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    a=parser.parse_args()
    _,inputs,imgs,langs,ktr,kdev,K,_=read_data(a.repo,a.features)
    q,da=proto(inputs,imgs,langs,kdev); p,ii,ll,y=q; A,B=ranks(ii,ll,y)
    inc=readzip(HERE/'ST2_Development_0.6860.zip',inputs,da)
    out={}; out['floor']=official(y,y,da); out['painting_count']=len(set(ii)); out['rows']=len(inputs)
    out['distinct_targets']=len(ii); out['incumbent_reversals']=inverted(inc,A,B); out['large_gaps']=len(A)
    for name in ['ST2_groupedCV_candidate.zip','ST2_binomial_factor_candidate.zip','ST2_LatentFactor_Transfer_Dev.zip']:
        f=HERE/name
        if not f.exists():continue
        new=readzip(f,inputs,da)
        row=audit(new,inc,y,da)
        row['candidate_reversals']=inverted(new,A,B)
        row['corrected']=int(((inc[A]-inc[B]<0)&(new[A]-new[B]>0)).sum())
        row['introduced']=int(((inc[A]-inc[B]>0)&(new[A]-new[B]<0)).sum())
        out[name]=row
    print(json.dumps(out,indent=2))
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
