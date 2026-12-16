"""Diagnostic for the pre-specified incremental-factor family (not the primary selection)."""
from stack import *
from audit import audit, readzip
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--repo',type=Path,default=HERE.parent/'artemotion_roadmap/upstream')
    cli.add_argument('--features',type=Path,default=HERE.parent/'st3_multilingual/features_cache')
    a=cli.parse_args()
    _,inputs,imgs,langs,k,kdev,K,_=read_data(a.repo,a.features)
    bank=pd.read_csv(HERE/'stack_cv.csv')
    base=bank[bank.name.eq('Archived baseline')].iloc[0]
    family=bank[bank.name.str.startswith('Second factor joint')]
    f=family[family.criterion.lt(base.criterion)&family.reversals.lt(base.reversals)].iloc[0]
    q,d=proto(inputs,imgs,langs,kdev); g=pd.factorize(q[1])[0]
    A,B=ranks(q[1],q[2],q[3])
    train=np.flatnonzero(k.sum(axis=(1,2))>0)
    mu=img_oof(k,K,train,lang_prior(k,train),.25)
    est=[predict(q,mu,fit_factor(mu,k,train,dim,65),dim) for dim in (1,2)]
    inc=readzip(HERE/'ST2_Development_0.6860.zip',inputs,d)
    p=shift(inc,*est,g)[f['name']]
    row=audit(p,inc,q[3],d)
    row.update(model=f['name'], candidate_reversals=inverted(p,A,B),
               incumbent_reversals=inverted(inc,A,B), large_gaps=len(A),
               corrected=int(((inc[A]-inc[B]<0)&(p[A]-p[B]>0)).sum()),
               introduced=int(((inc[A]-inc[B]>0)&(p[A]-p[B]<0)).sum()),
               status='Exploratory secondary family. Not the primary model selected on grouped CV.')
    print(json.dumps(row,indent=2))
    (HERE/'st2_secondary_audit.json').write_text(json.dumps(row,indent=2)+'\n')
    sub=inputs[KEY].copy(); sub['p_positive']=p[d.row]
    assert len(sub)==len(inputs) and not sub.duplicated(KEY).any() and sub.p_positive.between(0,1).all()
    with zipfile.ZipFile(HERE/'ST2_exploratory_0.685828_NOT_VALIDATED.zip','w',compression=zipfile.ZIP_DEFLATED) as za:
        za.writestr('predictions.csv',sub.to_csv(index=False,float_format='%.12f'))
