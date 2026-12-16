import numpy as np,pandas as pd,scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupShuffleSplit
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.preprocessing import normalize
from pathlib import Path
import sys,json
R=Path('artemotion_roadmap/upstream')
emo=['amusement','anger','awe','contentment','disgust','excitement','fear','sadness']
d=pd.read_csv(R/'annotations/artelingo28_train_val.csv')
train=d.query("split=='train' and emotion in @emo").reset_index(drop=True)
truth=d.query("split=='val' and emotion in @emo")
phase=pd.read_csv(R/'phase_inputs/dev/st1_test.csv').rename(columns={'image':'image_name','id':'row'})
imgs=d[['image_name','painting']].drop_duplicates(); assert not imgs.image_name.duplicated().any()
phase=phase.merge(imgs,on='image_name',validate='many_to_one').assign(emotion=emo[0])
n=len(train); a=pd.concat([train,phase],ignore_index=True)
lng=pd.Categorical(a.language)
l=lng.codes.astype(np.int64)
p=pd.Categorical(a.painting)
i=p.codes.astype(np.int64)
y=pd.Categorical(a.emotion,categories=emo).codes
L,K,Q=len(lng.categories),len(emo),len(p.categories)
print('TRAIN',n,L,Q,flush=True)
fit,hold=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=1337).split(train,groups=train.painting))
assert not (set(i[fit]) & set(i[hold])) and not (set(i[:n]) & set(i[n:]))
labelcount=np.bincount(y[fit],minlength=K).clip(1)
# Metrics explicitly follow eight-class language-wise macro-F1.
def score(ids,pred,target=None):
    target=y[ids] if target is None else target
    cf=np.bincount((l[ids]*8+target)*8+pred,minlength=L*64).reshape(L,8,8)
    return (2*np.diagonal(cf,axis1=1,axis2=2)/(cf.sum(1)+cf.sum(2)).clip(1)).mean()
caps=a.caption.astype(str).tolist()
Vs=[]
for mode,ngrams,m in [('char',(3,5),2**19),('word',(1,2),2**18)]:
    hv=HashingVectorizer(analyzer=mode,ngram_range=ngrams, token_pattern=r'(?u)\b\w+\b', n_features=m,norm=None,alternate_sign=False,dtype=np.float32)
    x=hv.transform(caps)
    Vs.append(x)
    print('hash',mode,x.shape,x.nnz,flush=True)
LC=sp.csr_matrix((np.full(len(a),.25,np.float32),(np.arange(len(a)),l)),shape=(len(a),L))
def text_predictions(fit,hold):
    counts=np.bincount(l[fit]*8+y[fit],minlength=L*8).reshape(L,8)
    weight=((counts.sum(axis=1)[l[fit]]/np.median(counts.sum(1)))**-.25)*((counts[l[fit],y[fit]]/counts.sum(axis=1)[l[fit]])**-.25)
    weight=np.float32(weight.clip(.2,8)/weight.mean())
    pred=[]
    for ix,(x,C) in enumerate(zip(Vs,(1.2e-6,1.8e-6))):
        t=TfidfTransformer(sublinear_tf=True).fit(x[fit])
        xf=sp.hstack([t.transform(x[fit]),LC[fit]],format='csr')
        xv=sp.hstack([t.transform(x[hold]),LC[hold]],format='csr')
        mod=SGDClassifier(loss='modified_huber',alpha=C,average=True,random_state=311,max_iter=22,tol=.0005)
        mod.fit(xf,y[fit],sample_weight=weight)
        assert np.array_equal(mod.classes_,np.arange(K))
        pred.append(mod.decision_function(xv))
        print('text',ix,score(hold,pred[-1].argmax(1)) if max(hold)<n else 'inference',flush=True)
    return pred
feats=[]
for stem in ['clip_b32','dinov2_s','siglip_base']:
    src=np.load(f'st3_multilingual/features_cache/{stem}.npz')
    z=np.zeros((Q,src['features'].shape[1]),dtype=np.float32)
    ix=p.categories.get_indexer(src['painting']); ok=ix>=0
    z[ix[ok]]=src['features'][ok]
    feats.append(normalize(z))
z=normalize(np.concatenate(feats,axis=1))
S=z@z.T
def img_predictions(fit,hold):
    count=np.bincount((i[fit]*L+l[fit])*K+y[fit],minlength=Q*L*K).reshape(Q,L,K)
    how=count.sum(axis=(1,2)); ip=np.flatnonzero(how>0)
    gp=count.sum(1)
    lang=count.sum(0)
    cp=gp.sum(0)/gp.sum()
    lp=(lang+.5)/(lang+.5).sum(1,keepdims=True)
    g=(gp+.25)/(gp+.25).sum(1,keepdims=True)
    # Blend global lookalike paintings and ridge estimates of a centered emotion prior.
    c=S[:,ip]
    ker=np.exp((c-1)*5)
    nbr=ker**2
    mean=np.einsum('qt,tk->qk',nbr,g[ip])/nbr.sum(1,keepdims=True)
    traink=ker[ip].copy(); traink.flat[::len(ip)+1]+=.4
    reg=ker@cho_solve(cho_factor(traink),np.log((g[ip]+.015)/(cp+.015)))
    adj=count[ip]+np.maximum(4., .25*count[ip].sum(2,keepdims=True))*g[ip,None,:]
    adj=adj/adj.sum(2,keepdims=True)
    centered_lang=np.log((adj+.02)/(g[ip,None,:]+.02))-np.log((lp[None,:,:]+.02)/(cp+.02))
    local=(nbr@centered_lang.reshape(len(ip),L*K)).reshape(Q,L,K)/nbr.sum(1)[:,None,None]
    return np.stack([np.log((mean[i[hold]]+.01)/(cp+.01)),reg[i[hold]],local[i[hold],l[hold]]],axis=0)
tp=text_predictions(fit,hold)
ip=img_predictions(fit,hold)
def fusion(tp,ip,w,b,lam,r,local,c):
    text=w*tp[0]+(1-w)*tp[1]+b
    image=(1-r)*ip[0]+r*ip[1]+local*ip[2]
    margin=np.diff(np.sort(text,axis=1)[:,-2:],axis=1)
    return text,text + lam*image/(1+c*margin)
lc=np.bincount(l[fit]*8+y[fit],minlength=L*8).reshape(L,8)
lp=(lc+1)/(lc+1).sum(1,keepdims=True)
candidates=[]
for w in [.5,.75,1]:
 for s in [0.,.08,.16,.24,.32]:
    b=-s*np.log(lp[l[hold]])
    for lam in [0.,.15,.3,.55,.8]:
     for r,local in [(0,0),(1,0),(1,.25),(1,.6)] if lam else [(0,0)]:
      for c in [0,1.5] if lam else [0]:
        t,m=fusion(tp,ip,w,b,lam,r,local,c)
        candidates.append((float(score(hold,m.argmax(1))),w,s,lam,r,local,c))
candidates.sort(reverse=True)
best=candidates[0]; best_t=max(c for c in candidates if c[3]==0); best_m=max(c for c in candidates if c[3]>0)
print('HELDOUT',len(hold),len(np.unique(i[hold])),'TEXT',best_t,'VISION',best_m,flush=True)
val=np.arange(n,len(a))
tp=text_predictions(np.arange(n),val); ip=img_predictions(np.arange(n),val)
lookup=truth.rename(columns={'caption':'caption','image_name':'image_name'}).groupby(['language','image_name','caption']).emotion.agg(['first','nunique','size']).reset_index()
pairs=phase.merge(lookup,on=['language','image_name','caption'],how='left',validate='many_to_one').assign(pos=np.arange(len(phase)))
good=pairs[pairs['size'].eq(1)].copy()
good['truth']=pd.Categorical(good['first'],categories=emo).codes
ids=good.pos.to_numpy()
truth_ids=good.truth.to_numpy()
pairs['cap_n']=pairs.groupby(['language','caption']).row.transform('size')
diagnostics=pairs.query('cap_n==2').groupby(['language','caption'],sort=False).filter(lambda f:f['size'].eq(1).sum()==1 and f['size'].isna().sum()==1)
rep=diagnostics[diagnostics['size'].notna()].set_index(['language','caption'])
dec=diagnostics[diagnostics['size'].isna()].set_index(['language','caption']).reindex(rep.index)
ri=rep.pos.to_numpy(); di=dec.pos.to_numpy(); rt=pd.Categorical(rep['first'],categories=emo).codes
def evaluate(t,m):
    r=m[ri]==rt; d=m[di]==rt
    b,c=int((r&~d).sum()),int((d&~r).sum())
    return {'unique_real':len(ids),'text':score(n+ids,t[ids],truth_ids),'multimodal':score(n+ids,m[ids],truth_ids),
    'paired':len(ri),'real_only_correct':b,'decoy_only_correct':c,'image_p':binomtest(b,b+c,.5,alternative='greater').pvalue if b+c else 1.,
    'text_agreement':(t[ri]==t[di]).mean()}
def convert(cand):
    _,w,s,lam,r,local,c=cand
    b=-s*np.log(lp[l[val]])
    t,m=fusion(tp,ip,w,b,lam,r,local,c)
    return t.argmax(1),m.argmax(1)
t,_=convert(best_t); _,m=convert(best_m)
print('DEVELOPMENT',json.dumps(evaluate(t,m)),flush=True)
if len(sys.argv)>1:
    from zipfile import ZipFile,ZIP_DEFLATED
    out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
    with ZipFile(out/'ST1_cpu_candidate.zip','w',ZIP_DEFLATED) as zz:
        for fn,ids in [('text',t),('multimodal',m)]:
           zz.writestr('predictions_'+fn+'.csv',pd.DataFrame({'id':phase.row,'label':np.array(emo)[ids]}).to_csv(index=False))
    (out/'results.json').write_text(json.dumps({'heldout_text':best_t,'heldout_vision':best_m,'development':evaluate(t,m)},indent=2))
