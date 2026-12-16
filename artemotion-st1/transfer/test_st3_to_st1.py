import numpy as np,pandas as pd,scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import SGDClassifier
from scipy.stats import binomtest
from sklearn.preprocessing import normalize
from pathlib import Path
from sklearn.model_selection import KFold
from transfer_head import POS, visual_valence
from zipfile import ZipFile
import sys,json
R=Path('artemotion_roadmap/upstream')
emo=['amusement','anger','awe','contentment','disgust','excitement','fear','sadness']
d=pd.read_csv(R/'annotations/artelingo28_train_val.csv')
train=d.query("split=='train' and emotion in @emo").reset_index(drop=True)
truth=d.query("split=='val' and emotion in @emo")
phase=pd.read_csv(R/'phase_inputs/dev/st1_test.csv').rename(columns={'image':'image_name','id':'row'})
phase=phase.assign(painting=phase.image_name.str.rsplit('/',n=1).str[-1].str.rsplit('.',n=1).str[0],emotion=emo[0])
n=len(train); a=pd.concat([train,phase],ignore_index=True)
lng=pd.Categorical(a.language)
l=lng.codes.astype(np.int64)
p=pd.Categorical(a.painting)
i=p.codes.astype(np.int64)
y=pd.Categorical(a.emotion,categories=emo).codes.astype(np.int64)
L,K,Q=len(lng.categories),len(emo),len(p.categories)
print('TRAIN',n,L,Q,flush=True)
assert not (set(i[:n]) & set(i[n:]))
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
coverage=np.linalg.norm(z,axis=1)>1e-8
pos=np.isin(np.arange(K),POS)
out=Path(sys.argv[1]); out.mkdir(exist_ok=True,parents=True)
configs=[(w,s) for w in (.5,.75,1.) for s in (0.,.08,.16,.24,.32)]
variants=[(x,g,c) for x in (0.,.15,.3,.55,.8) for g in (0.,.5,1.) for c in (0.,1.5)
          if x or (g==0 and c==0)]
def raw(fit,ev):
   t=text_predictions(fit,ev)
   vp,vl=visual_valence(z,fit,i,l,y,L,i[ev],l[ev],coverage)
   lc=np.bincount(l[fit]*8+y[fit],minlength=L*8).reshape(L,8)
   lp=(lc+1)/(lc+1).sum(1,keepdims=True)
   return t,vp,vl,np.log(lp[l[ev]])
def text_scores(t,b,w,s):
   return w*t[0]+(1-w)*t[1]-s*b
def fused(t,vp,vl,v):
   strength,local,gate=v
   best_pos=t[:,pos].max(1); best_neg=t[:,~pos].max(1)
   diff=strength*(vp+local*vl)/(1+gate*np.abs(best_pos-best_neg))
   return t+diff[:,None]*pos
folds=[]
images=np.unique(i[:n])
for f,h in KFold(3,shuffle=True,random_state=631).split(images):
    fi=np.flatnonzero(np.isin(i[:n],images[f])); hi=np.flatnonzero(np.isin(i[:n],images[h]))
    assert not np.intersect1d(i[fi],i[hi]).size
    folds.append((hi,*raw(fi,hi)))
    print('FOLD',len(folds),len(hi),flush=True)
txt_rank=sorted([(float(np.mean([score(h,text_scores(t,b,w,s).argmax(1)) for h,t,vp,vl,b in folds])),w,s)
                 for w,s in configs],reverse=True)
ts,w,s=txt_rank[0]
rank=[]
for v in variants:
    q=[score(h,fused(text_scores(t,b,w,s),vp,vl,v).argmax(1)) for h,t,vp,vl,b in folds]
    rank.append((float(np.mean(q)),v,list(map(float,q))))
rank.sort(reverse=True)
bs=[e for e in rank if not e[1][0]][0]
trial=next(e for e in rank if e[1][0])
# Conservative acceptance: positive mean and nonnegative improvement in every fold.
locked=trial if all(a>=b for a,b in zip(trial[2],bs[2])) and trial[0]>bs[0] else bs
ev=np.arange(n,len(a))
t,vp,vl,b=raw(np.arange(n),ev)
tx=text_scores(t,b,w,s)
pred=phase[['row','image_name','language','caption']].copy().assign(text=tx.argmax(1),trial=fused(tx,vp,vl,trial[1]).argmax(1))
assert len(pred)==len(phase) and pred.row.is_unique
pred['support']=coverage[i[ev]].astype(int)
from sklearn.metrics import f1_score
truth=truth.rename(columns={'emotion':'gold'})
keys=['language','caption']
pairs=pred.loc[pred.groupby(keys).row.transform('size').eq(2)]
real=pairs.merge(truth.loc[~truth.duplicated(keys,keep=False),keys+['image_name','gold']],
                 on=keys+['image_name'],validate='one_to_one')
dec=real[keys+['row','gold']].rename(columns={'row':'real_id'}).merge(pairs,on=keys,validate='one_to_many')
dec=dec.loc[dec.row.ne(dec.real_id)].set_index('real_id').loc[real.row]
inc=next(Path('.').glob('library-read-*/ST1_Development_0.6369.zip'))
with ZipFile(inc) as f:
   for k in ('text','multimodal'):
      q=pd.read_csv(f.open('predictions_'+k+'.csv')).set_index('id').label
      real['inc_'+k]=q.loc[real.row].to_numpy()
      dec['inc_'+k]=q.loc[dec.row].to_numpy()
for k in ('text','trial'):
    real[k]=np.array(emo)[real[k]];dec[k]=np.array(emo)[dec[k]]
def ev_score(k):
   x=real[k].eq(real.gold).to_numpy(); y=dec[k].eq(dec.gold).to_numpy()
   a,b=int((x&~y).sum()),int((~x&y).sum())
   s=[f1_score(g.gold,g[k],labels=sorted(g.gold.unique()),average='macro',zero_division=0.)
           for _,g in real.groupby('language') if len(g)>=50]
   return {'macro_f1':float(np.mean(s)), 'real_wins':a, 'decoy_wins':b,
           'p_exact':float(binomtest(a,a+b,.5,alternative='greater').pvalue if a+b else 1),
           'pair_agreement':float((real[k].to_numpy()==dec[k].to_numpy()).mean())}
report={'training_only':{'text_grid':txt_rank,'fused_text_control':bs,'best_nonzero':trial,'locked':locked},
        'development_same_pairs':{k:ev_score(k) for k in ['text','trial','inc_text','inc_multimodal']},
        'dev_pairs':len(real),'phase_rows':len(pred),'coverage':int(pred.support.sum())}
(out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(out/'development_components.npz', id=pred.row.to_numpy().astype(str),
                    text_logits=tx, global_residual=vp, local_residual=vl,
                    labels=np.array(emo), represents_image=pred.support.to_numpy())
print(json.dumps({k:v for k,v in report.items() if k!='training_only'},indent=2),flush=True)
print('LOCKED',locked,'NON-ZERO',trial,'CONTROL',bs,flush=True)
