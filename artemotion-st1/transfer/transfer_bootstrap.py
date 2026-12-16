"""Paired, painting-cluster bootstrap for transfer vs the matched text model."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

repo=Path('artemotion_roadmap/upstream')
out=Path(sys.argv[1])
report=json.loads((out/'metrics.json').read_text())
phase=pd.read_csv(repo/'phase_inputs/dev/st1_test.csv')
key=['language','caption']
arc=np.load(out/'development_components.npz')
score=pd.DataFrame({'id':arc['id'],'row':np.arange(len(arc['id']))})
phase=phase.merge(score,on='id',validate='one_to_one')
phase=phase.loc[phase.groupby(key).id.transform('size').eq(2)]
lab=pd.read_csv(repo/'annotations/artelingo28_train_val.csv')
lab=lab.loc[lab.split.eq('val') & lab.emotion.isin(arc['labels'])].rename(columns={'image_name':'image'})
lab=lab[~lab.duplicated(key,keep=False)]
rows=phase.merge(lab[key+['emotion','image','painting']],on=key+['image'],validate='one_to_one')
assert len(rows)==report['dev_pairs']
keep=rows.language.value_counts().loc[lambda s:s>=50].index
rows=rows[rows.language.isin(keep)]
art=pd.Categorical(rows.painting); lang=pd.Categorical(rows.language,categories=sorted(keep))
y=pd.Categorical(rows.emotion,categories=arc['labels']).codes.astype('int64')
rr=rows.row.to_numpy()
text=arc['text_logits'][rr]
local=arc['local_residual'][rr]; image=arc['global_residual'][rr]
pos=np.isin(arc['labels'],['amusement','awe','contentment','excitement'])
s,g,c=report['training_only']['best_nonzero'][1]
effect=s*(image+g*local)/(1+c*np.abs(text[:,pos].max(1)-text[:,~pos].max(1)))
new=text+effect[:,None]*pos
I=len(art.categories);L=len(lang.categories)
u=np.zeros((2,I,L,8,8),dtype=int)
for k in (0,1):
   np.add.at(u[k],(art.codes,lang.codes,y,(text if k==0 else new).argmax(1)),1)
fixed=u[0].sum(0).sum(-1)>0
def macro(conf):
   tp=np.diagonal(conf,axis1=-2,axis2=-1)
   a=(2*tp)/(conf.sum(-1)+conf.sum(-2)).clip(1)
   return ((a*fixed).sum(-1)/fixed.sum(-1)).mean(-1)
a=macro(u.sum(1)); actual=a[1]-a[0]
assert abs(actual-(report['development_same_pairs']['trial']['macro_f1']-report['development_same_pairs']['text']['macro_f1']))<1e-12
rng=np.random.default_rng(7789)
boots=rng.multinomial(I,np.ones(I)/I,size=1500)
ds=[]
for start in range(0,len(boots),40):
   mat=np.einsum('bi,milxy->bmlxy',boots[start:start+40],u,optimize=True)
   r=macro(mat); ds.extend(r[:,1]-r[:,0])
data={'estimate':actual,'95pct_cluster_ci':np.quantile(ds,[.025,.975]).tolist(),
      'replicates':len(ds),'painting_clusters':I,'real_labels_fixed_by_language':True}
(out/'paired_uncertainty.json').write_text(json.dumps(data,indent=2)+'\n')
print(json.dumps(data,indent=2))
