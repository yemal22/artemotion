"""Denoise the train-time cultural contrast targets; image-only inference."""
import argparse, json, sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from transfer_rank import load, image_kernels, image_basis, lang_precision, eval_scores

ARMS={"control":0,"weak":3,"moderate":7,"strong":12}
def predict(a,b,c,arms):
    n=c.sum(2); k=c[:,:,:4].sum(2); shares=k/n.clip(1)
    w=np.minimum(np.where(n<5,.5*n,n),15)/5
    L=n.shape[1]; D=a.shape[1]
    precision=lang_precision(shares,n)
    def split(v):
        return v[:D], v[D:-L].reshape(D,L), v[-L:]
    def objective(v):
        s,l,bias=split(v)
        z=(a@s)[:,None]+a@l+bias
        err=w*(expit(z)-shares)
        r=l@precision
        cost=(w*(np.logaddexp(0,z)-shares*z)).sum()+.5*(.4*s@s+.25*(l*r).sum())
        return cost,np.r_[a.T@err.sum(1)+.4*s,(a.T@err+.25*r).ravel(),err.sum(0)]
    prior=((w*shares).sum(0)+.1)/(w.sum(0)+.2)
    init=np.r_[np.zeros(D*(L+1)),logit(prior)]
    opt=minimize(objective,init,jac=True,method="L-BFGS-B",options={"maxiter":115,"ftol":3e-9})
    assert np.isfinite(opt.fun) and np.isfinite(opt.x).all()
    s,l,bias=split(opt.x)
    base=(b@s)[:,None]+b@l+bias
    out={}
    mask=w>0; cnt=mask.sum(1,keepdims=True).clip(1)
    # Positive share from the other languages on the same TRAIN painting
    # provides a neutral painting-specific prior. No votes are used at predict time.
    k_others=k.sum(1,keepdims=True)-k
    n_others=n.sum(1,keepdims=True)-n
    peer=(k_others+.5)/(n_others+1)
    for name in arms:
        m=ARMS[name]
        y=(k+m*peer)/(n+m).clip(1)
        ctr=(y-(y*mask).sum(1,keepdims=True)/cnt)*mask
        sd=np.linalg.norm(ctr,axis=1,keepdims=True)
        tgt=ctr*np.sqrt(cnt)/sd.clip(1e-6)
        # Match the original correction when m=0. With smoothing, trust higher
        # support slightly more; normalize mass so the fixed ridge is comparable.
        wt=(n/(n+m).clip(1))**.5
        z=base.copy()
        for h in range(L):
            rows=mask[:,h] & (cnt[:,0]>=3) & (sd[:,0]>1e-8)
            if rows.sum()<20: continue
            ww=wt[rows,h]
            ww=ww/ww.mean()
            design=a[rows]; yy=tgt[rows,h]
            mx=np.average(design,0,ww); my=np.average(yy,weights=ww)
            x=design-mx
            bx=x*ww[:,None]
            gram=bx.T@x
            gram.flat[::len(gram)+1]+=1
            coef=cho_solve(cho_factor(gram),bx.T@(yy-my))
            z[:,h]+=.25*(my+(b-mx)@coef)
        out[name]=expit(z)
    return out

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ("repo","features","out","incumbent"): cli.add_argument("--"+f,required=True)
    args=cli.parse_args()
    ids,lang,f,tr,dev_i,c,meta,dev=load(args)
    n=c.sum(2); k=c[:,:,:4].sum(2)
    def run(fit,tgt,arms):
        K=image_kernels(f,fit)
        z=image_basis(K,fit)
        return predict(z[fit],z[tgt],c[fit],arms)
    oof={name:np.zeros((len(ids), len(lang))) for name in ARMS}
    folds=[]
    for a,b in KFold(n_splits=5,shuffle=True,random_state=42).split(tr):
        fit,held=tr[a],tr[b]
        pred=run(fit,held,ARMS)
        for name,p in pred.items(): oof[name][held]=p
        folds.append({name:eval_scores(p,k[held]/n[held].clip(1),n[held]) for name,p in pred.items()})
        print("Train fold",len(folds),{name:round(s["contrast"],5) for name,s in folds[-1].items()},flush=True)
    scores={name:eval_scores(p[tr],k[tr]/n[tr].clip(1),n[tr]) for name,p in oof.items()}
    # For development, score the highest contrast challenger passing only the
    # predeclared OOF balance gates. If none qualifies, score the best diagnostic.
    ref=scores["control"]
    admissible=[name for name,z in scores.items() if name!="control" and
                z["contrast"]>ref["contrast"] and z["macro_bits"]<=ref["macro_bits"]+.002
                and z["reversals"]<=ref["reversals"] and
                sum(fold[name]["contrast"]>fold["control"]["contrast"] for fold in folds)>=3]
    selected=max(admissible or [a for a in ARMS if a!="control"],key=lambda a:scores[a]["contrast"])
    print("Train-only selection",selected,"qualified",bool(admissible),scores,flush=True)
    p=run(tr,dev_i,["control",selected])
    row=np.searchsorted(dev_i,ids.get_indexer(dev.painting)); col=lang.get_indexer(dev.language)
    y=np.zeros_like(p["control"]); dn=np.zeros_like(y)
    y[row,col]=dev.k/dev.n; dn[row,col]=dev.n
    with ZipFile(args.incumbent) as archive:
        archived=pd.read_csv(archive.open("predictions.csv"))
    assert archived[["painting","language"]].equals(dev[["painting","language"]])
    p["retained"]=np.zeros_like(y);p["retained"][row,col]=archived.p_positive
    result={name:eval_scores(s,y,dn) for name,s in p.items()}
    print("Development",result,flush=True)
    def contrast_per_paint(s):
        h=pd.DataFrame({"id":row,"gold":y[row,col],"prediction":s[row,col]})
        return np.array([g.gold.corr(g.prediction) for _,g in h.groupby("id")
                         if len(g)>=3 and g.gold.nunique()>1])
    d=contrast_per_paint(p[selected])-contrast_per_paint(p["control"])
    bs=np.random.default_rng(197).choice(d,(10_000,len(d)),replace=True).mean(1)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    (out/"noise_aware_metrics.json").write_text(json.dumps({"selected":selected,"qualified":bool(admissible),
        "train_oof":scores,"folds":folds,"dev":result,"selected_minus_control_dev_ci95":np.quantile(bs,[.025,.975]).tolist()},indent=2)+"\n")

if __name__=="__main__":
    with threadpool_limits(limits=2): main()
