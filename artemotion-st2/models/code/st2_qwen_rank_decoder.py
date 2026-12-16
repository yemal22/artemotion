"""Decode visual evidence of language differences from fine-tuned Qwen features."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.decomposition import PCA


def reduce_visual(f,train):
    x=f.astype(np.float32)
    mean=x[train].mean(0)
    x=x-mean
    x=x/np.linalg.norm(x,axis=1,keepdims=True).clip(.00001)
    dimension=min(x.shape[1],80)
    fit=PCA(n_components=dimension,svd_solver="randomized",random_state=102)
    fit.fit(x[train])
    normalized=fit.transform(x)/(fit.explained_variance_.clip(.0003)**.36)
    return normalized.astype(float)


def pair_residual(features,k,n,fit,prior):
    """Infer a visual logit for each language from paired Bernoulli outcomes."""
    x=reduce_visual(features,fit)
    y=x[fit]
    kp,npanel=k[fit],n[fit]
    dim=x.shape[1]
    languages=n.shape[1]
    left,right=np.tril_indices(languages,-1)
    good=(npanel[:,left]>=3)&(npanel[:,right]>=3)
    image,index=np.nonzero(good)
    a,b=left[index],right[index]
    win=kp[image,a]*(npanel[image,b]-kp[image,b])
    loss=kp[image,b]*(npanel[image,a]-kp[image,a])
    total=win+loss
    ok=total>0
    image,a,b,win,total=(z[ok] for z in (image,a,b,win,total))
    label=(win+.4)/(total+.8)
    bias=prior.bias+prior.locations[:,None]*prior.slope
    offset=bias[image,a]-bias[image,b]
    exposure=total**.44
    weight=exposure/(np.bincount(image,weights=exposure,minlength=len(fit))[image]+3.)**.46
    mass=weight.sum()
    paired=y.shape[0]*languages
    regular=.0045
    def objective(flat):
        coeff=flat.reshape(dim,languages)
        coeff=coeff-coeff.mean(axis=-1,keepdims=True)
        eta=y@coeff
        z=eta[image,a]-eta[image,b]+offset
        risk=np.dot(weight,np.logaddexp(0,z)-label*z)/mass
        error=weight*(expit(z)-label)/mass
        grad_eta=(np.bincount(image*languages+a,weights=error,minlength=paired)
                  -np.bincount(image*languages+b,weights=error,minlength=paired)).reshape(len(y),languages)
        grad=y.T@grad_eta
        return risk+.5*regular*(flat@flat),grad.ravel()+regular*flat
    result=minimize(objective,np.zeros(dim*languages),jac=True,method="L-BFGS-B",
                    options={"maxiter":85,"ftol":1e-11})
    if not np.isfinite(result.fun):
        raise FloatingPointError("Non-finite pairwise visual decoder")
    return np.clip(x@result.x.reshape(dim,languages),-.85,.85)
