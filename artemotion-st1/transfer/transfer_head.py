"""ST3 image-to-valence model; ST1 caption model independent of images."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logit
from sklearn.preprocessing import normalize

POS = np.array([0, 2, 3, 5])  # alphabetical ordering in the ST1 scorer

def visual_valence(features, fit, art, language, emotion, languages, target_art, target_lang,
                   support, base_ridge=.4, global_k=30.):
    """Predict every requested painting-language pair, not only ST3 scored rows.

    Weighted kernel ridge first predicts shared smoothed log-odds of positive
    votes. A second, more regularized component predicts language-specific
    deviations after removing both common painting valence and language prior.
    """
    f=np.asarray(features)
    Q=f.shape[0]; P=np.bincount(art[fit]*languages+language[fit],minlength=Q*languages).reshape(Q,languages)
    sel=fit[np.isin(emotion[fit], POS)]
    Z=np.bincount(art[sel]*languages+language[sel],minlength=Q*languages).reshape(P.shape)
    tr=np.flatnonzero(P.sum(1)>0)
    assert support[tr].all()
    p_lang=(Z.sum(0)+1)/(P.sum(0)+2)
    sh=(Z.sum(1)+global_k*(Z.sum()+1)/(P.sum()+2))/(P.sum(1)+global_k)
    prior_global=(Z.sum()+1)/(P.sum()+2)
    old=logit(sh[tr])-logit(prior_global)
    local=logit((Z[tr]+12*sh[tr,None])/(P[tr]+12))-logit(sh[tr,None])
    # Remove average relative language bias; shrink rare-language directions.
    av=(local*P[tr]).sum(0)/P[tr].sum(0).clip(1)
    local=(local-av)*P[tr]/(P[tr]+6)
    # Equal, unit-normalized encoder stack. Kernel uses only features.
    f=normalize(f-f[tr].mean(0))
    s=np.exp(2.8*(np.clip(f@f[tr].T,-1,1)-1))
    train=s[tr].astype('float64')
    train.flat[::len(tr)+1]+=base_ridge
    weights=cho_solve(cho_factor(train, check_finite=True),np.c_[old,local],check_finite=True)
    group=s@weights
    a=group[target_art,0]; b=group[target_art,1+target_lang]
    return np.where(support[target_art],a,0.),np.where(support[target_art],b,0.)
