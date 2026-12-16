"""Combine a coverage-based painting level with the visual ordering correction."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit

from audit_dev import read_predictions
from st2 import align_data, bit_loss, score_triples, write_submission
from st2_qwen_transfer import official_weights
from st2_source_checks import inversion_keys
from st2_visual_disagreement_only import INCUMBENT, OUT, WORK, lock_mean


def main():
    inputs,_,_,_,_,langs,_,q,rows=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    with np.load(OUT/"coverage_forecasts.npz",allow_pickle=False) as d:
        base,level=d["Current submission"],d["Coverage shift"]
    with np.load(OUT/"disagreement_forecasts.npz",allow_pickle=False) as d:
        rank=d["Rank selected"]
        np.testing.assert_allclose(base,d["Baseline"],atol=1e-12)
    official=read_predictions(INCUMBENT,inputs)
    np.testing.assert_allclose(official,base[rows],atol=1e-12)
    combination=lock_mean(logit(level)+logit(rank)-logit(base),level,q.context)
    check=(q.truth[rows],q.positions[rows],langs.get_indexer(inputs.source_language),q.language[rows])
    w=official_weights(*check[1:],len(langs))
    w/=w.sum()
    left,right=inversion_keys(q)
    before=np.sign(base[left]-base[right])
    result={}
    options={"Current submission":base,"Coverage only":level,"Visual ordering only":rank,"Combined":combination}
    for name,p in options.items():
        value=score_triples(p[rows],*check,len(langs))[0]
        direction=np.sign(p[left]-p[right])
        delta=w*(bit_loss(base[rows],check[0])-bit_loss(p[rows],check[0]))
        contribution=np.bincount(check[1],weights=delta)[np.unique(check[1])]
        sample=np.random.default_rng(12791).choice(contribution,(20000,len(contribution)),replace=True).sum(1)
        odds=(direction<0).sum()+.5*(direction==0).sum()
        result[name]={
            "dev":value,
            "inversions":float(odds),
            "pairs":len(left),
            "fixed":int(((before<0)&(direction>0)).sum()),
            "new":int(((before>0)&(direction<0)).sum()),
            "gain":float(delta.sum()),
            "gain_ci95":np.quantile(sample,[.025,.975]).tolist(),
        }
    selected=min(result,key=lambda name:result[name]["dev"])
    candidate="Combined" if result["Combined"]["dev"]<result["Current submission"]["dev"] and (
        result["Combined"]["inversions"]<result["Current submission"]["inversions"]
    ) else selected
    if candidate!="Current submission":
        p=options[candidate]
        final=OUT/"st2_visual_coverage_selected.zip"
        write_submission(inputs,p[rows],final)
        exported=read_predictions(final,inputs)
        np.testing.assert_allclose(exported,p[rows],atol=1e-12)
        np.testing.assert_allclose(result[candidate]["dev"],score_triples(exported,*check,len(langs))[0],atol=1e-12)
    report={"models":result,"submission":candidate,"best_log_loss":selected,
            "rows":len(inputs),"paintings":len(np.unique(check[1]))}
    (OUT/"visual_coverage_verified.json").write_text(json.dumps(report,indent=2)+"\n")
    print(pd.DataFrame(result).T.to_string())
    print("Exported:",candidate)


if __name__=="__main__":
    main()
