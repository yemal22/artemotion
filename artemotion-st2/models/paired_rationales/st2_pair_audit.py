"""Audit previously scored ST2 variants selected by the training-fold inversion rate."""

from pathlib import Path

import numpy as np
import pandas as pd

from audit_dev import read_predictions
from st2 import align_data, score_triples, write_submission


WORK=Path(".st2-work")
HERE=WORK/"paired_rationales"


def errors(query,p):
    margins=[]
    for group in np.unique(query.context):
        labels=np.flatnonzero(query.context==group)
        selected=query.truth[labels,None]-query.truth[labels]>=.40-1e-9
        difference=p[labels,None]-p[labels]
        margins.extend(np.sign(difference[selected]))
    return np.array(margins)


def evaluate(model,q,keys,inputs,idx,languages,before):
    score=score_triples(model[idx],*keys,languages)[0]
    dif=errors(q,model)
    ties=(dif==0).sum()
    mistakes=(dif<0).sum()+.5*ties
    fixed=np.sum((before<0)&(dif>0))
    new=np.sum((before>0)&(dif<0))
    return score, mistakes, len(dif), fixed, new, ties


def run():
    inputs,_,_,_,_,langs,_,dev,idx=align_data(".st3-grid/annotations.csv",WORK/"st2_dev_inputs.csv","dev")
    cv=pd.read_csv(HERE/"cv.csv").sort_values(["inversion_rate","cv"])
    keys=(dev.truth[idx],dev.positions[idx],langs.get_indexer(inputs.source_language),dev.language[idx])
    with np.load(HERE/"dev_probabilities.npz",allow_pickle=False) as v:
        qwen=v["Qwen 2B"]
        before=errors(dev,qwen)
        report=[]
        for label,prefix in (("Paired explanations, ranking-selected","separate positive and negative rationales"),
                             ("Contrast transfer, ranking-selected","transfer order")):
            row=cv.loc[cv.model.str.startswith(prefix)].iloc[0]
            name=row["model"]
            result=evaluate(v[name],dev,keys,inputs,idx,len(langs),before)
            report.append((label,name,row["cv"],row["inversion_rate"],*result))
            if prefix=="transfer order":
                output=HERE/"ranking_selected.zip"
                write_submission(inputs,v[name][idx],output)
                np.testing.assert_allclose(read_predictions(output,inputs),v[name][idx],atol=1e-12)
        for label,path in (("Paired explanations","paired.zip"),("Joint ranking","ranked.zip"),
                           ("Selected contrast transfer","transfer.zip")):
            p=np.empty(len(dev.truth))
            p[idx]=read_predictions(HERE/path,inputs)
            report.append((label,"export",np.nan,np.nan,*evaluate(p,dev,keys,inputs,idx,len(langs),before)))
    rows=pd.DataFrame(report,columns=["variant","model","cv","cv_inversion_rate","dev",
                                     "inversions","pairs","fixed","new","ties"])
    rows.to_csv(HERE/"inversion_audit.csv",index=False)
    print(rows.to_string(index=False))


if __name__=="__main__":
    run()
