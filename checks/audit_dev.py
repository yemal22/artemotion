"""Audit ArtEmotion Development archives. Never import this module into model inference.

ST1 control checks use only unambiguous original/decoy pairs reconstructed
from public validation annotations: the organizer's private exact pairing is
not inferred from opaque row IDs.
"""
import argparse
import itertools
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

POS = {'amusement', 'awe', 'contentment', 'excitement'}
NEG = {'anger', 'disgust', 'fear', 'sadness'}
EMOTIONS = sorted(POS | NEG)


def exact_predictions(inputs, predictions, keys, value, labels=False):
    assert list(predictions.columns) == keys + [value], predictions.columns
    assert not inputs.duplicated(keys).any()
    assert not predictions.duplicated(keys).any()
    assert not predictions.isna().any().any()
    if labels:
        assert predictions[value].isin(EMOTIONS).all()
    else:
        assert predictions[value].between(0, 1).all()
    joined = inputs.merge(predictions, on=keys, how='outer', validate='one_to_one', indicator=True)
    assert joined['_merge'].eq('both').all(), joined['_merge'].value_counts()
    return joined.drop(columns='_merge')


def from_zip(archive, names):
    with ZipFile(archive) as z:
        assert z.testzip() is None
        assert sorted(z.namelist()) == sorted(names), z.namelist()
        return [pd.read_csv(z.open(n)) for n in names]


def bits(y, q):
    q = np.clip(q, 0.01, 0.99)
    return -y * np.log2(q) - (1-y) * np.log2(1-q)


def correlations(g):
    if len(g) < 3 or g.y.nunique() <= 1:
        return np.nan
    if g.p_positive.nunique() <= 1:
        return 0.
    return np.corrcoef(g.p_positive, g.y)[0, 1]


def reversals(df):
    bad, total = 0., 0
    for _, g in df.groupby('painting'):
        for (a, p), (b, q) in itertools.combinations(g[['y', 'p_positive']].to_numpy(), 2):
            if abs(a-b) >= .4 - 1e-12:
                total += 1
                bad += float((a-b)*(p-q)<0) if p != q else .5
    return {'reversals': bad, 'large_gap_pairs': total}


def audit_st1(path, dev, annotations):
    tex, mm = from_zip(path, ['predictions_text.csv', 'predictions_multimodal.csv'])
    d = exact_predictions(dev, tex.rename(columns={'label':'text'}), ['id'], 'text', True)
    d = exact_predictions(d, mm.rename(columns={'label':'multi'}), ['id'], 'multi', True)
    keys = ['language', 'caption']
    lookup = annotations.rename(columns={'image_name':'image'})
    # Avoid any artificial alignment of repeats or ambiguous caption labels.
    d = d.loc[d.groupby(keys)['id'].transform('size').eq(2)]
    g = lookup.loc[~lookup.duplicated(keys, keep=False), keys + ['image', 'emotion']]
    same = d.merge(g, on=keys + ['image'], how='inner', validate='one_to_one')
    wrong = d.merge(same[keys+['id','emotion']].rename(columns={'id':'real_id'}), on=keys)
    wrong = wrong.loc[wrong.id.ne(wrong.real_id)]
    p = same.merge(wrong[keys+['text','multi']].rename(columns={'text':'text_decoy','multi':'multi_decoy'}), on=keys, validate='one_to_one')
    c1, c0 = p.multi.eq(p.emotion), p.multi_decoy.eq(p.emotion)
    a, b = int((c1 & ~c0).sum()), int((~c1 & c0).sum())
    def macro(col):
        vals = [f1_score(g.emotion, g[col], labels=sorted(g.emotion.unique()), average='macro', zero_division=0)
                for _, g in p.groupby('language') if len(g) >= 50]
        return float(np.mean(vals))
    return {'unambiguous_pairs':len(p),'expected_pairs':len(dev)//2,'text_macro_f1_subset':macro('text'),
            'multimodal_macro_f1_subset':macro('multi'), 'shuffled_macro_f1_subset':macro('multi_decoy'),
            'text_agreement_subset':float(p.text.eq(p.text_decoy).mean()),'image_p_exact_subset':binomtest(a,a+b,.5,alternative='greater').pvalue if a+b else 1.,
            'real_wins_subset':a,'decoy_wins_subset':b}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repo', type=Path)
    for s in (1,2,3):
        ap.add_argument(f'--st{s}', type=Path)
    args = ap.parse_args()
    ann = pd.read_csv(args.repo/'annotations/artelingo28_train_val.csv').query("split == 'val' and emotion in @EMOTIONS").copy()
    g = ann.assign(positive=ann.emotion.isin(POS)).groupby(['painting','language']).positive.agg(y='mean',n='size').reset_index().query('n >= 5')
    report = {}
    if args.st1:
        report['ST1'] = audit_st1(args.st1, pd.read_csv(args.repo/'phase_inputs/dev/st1_test.csv'), ann)
    if args.st2:
        d = pd.read_csv(args.repo/'phase_inputs/dev/st2_test.csv')
        p = exact_predictions(d, from_zip(args.st2,['predictions.csv'])[0], ['painting','source_language','target_language'],'p_positive')
        p = p.merge(g.rename(columns={'language':'target_language'}), on=['painting','target_language'], validate='many_to_one')
        assert len(d) == len(p)
        p['bits'] = bits(p.y, p.p_positive)
        n = p.groupby('target_language').agg(sources=('source_language','nunique'),paintings=('painting','nunique')).query('sources >= 5 and paintings >= 3')
        ranked = p[p.target_language.isin(n.index)]
        macro = ranked.groupby(['target_language','source_language']).bits.mean().groupby(level=0).mean().mean()
        agg = p.groupby(['painting','target_language'],as_index=False)[['y','p_positive']].mean()
        report['ST2'] = {'macro_bits':float(macro),'triples':len(p),'ranked_languages':len(n),'paintings':int(p.painting.nunique()),**reversals(agg)}
    if args.st3:
        d = pd.read_csv(args.repo/'phase_inputs/dev/st3_test.csv')
        p = exact_predictions(d, from_zip(args.st3,['predictions.csv'])[0], ['painting','language'],'p_positive')
        p = p.merge(g,on=['painting','language'],validate='one_to_one')
        assert len(d) == len(p)
        p['bits'] = bits(p.y,p.p_positive)
        ll = p.groupby('language').bits.agg(['mean','size']).query('size >= 20')
        corr = pd.Series({name:correlations(g) for name,g in p.groupby('painting')}).dropna()
        report['ST3'] = {'contrast':float(corr.mean()),'macro_bits':float(ll['mean'].mean()),'scored_paintings':len(corr),'rows':len(p),**reversals(p)}
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
