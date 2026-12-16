"""Train vote-augmentation ablations on artwork-disjoint folds, then score official dev."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from refine import GradedTranslation, image_residual
from st2 import align_data, score_triples, visual_offset
from st2_local_covariance import group_mean, load_bank
from st2_panel_calibration import data
from st2_qwen_qlora_eval import compare_cv, incumbent_oof
from st2_qwen_transfer import inversions
from st2_source_checks import inversion_keys

WORK = Path(".st2-work")
OUT = WORK / "independent_votes"
REFERENCE = Path("deliverables/ST2_Development_0.6860.zip")


def read_sources(paintings, languages, train, dev):
    extra = pd.read_csv(OUT / "extra_counts.csv")
    wk = pd.read_csv(OUT / "wiki_auxiliary.csv")
    pt = pd.read_csv(OUT / "artemis_pair_counts.csv")
    same = paintings.get_indexer(extra.painting)
    wkid = paintings.get_indexer(wk.painting)
    first = paintings.get_indexer(pt.more_positive)
    second = paintings.get_indexer(pt.less_positive)
    for group in (same, wkid, first, second):
        assert np.isin(group, train).all()
        assert not np.isin(group, dev).any()
    es = np.zeros((len(paintings), len(languages)))
    en = np.zeros_like(es)
    columns = languages.get_indexer(extra.language.str.title())
    assert (columns >= 0).all()
    es[same, columns] = extra["sum"]
    en[same, columns] = extra["size"]
    return es, en, (wkid, wk.positive.to_numpy(), wk.binary.to_numpy()), (
        first, second, pt.comparisons.to_numpy())


def english_proxy(k, n, fit, wiki, english):
    ids, pos, count = wiki
    keep = np.isin(ids, fit) & (count >= 4)
    ids, pos, count = ids[keep], pos[keep], count[keep]
    assert len(ids) and set(ids).issubset(fit)
    z = logit((pos+1.)/(count+2.))
    eligible = n[ids, english] >= 5

    def objective(theta):
        score = z[eligible] + theta[0]
        mass = n[ids[eligible], english]
        successes = k[ids[eligible], english]
        loss = np.sum(mass*np.logaddexp(0., score)-successes*score) + 6.*theta[0]**2
        grad = np.sum(mass*expit(score)-successes) + 12.*theta[0]
        return loss, np.array([grad])

    fit_offset = minimize(objective, [0.], jac=True, method="L-BFGS-B")
    return ids, expit(z + fit_offset.x[0]), np.minimum(count * .30, 4.)


def include_rank_preferences(model, k, n, fit, edges):
    first, second, counts = edges
    mask = np.isin(first, fit) & np.isin(second, fit)
    keep = np.flatnonzero(mask)
    assert set(first[keep]).issubset(fit) and set(second[keep]).issubset(fit)
    if not len(keep):
        return
    artwork, endpoint = np.unique(np.r_[first[keep], second[keep]], return_inverse=True)
    a, b = np.split(endpoint, 2)
    location = np.searchsorted(fit, artwork)
    initial = model.locations[location].copy()
    p = expit(initial[:, None]*model.slope + model.bias)
    moments = ((n[artwork] >= 5)*.60+.40)*n[artwork]*p*(1.-p)
    stiffness = (moments*model.slope**2).sum(1) + .65
    edge_weight = np.minimum(counts[keep], 3.)*.75

    def objective(delta):
        pos = initial+delta
        log_odds = pos[a]-pos[b]
        score = .5*np.sum(stiffness*delta**2)+np.sum(edge_weight*np.logaddexp(0., -log_odds))
        h = edge_weight*(expit(log_odds)-1.)
        grad = stiffness*delta
        np.add.at(grad, a, h)
        np.add.at(grad, b, -h)
        return score, grad

    model.locations[location] += minimize(objective, np.zeros_like(initial), jac=True,
                                          method="L-BFGS-B").x


def forecast(k, n, fit, scope, kernel, edges=None):
    model = GradedTranslation(k, n, fit)
    if edges is not None:
        include_rank_preferences(model, k, n, fit, edges)
    common = visual_offset(kernel, fit, model, 5.)
    deviation = image_residual(kernel, k, n, fit, model, 5.)
    return logit(model.posterior(scope, common, .90, .65, deviation).clip(.01,.99))


def corrections(k, n, fit, scope, kernel, sources, english):
    assert np.isin(fit, scope.painting).sum() == 0
    successes, votes, wiki, edges = sources
    base = forecast(k, n, fit, scope, kernel)
    adjusted = {}

    for label, count, cap, weight in (
        ("Original / English", votes * (np.arange(n.shape[1])==english), 10., 1.),
        ("Original / Arabic and Chinese", votes * (np.arange(n.shape[1])!=english), 10., 1.),
        ("Original / balanced counts", votes, 8., .65),
        ("Original / full counts", votes, np.inf, 1.),
    ):
        use = np.zeros_like(n)
        use[fit] = np.minimum(count[fit], cap)*weight
        assert not use[scope.painting].any()
        ratio = np.divide(successes, votes, out=np.zeros_like(k), where=votes>0.)
        adjusted[label] = forecast(k+ratio*use, n+use, fit, scope, kernel)-base

    ids, mean, weight = english_proxy(k, n, fit, wiki, english)
    kp, np_ = k.copy(), n.copy()
    kp[ids, english] += weight*mean
    np_[ids, english] += weight
    adjusted["WikiArt independent multiselect"] = forecast(kp, np_, fit, scope, kernel)-base
    adjusted["ArtEmis 2 comparative"] = forecast(k, n, fit, scope, kernel, edges)-base
    adjusted["Balanced originals and auxiliary"] = (
        adjusted["Original / balanced counts"] + adjusted["WikiArt independent multiselect"]
        + adjusted["ArtEmis 2 comparative"])
    return adjusted


def candidates(query, reference, delta):
    target = {"Reference": reference}
    base = logit(reference.clip(.01,.99))
    for model, change in delta.items():
        rank = change-group_mean(change, query.context)
        for part, value in (("full",change), ("difference only",rank)):
            for amount in (.25, .5, 1.):
                target[f"{model} | {part} | {amount:g}"] = expit(base+value*amount)
    return target


def heldout_summary(held, languages, train):
    folds, cv = compare_cv(held, languages, train)
    reference = cv.loc[cv.model.eq("Reference")].iloc[0]
    cv["improves_both"] = (cv.cv<reference.cv) & (cv.inversions<reference.inversions)
    cv["both_partitions"] = True
    for part in (0, 1):
        _, summary = compare_cv({i: held[i] for i in range(5*part, 5*(part+1))}, languages, train)
        summary.to_csv(OUT/f"partition_{part}_cv.csv", index=False)
        ref = summary.loc[summary.model.eq("Reference")].iloc[0]
        gradual = summary.set_index("model")
        mask = (gradual.cv <= ref.cv) & (gradual.inversions <= ref.inversions)
        cv["both_partitions"] &= cv.model.map(mask)
    verified = cv.loc[cv.improves_both & cv.both_partitions].head(1)
    selected = verified.model.item() if len(verified) else "Reference"
    if not len(verified):
        test = cv[cv.improves_both].head(1)
        if not len(test):
            test = cv[cv.model.ne("Reference")].head(1)
        if len(test):
            selected = test.model.item()
    cv["preselected"] = cv.model.eq(selected)
    folds.to_csv(OUT/"folds.csv", index=False)
    cv.to_csv(OUT/"cv.csv", index=False)
    print(cv.head(13).to_string(index=False), flush=True)
    return cv, selected


def main():
    inputs, k, n, train, paintings, languages, paths, dev, row = align_data(
        ".st3-grid/annotations.csv", WORK/"st2_dev_inputs.csv", "dev")
    _, _, _, _, _, _, _, keys, records = data()
    queries = [r[2] for r in records]
    reference = np.empty(len(dev.truth))
    reference[row] = read_predictions(REFERENCE, inputs)
    source = read_sources(paintings, languages, train, dev.painting)
    english = languages.get_loc("English")

    with threadpool_limits(limits=3):
        kernel = load_bank(paths)["Global pair rank"]
        previous = incumbent_oof(train, queries, languages)
        held = {}
        for i, (seed, fold, query, *_rest) in enumerate(records):
            hold = np.random.default_rng(seed).permutation(train)[fold::5]
            fit = np.setdiff1d(train, hold)
            assert set(query.painting).issubset(hold)
            models = corrections(k, n, fit, query, kernel, source, english)
            held[i] = (query, candidates(query, previous[i], models))
            print(f"Fold {i+1}/{len(records)} complete.", flush=True)
        cv, selected = heldout_summary(held, languages, train)
        predictions = candidates(dev, reference, corrections(k, n, train, dev, kernel, source, english))

    start, end = inversion_keys(dev)
    old_is_inverted = reference[start] < reference[end]
    dev_rows = []
    for name, p in predictions.items():
        score = score_triples(p[row], *keys, len(languages))[0]
        inverted, total = inversions(dev, p)
        new = p[start] < p[end]
        fixed = int((old_is_inverted & ~new).sum())
        introduced = int((~old_is_inverted & new).sum())
        dev_rows.append((name, score, inverted, total, fixed, introduced, name==selected))
    dev_scores = pd.DataFrame(dev_rows, columns=["model", "dev", "inversions", "strong_pairs", "corrected",
                                                "new_inversions", "preselected"]).sort_values("dev")
    dev_scores.to_csv(OUT/"dev.csv", index=False)
    np.savez_compressed(OUT/"predictions.npz", **predictions)
    report = {"reference_cv": cv.loc[cv.model.eq("Reference")].iloc[0].to_dict(),
              "reference_dev": dev_scores.loc[dev_scores.model.eq("Reference")].iloc[0].to_dict(),
              "selected_cv": cv.loc[cv.model.eq(selected)].iloc[0].to_dict(),
              "selected_dev": dev_scores.loc[dev_scores.model.eq(selected)].iloc[0].to_dict(),
              "train_paintings": len(train), "dev_paintings": len(dev.painting)}
    (OUT/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(dev_scores.head(12).to_string(index=False))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
