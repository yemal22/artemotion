"""Fit ST2 forecasts from scratch using visual evidence, source votes and training rationales."""

from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import MaskedPaintings, align_data, infer_source_counts, score_triples, simulate, source_rows, visual_similarity, write_submission


WORK = Path(".st2-work")
HERE = WORK / "rethink"
ANNOTATION = Path(".st3-grid/annotations.csv")
REFERENCE = Path("deliverables/ST2_Development_0.6915.zip")
LANGUAGE_NAMES = {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
CJK = re.compile(r"[\u3400-\u9fff]+")


def rationale_counts(paintings):
    """Represent words in the context of their annotation language, including unscored reactions."""
    raw = pd.read_csv(ANNOTATION, usecols=["painting", "language", "caption", "split", "genre"])
    meta = raw.drop_duplicates("painting").set_index("painting").genre.reindex(paintings)
    raw = raw.loc[raw.split.eq("train") & raw.caption.notna()].copy()
    raw.language = raw.language.replace(LANGUAGE_NAMES)
    keys = raw.painting.map(dict(zip(paintings, range(len(paintings))))).to_numpy()

    def terms(lines):
        for language, text in lines:
            words = [token for token in WORD.findall(text.casefold()) if len(token) >= 2]
            for token in CJK.findall(text):
                words.extend(token[start:start + 2] for start in range(len(token) - 1))
            yield [f"{language}:{word}" for word in set(words)]

    tokens = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False, dtype=np.float32)
    hashed = tokens.transform(terms(zip(raw.language, raw.caption)))
    by_painting = sparse.csr_matrix(
        (np.ones(len(keys), dtype=np.float32), (keys.astype(int), np.arange(len(keys)))),
        shape=(len(paintings), len(keys)),
    )
    return (by_painting @ hashed).tocsr(), pd.get_dummies(meta, dtype=float).to_numpy()


def latent_rationales(raw, fit, width):
    """Discover topics with training paintings only, after removing near-constant words."""
    matrix = raw[fit]
    freq = np.asarray((matrix > 0).sum(0)).ravel()
    dispersion = np.minimum(freq, len(fit) - freq)
    cols = np.flatnonzero(dispersion >= max(4, len(fit) // 120))
    checked = matrix[:, cols].copy()
    checked.data = np.log1p(checked.data)
    term_weight = np.log1p(len(fit) / freq[cols]) ** .65
    checked = checked.multiply(term_weight).tocsr()
    length = np.asarray(checked.power(2).sum(1)).ravel() ** .5
    checked = checked.multiply(1. / length.clip(1.)[:, None])
    svd = TruncatedSVD(n_components=width, n_iter=4, random_state=128)
    scores = svd.fit_transform(checked)
    return (scores - scores.mean(0)) / scores.std(0).clip(.012)


def rationale_projections(raw, kernel, fit, test, strength=2.0):
    """Fit a concept predictor. Use exact leave-one-out predictions as training features."""
    scores = latent_rationales(raw, fit, 36)
    gram = kernel[np.ix_(fit, fit)].copy()
    gram.flat[::len(fit) + 1] += strength
    factor = cho_factor(gram)
    coefficient = cho_solve(factor, scores)
    inverse_diagonal = np.diag(cho_solve(factor, np.eye(len(fit))))
    loo = scores - coefficient / inverse_diagonal[:, None]
    # Remove the rationale topic fit to the same painting when generating its features.
    # The rationale basis is fitted on outer-training paintings, and excludes all evaluation rationales.
    testing = kernel[np.ix_(test, fit)] @ coefficient
    output = np.zeros((len(kernel), scores.shape[1]))
    output[fit], output[test] = loo, testing
    return output


def basis(kernel, fit, n_components=55):
    landmarks = np.random.default_rng(71).choice(fit, size=min(320, len(fit)), replace=False)
    eig, axes = eigh(kernel[np.ix_(landmarks, landmarks)], subset_by_index=(len(landmarks) - n_components, len(landmarks) - 1))
    raw = kernel[:, landmarks] @ (axes / eig.clip(1e-6)**.5)
    return (raw - raw[fit].mean(0)) / raw[fit].std(0).clip(.021)


def training_panels(k, n, fit, weak_weight, repeats=6):
    """Include the lightly annotated languages as low-weight training labels."""
    rng = np.random.default_rng(987)
    available = n[fit] >= 5
    active = available.sum(1) >= 3
    fit, available = fit[active], available[active]
    ratios = k[fit] / n[fit].clip(1)
    shown = []
    out_context, out_language, labels, row_weights = [], [], [], []
    for rep in range(repeats):
        reveal = np.where(available, rng.random(available.shape), 2.).argsort(1).argsort(1)
        reveal = reveal < available.sum(1, keepdims=True) // 2
        shown.append(np.where(reveal, ratios.round(6), np.nan))
        weak = (~available) & (n[fit] > 0) & (rng.random(available.shape) < .30)
        context, language = np.nonzero((available & ~reveal) | weak)
        out_context.append(context + rep * len(fit))
        out_language.append(language)
        labels.append(ratios[context, language])
        strength = n[fit[context], language]
        row_weights.append(np.where(strength >= 5, 1., weak_weight * (strength / 4.)**.7 / .30))
    return MaskedPaintings(np.tile(fit, repeats), np.concatenate(shown), np.concatenate(out_context),
                           np.concatenate(out_language), np.concatenate(labels)), np.concatenate(row_weights)


def get_panel(query, rate, n):
    evidence = np.isfinite(query.source)
    p = np.nan_to_num(query.source)
    votes, total = infer_source_counts(query.source)
    available = evidence.sum(1)
    x = p - rate
    mean = (x * evidence).sum(1) / available
    std = np.sqrt((((x - mean[:, None]) * evidence)**2).sum(1) / available)
    max_gap = (p.max(1) - np.where(evidence, p, 1.).min(1))
    low = (evidence & (p < .05)).sum(1) / available
    high = (evidence & (p > .95)).sum(1) / available
    target_present = np.zeros_like(evidence)
    target_present[query.context, query.language] = True
    all_present = evidence | target_present
    reliability = total / (total + 4.)
    weighted = (votes - total * rate) / (total + 4.)
    joint = np.column_stack((
        np.ones(len(evidence)), 3. * mean, 7. * (std - .17), 2. * (max_gap - .45),
        2. * low, 2. * (high - .22), (available - 5.) / 2.,
        4. * mean * (std - .17), 5. * mean * np.abs(mean),
        (total.sum(1) / available - 5.6) * .8,
        4. * (weighted.sum(1) / reliability.sum(1) - mean),
    ))
    languages = (n >= 5).sum(0).clip(1)
    eligible = languages > 45
    offsets = np.column_stack((2.8 * weighted[:, eligible],
                               .6 * (all_present[:, eligible] - .40)))
    return joint, offsets, mean


def features(query, visual, genre, rate, n, mode, topics):
    common, slots, mean = get_panel(query, rate, n)
    image = visual[query.painting]
    gen = genre[query.painting]
    if mode == "panel":
        return np.column_stack([common, slots])
    if mode == "vision":
        return np.column_stack([common, slots, .30 * image, .42 * gen, .55 * image[:, :12] * mean[:, None]])
    language_topics = topics[query.painting]
    return np.column_stack([common, slots, .24 * image, .42 * gen, .95 * language_topics,
                            1.15 * language_topics[:, :14] * mean[:, None]])


def logistic_fit(x, q, weights, ridge, pooled=None):
    y = q.truth
    output = []
    pos = q.context
    if pooled is None:
        combined = x[pos]
        # The population fit captures shared reactions. The per-language fits can depart from it.
        start = logit(np.average(y, weights=weights))
        center = np.zeros(x.shape[1])
        center[0] = start
        output.append(fit_objective(combined, y, weights, center, ridge * 3.))
        pooled = output[0]
    for target in range(q.source.shape[1]):
        rows = np.flatnonzero(q.language == target)
        if len(rows) == 0:
            output.append(pooled)
            continue
        output.append(fit_objective(x[pos[rows]], y[rows], weights[rows], pooled, ridge))
    return np.asarray(output[-q.source.shape[1]:])


def fit_objective(x, y, weights, center, ridge):
    penalty = np.full(x.shape[1], ridge)
    penalty[0] = ridge * .40

    def objective(coef):
        log_odds = x @ (center + coef)
        mismatch = weights * (expit(log_odds) - y)
        loss = weights @ (np.logaddexp(0., log_odds) - y * log_odds)
        return loss + .5 * penalty @ coef**2, x.T @ mismatch + penalty * coef

    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 55, "ftol": 5e-10})
    return center + fit.x


def run_predictions(k, n, fit, q, kernel, explanations, genre):
    test = np.unique(q.painting)
    vision = basis(kernel, fit)
    topics = rationale_projections(explanations, kernel, fit, test)
    sufficient = n[fit] >= 5
    rate = (np.sum(k[fit] * sufficient, axis=0) + 6.) / (np.sum(n[fit] * sufficient, axis=0) + 10.)
    prediction = {}
    for amount in (0., .45):
        t, weights = training_panels(k, n, fit, amount)
        for mode in ("panel", "vision", "rationales"):
            train_x = features(t, vision, genre, rate, n[fit], mode, topics)
            test_x = features(q, vision, genre, rate, n[fit], mode, topics)
            for penalty in (30., 110., 350.):
                beta = logistic_fit(train_x, t, weights, penalty)
                tag = f"Direct {mode} / weak {amount:g} / ridge {penalty:g}"
                prediction[tag] = expit(np.einsum("ij,ij->i", test_x[q.context], beta[q.language]))
    return prediction


def calculate(query, prediction, mapping, keys, width):
    inverted, count = inversion_rate(query, prediction)
    return score_triples(prediction[mapping], *keys, width)[0], inverted * count, count


def main(partitions):
    inputs, k, n, train, paintings, langs, paths, dev, devmap = align_data(
        ANNOTATION, WORK / "st2_dev_inputs.csv", "dev"
    )
    with threadpool_limits(limits=2):
        rationale, genre = rationale_counts(paintings)
        kernel = visual_similarity(Path(".st3-grid/advanced"), paths)
        del paths
        cv_rows, cv_metrics, cv_arrays = [], [], []
        for partition, mask_seed in CV_SEEDS[:partitions]:
            order = np.random.default_rng(partition).permutation(train)
            by_fold, row_parts, key_parts = [], [], []
            cursor = 0
            for fold in range(5):
                held = order[fold::5]
                q = simulate(k, n, held, 3, mask_seed + fold)
                fit = np.setdiff1d(train, held)
                estimates = run_predictions(k, n, fit, q, kernel, rationale, genre)
                rows, src = source_rows(q)
                keys = q.truth[rows], q.positions[rows], src, q.language[rows]
                by_fold.append(estimates)
                row_parts.append(rows + cursor)
                key_parts.append(keys)
                cursor += len(q.language)
                print(f"Training partition {partition}, fold {fold+1}/5", flush=True)
            keys = tuple(np.concatenate(column) for column in zip(*key_parts))
            index = np.concatenate(row_parts)
            out = {label: np.concatenate([p[label] for p in by_fold]) for label in by_fold[0]}
            scores = {label: score_triples(p[index], *keys, len(langs))[0] for label, p in out.items()}
            cv_metrics.append(scores)
            cv_rows.append({"pred_index": index, "truth": keys[0], "painting": keys[1], "source": keys[2], "target": keys[3]})
            cv_arrays.append(out)
        cv_score = pd.DataFrame(cv_metrics)
        ranked = cv_score.mean().sort_values()
        selections = {mode: ranked[ranked.index.str.startswith(f"Direct {mode}")].index[0]
                      for mode in ("panel", "vision", "rationales")}
        print("Training-selected standalone models\n", ranked.head(18).to_string(), flush=True)
        guess = run_predictions(k, n, train, dev, kernel, rationale, genre)
    reference = np.empty(len(dev.language))
    reference[devmap] = read_predictions(REFERENCE, inputs)
    compare = {"Reference": reference, **{mode: guess[label] for mode, label in selections.items()}}
    compare["Selected"] = guess[ranked.index[0]]
    compare["Independent average"] = np.mean([compare[mode] for mode in selections], axis=0)
    keys = (dev.truth[devmap], dev.positions[devmap], langs.get_indexer(inputs.source_language), dev.language[devmap])
    table = pd.DataFrame.from_dict(
        {tag: calculate(dev, p, devmap, keys, len(langs)) for tag, p in compare.items()}, orient="index",
        columns=["dev", "inversions", "pairs"]
    )
    print("Development scores\n", table.to_string(), flush=True)
    table.to_csv(HERE / "direct_dev.csv")
    ranked.to_csv(HERE / "direct_cv.csv")
    np.savez_compressed(HERE / "direct_dev.npz", **compare, **guess)
    for i, (out, info) in enumerate(zip(cv_arrays, cv_rows)):
        np.savez_compressed(HERE / f"direct_cv_{i}.npz", **out, **info)
    write_submission(inputs, compare["Selected"][devmap], HERE / "direct_selected.zip")


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--partitions", type=int, choices=(1, 2), default=2)
    main(args.parse_args().partitions)
