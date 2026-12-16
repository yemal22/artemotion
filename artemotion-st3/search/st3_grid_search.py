"""Tune the ST3 joint logistic model with cached image embeddings.

Requires numpy, pandas, scipy, and threadpoolctl. Example:
    python st3_grid_search.py --annotations artelingo28_train_val.csv \
        --dev-pairs st3_test.csv \
        --clip st3_clip_l_224_global_quadrants.npz \
        --siglip st3_siglip2_so400m_384_global.npz --output results

Selection uses five painting-disjoint folds within training. Only the
original and selected configurations are evaluated on development.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits


POSITIVE = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE = {"anger", "disgust", "fear", "sadness"}
PAIR = ["painting", "language"]


@dataclass(frozen=True)
class Setting:
    landmarks: int = 450
    sampling: str = "random"
    kernel: str = "rbf"
    strength: float = 0.8
    covariance_mix: float = 0.95
    penalty: float = 0.25
    shared_penalty: float = 0.4


BASELINE = Setting()


def load_pairs(annotation_path, dev_path):
    annotations = pd.read_csv(annotation_path, usecols=PAIR + ["emotion", "split", "image_name"])
    votes = annotations.loc[annotations["emotion"].isin(POSITIVE | NEGATIVE)].assign(
        positive=lambda frame: frame["emotion"].isin(POSITIVE)
    )
    targets = votes.groupby(["split"] + PAIR, as_index=False).agg(
        k=("positive", "sum"), n=("positive", "size")
    )
    targets["p_positive"] = targets["k"] / targets["n"]
    train = targets.loc[targets["split"].eq("train") & targets["n"].ge(5)].copy()
    dev = pd.read_csv(dev_path, usecols=PAIR).merge(
        targets.loc[targets["split"].eq("val")], on=PAIR, how="left", validate="one_to_one"
    )
    if train.empty or dev.empty or not dev["n"].ge(5).all():
        raise ValueError("The dev pairs must match the official development annotations.")
    if set(train["painting"]) & set(dev["painting"]):
        raise ValueError("Some paintings are shared by training and development.")

    folds = (
        train[["painting"]].drop_duplicates().sample(frac=1, random_state=42).reset_index(drop=True)
    )
    folds["fold"] = folds.index % 5
    train = train.merge(folds, on="painting", validate="many_to_one")
    paintings = pd.Index(pd.concat([train["painting"], dev["painting"]]).unique()).sort_values()
    languages = pd.Index(sorted(train["language"].unique()))
    paths = annotations[["painting", "image_name"]].drop_duplicates().set_index("painting")
    names = paths.reindex(paintings)["image_name"].str.strip()
    if names.isna().any() or names.duplicated().any():
        raise ValueError("Expected a unique image path for each painting.")
    for frame in (train, dev):
        frame["pid"] = paintings.get_indexer(frame["painting"])
        frame["lid"] = languages.get_indexer(frame["language"])
        if frame["lid"].lt(0).any():
            raise ValueError("Development contains a language absent from training.")
    return train, dev, names.to_numpy(), len(languages)


def load_vectors(path, names, width):
    with np.load(path, allow_pickle=False) as cache:
        if "image_names" in cache and "vectors" in cache:
            cache_names, vectors = cache["image_names"], cache["vectors"]
        else:
            cache_names, vectors = cache["names"], cache["features"]
    index = pd.Index(cache_names.astype(str))
    positions = index.get_indexer(names)
    if (positions < 0).any():
        positions = pd.Index([Path(name).name for name in index]).get_indexer(
            [Path(name).name for name in names]
        )
    if (positions < 0).any():
        raise ValueError(f"{path} lacks {(positions < 0).sum()} required paintings.")
    if len(vectors) != len(index) or vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError(f"{path} contains malformed or non-finite embeddings.")
    if width is not None and vectors.shape[1] != width:
        raise ValueError(f"{path} needs {width} features per image, got {vectors.shape[1]}.")
    return vectors[positions]


def covariance_from_votes(weights, shares):
    observed = weights > 0
    z = logit((shares * 5 * weights + 0.5) / (5 * weights + 1))
    mass = weights.sum(axis=0).clip(1)
    bias = (z * weights).sum(axis=0) / mass
    for _ in range(8):
        base = ((z - bias) * weights).sum(axis=1, keepdims=True) / weights.sum(axis=1, keepdims=True).clip(1)
        bias = ((z - base) * weights).sum(axis=0) / mass
    residual = (z - base - bias) * observed
    mask = observed.astype(float)
    covariance = (residual.T @ residual) / (mask.T @ mask + 40)
    values, vectors = eigh(covariance)
    covariance = (vectors * values.clip(0.02)) @ vectors.T
    return covariance / np.mean(np.diag(covariance))


def diverse_order(similarity, training_ids, count):
    """Greedily pick the painting least similar to its nearest chosen landmark."""
    gram = similarity[np.ix_(training_ids, training_ids)]
    nearest = np.full(len(training_ids), -np.inf)
    available = np.ones(len(training_ids), dtype=bool)
    selected = []
    candidate = np.random.default_rng(197).integers(len(training_ids))
    for _ in range(count):
        selected.append(candidate)
        available[candidate] = False
        nearest = np.maximum(nearest, gram[candidate])
        candidate = np.argmin(np.where(available, nearest, np.inf))
    return training_ids[selected]


@dataclass
class Fold:
    training_ids: np.ndarray
    positions: np.ndarray
    weights: np.ndarray
    shares: np.ndarray
    covariance: np.ndarray
    similarity: np.ndarray
    diverse_landmarks: np.ndarray | None
    held_ids: np.ndarray
    held_languages: np.ndarray


def prepare_fold(features, fit, target, language_count, diverse_count=0):
    ids = np.unique(fit["pid"])
    weights = np.zeros((len(ids), language_count))
    shares = np.zeros_like(weights)
    row = np.searchsorted(ids, fit["pid"])
    language = fit["lid"].to_numpy()
    weights[row, language] = np.minimum(fit["n"], 15) / 5
    shares[row, language] = fit["p_positive"]

    # These blocks use statistics from this fold's training paintings only.
    # A full cosine matrix lets the grid reuse the same calculations.
    similarity = np.zeros((len(features[0]), len(features[0])))
    for block in features:
        x = block.astype(np.float64)
        x -= x[ids].mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
        similarity += (x @ x.T) / len(features)
    landmarks = diverse_order(similarity, ids, min(diverse_count, len(ids))) if diverse_count else None
    return Fold(ids, target.index.to_numpy(), weights, shares,
                covariance_from_votes(weights, shares), similarity, landmarks,
                target["pid"].to_numpy(), target["lid"].to_numpy())


def nystrom(fold, setting):
    count = min(setting.landmarks, len(fold.training_ids))
    if setting.sampling == "random":
        landmarks = np.random.default_rng(197).choice(fold.training_ids, count, replace=False)
    else:
        landmarks = fold.diverse_landmarks[:count]
    similarity = fold.similarity[:, landmarks]
    if setting.kernel == "rbf":
        kernel = np.exp(setting.strength * (similarity - 1))
    elif setting.kernel == "polynomial":
        kernel = ((1 + similarity) / 2) ** setting.strength
    else:
        kernel = similarity

    values, vectors = eigh(kernel[landmarks])
    coordinates = (kernel @ vectors) / np.sqrt(values.clip(1e-5))
    return coordinates - coordinates[fold.training_ids].mean(axis=0)


def fit_predict(fold, setting):
    coordinates = nystrom(fold, setting)
    x = coordinates[fold.training_ids]
    width = x.shape[1]
    languages = fold.weights.shape[1]
    precision = np.linalg.inv(
        (1 - setting.covariance_mix) * np.eye(languages) + setting.covariance_mix * fold.covariance
    )
    positive = fold.weights * fold.shares
    prior = (positive.sum(axis=0) + 0.1) / (fold.weights.sum(axis=0) + 0.2)

    def unpack(parameters):
        return parameters[:width], parameters[width:-languages].reshape(width, languages), parameters[-languages:]

    def objective(parameters):
        shared, local, intercept = unpack(parameters)
        logits = (x @ shared)[:, None] + x @ local + intercept
        residual = fold.weights * expit(logits) - positive
        regularized = local @ precision
        loss = (fold.weights * np.logaddexp(0, logits) - positive * logits).sum()
        loss += 0.5 * setting.shared_penalty * (shared ** 2).sum()
        loss += 0.5 * setting.penalty * (local * regularized).sum()
        gradient = np.r_[
            x.T @ residual.sum(axis=1) + setting.shared_penalty * shared,
            (x.T @ residual + setting.penalty * regularized).ravel(),
            residual.sum(axis=0),
        ]
        return loss, gradient

    start = np.r_[np.zeros(width * (languages + 1)), logit(prior)]
    model = minimize(objective, start, jac=True, method="L-BFGS-B",
                     options={"maxiter": 90, "ftol": 3e-9})
    if not model.success and model.status != 1:
        raise RuntimeError(model.message)
    shared, local, intercept = unpack(model.x)
    target = coordinates[fold.held_ids]
    logits = (target @ shared)[:, None] + target @ local + intercept
    return expit(logits[np.arange(len(target)), fold.held_languages])


class Scorer:
    """The original notebook's per-painting contrast and language-macro loss."""

    def __init__(self, target):
        self.paintings = target["pid"].to_numpy()
        self.languages = target["lid"].to_numpy()
        self.n = target["n"].to_numpy()
        self.k = target["k"].to_numpy()
        self.gold = target["p_positive"].to_numpy()
        self.paint_counts = np.bincount(self.paintings)
        self.lang_counts = np.bincount(self.languages)
        self.gold_delta = self._center(self.gold)
        self.gold_ss = np.bincount(self.paintings, weights=self.gold_delta ** 2)
        self.scored = (self.paint_counts >= 3) & (self.gold_ss > 1e-24)

    def _center(self, values):
        means = np.bincount(self.paintings, weights=values) / self.paint_counts.clip(1)
        return values - means[self.paintings]

    def score(self, probabilities):
        delta = self._center(probabilities)
        ss = np.bincount(self.paintings, weights=delta ** 2)
        cross = np.bincount(self.paintings, weights=delta * self.gold_delta)
        divisor = np.sqrt(ss * self.gold_ss)
        correlation = np.divide(
            cross, divisor, out=np.zeros_like(cross), where=(ss > 1e-24) & self.scored
        )
        p = probabilities.clip(0.01, 0.99)
        loss = -(self.k * np.log2(p) + (self.n - self.k) * np.log2(1 - p)) / self.n
        per_language = np.bincount(self.languages, weights=loss) / self.lang_counts.clip(1)
        return float(correlation[self.scored].mean()), float(per_language[self.lang_counts >= 20].mean())


def evaluate_grid(train, folds, settings, workers):
    scorer = Scorer(train)

    def evaluate(setting):
        out_of_fold = np.full(len(train), np.nan)
        for fold in folds:
            out_of_fold[fold.positions] = fit_predict(fold, setting)
        if not np.isfinite(out_of_fold).all():
            raise RuntimeError("Missing out-of-fold predictions.")
        return setting, scorer.score(out_of_fold)

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for setting, metrics in pool.map(evaluate, settings):
            print(f"{setting} → CV contrast {metrics[0]:.6f}, log loss {metrics[1]:.6f}", flush=True)
            results.append((setting, metrics))
    return results


def write_results(path, results):
    data = [dict(asdict(setting), contrast=contrast, macro_log_loss_bits=loss)
            for setting, (contrast, loss) in results]
    pd.DataFrame(data).to_csv(path, index=False, float_format="%.9f")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--dev-pairs", required=True, type=Path)
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--siglip", required=True, type=Path)
    parser.add_argument("--output", default=Path("st3_grid_results"), type=Path)
    parser.add_argument("--workers", default=3, type=int)
    parser.add_argument("--proxy", action="store_true",
                        help="Allow older encoders for testing. Saved scores are stamped as proxy results.")
    parser.add_argument("--quick", action="store_true", help="Test a smaller grid.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "proxy_" if args.proxy else ""
    train, dev, names, language_count = load_pairs(args.annotations, args.dev_pairs)
    widths = (None, None) if args.proxy else (3840, 1152)
    features = [load_vectors(path, names, width) for path, width in zip((args.clip, args.siglip), widths)]
    print(f"{'PROXY' if args.proxy else 'SPATIAL CLIP-L + SIGLIP2'} | "
          f"{len(train)} training pairs, {len(dev)} dev pairs, "
          f"{len(names)} paintings, embeddings {[x.shape[1] for x in features]}", flush=True)
    counts = (225, 450) if args.quick else (225, 450, 675)
    kernels = (("rbf", 0.8), ("polynomial", 2)) if args.quick else (
        ("linear", 1), ("rbf", 0.35), ("rbf", 0.8), ("rbf", 1.6), ("polynomial", 2), ("polynomial", 3)
    )
    grid = [
        replace(BASELINE, landmarks=count, sampling=sampling, kernel=kernel, strength=strength)
        for count, sampling, (kernel, strength) in product(counts, ("random", "diverse"), kernels)
    ]
    grid.remove(BASELINE)
    key = lambda result: (-result[1][0], result[1][1])
    with threadpool_limits(limits=1):
        folds = [
            prepare_fold(features, train.loc[train["fold"].ne(i)], train.loc[train["fold"].eq(i)],
                         language_count, max(counts))
            for i in range(5)
        ]
        cv = evaluate_grid(train, folds, [BASELINE, *grid], args.workers)
        write_results(args.output / f"{prefix}cv_grid.csv", sorted(cv, key=key))
        if not args.quick:
            contenders = [setting for setting, _ in sorted(cv, key=key)[:2]]
            refinement = [
                replace(setting, covariance_mix=mix, penalty=penalty)
                for setting, (mix, penalty) in product(
                    contenders, ((0.70, 0.25), (0.95, 0.125), (0.95, 0.5))
                )
            ]
            cv.extend(evaluate_grid(train, folds, refinement, args.workers))
        cv.sort(key=key)
        write_results(args.output / f"{prefix}cv_grid.csv", cv)
        best = cv[0][0]
        scorer = Scorer(dev)
        fold = prepare_fold(features, train, dev, language_count, best.landmarks if best.sampling == "diverse" else 0)
        dev_results = [(setting, scorer.score(fit_predict(fold, setting)))
                       for setting in dict.fromkeys([BASELINE, best])]
    write_results(args.output / f"{prefix}dev_comparison.csv", dev_results)
    print(f"Selected on CV: {best}", flush=True)
    for setting, metrics in dev_results:
        print(f"DEV {'original' if setting == BASELINE else 'selected'}: "
              f"contrast {metrics[0]:.6f}, log loss {metrics[1]:.6f}", flush=True)


if __name__ == "__main__":
    main()
