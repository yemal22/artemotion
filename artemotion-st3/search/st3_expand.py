"""Compare encoder fusion and contrast-aware heads for ArtEmotion ST3."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from st3_grid_search import (
    Fold, Scorer, Setting, covariance_from_votes, fit_predict, load_pairs, load_vectors, nystrom,
)


@dataclass(frozen=True)
class Variant:
    name: str
    dino_weight: float = 0.0
    clip_weight: float = 0.5
    gamma: float = 1.6
    landmarks: int = 675
    contrast_weight: float = 0.0
    ridge_mix: float = 0.0


CONTROL = Variant("Previous best")
GRID = [
    CONTROL,
    *[Variant("DINOv2 fusion", dino_weight=dino, clip_weight=clip, gamma=gamma)
      for dino, clip, gamma in [(0.15, 0.50, 1.6), (0.30, 0.50, 1.6), (0.50, 0.50, 1.6),
                                (0.30, 0.70, 1.6), (0.30, 0.30, 1.6), (0.30, 0.50, 0.8)]],
    *[Variant("Contrast-aware logistic", dino_weight=dino, contrast_weight=alpha)
      for dino, alpha in product((0.0, 0.30), (0.03, 0.10, 0.25))],
    *[Variant("Standardized contrast ridge", dino_weight=dino, ridge_mix=mix)
      for dino, mix in product((0.0, 0.30), (0.10, 0.25, 0.50))],
]


def prepare(features, fit, target, language_count):
    ids = np.unique(fit["pid"])
    labels = np.zeros((len(ids), language_count))
    weights = np.zeros_like(labels)
    coords = (np.searchsorted(ids, fit["pid"]), fit["lid"].to_numpy())
    labels[coords] = fit["p_positive"]
    weights[coords] = np.minimum(fit["n"], 15) / 5
    geometry = []
    for block in features:
        x = block.astype(np.float64)
        x -= x[ids].mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
        geometry.append(x @ x.T)
    context = Fold(ids, target.index.to_numpy(), weights, labels,
                   covariance_from_votes(weights, labels), None, None,
                   target["pid"].to_numpy(), target["lid"].to_numpy())
    return context, geometry


def contrast_arrays(shares, observed):
    counts = observed.sum(axis=1, keepdims=True).clip(1)
    centered = (shares - (shares * observed).sum(axis=1, keepdims=True) / counts) * observed
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    eligible = (counts[:, 0] >= 3) & (norm[:, 0] > 1e-12)
    return eligible, np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 1e-12)


def train_model(fold, setting, contrast_weight=0.0, ridge_mix=0.0):
    proj = nystrom(fold, setting)
    x = proj[fold.training_ids]
    dims, languages = x.shape[1], fold.weights.shape[1]
    precision = np.linalg.inv(
        (1 - setting.covariance_mix) * np.eye(languages) + setting.covariance_mix * fold.covariance
    )
    observed = fold.weights > 0
    positive = fold.weights * fold.shares
    prior = (positive.sum(axis=0) + 0.1) / (fold.weights.sum(axis=0) + 0.2)
    eligible, normalized_gold = contrast_arrays(fold.shares, observed)
    y = normalized_gold[eligible]
    mask = observed[eligible]
    counts = mask.sum(axis=1, keepdims=True)
    contrast_scale = contrast_weight * fold.weights.sum() / max(1, len(y))

    def unpack(flat):
        return flat[:dims], flat[dims:-languages].reshape(dims, languages), flat[-languages:]

    def objective(flat, scale):
        shared, local, bias = unpack(flat)
        logits = (x @ shared)[:, None] + x @ local + bias
        p = expit(logits)
        residual = fold.weights * p - positive
        regularized = local @ precision
        loss = (fold.weights * np.logaddexp(0, logits) - positive * logits).sum()
        loss += 0.5 * setting.shared_penalty * (shared ** 2).sum()
        loss += 0.5 * setting.penalty * (local * regularized).sum()
        if scale:
            predicted = p[eligible]
            centered = (predicted - (predicted * mask).sum(axis=1, keepdims=True) / counts) * mask
            norm_sq = (centered ** 2).sum(axis=1, keepdims=True) + 1e-6
            norm = np.sqrt(norm_sq)
            correlation = (centered * y).sum(axis=1, keepdims=True) / norm
            derivative = (y / norm - correlation * centered / norm_sq) * mask
            loss -= scale * correlation.sum()
            residual[eligible] -= scale * derivative * predicted * (1 - predicted)
        gradient = np.r_[
            x.T @ residual.sum(axis=1) + setting.shared_penalty * shared,
            (x.T @ residual + setting.penalty * regularized).ravel(),
            residual.sum(axis=0),
        ]
        return loss, gradient

    start = np.r_[np.zeros(dims * (languages + 1)), logit(prior)]
    # Warm-start the Pearson objective from the ordinary joint logistic fit.
    original = minimize(objective, start, args=(0.,), jac=True, method="L-BFGS-B",
                        options={"maxiter": 90, "ftol": 3e-9})
    if contrast_scale:
        result = minimize(objective, original.x, args=(contrast_scale,), jac=True,
                          method="L-BFGS-B", options={"maxiter": 90, "ftol": 3e-9})
    else:
        result = original
    shared, local, bias = unpack(result.x)
    xtest = proj[fold.held_ids]
    logits = (xtest @ shared)[:, None] + xtest @ local + bias
    if ridge_mix:
        # This head learns each language's position relative to other votes
        # on the same training painting. Train-only intercepts handle priors.
        standardized = normalized_gold * np.sqrt(observed.sum(axis=1, keepdims=True))
        for language in np.unique(fold.held_languages):
            take = observed[:, language] & eligible
            if take.sum() < 20:
                continue
            xin = x[take]
            mean = xin.mean(axis=0)
            xin = xin - mean
            target = standardized[take, language]
            center = target.mean()
            gram = xin.T @ xin
            gram.flat[::dims + 1] += 1.0
            coeff = cho_solve(cho_factor(gram), xin.T @ (target - center))
            logits[:, language] += ridge_mix * (center + (xtest - mean) @ coeff)
    p = expit(logits[np.arange(len(xtest)), fold.held_languages])
    if not np.isfinite(p).all():
        raise RuntimeError("The trained model returned non-finite probabilities.")
    return p


def predict(context, geometry, variant):
    clip, siglip, dino = geometry
    text_aligned = variant.clip_weight * clip + (1 - variant.clip_weight) * siglip
    fold = replace(context, similarity=(1 - variant.dino_weight) * text_aligned + variant.dino_weight * dino)
    setting = Setting(landmarks=variant.landmarks, strength=variant.gamma)
    if variant.contrast_weight or variant.ridge_mix:
        return train_model(fold, setting, variant.contrast_weight, variant.ridge_mix)
    return fit_predict(fold, setting)


def name(v):
    return (f"{v.name} | DINO={v.dino_weight:g}, CLIP share={v.clip_weight:g}, "
            f"gamma={v.gamma:g}, contrast={v.contrast_weight:g}, ridge={v.ridge_mix:g}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--dev-pairs", required=True)
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--siglip", required=True, type=Path)
    parser.add_argument("--dino", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--proxy-quick", action="store_true",
                        help="Smoke test only with older cached representations.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    train, dev, names, n_languages = load_pairs(args.annotations, args.dev_pairs)
    widths = (None, None, None) if args.proxy_quick else (3840, 1152, 1536)
    features = [load_vectors(path, names, width)
                for path, width in zip((args.clip, args.siglip, args.dino), widths)]
    settings = GRID if not args.proxy_quick else [CONTROL, GRID[2], GRID[8], GRID[14]]
    scorer = Scorer(train)
    dev_scorer = Scorer(dev)

    with threadpool_limits(limits=1):
        folds = [prepare(features, train.loc[train.fold.ne(i)], train.loc[train.fold.eq(i)], n_languages)
                 for i in range(5)]

        def cross_validate(variant):
            oof = np.full(len(train), np.nan)
            for context, geometry in folds:
                oof[context.positions] = predict(context, geometry, variant)
            assert np.isfinite(oof).all()
            contrast, loss = scorer.score(oof)
            print(f"{name(variant)} | CV {contrast:.6f} | log loss {loss:.6f}", flush=True)
            return variant, contrast, loss

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cv = sorted(pool.map(cross_validate, settings), key=lambda row: (-row[1], row[2]))
        pd.DataFrame([(name(v), c, ll) for v, c, ll in cv],
                     columns=["model", "contrast", "macro_log_loss_bits"]).to_csv(args.output / "cv.csv", index=False)

        best = cv[0][0]
        context, geometry = prepare(features, train, dev, n_languages)
        rows = []
        for variant in dict.fromkeys([CONTROL, best]):
            p = predict(context, geometry, variant)
            c, ll = dev_scorer.score(p)
            rows.append((name(variant), c, ll))
            print(f"{name(variant)} | DEV {c:.6f} | log loss {ll:.6f}", flush=True)
            if variant == best and not args.proxy_quick:
                pairs = dev[["painting", "language"]].assign(p_positive=p)
                assert len(pairs) == 849 and not pairs.duplicated(["painting", "language"]).any()
                assert pairs["p_positive"].between(0, 1).all()
                with ZipFile(args.output / "ST3_Expansion_Development.zip", "w", compression=ZIP_DEFLATED) as result:
                    result.writestr("predictions.csv", pairs.to_csv(index=False, float_format="%.10f"))
        pd.DataFrame(rows, columns=["model", "contrast", "macro_log_loss_bits"]).to_csv(
            args.output / "dev.csv", index=False
        )


if __name__ == "__main__":
    main()
