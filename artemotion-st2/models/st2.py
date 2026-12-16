from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

POSITIVE = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE = {"anger", "disgust", "fear", "sadness"}
TRIPLE = ["painting", "source_language", "target_language"]


@dataclass
class MaskedPaintings:
    painting: np.ndarray
    source: np.ndarray
    context: np.ndarray
    language: np.ndarray
    truth: np.ndarray | None
    trial: np.ndarray | None = None

    @property
    def positions(self):
        return self.painting[self.context]


def align_data(annotation_file, input_file, phase):
    annotation = pd.read_csv(annotation_file, usecols=["painting", "language", "split", "emotion", "image_name"])
    annotation["language"] = annotation.language.replace(
        {"arabic": "Arabic", "chinese": "Chinese", "english": "English"}
    )
    valid = annotation.loc[annotation.emotion.isin(POSITIVE | NEGATIVE)].assign(
        positive=lambda a: a.emotion.isin(POSITIVE)
    )
    votes = valid.groupby(["split", "painting", "language"], as_index=False).agg(
        k=("positive", "sum"), n=("positive", "size")
    )
    inputs = pd.read_csv(input_file)
    required = TRIPLE + ["source_p_positive"]
    if inputs.empty or inputs[required].isna().any().any() or inputs.duplicated(TRIPLE).any():
        raise ValueError("The ST2 file must contain unique, complete triples.")
    if not inputs.source_p_positive.between(0, 1).all():
        raise ValueError("A revealed proportion is outside [0, 1].")
    train = votes[votes.split.eq("train")].copy()
    if set(train.painting).intersection(inputs.painting):
        raise ValueError("Training and target paintings overlap.")
    paintings = pd.Index(sorted(set(train.painting) | set(inputs.painting)))
    languages = pd.Index(sorted(set(train.language) | set(inputs.source_language) | set(inputs.target_language)))
    k = np.zeros((len(paintings), len(languages)))
    n = np.zeros_like(k)
    ix = (paintings.get_indexer(train.painting), languages.get_indexer(train.language))
    k[ix], n[ix] = train.k, train.n

    revealed = inputs[["painting", "source_language", "source_p_positive"]].drop_duplicates()
    if revealed.duplicated(["painting", "source_language"]).any():
        raise ValueError("The official rows disagree on one revealed distribution.")
    targets = inputs[["painting", "target_language"]].drop_duplicates().reset_index(drop=True)
    hidden = targets.rename(columns={"target_language": "source_language"})
    if not hidden.merge(revealed, on=["painting", "source_language"]).empty:
        raise ValueError("A hidden language appears among the revealed sources.")
    contexts = pd.Index(inputs.painting.drop_duplicates())
    source = np.full((len(contexts), len(languages)), np.nan)
    source[contexts.get_indexer(revealed.painting), languages.get_indexer(revealed.source_language)] = revealed.source_p_positive
    if phase == "dev":
        gold = votes.loc[votes.split.eq("val")].rename(columns={"language": "target_language"})
        labels = targets.merge(gold[["painting", "target_language", "k", "n"]],
                               on=["painting", "target_language"], how="left", validate="one_to_one")
        if not labels.n.ge(5).all():
            raise ValueError("Dev targets do not match the released eligible annotations.")
        truth = labels.k.to_numpy() / labels.n.to_numpy()
    else:
        truth = None
    query = MaskedPaintings(paintings.get_indexer(contexts), source,
                           contexts.get_indexer(targets.painting), languages.get_indexer(targets.target_language), truth)
    target_keys = pd.MultiIndex.from_frame(targets)
    row_index = target_keys.get_indexer(pd.MultiIndex.from_frame(inputs[["painting", "target_language"]]))
    if (row_index < 0).any():
        raise ValueError("A submission row could not be aligned to its target.")
    valid_train = np.flatnonzero((n >= 5).any(axis=1))
    paths = annotation[["painting", "image_name"]].drop_duplicates("painting").set_index("painting").image_name
    return inputs, k, n, valid_train, paintings, languages, paths.reindex(paintings), query, row_index


def simulate(k, n, painting_ids, repeats, seed):
    rng = np.random.default_rng(seed)
    pids, revealed, rows, labels, target, trials = [], [], [], [], [], []
    for repeat in range(repeats):
        for pid in painting_ids:
            available = np.flatnonzero(n[pid] >= 5)
            if len(available) < 3:
                continue
            order = rng.permutation(available)
            a, b = np.split(order, [len(order) // 2])
            known = np.full(n.shape[1], np.nan)
            known[a] = np.round(k[pid, a] / n[pid, a], 6)
            rows.extend([len(pids)] * len(b))
            labels.extend(b)
            target.extend(k[pid, b] / n[pid, b])
            trials.extend([repeat] * len(b))
            pids.append(pid)
            revealed.append(known)
    return MaskedPaintings(np.asarray(pids), np.asarray(revealed), np.asarray(rows), np.asarray(labels),
                           np.asarray(target), np.asarray(trials))


def source_rows(query):
    target, observed_language = np.nonzero(np.isfinite(query.source[query.context]))
    return target, observed_language


def bit_loss(probabilities, truth):
    p = np.clip(probabilities, 0.01, 0.99)
    return -(truth * np.log2(p) + (1 - truth) * np.log2(1 - p))


def score_triples(prediction, truth, painting, source, target, language_count):
    losses = bit_loss(prediction, truth)
    pair = target * language_count + source
    counts = np.bincount(pair, minlength=language_count**2).reshape(language_count, language_count)
    total = np.bincount(pair, weights=losses, minlength=language_count**2).reshape(counts.shape)
    partners = (counts > 0).sum(axis=1)
    painting_counts = np.bincount(np.unique(target.astype(np.int64) * (int(max(painting)) + 1) + painting)
                                 // (int(max(painting)) + 1), minlength=language_count)
    by_language = (total / counts.clip(1)).sum(axis=1) / partners.clip(1)
    ranked = (partners >= 5) & (painting_counts >= 3)
    if not ranked.any():
        raise ValueError("There are no target languages with enough evaluation data.")
    return float(by_language[ranked].mean()), by_language, ranked


def score(query, prediction):
    row, src = source_rows(query)
    return score_triples(prediction[row], query.truth[row], query.positions[row],
                         src, query.language[row], query.source.shape[1])[0]


def prior(k, n, ids):
    valid = n[ids] >= 5
    success = (k[ids] * valid).sum(axis=0)
    total = (n[ids] * valid).sum(axis=0)
    pooled = success.sum() / total.sum()
    return np.divide(success, total, out=np.full_like(success, pooled), where=total > 0)


def infer_source_counts(values):
    """The released CSV gives fractions rather than the source vote count."""
    p = np.nan_to_num(values)
    n = np.full(p.shape, 5.0)
    unresolved = np.isfinite(values)
    for count in range(5, 12):
        exact = unresolved & (np.abs(p * count - np.rint(p * count)) < 6e-6)
        n[exact] = count
        unresolved &= ~exact
    n[~np.isfinite(values)] = 0
    return n * p, n


class Translation:
    def __init__(self, k, n, ids):
        self.mu = prior(k, n, ids)
        # Reduced weights allow less commonly annotated training pairs to inform bias.
        weight = np.where(n[ids] >= 5, 1.0, 0.40)
        nn, kk = n[ids] * weight, k[ids] * weight
        bias = logit(self.mu.clip(.03, .97))
        locations = np.zeros(len(ids))
        for _ in range(18):
            p = expit(locations[:, None] + bias)
            locations += ((kk - nn * p).sum(1) - 0.65 * locations) / ((nn * p * (1-p)).sum(1) + 0.65)
            p = expit(locations[:, None] + bias)
            bias += ((kk - nn * p).sum(0) - 3.0 * bias) / ((nn * p * (1-p)).sum(0) + 3.0)
        self.bias = bias
        self.locations = locations
        self.width = max(float(np.std(locations)) * 1.10, .30)
        actual = k[ids] / n[ids].clip(1)
        eligible = (n[ids] >= 5).astype(float)
        z = (actual - self.mu) * eligible
        observations = eligible.T @ eligible
        covariance = (z.T @ z) / (observations + 35)
        eigen, vec = np.linalg.eigh(covariance)
        self.covariance = (vec * eigen.clip(.009)) @ vec.T
        self.pair_count = observations
        self.nodes, quadrature = hermgauss(24)
        self.log_weight = np.log(quadrature) - 0.5 * np.log(np.pi)

    def posterior(self, query, visual=None, width_multiplier=1.0):
        k, n = infer_source_counts(query.source)
        offsets = self.nodes * np.sqrt(2) * self.width * width_multiplier
        if visual is not None:
            offsets = offsets[None, :] + visual[query.painting, None]
        else:
            offsets = np.broadcast_to(offsets, (len(query.painting), len(offsets)))
        logits = self.bias[None, None, :] + offsets[:, :, None]
        log_likelihood = np.einsum("cl,chl->ch", k, logits)
        log_likelihood -= np.einsum("cl,chl->ch", n, np.logaddexp(0, logits))
        mass = log_likelihood + self.log_weight
        mass = np.exp(mass - logsumexp(mass, axis=1, keepdims=True))
        return np.einsum("ch,chl->cl", mass, expit(logits))[query.context, query.language]

    def conditional(self, query, ridge=.025):
        answers = np.empty_like(query.source)
        for i, seen in enumerate(query.source):
            src = np.flatnonzero(np.isfinite(seen))
            css = self.covariance[np.ix_(src, src)] + ridge * np.eye(len(src))
            coefficient = np.linalg.solve(css, seen[src] - self.mu[src])
            answers[i] = self.mu + self.covariance[:, src] @ coefficient
        return np.clip(answers[query.context, query.language], .025, .975)


def visual_similarity(feature_folder, image_names):
    names = image_names
    blocks = []
    candidates = (
        ("clip_features.npz",),
        ("frontier/siglip_features.npz", "siglip_features.npz"),
        ("frontier/dino_features.npz", "dino_features.npz"),
        ("frontier/clipl_small_features.npz", "clipl_small_features.npz"),
    )
    if feature_folder is None:
        return None
    for locations in candidates:
        path = next((feature_folder / name for name in locations if (feature_folder / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing the frozen image features: {locations[0]}")
        with np.load(path, allow_pickle=False) as archive:
            rows = pd.Index(archive["names"].astype(str)).get_indexer(names.fillna(""))
            if (rows < 0).any():
                raise ValueError("Some paintings lack frozen image features.")
            x = archive["features"][rows].astype(float)
        x -= x.mean(0)
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
        blocks.append(x)
    return np.exp(0.7 * (sum(x @ x.T for x in blocks) / len(blocks) - 1.0))


def visual_offset(kernel, ids, estimator, ridge=5.0):
    gram = kernel[np.ix_(ids, ids)].copy()
    gram.flat[::len(ids) + 1] += ridge
    return kernel[:, ids] @ cho_solve(cho_factor(gram), estimator.locations)


def supervised_features(estimator, query, bayes, conditional):
    src = query.source
    revealed = np.isfinite(src)
    raw = np.nan_to_num(src)
    count = revealed.sum(1)
    adjusted = (raw - estimator.mu) * revealed
    p_mean = raw.sum(1) / count
    p_std = np.sqrt((((raw - p_mean[:, None]) * revealed) ** 2).sum(1) / count)
    z = (logit((raw * 5 + .5) / 6) - estimator.bias) * revealed
    cube = np.column_stack((
        p_mean, p_std, count, adjusted.sum(1) / count, z.sum(1) / count,
        np.where(revealed, src, 1.0).min(1), raw.max(1),
        ((raw == 0) & revealed).sum(1) / count,
        ((raw == 1) & revealed).sum(1) / count,
    ))
    per_target = np.column_stack((estimator.mu[query.language], estimator.bias[query.language], bayes, conditional))
    return np.column_stack((cube[query.context], per_target, query.language,
                            np.where(revealed[query.context], src[query.context] - .5, 0.0),
                            revealed[query.context])).astype(np.float32)


def fit_masked_boost(x, truth, n_lang, lang):
    weights = np.bincount(lang, minlength=n_lang).clip(1)
    weights = (np.median(weights) / weights[lang]).clip(.35, 4) ** .45
    x = np.vstack((x, x))
    w = np.r_[truth * weights, (1 - truth) * weights]
    y = np.r_[np.ones(len(truth)), np.zeros(len(truth))]
    use = w > 0
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, min_samples_leaf=65, learning_rate=.06,
        l2_regularization=12., early_stopping=False, random_state=641,
        categorical_features=[13],
    )
    return model.fit(x[use], y[use], sample_weight=w[use])


def candidates(k, n, ids, query, kernel, with_boost=True):
    estimator = Translation(k, n, ids)
    visible = query.source[query.context]
    pooled = np.nansum(visible, axis=1) / np.isfinite(visible).sum(1)
    bayes = estimator.posterior(query)
    conditional = estimator.conditional(query)
    predictions = {
        "Pooled": .70 * pooled + .30 * estimator.mu[query.language],
        "Bayes": bayes,
        "Conditional": conditional,
        "Bayes+conditional": .65 * bayes + .35 * conditional,
    }
    if kernel is not None:
        visual = visual_offset(kernel, ids, estimator)
        image_bayes = estimator.posterior(query, visual, width_multiplier=.90)
        predictions.update({
            "Vision Bayes": image_bayes,
            "Vision Bayes+conditional": .65 * image_bayes + .35 * conditional,
        })
    if with_boost:
        held_train = simulate(k, n, ids, repeats=7, seed=2183)
        train_bayes = estimator.posterior(held_train)
        train_conditional = estimator.conditional(held_train)
        x = supervised_features(estimator, held_train, train_bayes, train_conditional)
        x_test = supervised_features(estimator, query, bayes, conditional)
        model = fit_masked_boost(x, held_train.truth, k.shape[1], held_train.language)
        boost = model.predict_proba(x_test)[:, 1]
        predictions["Masked boosting"] = boost
        predictions["Boost+Bayes"] = .55 * boost + .45 * bayes
        if kernel is not None:
            predictions["Boost+Vision Bayes"] = .55 * boost + .45 * image_bayes
    return predictions


def write_submission(inputs, probabilities, output):
    if probabilities.shape != (len(inputs),) or not np.isfinite(probabilities).all():
        raise ValueError("Expected a finite probability for every official triple.")
    table = inputs[TRIPLE].assign(p_positive=probabilities)
    if table.duplicated(TRIPLE).any() or not table.p_positive.between(0, 1).all():
        raise ValueError("Invalid submission keys or probabilities.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        temp_zip = Path(temp) / output.name
        with ZipFile(temp_zip, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("predictions.csv", table.to_csv(index=False, float_format="%.12f"))
        temp_zip.replace(output)
