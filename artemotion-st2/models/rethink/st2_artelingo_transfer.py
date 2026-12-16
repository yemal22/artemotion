"""Use original ArtELingo population reactions to pretrain representations for ST2."""

from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit, logit, softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from refine import GradedTranslation, image_residual
from st2 import NEGATIVE, POSITIVE, align_data, bit_loss, score_triples, simulate, source_rows, visual_offset, visual_similarity, write_submission
from st2_direct import basis, features, logistic_fit, training_panels
from st2_disagreement_calibration import official_weights


WORK = Path(".st2-work")
HERE = WORK / "rethink"
ANNOTATION = Path(".st3-grid/annotations.csv")
EXTERNAL = HERE / "artelingo_release_lite.csv"
EMOTIONS = sorted(POSITIVE) + sorted(NEGATIVE) + ["something else"]
LANGUAGES = ["english", "arabic", "chinese"]


def normalize(raw, keep_numbers=False):
    plain = unicodedata.normalize("NFKD", unquote(str(raw))).casefold()
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+" if keep_numbers else r"[^\W\d_]+", plain))


def artwork_key(name):
    artist, _, title = str(name).partition("_")
    return normalize(artist), normalize(title)


def reject_paintings(paintings, official_names):
    keys = set(map(artwork_key, official_names))
    groups = {}
    for artist, title in keys:
        groups.setdefault(artist, set()).add(title)
    distinctive_titles = {title for _, title in keys if len(title) >= 21 and len(title.split()) >= 4}
    result = {}
    reasons = {"canonical or title match": 0, "near alias": 0}
    for name in paintings:
        artist, title = artwork_key(name)
        hold = groups.get(artist, ())
        if title in hold or title in distinctive_titles:
            reasons["canonical or title match"] += 1
            continue
        if any(min(len(title), len(other)) >= 10 and
               SequenceMatcher(None, title, other).ratio() >= .84 for other in hold):
            reasons["near alias"] += 1
            continue
        if artist and title:
            result[name] = (artist, title)
    if not set(result.values()).isdisjoint(keys):
        raise ValueError("An official artwork remains in the external corpus.")
    print("Excluded independent-corpus artworks:", reasons, flush=True)
    return result


def external_panels(official_names, source):
    reactions = pd.read_csv(source, usecols=["painting", "language", "emotion", "art_style"])
    use = reactions.language.isin(LANGUAGES) & reactions.emotion.isin(EMOTIONS) & reactions.painting.notna()
    reactions = reactions.loc[use]
    good = reject_paintings(reactions.painting.unique(), official_names)
    reactions = reactions.loc[reactions.painting.isin(good)]
    styles = (reactions.groupby(["painting", "art_style"], observed=True).size()
              .sort_values(ascending=False).reset_index().drop_duplicates("painting").set_index("painting").art_style)
    names = pd.Index(sorted(good))
    shape = (len(names), len(LANGUAGES), len(EMOTIONS))
    counts = np.zeros(shape, dtype=np.float32)
    table = reactions.groupby(["painting", "language", "emotion"], observed=True).size().reset_index(name="count")
    i = names.get_indexer(table.painting)
    j = pd.Index(LANGUAGES).get_indexer(table.language)
    k = pd.Index(EMOTIONS).get_indexer(table.emotion)
    counts[i, j, k] = table["count"]
    assert int(counts.sum()) == len(reactions)
    metadata = pd.DataFrame([good[item] for item in names], columns=["artist", "title"], index=names)
    metadata["style"] = styles.reindex(names).fillna("").map(normalize)
    metadata["year"] = [int(match.group()) // 25 * 25 if match else 0
                        for match in (re.search(r"(?<!\d)(?:1[0-9]|20)[0-9]{2}(?!\d)", str(name)) for name in names)]
    print(f"External data after overlap filtering: {len(names):,} artworks and {len(reactions):,} reactions", flush=True)
    print("Numbers with 5+ external votes in each language:", dict(zip(LANGUAGES, (counts.sum(-1) >= 5).sum(0))), flush=True)
    return metadata, counts


def metadata_for_official(paintings, paths):
    meta = pd.DataFrame([artwork_key(painting) for painting in paintings],
                        index=paintings, columns=["artist", "title"])
    meta["style"] = paths.str.split("/").str[0].map(normalize)
    meta["year"] = [int(match.group()) // 25 * 25 if match else 0
                    for match in (re.search(r"(?<!\d)(?:1[0-9]|20)[0-9]{2}(?!\d)", str(name)) for name in paintings)]
    return meta


def panel_targets(counts):
    totals = counts.sum(-1)
    average = (counts.sum(0) + 10.) / (totals.sum(0)[:, None] + 10. * len(EMOTIONS))
    smooth = (counts + 2.5 * average) / (totals[..., None] + 2.5)
    pos = counts[..., :4].sum(-1)
    scored = counts[..., :8].sum(-1)
    p0 = (average[:, :4].sum(1) / average[:, :8].sum(1))
    positive = (pos + 3 * p0) / (scored + 3.)
    logodds = logit(positive)
    common = logodds.mean(1)
    contrast = logodds - common[:, None]
    i, j = np.tril_indices(len(LANGUAGES), -1)
    disagreements = (contrast[:, i] - contrast[:, j]) ** 2
    weak = (totals < 5).sum(1).astype(float) / 3
    return np.column_stack((logit(smooth.reshape(len(counts), -1).clip(.001, .999)),
                            common, contrast, disagreements, weak)), totals


def pretrain_representation(meta, counts, test):
    raw, totals = panel_targets(counts)
    order = np.random.default_rng(930).permutation(len(meta))
    audit = order[:5500]
    fit = order[5500:]

    def text_encoder(analyzer, ngrams, min_document):
        return TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=min_document,
                               max_features=34000, sublinear_tf=True, dtype=np.float32)

    def items(data):
        return [{f"artist:{a}": 1.3, f"style:{s}": .7, f"period:{y}": .65,
                 f"style-period:{s}:{y}": .55, f"artist-style:{a}:{s}": .70}
                for a, s, y in data[["artist", "style", "year"]].itertuples(index=False, name=None)]

    names = (text_encoder("word", (1, 2), 4), text_encoder("char_wb", (3, 5), 9))
    encoder = DictVectorizer(dtype=np.float32)
    enc_meta = encoder.fit_transform(items(meta.iloc[fit])).tocsr()
    tr = [block.fit_transform(meta.iloc[fit].title) for block in names]
    va = [block.transform(meta.iloc[audit].title) for block in names]
    te = [block.transform(test.title) for block in names]
    matrices = (
        sparse.hstack([*tr, enc_meta], format="csr"),
        sparse.hstack([*va, encoder.transform(items(meta.iloc[audit]))], format="csr"),
        sparse.hstack([*te, encoder.transform(items(test))], format="csr"),
    )
    strength = (np.sqrt(totals.clip(0., 14.)).mean(1) / 2.2).clip(.35, 1.65)
    y = raw.astype(np.float32)
    sectors = list(range(len(LANGUAGES)))
    regularization = (3.5, 13.)
    encoded = {}
    for ridge in regularization:
        model = Ridge(alpha=ridge, solver="lsqr", tol=1e-3, max_iter=45)
        model.fit(matrices[0], y[fit], sample_weight=strength[fit])
        v = model.predict(matrices[1])
        matrix = model.predict(matrices[2]).astype(np.float32)
        baseline = y[fit].mean(0)
        print(f"External affect training ridge {ridge:g}: held-artwork common valence RMSE "
              f"{np.mean((v[:, 27]-y[audit, 27])**2)**.5:.5f} vs "
              f"{np.mean((baseline[27]-y[audit, 27])**2)**.5:.5f} for global prior", flush=True)
        encoded[f"reaction-{ridge:g}"] = matrix
    return encoded


def generate_predictions(k, n, fit, query, kernel, genre, blocks):
    vision = basis(kernel, fit)
    counts = n[fit] >= 5
    rate = ((k[fit]*counts).sum(0) + 6.) / ((n[fit]*counts).sum(0) + 10.)
    train, weight = training_panels(k, n, fit, .45)
    ref_x = features(train, vision, genre, rate, n[fit], "vision", None)
    old_x = features(query, vision, genre, rate, n[fit], "vision", None)
    baseline = fit_predict(ref_x, train, weight, old_x, query, 30.)
    direct = {"Direct visual control": baseline}
    structural, delta = {}, {}
    vote_model = GradedTranslation(k, n, fit)
    raw = visual_offset(kernel, fit, vote_model, 5.)
    raw_contrast = 1.15 * image_residual(kernel, k, n, fit, vote_model, 4.)
    latent_control = vote_model.posterior(query, raw, .90, .65, raw_contrast)
    structural["Conditional visual control"] = latent_control
    for name, encoded in blocks.items():
        pre = encoded - encoded[fit].mean(0)
        z = pre / pre[fit].std(0).clip(.08)
        for choice, s in (("level", z[:, 27:28]), ("profile", z)):
            for penalty in (25., 100.):
                x = np.column_stack((ref_x, .65 * s[train.painting]))
                q = np.column_stack((old_x, .65 * s[query.painting]))
                direct[f"{name} / direct {choice} / {penalty:g}"] = fit_predict(x, train, weight, q, query, penalty)
        shape = pre / np.linalg.norm(pre, axis=1, keepdims=True).clip(.005)
        emotion_kernel = np.exp(.70 * ((shape @ shape.T).clip(-1., 1.) - 1.))
        for fusion in (.25, .55):
            merged = (1-fusion) * kernel + fusion * emotion_kernel
            prediction_v = visual_offset(merged, fit, vote_model, 5.)
            prediction_o = 1.15 * image_residual(merged, k, n, fit, vote_model, 4.)
            for tab, a, b in (("joint", prediction_v, prediction_o),
                              ("level", prediction_v, raw_contrast),
                              ("contrast", raw, prediction_o)):
                title = f"{name} / conditional {tab} / {fusion:g}"
                forecast = vote_model.posterior(query, a, .90, .65, b)
                structural[title] = forecast
                delta[title] = logit(forecast.clip(.01,.99)) - logit(latent_control.clip(.01,.99))
    return direct, structural, delta


def fit_predict(train_x, train, weight, query_x, query, penalty):
    beta = logistic_fit(train_x, train, weight, penalty)
    return expit(np.einsum("ij,ij->i", query_x[query.context], beta[query.language]))


def packages(direct, structural, delta, reference):
    guesses = {**direct, **structural, "Reference": reference}
    anchor = logit(reference.clip(.01, .99))
    for name, differences in delta.items():
        for strength in (.4, 1.):
            guesses[f"{name} / refit {strength:g}"] = expit(anchor + strength * differences.clip(-.9, .9))
    return guesses


def chosen_features(ranking):
    return {
        "direct": next(label for label in ranking.index if " / direct " in label),
        "conditional": next(label for label in ranking.index if " / conditional " in label and "refit" not in label),
        "selected": ranking.index[0],
        "transfer to reference": next(label for label in ranking.index if "refit" in label),
    }


def run(source):
    inputs,k,n,train,paintings,languages,paths,dev,mapping = align_data(
        ANNOTATION, WORK / "st2_dev_inputs.csv", "dev"
    )
    all_names = pd.read_csv(ANNOTATION, usecols=["painting", "genre"]).drop_duplicates("painting")
    genre = pd.get_dummies(all_names.set_index("painting").genre.reindex(paintings), dtype=float).to_numpy()
    before = np.load(WORK / "target_0600/reference.npz")
    with threadpool_limits(limits=3):
        block_file = HERE / "artelingo_external_features.npz"
        if block_file.is_file():
            with np.load(block_file, allow_pickle=False) as people:
                np.testing.assert_array_equal(people["paintings"], paintings.to_numpy(dtype=str))
                blocks = {name:people[name] for name in people.files if name != "paintings"}
        else:
            meta, backed = external_panels(all_names.painting, source)
            goal = metadata_for_official(paintings, paths)
            blocks = pretrain_representation(meta, backed, goal)
            np.savez_compressed(block_file, paintings=paintings.to_numpy(dtype=str), **blocks)
        kernel = visual_similarity(Path(".st3-grid/advanced"), paths)
        cursor = 0
        reports = []
        for partition, seed in CV_SEEDS:
            predictions, values = [], []
            order = np.random.default_rng(partition).permutation(train)
            for fold in range(5):
                held = order[fold::5]
                q = simulate(k, n, held, 3, seed + fold)
                fit = np.setdiff1d(train, held)
                result = generate_predictions(k, n, fit, q, kernel, genre, blocks)
                forecast = packages(*result, before["cv"][cursor:cursor+len(q.language)])
                rows, src = source_rows(q)
                values.append((q.truth[rows], q.positions[rows], src, q.language[rows]))
                predictions.append({name:p[rows] for name,p in forecast.items()})
                cursor += len(q.language)
                print(f"ArtELingo transfer partition {partition}, fold {fold+1}/5", flush=True)
            key = [np.concatenate(column) for column in zip(*values)]
            reports.append({name:score_triples(np.concatenate([p[name] for p in predictions]),
                                             *key, len(languages))[0] for name in forecast})
        assert cursor == len(before["cv"])
        ranking = pd.DataFrame(reports).mean().sort_values()
        ranking.to_csv(HERE / "artelingo_cv.csv")
        print(ranking.head(10).to_string(), flush=True)
        selected = chosen_features(ranking)
        forecasts = packages(*generate_predictions(k, n, train, dev, kernel, genre, blocks), before["dev"])
    forecasts["Reference"] = np.zeros(len(dev.language))
    forecasts["Reference"][mapping] = read_predictions("deliverables/ST2_Development_0.6915.zip", inputs)
    keys = (dev.truth[mapping], dev.positions[mapping], languages.get_indexer(inputs.source_language), dev.language[mapping])
    rows = []
    for key, label in {"reference":"Reference", "direct control":"Direct visual control",
                       "conditional control":"Conditional visual control", **selected}.items():
        p = forecasts[label]
        score = score_triples(p[mapping], *keys, len(languages))[0]
        errors, count = inversion_rate(dev, p)
        rows.append((key, label, score, errors * count, count))
        if key in selected:
            output = HERE / f"artelingo_{key.replace(' ', '_')}.zip"
            write_submission(inputs, p[mapping], output)
            np.testing.assert_allclose(read_predictions(output, inputs), p[mapping], atol=1e-12)
    table = pd.DataFrame(rows, columns=["variant", "model", "dev", "inversions", "pairs"])
    table.to_csv(HERE / "artelingo_dev.csv", index=False)
    np.savez_compressed(HERE / "artelingo_dev.npz", **forecasts)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--external", type=Path, default=EXTERNAL)
    run(args.parse_args().external)
