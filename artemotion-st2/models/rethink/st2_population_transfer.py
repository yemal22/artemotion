"""Pretrain affective audience profiles on external artwork ratings and adapt them to ST2."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit, logit, softmax
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from audit_dev import read_predictions
from cpu_profiles import CV_SEEDS, inversion_rate
from st2 import align_data, infer_source_counts, score_triples, simulate, source_rows, visual_similarity, write_submission
from st2_artelingo_transfer import ANNOTATION, EXTERNAL, HERE, LANGUAGES, WORK, external_panels, metadata_for_official
from st2_direct import basis


def estimate_profiles(meta, count, destination, width):
    votes = count.sum(-1)
    common = (count.sum(0) + 1.) / (votes.sum(0, keepdims=False)[:, None] + count.shape[-1])
    corrected = (count + 3.5 * common) / (votes[..., None] + 3.5)
    neutral = np.sqrt(corrected.mean(1))
    contrasts = np.sqrt(corrected) - neutral[:, None]
    vector = np.column_stack((1.35 * neutral, .75 * contrasts.reshape(len(count), -1)))
    groups = MiniBatchKMeans(n_clusters=width, n_init=4, batch_size=2048, random_state=608)
    groups.fit(vector)
    distance = groups.transform(vector) ** 2
    # Soft profiles preserve uncertainty when two groups describe the same artwork equally well.
    h = (np.median(np.min(distance, axis=1)) * .42).clip(.004, .03)
    membership = softmax(-distance / h, axis=1)
    positive = (membership.T @ count[..., :4].sum(-1)) / (membership.T @ count[..., :8].sum(-1))
    mass = membership.mean(0)
    response = np.log(membership + .06)
    response -= np.log(mass + .06)

    title = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=27000,
                            sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=10, max_features=25000,
                           dtype=np.float32)
    effects = DictVectorizer(dtype=np.float32)

    def tags(v):
        return [{f"a:{x}": 1.2, f"p:{y}": .55, f"s:{z}": .7, f"p:{y}-s:{z}": .5}
                for x,y,z in v[["artist", "year", "style"]].itertuples(index=False, name=None)]

    idx = np.random.default_rng(361).permutation(len(meta))
    learn, valid = idx[4000:], idx[:4000]
    m1 = sparse.hstack((title.fit_transform(meta.iloc[learn].title), char.fit_transform(meta.iloc[learn].title),
                        effects.fit_transform(tags(meta.iloc[learn]))), format="csr")

    def convert(data):
        return sparse.hstack((title.transform(data.title), char.transform(data.title),
                              effects.transform(tags(data))), format="csr")

    model = Ridge(alpha=4.5, solver="lsqr", tol=1.6e-3, max_iter=45)
    model.fit(m1, response[learn].astype(np.float32))
    small = softmax(np.log(mass) + 1.25 * model.predict(convert(meta.iloc[valid])), axis=1)
    measure = -(membership[valid] * np.log(small.clip(1e-8))).sum(1).mean()
    reference = -(membership[valid] * np.log(mass)).sum(1).mean()
    print(f"External {width} profiles: matched independently by artwork, prediction "
          f"cross-entropy {measure:.5f} vs {reference:.5f}", flush=True)
    return np.log(mass) + 1.25 * model.predict(convert(destination)), positive


def baseline_proportions(success, total):
    eligible = np.where(total >= 5., 1., .45)
    return ((eligible * success).sum(0) + 6.) / ((eligible * total).sum(0) + 10.)


def train_population(layout, external_prior, profile, success, total, langs, regularizer, strength):
    sample = np.where(total >= 5., 1., .45)
    base = logit(baseline_proportions(success, total))
    main = logit(profile.mean(1).clip(.01,.99))
    offsets = np.broadcast_to((main-main.mean())[:, None], (len(main),len(langs))).copy()
    for index, name in enumerate(LANGUAGES):
        if name.title() in langs:
            column = langs.get_loc(name.title())
            bridge = logit(profile[:,index].clip(.01,.99))
            offsets[:, column] = .45 * offsets[:, column] + .55 * (bridge - bridge.mean())
    initial = expit(base + offsets).astype(np.float32)
    logits = logit(initial)
    k = (success * sample).astype(np.float32)
    n = (total * sample).astype(np.float32)
    features = (layout / np.sqrt(layout.shape[1])).astype(np.float32)
    coefficient = np.zeros((features.shape[1], profile.shape[0]), dtype=np.float32)
    observation = strength * external_prior.astype(np.float32)
    reg = (regularizer / (len(success) / 10))
    hessian = np.square(features).sum(0) / len(success) + reg
    momentum = np.zeros_like(coefficient)
    for _ in range(30):
        chart = observation + features @ coefficient
        ll_vote = k @ logits.T - n @ np.logaddexp(0., logits.T)
        membership = softmax(chart + .65 * ll_vote, axis=1)
        denominator = membership.T @ n + regularizer
        phase = (membership.T @ k + regularizer * initial) / denominator
        logits = logit(phase.clip(.015,.985))
        for _ in range(4):
            prior = softmax(observation + features @ coefficient, axis=1)
            grad = features.T @ (membership - prior) / len(success) - reg * coefficient
            momentum = .42 * momentum + .58 * grad / hessian[:,None]
            coefficient += .63 * momentum
    return coefficient, logits


def predict_population(fit, query, k, n, kernel, languages, profiles, genres):
    image = basis(kernel, fit, n_components=55)
    features = np.column_stack((np.ones(len(image)), image, 1.35 * genres))
    eval_x = (features[query.painting] / np.sqrt(features.shape[1])).astype(np.float32)
    ksrc, nsrc = infer_source_counts(query.source)
    forecasts = {}
    for label, (anchor, population) in profiles.items():
        for transfer in (0., .7, 1.25):
            for shrink in (9., 30.):
                coef, chart = train_population(features[fit], anchor[fit], population, k[fit], n[fit],
                                                languages, shrink, transfer)
                ar = transfer * anchor[query.painting] + eval_x @ coef
                ll = ksrc @ chart.T - nsrc @ np.logaddexp(0., chart.T)
                for certainty in (.65, 1.0):
                    mass = softmax(ar + certainty * ll, axis=1)
                    p = mass @ expit(chart)
                    result = p[query.context, query.language]
                    assert np.isfinite(result).all()
                    forecasts[f"{label} / transfer {transfer:g} / prior {shrink:g} / source {certainty:g}"] = result
    return forecasts


def run():
    inputs,k,n,train,paintings,languages,paths,dev,index = align_data(ANNOTATION, WORK / "st2_dev_inputs.csv", "dev")
    info = pd.read_csv(ANNOTATION, usecols=["painting", "genre"]).drop_duplicates("painting")
    genre = pd.get_dummies(info.set_index("painting").genre.reindex(paintings),dtype=float).to_numpy()
    with threadpool_limits(limits=3):
        path = HERE / "artelingo_population_features.npz"
        if path.is_file():
            with np.load(path,allow_pickle=False) as r:
                np.testing.assert_array_equal(r["paintings"],paintings.to_numpy(dtype=str))
                profiles={str(i):(r[f"prior_{i}"],r[f"panel_{i}"]) for i in (12,24)}
        else:
            meta, count = external_panels(info.painting, EXTERNAL)
            official = metadata_for_official(paintings, paths)
            profiles = {str(g): estimate_profiles(meta, count, official, g) for g in (12,24)}
            save = {key: array for group, (prior, profile) in profiles.items()
                    for key, array in ((f"prior_{group}",prior),(f"panel_{group}",profile))}
            np.savez_compressed(path, paintings=paintings.to_numpy(dtype=str), **save)
        kernel = visual_similarity(Path(".st3-grid/advanced"), paths)
        reports = []
        for seed, mask in CV_SEEDS:
            order = np.random.default_rng(seed).permutation(train)
            all_pred, all_key = [], []
            for fold in range(5):
                held = order[fold::5]
                q = simulate(k,n,held,3,mask+fold)
                r,s = source_rows(q)
                pred = predict_population(np.setdiff1d(train,held),q,k,n,kernel,languages,profiles,genre)
                all_pred.append({name:p[r] for name,p in pred.items()})
                all_key.append((q.truth[r],q.positions[r],s,q.language[r]))
                print(f"Population transfer partition {seed}, fold {fold+1}/5",flush=True)
            keys = list(map(np.concatenate, zip(*all_key)))
            reports.append({name: score_triples(np.concatenate([d[name] for d in all_pred]),
                                               *keys, len(languages))[0] for name in pred})
        rank = pd.DataFrame(reports).mean().sort_values()
        rank.to_csv(HERE / "artelingo_population_cv.csv")
        print(rank.head(12).to_string(), flush=True)
        models = predict_population(train,dev,k,n,kernel,languages,profiles,genre)
    reference = np.empty(len(dev.language))
    reference[index] = read_predictions("deliverables/ST2_Development_0.6915.zip", inputs)
    models["Reference"] = reference
    keys = (dev.truth[index],dev.positions[index],languages.get_indexer(inputs.source_language),dev.language[index])
    labels = {"reference":"Reference", "selected":rank.index[0],
              "title transfer":next(name for name in rank.index if "transfer 0 /" not in name),
              "external profile only":next(name for name in rank.index if "transfer 0 /" in name)}
    records = []
    for kind,name in labels.items():
        pred = models[name]
        err, n = inversion_rate(dev,pred)
        loss = score_triples(pred[index], *keys, len(languages))[0]
        records.append((kind,name,loss,err*n,n))
        if kind == "selected":
            export = HERE / "artelingo_population_selected.zip"
            write_submission(inputs,pred[index],export)
            np.testing.assert_allclose(read_predictions(export,inputs),pred[index],atol=1e-12)
    out = pd.DataFrame(records,columns=["variant","model","dev","inversions","pairs"])
    out.to_csv(HERE / "artelingo_population_dev.csv",index=False)
    print(out.to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
