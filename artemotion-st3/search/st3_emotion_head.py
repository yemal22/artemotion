"""ST3 multitask neural head for eight emotions and positive vote share."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from st3_expand import CONTROL, predict, prepare
from st3_grid_search import NEGATIVE, POSITIVE, Scorer, Setting, load_pairs, load_vectors, nystrom


@dataclass(frozen=True)
class Experiment:
    dino: float
    contrast: float
    head: str
    width: int


# The blend coefficient is selected on training OOF predictions only.
EXPERIMENTS = [
    Experiment(0.0, 0.0, "emotion", 96),
    Experiment(0.0, 0.12, "emotion", 96),
    Experiment(0.25, 0.0, "emotion", 96),
    Experiment(0.25, 0.12, "emotion", 96),
    Experiment(0.25, 0.04, "binary", 96),
    Experiment(0.25, 0.12, "emotion", 48),
]
BLENDS = (0.15, 0.30, 0.50, 0.75, 1.0)


def emotion_cube(path, train, n_images, n_lang):
    labels = sorted(POSITIVE) + sorted(NEGATIVE)
    raw = pd.read_csv(path, usecols=["painting", "language", "emotion", "split"])
    raw = raw[raw.split.eq("train") & raw.emotion.isin(labels)]
    counts = raw.groupby(["painting", "language", "emotion"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=labels, fill_value=0).reindex(
        pd.MultiIndex.from_frame(train[["painting", "language"]]), fill_value=0
    )
    cube = np.zeros((n_images, n_lang, 8), np.float32)
    cube[train.pid.to_numpy(), train.lid.to_numpy()] = counts.to_numpy()
    np.testing.assert_array_equal(counts.to_numpy().sum(axis=1), train.n.to_numpy())
    return cube


class EmotionHead(nn.Module):
    def __init__(self, width, hidden, rates, num_classes):
        super().__init__()
        self.n_languages = rates.shape[0]
        self.classes = num_classes
        self.encoder = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(width, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Dropout(0.30)
        )
        self.shared = nn.Linear(hidden, num_classes, bias=False)
        self.language = nn.Linear(hidden, rates.size, bias=False)
        self.intercept = nn.Parameter(torch.from_numpy(rates).float())

    def forward(self, x):
        z = self.encoder(x)
        return self.shared(z)[:, None] + self.language(z).reshape(-1, self.n_languages, self.classes) + self.intercept


def prob_positive(logits):
    if logits.size(-1) == 1:
        return logits[..., 0].sigmoid()
    return logits.softmax(-1)[..., :4].sum(-1)


def train_predict(fold, geometry, cube, experiment, device):
    clip, siglip, dino = geometry
    sim = (1 - experiment.dino) * 0.5 * (clip + siglip) + experiment.dino * dino
    from dataclasses import replace
    x = nystrom(replace(fold, similarity=sim), Setting(landmarks=450, strength=0.8))
    train_norm = np.sqrt(np.mean(x[fold.training_ids] ** 2)).clip(1e-6)
    x = torch.as_tensor(x / train_norm, dtype=torch.float32, device=device)
    labels = cube[fold.training_ids]
    weights = labels.sum(axis=-1)
    shares = labels[..., :4].sum(axis=-1) / weights.clip(1)
    examples = labels / weights.clip(1)[..., None]
    classes = 1 if experiment.head == "binary" else 8
    if classes == 1:
        rate = (labels[..., :4].sum(axis=(0, 2)) + 0.5) / (weights.sum(axis=0) + 1)
        bias = np.log(rate / (1 - rate))[:, None]
    else:
        masses = labels.sum(axis=0) + 0.5
        bias = np.log(masses / masses.sum(axis=-1, keepdims=True))
    ex = torch.as_tensor(examples, device=device)
    sp = torch.as_tensor(shares, device=device)
    w = torch.as_tensor(np.minimum(weights, 15), device=device)
    train_x = x[fold.training_ids]
    eval_x = x[fold.held_ids]
    target_lang = torch.as_tensor(fold.held_languages, device=device)
    index = torch.arange(len(eval_x), device=device)
    predictions = []
    for seed in (943, 2027):
        torch.manual_seed(seed)
        model = EmotionHead(train_x.shape[1], experiment.width, bias, classes).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.06)
        for epoch in range(27):
            model.train()
            permutation = torch.randperm(len(train_x), device=device)
            for batch in permutation.split(96):
                logits = model(train_x[batch])
                p = prob_positive(logits)
                b = w[batch]
                votes = sp[batch]
                loss = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), votes, reduction="none")
                if classes == 8:
                    multiclass = -(ex[batch] * logits.log_softmax(dim=-1)).sum(dim=-1)
                    loss = 0.6 * loss + 0.4 * multiclass
                loss = (loss * b).sum() / b.sum().clamp_min(1)
                if experiment.contrast:
                    mask = (b > 0)
                    count = mask.sum(dim=-1, keepdim=True).clamp_min(1)
                    pc = (p - (p * mask).sum(dim=-1, keepdim=True) / count) * mask
                    yc = (votes - (votes * mask).sum(dim=-1, keepdim=True) / count) * mask
                    denominator = ((pc.square().sum(dim=-1) + 1e-5) *
                                   (yc.square().sum(dim=-1) + 1e-5)).sqrt()
                    valid = (count[:, 0] >= 3) & (yc.square().sum(dim=-1) > 1e-8)
                    corr = (pc * yc).sum(dim=-1) / denominator
                    loss -= experiment.contrast * (corr * valid).sum() / valid.sum().clamp_min(1)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optim.step()
            if epoch in (14, 20, 26):
                model.eval()
                with torch.inference_mode():
                    predictions.append(prob_positive(model(eval_x))[index, target_lang].cpu().numpy())
    return np.mean(predictions, axis=0)


def run(args):
    train, dev, names, n_lang = load_pairs(args.annotations, args.dev_pairs)
    filenames = (args.clip, args.siglip, args.dino)
    vectors = [load_vectors(path, names, width) for path, width in zip(filenames, (3840, 1152, 1536))]
    counts = emotion_cube(args.annotations, train, len(names), n_lang)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    scorer = Scorer(train)
    with threadpool_limits(limits=1):
        folds = [prepare(vectors, train.loc[train.fold.ne(i)], train.loc[train.fold.eq(i)], n_lang)
                 for i in range(5)]
        reference = np.zeros(len(train))
        for fold, geometry in folds:
            reference[fold.positions] = predict(fold, geometry, CONTROL)
        results = [{"config": "Previous best", "blend": 0.0, "contrast": scorer.score(reference)[0],
                    "macro_log_loss_bits": scorer.score(reference)[1]}]
        best_score, best_config, best_mix = results[0]["contrast"], None, 0.0
        print(f"Previous best OOF {best_score:.6f}", flush=True)
        for exp in EXPERIMENTS:
            neural = np.zeros(len(train))
            for fold, geometry in folds:
                neural[fold.positions] = train_predict(fold, geometry, counts, exp, device)
            for mix in BLENDS:
                c, ll = scorer.score((1 - mix) * reference + mix * neural)
                results.append({"config": str(exp), "blend": mix, "contrast": c, "macro_log_loss_bits": ll})
                print(f"{exp} | weight {mix:.2f} | OOF {c:.6f} | log loss {ll:.6f}", flush=True)
                if c > best_score:
                    best_score, best_config, best_mix = c, exp, mix
        pd.DataFrame(results).sort_values("contrast", ascending=False).to_csv(args.output / "cv.csv", index=False)
        fold, geometry = prepare(vectors, train, dev, n_lang)
        baseline = predict(fold, geometry, CONTROL)
        p = baseline.copy()
        if best_config is not None:
            neural = train_predict(fold, geometry, counts, best_config, device)
            p = (1 - best_mix) * baseline + best_mix * neural
        dev_scorer = Scorer(dev)
        table = pd.DataFrame([dev_scorer.score(s) for s in (baseline, p)],
                             columns=["contrast", "macro_log_loss_bits"])
        table.insert(0, "model", ["Previous best", f"{best_config} | weight {best_mix:.2f}"])
        table.to_csv(args.output / "dev.csv", index=False)
        print(table.to_string(index=False), flush=True)
        if best_config is not None:
            predictions = dev[["painting", "language"]].assign(p_positive=p)
            assert len(predictions) == 849 and predictions.p_positive.between(0, 1).all()
            with ZipFile(args.output / "ST3_Neural_Development.zip", "w", compression=ZIP_DEFLATED) as z:
                z.writestr("predictions.csv", predictions.to_csv(index=False, float_format="%.10f"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--dev-pairs", required=True)
    for key in ("--clip", "--siglip", "--dino", "--output"):
        parser.add_argument(key, required=True, type=Path)
    run(parser.parse_args())
