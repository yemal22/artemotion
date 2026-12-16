"""Verify an exported ST2 CSV and compare log loss with the current reference."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from st2 import TRIPLE, align_data, bit_loss, score_triples


def read_predictions(path, expected):
    with ZipFile(path) as archive:
        if archive.namelist() != ["predictions.csv"]:
            raise ValueError(f"Unexpected files in {path}")
        table = pd.read_csv(archive.open("predictions.csv"))
    if list(table.columns) != TRIPLE + ["p_positive"] or len(table) != len(expected):
        raise ValueError("Unexpected submission shape")
    if not table[TRIPLE].equals(expected[TRIPLE]) or not table.p_positive.between(0, 1).all():
        raise ValueError("Invalid rows or probabilities")
    return table.p_positive.to_numpy()


def compare(path):
    work = Path(".st2-work")
    inputs, _, _, _, paintings, languages, _, query, mapping = align_data(
        ".st3-grid/annotations.csv", work / "st2_dev_inputs.csv", "dev"
    )
    truth = query.truth[mapping]
    painting = query.positions[mapping]
    target = query.language[mapping]
    source = languages.get_indexer(inputs.source_language)
    size = len(languages)
    reference = read_predictions(work / "st2_dev_submission.zip", inputs)
    candidate = read_predictions(path, inputs)
    old, _, ranked = score_triples(reference, truth, painting, source, target, size)
    new = score_triples(candidate, truth, painting, source, target, size)[0]
    pmin = score_triples(truth, truth, painting, source, target, size)[0]

    pair = size * target + source
    count = np.bincount(pair, minlength=size**2).reshape(size, size)
    partners = (count > 0).sum(1).clip(1)
    weight = ranked[target] / (count[target, source] * partners[target] * ranked.sum())
    improvement = weight * (bit_loss(reference, truth) - bit_loss(candidate, truth))
    contributions = np.bincount(painting, weights=improvement, minlength=len(paintings))[np.unique(painting)]
    np.testing.assert_allclose(contributions.sum(), old - new, atol=1e-12)
    boot = np.random.default_rng(2802).choice(contributions, (20000, len(contributions)), replace=True).sum(1)

    print(json.dumps({
        "dev": new, "reference": old, "gain": old - new, "gap_to_target": new - .6,
        "oracle": pmin, "gain_bootstrap_fixed_weights": np.quantile(boot, [.025, .975]).tolist(),
        "rows": len(inputs), "paintings": len(contributions), "ranked_languages": int(ranked.sum())
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_zip", type=Path)
    compare(parser.parse_args().prediction_zip)
