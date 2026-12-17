"""Development only. Run python checks/st1_languages.py TASK_REPO RUN.zip"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from audit_dev import EMOTIONS, audit_st1, exact_predictions, from_zip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.repo / "phase_inputs/dev/st1_test.csv")
    gold = pd.read_csv(args.repo / "annotations/artelingo28_train_val.csv")
    gold = gold.query("split == 'val' and emotion in @EMOTIONS").copy()
    text, joint = from_zip(args.run, ["predictions_text.csv", "predictions_multimodal.csv"])
    rows = data
    for pred, name in [(text, "text"), (joint, "joint")]:
        rows = exact_predictions(rows, pred.rename(columns={"label": name}), ["id"], name, True)

    # Repeated keys are usable for real F1 only when their predictions agree.
    # Keep every annotation, including repeated captions with distinct gold labels.
    key = ["language", "caption", "image"]
    if rows.groupby(key, dropna=False)[["text", "joint"]].nunique().gt(1).any().any():
        raise ValueError("Ambiguous predictions for a repeated real key")
    real = gold.rename(columns={"image_name": "image"}).merge(
        rows.drop_duplicates(key), on=key, how="left", validate="many_to_one")
    if real[["text", "joint"]].isna().any().any() or len(real)*2 != len(rows):
        raise ValueError("Incomplete Development alignment")
    scores = {}
    for language, group in real.groupby("language"):
        if len(group) >= 50:
            scores[language] = [f1_score(group.emotion, group[c], average="macro",
                                labels=sorted(group.emotion.unique()), zero_division=0)
                                for c in ("text", "joint")]
    table = pd.DataFrame.from_dict(scores, orient="index", columns=["text", "joint"])
    table["gain"] = table.joint - table.text
    print(table.sort_values("gain").to_string())
    print(table.mean(), "improved", int((table.gain > 0).sum()), "of", len(table))
    print("Text consistent across repeated captions:",
          rows.groupby(key[:2]).text.nunique().eq(1).all())
    print("Separate paired check on unambiguous subset only:", audit_st1(args.run, data, gold))


if __name__ == "__main__":
    main()
