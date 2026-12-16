"""Audit same-artwork annotations using only the official ST2 training set."""
from argparse import ArgumentParser
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile
import json
import re
import unicodedata

import numpy as np
import pandas as pd

from st2 import NEGATIVE, POSITIVE, align_data

WORK = Path(".st2-work")
OUTPUT = WORK / "independent_votes"
ALIGNED = Path(".st3-grid/annotations.csv")
CATEGORIES = POSITIVE | NEGATIVE
WIKI_POS = {"gratitude", "happiness", "humility", "love", "optimism", "trust"}
WIKI_NEG = {"anger", "arrogance", "disgust", "fear", "pessimism", "regret", "sadness", "shame"}


def slug(value):
    return unicodedata.normalize("NFC", unquote(str(value))).strip().casefold()


def caption_key(value, language):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    if language == "arabic":
        value = re.sub("[آأإٱ]", "ا", value).replace("ى", "ي").replace("ـ", "")
    return "".join(char for char in value if char.isalnum())


def make_index(paintings, training, official):
    index = defaultdict(set)
    for row in official.itertuples(index=False):
        for matching in (row.painting, row.image_name.rsplit("/", 1)[-1].removesuffix(".jpg")):
            index[slug(matching)].add(row.painting)
    allowed = set(paintings[training])
    return {key: next(iter(match)) for key, match in index.items()
            if len(match) == 1 and match.issubset(allowed)}


def original_rows(index, official, source):
    language_names = sorted(official.language.unique())
    options = dict(usecols=["painting", "language", "emotion", "utterance"], keep_default_na=False)
    matched = []
    external_languages = defaultdict(int)
    for chunk in pd.read_csv(source, chunksize=100_000, **options):
        chunk["official"] = chunk.painting.map(index)
        exact = chunk[chunk.official.notna()]
        for language, count in exact.language.value_counts().items():
            external_languages[language] += int(count)
        matched.append(exact[exact.language.isin(language_names)])
    original = pd.concat(matched, ignore_index=True)
    known = official[official.language.isin(original.language)].copy()
    known["text"] = [caption_key(s, l) for s, l in zip(known.caption, known.language)]
    original["text"] = [caption_key(s, l) for s, l in zip(original.utterance, original.language)]
    pairs = {(p, l): set(g.text) for (p, l), g in known.groupby(["painting", "language"])}
    rows, statistics = [], {"all_matched_languages_before_filtering": dict(external_languages)}
    for language, group in original.groupby("language"):
        unique = group[group.text.ne("")].drop_duplicates(["official", "text"], keep=False)
        dup = []
        for row in unique.itertuples(index=False):
            candidates = pairs.get((row.official, language), ())
            match = row.text in candidates or any(
                (row.text[:7] == text[:7] or row.text[-7:] == text[-7:])
                and min(len(row.text), len(text)) >= 20
                and abs(len(row.text)-len(text)) <= .10*max(len(row.text),len(text))
                and SequenceMatcher(None, row.text, text, autojunk=False).ratio() >= .96
                for text in candidates)
            dup.append(match)
        valid = unique.loc[~np.asarray(dup) & unique.emotion.isin(CATEGORIES)]
        rows.extend((r.official, language, r.emotion, r.emotion in POSITIVE) for r in valid.itertuples(index=False))
        statistics[language] = {
            "matched_responses": len(group), "matched_paintings": group.official.nunique(),
            "duplicate_or_empty_external_captions": len(group)-len(unique),
            "already_in_official": int(sum(dup)), "distinct_valid_responses": len(valid),
            "paintings_with_distinct_valid_responses": valid.official.nunique(),
            "new_language_paintings": int(sum((p, language) not in pairs for p in valid.official.unique())),
        }
    return pd.DataFrame(rows, columns=["painting", "language", "emotion", "positive"]), statistics


def wiki_responses(index):
    with ZipFile(WORK / "target_0600/wikiart_emotions.zip") as archive:
        with archive.open("WikiArt-info.tsv") as handle:
            info = pd.read_csv(handle, sep="\t", encoding="utf-8-sig", dtype=str)
        links = {}
        for item in info[["ID", "Painting Info URL"]].itertuples(index=False, name=None):
            segments = urlsplit(item[1]).path.rstrip("/").split("/")
            if len(segments) >= 4:
                match = index.get(slug(f"{segments[-2]}_{segments[-1]}"))
                if match:
                    links[item[0]] = match
        with archive.open("WikiArt-annotations.csv") as handle:
            data = pd.read_csv(handle, dtype=str, keep_default_na=False,
                               usecols=lambda x: x == "Worker ID" or x.startswith("ImageOnly"))
    result = []
    for num in range(1, 6):
        group = data[["Worker ID", f"ImageOnly #{num}: ID", f"ImageOnly #{num}: Emotions"]].copy()
        group.columns = ["worker", "painting", "emotion"]
        group.painting = group.painting.map(links)
        result.append(group[group.painting.notna()])
    rows = pd.concat(result, ignore_index=True)
    rows = rows[~rows.duplicated(["painting", "worker"], keep=False)].copy()
    tags = rows.emotion.map(lambda x: set(x.split()))
    rows["positive"] = tags.map(lambda x: bool(x & WIKI_POS) and not bool(x & WIKI_NEG))
    rows["negative"] = tags.map(lambda x: bool(x & WIKI_NEG) and not bool(x & WIKI_POS))
    rows["mixed"] = tags.map(lambda x: bool(x & WIKI_POS) and bool(x & WIKI_NEG))
    rows["binary"] = rows.positive | rows.negative
    return rows


def artemis_responses(index, official):
    edges = pd.read_csv(WORK / "artemis_v2/Contrastive.csv",
                        usecols=["painting", "anchor_painting", "emotion", "utterance"], keep_default_na=False)
    edges.painting = edges.painting.map(index)
    edges.anchor_painting = edges.anchor_painting.map(index)
    target_examples = int((edges.painting.notna() & edges.emotion.isin(CATEGORIES)).sum())
    edges = edges[edges.painting.notna() & edges.anchor_painting.notna() &
                  edges.emotion.isin(CATEGORIES) & edges.painting.ne(edges.anchor_painting)].copy()
    edges["text"] = edges.utterance.map(lambda x: caption_key(x, "english"))
    edges = edges[edges.text.ne("")].drop_duplicates(["painting", "anchor_painting", "text"], keep=False)
    known = official[official.language.eq("english")]
    official_keys = {(r.painting, caption_key(r.caption, "english")) for r in known.itertuples(index=False)}
    edges = edges.loc[[(p, t) not in official_keys for p, t in zip(edges.painting, edges.text)]]
    edges["positive"] = edges.emotion.isin(POSITIVE)
    subject = np.where(edges.positive, edges.painting, edges.anchor_painting)
    comparator = np.where(edges.positive, edges.anchor_painting, edges.painting)
    ranks = pd.DataFrame({"more_positive": subject, "less_positive": comparator})
    ranks = ranks.value_counts(sort=False).rename("comparisons").reset_index()
    return ranks, target_examples


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=WORK/"rethink/artelingo_release_lite.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    inputs, _, _, train, paintings, _, _, q, _ = align_data(ALIGNED, WORK/"st2_dev_inputs.csv", "dev")
    assert set(train).isdisjoint(q.painting)
    official = pd.read_csv(ALIGNED, keep_default_na=False,
                           usecols=["painting", "image_name", "language", "split", "caption", "emotion"])
    index = make_index(paintings, train, official[["painting", "image_name"]].drop_duplicates())
    official = official[official.split.eq("train") & official.painting.isin(paintings[train])].copy()
    official.language = official.language.str.casefold()
    new, audits = original_rows(index, official, args.source)
    wiki = wiki_responses(index)
    edges, target_count = artemis_responses(index, official)
    for items in (new.painting, wiki.painting, edges.more_positive, edges.less_positive):
        assert set(items).issubset(set(paintings[train]))
        assert set(items).isdisjoint(inputs.painting)
    wiki_agg = wiki.groupby("painting")[["positive", "negative", "mixed", "binary"]].sum()
    wiki_agg["responses"] = wiki.groupby("painting").size()
    audits["wikiart"] = {"paintings": wiki.painting.nunique(), "responses": len(wiki),
                        "workers": wiki.worker.nunique(), "positive": int(wiki.positive.sum()),
                        "negative": int(wiki.negative.sum()), "mixed": int(wiki.mixed.sum())}
    audits["artemis2"] = {"matched_target_votes": target_count, "both_training": int(edges.comparisons.sum()),
                         "unique_edges": len(edges),
                         "paintings_either_side": len(set(edges.more_positive) | set(edges.less_positive))}
    print(json.dumps(audits, indent=2))
    (out/"source_audit.json").write_text(json.dumps(audits, indent=2)+"\n")
    if len(new):
        extra = new.groupby(["painting", "language"]).positive.agg(["sum", "size"]).reset_index()
    else:
        extra = pd.DataFrame(columns=["painting","language","sum","size"])
    extra.to_csv(out/"extra_counts.csv", index=False)
    wiki_agg.to_csv(out/"wiki_auxiliary.csv")
    edges.to_csv(out/"artemis_pair_counts.csv", index=False)


if __name__ == "__main__":
    main()
