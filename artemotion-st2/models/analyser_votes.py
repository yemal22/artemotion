"""Validate anonymous pilot responses and compare two disjoint cohorts."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

POSITIVE={"amusement","awe","contentment","excitement"}
NEGATIVE={"anger","disgust","fear","sadness"}
LANGUAGES={"ko":"Korean","tl":"Tagalog","ky":"Kyrgyz"}
ANSWER=POSITIVE|NEGATIVE|{"other","skip"}
PILOT="ST2-3LANG-V1"
ROOT=Path(__file__).parent


def collect(files, codes, artworks):
    entries={}
    conflicts=set()
    rejected=[]
    for f in sorted(files):
        try:
            d=json.loads(f.read_text())
            if not isinstance(d,dict) or d.get("pilot")!=PILOT or d.get("consent") is not True:
                raise ValueError("unrecognized protocol or consent missing")
            token=d.get("code")
            if not isinstance(token,str) or token not in codes.index:
                raise ValueError("code not in the issued list")
            if LANGUAGES.get(d.get("language"))!=codes.loc[token,"language"]:
                raise ValueError("language incompatible with code")
            rows=d.get("responses")
            if not isinstance(rows,list) or any(not isinstance(row,dict) for row in rows):
                raise ValueError("missing response list")
            result={row["artwork_id"]:row["emotion"] for row in rows}
            if set(result)!=artworks or len(rows)!=len(artworks) or any(value not in ANSWER for value in result.values()):
                raise ValueError("missing, repeated or invalid response")
            if token in entries and entries[token]!=result:
                conflicts.add(token)
            else:
                entries[token]=result
        except (ValueError,KeyError,TypeError) as error:
            rejected.append((f.name,str(error)))

    votes=[]
    for token,result in sorted(entries.items()):
        if token in conflicts:
            rejected.append((token,"conflicting files for the same participant code"))
            continue
        record=codes.loc[token]
        votes.extend((painting,record.language,record.group,emotion) for painting,emotion in result.items())
    return pd.DataFrame(votes,columns=["artwork_id","language","group","emotion"]), rejected, len(entries)-len(conflicts)


def aggregate(votes, artwork_lookup):
    return (votes.assign(positive=votes.emotion.isin(POSITIVE),
                         valid=votes.emotion.isin(POSITIVE|NEGATIVE))
            .groupby(["artwork_id","language","group"],as_index=False)
            .agg(successes=("positive","sum"),valid_votes=("valid","sum"),responses=("valid","size"))
            .merge(artwork_lookup,on="artwork_id",validate="many_to_one"))


def compare(panel, minimum):
    rows=[]
    for (art,kind),g in panel.groupby(["artwork_id","stratum"]):
        cols=g.set_index(["group","language"])
        for left,right in combinations(LANGUAGES.values(),2):
            pairs=[(group,l) for group in ("A","B") for l in (left,right)]
            if not set(pairs).issubset(cols.index):
                continue
            ratings=cols.loc[pairs]
            n=ratings.valid_votes.to_numpy()
            if (n<minimum).any():
                continue
            s=ratings.successes.to_numpy()
            pa,qa,pb,qb=s/n
            gap_a,gap_b=pa-qa,pb-qb
            # Group A identifies large gaps. Group B tests their direction independently.
            discovered=abs(gap_a)>=.4-1.e-9
            confirmed=bool(discovered and gap_a*gap_b>0.)
            replicated=bool(confirmed and abs(gap_b)>=.4-1.e-9)
            rows.append((art,kind,left,right,*n,gap_a,gap_b,discovered,confirmed,replicated))
    return pd.DataFrame(rows,columns=["artwork_id","stratum","language_1","language_2",
                                     "n_a_1","n_a_2","n_b_1","n_b_2","gap_a","gap_b",
                                     "large_gap_a","same_direction_b","large_gap_b_same_direction"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses",type=Path,help="Directory containing returned JSON files")
    parser.add_argument("--output",type=Path,default=Path("resultats"))
    parser.add_argument("--minimum",type=int,default=15)
    args=parser.parse_args()
    if args.minimum<5:
        parser.error("minimum must be at least five valid votes")
    if not args.responses.is_dir():
        parser.error("responses directory does not exist")
    art=pd.read_csv(ROOT/"tableaux.csv")
    codes=pd.read_csv(ROOT/"codes_prives.csv").set_index("code",verify_integrity=True)
    assert len(art)==24 and art.artwork_id.is_unique and art.split.eq("train").all()
    assert set(codes.group)=={"A","B"} and set(codes.language)==set(LANGUAGES.values())
    files=list(args.responses.glob("*.json"))
    votes,rejected,n_people=collect(files,codes,set(art.artwork_id))
    args.output.mkdir(parents=True,exist_ok=True)
    panel=aggregate(votes,art[["artwork_id","painting","stratum"]])
    panel.to_csv(args.output/"groupes.csv",index=False)
    comparisons=compare(panel,args.minimum)
    comparisons.to_csv(args.output/"comparaisons.csv",index=False)
    totals=(panel.groupby(["painting","language"],as_index=False)
            .agg(sum=("successes","sum"),size=("valid_votes","sum")))
    totals=totals[totals["size"].ge(5)].copy()
    totals.to_csv(args.output/"extra_counts.csv",index=False)
    pd.DataFrame(rejected,columns=["file_or_code","reason"]).to_csv(args.output/"fichiers_rejetes.csv",index=False)
    stats={"files_received":len(files),"participants_accepted":n_people,"valid_votes":int(panel.valid_votes.sum()),
           "minimum_per_group_and_language":args.minimum,"eligible_painting_language_comparisons":len(comparisons),
           "large_gaps_discovered_group_a":int(comparisons.large_gap_a.sum()),
           "same_direction_in_group_b":int(comparisons.same_direction_b.sum()),
           "large_gaps_replicated_in_group_b":int(comparisons.large_gap_b_same_direction.sum())}
    (args.output/"bilan.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
