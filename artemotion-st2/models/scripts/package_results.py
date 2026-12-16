"""Verify reported development results and archive source provenance and ablations."""
from io import StringIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

import pandas as pd

import verify_candidate

OUT = Path(".st2-work/independent_votes")
DEST = Path("deliverables/ST2_Votes_Supplementaires.zip")
MAIN = "Ajout de votes"
PAIR = "Régression entre langues"
ANCHOR = "Comparaisons ArtEmis 2"


def main():
    verify_candidate.PREVIOUS=Path("deliverables/ST2_Development_0.6860.zip")
    cases = [(MAIN,OUT),(PAIR,OUT/"pair_model"),(ANCHOR,OUT/"anchor_model")]
    scores=[]
    checked={}
    csvs={}
    for display,directory in cases:
        df=pd.read_csv(directory/"dev.csv")
        selected=df.loc[df.preselected].iloc[0]
        verify=verify_candidate.run(directory/"predictions.npz",selected.model,None)
        assert abs(verify["dev"]-selected.dev)<1.e-12
        assert verify["inversions"]==selected.inversions
        checked[display]=verify
        df["family"]=display
        scores.append(df)
        for name in ("cv.csv","folds.csv","partition_0_cv.csv","partition_1_cv.csv","dev.csv"):
            csvs[f"{display}/{name}"]=(directory/name).read_bytes()
    combined=pd.concat(scores,ignore_index=True)
    baseline=checked[MAIN]["reference"]
    reference_inv=checked[MAIN]["reference_inversions"]
    others=combined[combined.model.ne("Reference")]
    best=others.sort_values(["dev","inversions"]).iloc[0]
    minimum=others.sort_values(["inversions","dev"]).iloc[0]
    joint=others[(others.dev<baseline)&(others.inversions<reference_inv)]
    print(f"Variants {len(others)}. Simultaneous improvements {len(joint)}.")
    print(best[["family","model","dev","inversions"]].to_string())
    print(minimum[["family","model","dev","inversions"]].to_string())
    print(json.dumps(checked,ensure_ascii=False,indent=2))
    audit=json.loads((OUT/"full_release/source_audit.json").read_text())
    anchor=json.loads((OUT/"anchor_model/sources.json").read_text())

    lines=[
        "# ST2 · Votes supplémentaires",
        "",
        "## Résultat",
        "",
        "| Variante sélectionnée en validation croisée | Log loss dev (bits) | Inversions ≥ 40 points |",
        "| --- | ---: | ---: |",
        f"| Modèle actuel | {baseline:.4f} | {reference_inv:g}/265 |",
    ]
    for display,_ in cases:
        item=checked[display]
        lines.append(f"| {display} | {item['dev']:.4f} | {item['inversions']:g}/265 |")
    lines += [
        "",
        f"La validation croisée utilise deux partitions de cinq plis par tableau. Le dev officiel couvre {checked[MAIN]['paintings']} tableaux.",
        f"Parmi {len(others)} variantes, {len(joint)} améliorent les deux mesures simultanément sur le dev.",
        f"Le plus faible score exploratoire est {best.dev:.4f} bits avec {best.inversions:g}/265 inversions.",
        f"Le plus petit nombre d’inversions exploratoire est {minimum.inversions:g}/265 avec {minimum.dev:.4f} bits.",
        "",
        "## Provenance",
        "",
        "- ArtELingo original fournit 1 074 annotations valides distinctes sur 39 tableaux. Les légendes normalisées servent à dédoublonner les réponses. Le fichier ne donne pas d’identifiant d’annotateur permettant de vérifier leur indépendance.",
        f"- WikiArt Emotions fournit {audit['wikiart']['responses']} réponses image seule par {audit['wikiart']['workers']} contributeurs, sur {audit['wikiart']['paintings']} tableaux. Le protocole propose plusieurs émotions par réponse. Le modèle teste un signal auxiliaire calibré.",
        f"- ArtEmis 2 fournit {anchor['comparative_responses']} réponses comparatives sur {anchor['training_paintings']} tableaux d’entraînement après filtrage. Les ancres externes sont associées à des votes anglais d’ArtELingo et filtrées contre les tableaux officiels.",
        "- Pour chaque pli, les annotations supplémentaires sont utilisées uniquement pour les tableaux qui participent à l’ajustement. Le dev officiel sert à la mesure finale. Le modèle actuel est lu depuis son fichier de soumission.",
        "",
        "Les scripts utilisent les données et les caches du projet ST2 existant. L’archive contient les scripts de cette expérience, les résultats et les audits agrégés.",
        "",
        "- [Règles de la tâche](https://github.com/artemotion-28/artemotion-28)",
        "- [ArtELingo original](https://github.com/Vision-CAIR/artelingo)",
        "- [WikiArt Emotions](https://aclanthology.org/L18-1197/)",
        "- [ArtEmis 2](https://openaccess.thecvf.com/content/CVPR2022/html/Mohamed_It_Is_Okay_To_Not_Be_Okay_Overcoming_Emotional_Bias_CVPR_2022_paper.html)",
        "",
    ]
    csv=StringIO()
    combined.to_csv(csv,index=False)
    with ZipFile(DEST,"w",compression=ZIP_DEFLATED) as z:
        z.writestr("README.md","\n".join(lines))
        z.writestr("comparaison_dev.csv",csv.getvalue())
        z.writestr("verification.json",json.dumps(checked,ensure_ascii=False,indent=2))
        z.write(OUT/"full_release/source_audit.json","sources/artelingo_et_wikiart.json")
        z.write(OUT/"anchor_model/sources.json","sources/artemis2.json")
        for name,blob in csvs.items():
            z.writestr(name,blob)
        for script in ("audit_sources.py","evaluate_votes.py","evaluate_pair_votes.py","evaluate_anchor_votes.py",
                       "package_results.py"):
            z.write(OUT/script,f"scripts/{script}")
    with ZipFile(DEST) as z:
        assert z.testzip() is None


if __name__=="__main__":
    main()
