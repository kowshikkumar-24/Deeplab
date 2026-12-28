#!/usr/bin/env python3
"""usage: python rag/summarise_rag_scores.py --key rag/results/<run>/rag_blind_key.csv --sheets filled.xlsx [more.xlsx]"""
import argparse, sys
from pathlib import Path
import pandas as pd
if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
CRIT = ["Correct", "Grounded", "Right handling"]
def md(df):
    cols = [str(c) for c in df.columns]; L = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(L)
ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--sheets", nargs="+", required=True); a = ap.parse_args()
key = pd.read_csv(a.key).set_index("qid"); rec = []
for s in a.sheets:
    d = pd.read_excel(s, sheet_name="Scoring")
    for _, r in d.iterrows():
        if r["ID"] not in key.index: continue
        for side in "AB":
            for c in CRIT:
                v = r.get(f"{side}: {c}")
                if pd.notna(v): rec.append({"scorer": Path(s).stem, "qid": r["ID"], "type": r["Type"], "model": key.loc[r["ID"], f"{side}_model"], "criterion": c, "score": float(v)})
df = pd.DataFrame(rec)
if df.empty: sys.exit("No scores found. Check the sheets are filled in.")
ov = df.pivot_table(index="model", columns="criterion", values="score", aggfunc="mean").round(2); ov["Overall"] = ov.mean(axis=1).round(2)
ty = df.groupby(["type", "model"])["score"].mean().round(2).reset_index().pivot(index="type", columns="model", values="score").reset_index()
agree = ""
per = df.groupby(["qid", "model", "criterion", "scorer"])["score"].mean().unstack("scorer")
if per.shape[1] >= 2:
    c1, c2 = per.columns[:2]; diff = (per[c1] - per[c2]).abs().dropna()
    agree = f"\n## Scorer agreement ({c1} vs {c2})\nMean absolute difference {diff.mean():.2f}; within 1 point on {(diff <= 1).mean():.0%} of {len(diff)} scores.\n"
txt = f"# RAG blind quality scores (1-5)\n\n## Overall\n{md(ov.reset_index())}\n\n## By question type\n{md(ty)}\n{agree}"
out = Path(a.key).parent; (out / "rag_scores_summary.md").write_text(txt, encoding="utf-8"); print(txt)
