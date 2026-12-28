#!/usr/bin/env python3
"""Compare two or more scorers (humans and/or the AI-judged sheet) on the questions they ALL scored.
Works for the RAG sheets (key column 'qid') and the Phase 2 / Tamil sheets (key column 'prompt_id').
usage: python rag/compare_scorers.py --key <blind key csv> --sheets a.xlsx b.xlsx [c.xlsx ...] [--out report.md]"""
import argparse, sys
from itertools import combinations
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
def md(df):
    cols = [str(c) for c in df.columns]; L = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(L)

ap = argparse.ArgumentParser(); ap.add_argument("--key", required=True); ap.add_argument("--sheets", nargs="+", required=True); ap.add_argument("--out")
a = ap.parse_args()
if len(a.sheets) < 2: sys.exit("Give at least two sheets to compare.")
key = pd.read_csv(a.key); idcol = key.columns[0]; key = key.set_index(idcol)
rec = []
for s in a.sheets:
    d = pd.read_excel(s, sheet_name="Scoring"); name = Path(s).stem
    crit = [c[3:] for c in d.columns if str(c).startswith("A: ")]
    for _, r in d.iterrows():
        if r["ID"] not in key.index: continue
        for side in "AB":
            for c in crit:
                v = r.get(f"{side}: {c}")
                if pd.notna(v): rec.append({"scorer": name, "id": r["ID"], "model": key.loc[r["ID"], f"{side}_model"], "criterion": c, "score": float(v), "side": side})
df = pd.DataFrame(rec)
if df.empty: sys.exit("No scores found. Check the sheets are filled in and saved.")
scorers = list(dict.fromkeys(df["scorer"]))
# questions scored by every scorer (all of that scorer's criteria present on at least one side)
per = {s: set(df[df.scorer == s]["id"]) for s in scorers}
common = sorted(set.intersection(*per.values()))
if not common: sys.exit("The sheets have no scored questions in common.")
d = df[df["id"].isin(common)]
out = [f"# Scorer comparison\n\nQuestions scored by everyone: {len(common)} ({', '.join(common)})\n\nScorers: {', '.join(scorers)}\n"]
means = d.pivot_table(index="scorer", columns="model", values="score", aggfunc="mean").round(2).reset_index()
out.append("## Mean score by scorer and model (common questions only)\n" + md(means) + "\n")
byc = d.pivot_table(index=["criterion", "model"], columns="scorer", values="score", aggfunc="mean").round(2).reset_index()
out.append("## Mean score by criterion\n" + md(byc) + "\n")
piv = d.pivot_table(index=["id", "model", "criterion"], columns="scorer", values="score")
for s1, s2 in combinations(scorers, 2):
    x = piv[[s1, s2]].dropna(); diff = (x[s1] - x[s2]).abs()
    out.append(f"## Agreement: {s1} vs {s2}\n- Scores compared: {len(x)}\n- Exactly equal: {(diff == 0).mean():.0%}\n- Within 1 point: {(diff <= 1).mean():.0%}\n- Mean absolute difference: {diff.mean():.2f} points\n- Average difference ({s1} minus {s2}): {(x[s1] - x[s2]).mean():+.2f} (positive means {s1} marks higher)")
    byq = diff.groupby(level="id").mean().round(2); worst = byq[byq >= 1.5].sort_values(ascending=False)
    out.append("- Questions to discuss (average difference of 1.5 points or more): " + (", ".join(f"{i} ({v})" for i, v in worst.items()) if len(worst) else "none") + "\n")
    # does each scorer prefer the same model on each question?
    tot = d[d.scorer.isin([s1, s2])].groupby(["scorer", "id", "model"])["score"].sum().unstack("model")
    if tot.shape[1] == 2:
        m1, m2 = tot.columns; same = tie = n = 0
        for i in common:
            try: p1, p2 = tot.loc[(s1, i)], tot.loc[(s2, i)]
            except KeyError: continue
            n += 1; v1, v2 = p1[m1] - p1[m2], p2[m1] - p2[m2]
            if v1 == 0 or v2 == 0: tie += 1
            elif (v1 > 0) == (v2 > 0): same += 1
        out.append(f"- On {n} questions, both scorers preferred the same model on {same}, one saw a tie on {tie}, and they disagreed on {n - same - tie}.\n")
txt = "\n".join(out)
outp = Path(a.out) if a.out else Path(a.key).parent / "scorer_comparison.md"
outp.write_text(txt, encoding="utf-8"); print(txt); print(f"\nWrote {outp}")
