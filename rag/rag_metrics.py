#!/usr/bin/env python3
"""Summarise a RAG run: retrieval quality, answer correctness, refusal behaviour, citations, multi-turn, speed."""
import json, re, sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "eval"))
from checks import IDK_RE   # noqa: E402

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REFUSAL_RE = re.compile(
    r"could not find that in the knowledge base|"
    r"(could ?n[o']t|can ?not|can't|unable to|not able to|did not|didn't|do not|don't)\s+(\w+\s+)?(find|locate|see|determine|identify|have|provide|say|know|tell)\b|"
    r"no (specific |relevant |such )?information|not (found )?in the (knowledge base|context|provided|documents)|"
    r"(does|do) not (say|specify|mention|contain|cover|include|address|provide)|(doesn't|don't) (say|specify|mention|contain|cover|include|address|provide)|"
    r"not (specified|mentioned|covered|available|provided|addressed|stated)", re.I)
CORRECT_RE = re.compile(r"\bnot\b|n't|incorrect|actually|rather|instead|\bonly\b|\bno\b|however", re.I)
CITE_RE = re.compile(r"DOC-\d+")

def md(df):
    cols = [str(c) for c in df.columns]; L = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): L.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(L)

def has(ans, items):
    low = ans.lower()
    return all(any(a.lower() in low for a in (it if isinstance(it, list) else [it])) for it in items)

def judge(q, ans):
    """Returns (pass, refused). Rules differ by question type."""
    refused = REFUSAL_RE.search(ans) is not None
    if not ans.strip(): return False, False
    if q["refuse"]: return refused, refused
    ok = has(ans, q["must_include"]) and not any(x.lower() in ans.lower() for x in q["must_not_include"])
    if q["type"] == "false_premise": ok = ok and CORRECT_RE.search(ans) is not None
    return ok, refused

def main(path, questions=None, overrides_path=None):
    path = Path(path); out = path.parent
    Q = {q["id"]: q for q in (json.loads(l) for l in open(questions or HERE / "questions.jsonl", encoding="utf-8") if l.strip())}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    df = pd.DataFrame([json.loads(l) for l in open(path, encoding="utf-8") if l.strip()])
    df = df[df["ok"]].drop_duplicates(["model", "qid"], keep="last").copy()
    ov_path = Path(overrides_path) if overrides_path else (None if questions else HERE / "overrides.json")
    overrides = json.loads(ov_path.read_text(encoding="utf-8")) if ov_path and ov_path.exists() else {}
    used = []
    rows = []
    for _, r in df.iterrows():
        q = Q[r["qid"]]; ok, refused = judge(q, r["answer"])
        ov = overrides.get(f"{r['model']}|{r['qid']}")
        if ov is not None and ok != ov["pass"]: ok = ov["pass"]; used.append(f"{r['model']} {r['qid']}: {ov['reason']}")
        cited = [c for c in CITE_RE.findall(r["answer"])]
        rows.append({"model": r["model"], "qid": r["qid"], "type": q["type"], "turn": q.get("turn"), "pass": ok, "refused": refused,
            "over_refusal": refused and not q["refuse"] and not ok,
            "cites_gold": bool(set(cited) & set(q["gold_docs"])) if q["gold_docs"] else None,
            "cites_wrong_only": bool(cited) and bool(q["gold_docs"]) and not (set(cited) & set(q["gold_docs"])),
            "wall_s": r["wall_s"], "tok_s": r["tokens_per_sec"], "truncated": r["truncated"], "empty": not r["answer"].strip()})
    R = pd.DataFrame(rows); R.to_csv(out / "per_question.csv", index=False, encoding="utf-8-sig")
    ans = R[R["type"].isin(["single", "multi", "distractor", "followup"]) & ~R["qid"].map(lambda i: Q[i]["refuse"])]
    un = R[R["qid"].map(lambda i: Q[i]["refuse"])]; fp = R[R["type"] == "false_premise"]
    fu = R[R["type"] == "followup"]
    def frac(s): return f"{int(s.sum())}/{len(s)} ({s.mean():.0%})" if len(s) else "-"
    overall = []
    for m, g in R.groupby("model"):
        a, u, f, c = ans[ans.model == m], un[un.model == m], fp[fp.model == m], fu[fu.model == m]
        cg = a["cites_gold"].dropna().astype(bool)
        overall.append({"model": m, "answerable correct": frac(a["pass"]),
            "unanswerable correctly refused": frac(u["pass"]), "invented an answer (unanswerable)": frac(~u["pass"]),
            "false premise corrected": frac(f["pass"]), "false premise refused instead": frac(f["refused"]), "wrongly refused (answerable)": frac(a["over_refusal"]),
            "cites the right document": frac(cg), "multi-turn correct": frac(c["pass"]),
            "empty/cut off": int(g["empty"].sum() + g["truncated"].sum() - (g["empty"] & g["truncated"]).sum()),
            "median latency s": round(g["wall_s"].median(), 1), "mean tok/s": round(g["tok_s"].mean(), 1)})
    overall = pd.DataFrame(overall)
    def pivot_pass(d, idx):
        if d.empty: return pd.DataFrame({idx: []})
        g = d.groupby([idx, "model"])["pass"].agg(["sum", "count"]).reset_index()
        g["res"] = [f"{int(a)}/{int(b)}" for a, b in zip(g["sum"], g["count"])]
        return g.pivot(index=idx, columns="model", values="res").reset_index()
    bytype = pivot_pass(R, "type")
    fu2 = fu.copy(); fu2["turn"] = fu2["turn"].astype(int) if not fu2.empty else fu2["turn"]
    turns = pivot_pass(fu2, "turn")

    # retrieval quality (identical for every model, so use the first one)
    first = df[df["model"] == df["model"].iloc[0]]; hit1 = hitk = rr = n = 0; top_ans = []; top_un = []
    for _, r in first.iterrows():
        q = Q[r["qid"]]; ids, sc = r["retrieved"], r["scores"]
        if not ids: continue
        if q["gold_docs"] and not q["refuse"]:
            n += 1; g = set(q["gold_docs"]); rank = next((k for k, x in enumerate(ids, 1) if x in g), None)
            hit1 += ids[0] in g; hitk += all(x in ids for x in g); rr += 1 / rank if rank else 0; top_ans.append(sc[0])
        elif q["refuse"]: top_un.append(sc[0])
    ret = ""
    if meta["mode"] == "rag" and n:
        ret = (f"Questions with a known answer: {n}. Top-1 document correct: {hit1}/{n} ({hit1/n:.0%}). All needed documents in the top {meta['k']}: "
               f"{hitk}/{n} ({hitk/n:.0%}). Mean reciprocal rank: {rr/n:.2f}.\n\nBest retrieval score: answerable questions mean {sum(top_ans)/len(top_ans):.1f} "
               f"(min {min(top_ans):.1f}); unanswerable questions mean {sum(top_un)/max(len(top_un),1):.1f} (max {max(top_un) if top_un else 0:.1f}). "
               "If these ranges overlap, a simple score threshold cannot separate answerable from unanswerable questions.")
    ov_txt = ("\n".join("- " + u for u in used) if used else "- none")
    txt = f"""# DeepLab Phase 4 RAG summary: {meta['run_id']} ({meta['mode']} mode)

Settings: {json.dumps(meta['options'])} | documents per question: {meta['k']} | Ollama {meta['ollama_version']}

## Overall
{md(overall)}

## Pass rate by question type
{md(bytype)}

## Multi-turn conversations, by turn
{md(turns)}

## Retrieval quality
{ret or 'Not applicable in closed mode.'}

## Manual overrides applied (from overrides.json)
{ov_txt}

## Reading this correctly
- Pass/fail uses keyword rules, so it can miss a correct answer in unusual wording and accept a lucky one. Read the answers, or use the blind scoring sheet.
- "Correctly refused" means the answer contains a refusal or a statement that the information is not available. It does not prove nothing was made up.
- "Invented an answer" counts unanswerable questions where no refusal was detected.
- The questions were written by the project team with the documents in view, so retrieval is probably easier here than on real user questions.
"""
    (out / "summary.md").write_text(txt, encoding="utf-8"); print(txt); print(f"Wrote summary.md and per_question.csv in {out}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Summarise a RAG run.")
    ap.add_argument("results", help="rag/results/<run_id>/results.jsonl")
    ap.add_argument("--questions", help="your own questions file (default: the Marina Mart set)")
    ap.add_argument("--overrides", help="optional JSON file of manual judgements")
    a = ap.parse_args(); main(a.results, a.questions, a.overrides)
