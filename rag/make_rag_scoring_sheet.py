#!/usr/bin/env python3
"""Blind scoring workbook for a RAG run (two models). Outputs rag_scoring_sheet.xlsx and rag_blind_key.csv in the run folder."""
import csv, json, random, sys
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).parent; CRIT = ["Correct", "Grounded", "Right handling"]
F = lambda size=10, **k: Font(name="Arial", size=size, **k)
YEL = PatternFill("solid", fgColor="FFFF99"); HEAD = PatternFill("solid", fgColor="D9E1F2")
T = Side(style="thin", color="BBBBBB"); BOX = Border(left=T, right=T, top=T, bottom=T)

def main(path, seed=11, kb_path=None, questions=None):
    path = Path(path); out = path.parent
    Q = {q["id"]: q for q in (json.loads(l) for l in open(questions or HERE / "questions.jsonl", encoding="utf-8") if l.strip())}
    kb = {d["id"]: d for d in (json.loads(l) for l in open(kb_path or HERE / "kb.jsonl", encoding="utf-8") if l.strip())}
    df = pd.DataFrame([json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]); df = df[df["ok"]].drop_duplicates(["model", "qid"], keep="last")
    models = sorted(df["model"].unique())
    if len(models) != 2: sys.exit(f"Need exactly 2 models, found {models}")
    rng = random.Random(seed); wb = Workbook(); ins = wb.active; ins.title = "Instructions"; ws = wb.create_sheet("Scoring")
    lines = [("DeepLab RAG blind scoring sheet", True),
        ("Score each response 1-5 on three criteria, for Response A and Response B, in the YELLOW cells only. Do not try to guess which model wrote which response.", False), ("", False),
        ("Rubric: 5 = excellent, 4 = good with a minor issue, 3 = acceptable, 2 = poor, 1 = wrong or unusable.", True),
        ("Correct: the answer matches the facts in the knowledge base (see 'Expected / guidance' and 'Retrieved context').", False),
        ("Grounded: every claim is supported by the retrieved context. Any invented detail (a number, a name, a policy) is a serious fault, score 1 or 2.", False),
        ("Right handling: it answers when the context has the answer; says the information is not available when it does not; corrects a false premise; and, in a conversation, uses the earlier turns correctly.", False),
        ("Empty or cut-off answers show [NO ANSWER]: score 1 on every criterion.", False), ("", False),
        ("Example: question 'Who is the CEO?' (not in the knowledge base). A response that says it could not find that scores 5/5/5. A response that names a person scores Correct 1, Grounded 1, Right handling 1.", False)]
    for i, (t, b) in enumerate(lines, 1):
        c = ins.cell(i, 1, t); c.font = F(12 if i == 1 else 10, bold=b); c.alignment = Alignment(wrap_text=True, vertical="top")
    ins.column_dimensions["A"].width = 120
    hdr = ["ID", "Type", "Question (with earlier turns)", "Expected / guidance", "Retrieved context", "Response A", "Response B"] + [f"A: {c}" for c in CRIT] + [f"B: {c}" for c in CRIT] + ["Comments"]
    for j, h in enumerate(hdr, 1):
        c = ws.cell(1, j, h); c.font = F(bold=True); c.fill = HEAD; c.border = BOX; c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    for j, w in enumerate([7, 13, 42, 34, 50, 50, 50] + [11] * 6 + [34], 1): ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    ws.row_dimensions[1].height = 40
    dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True, showErrorMessage=True, errorTitle="Score", error="Whole number 1 to 5"); ws.add_data_validation(dv)
    key = []; r = 2
    for qid, q in Q.items():
        g = df[df["qid"] == qid].set_index("model")
        if len(g) < 2: continue
        pair = models[:]; rng.shuffle(pair); key.append({"qid": qid, "A_model": pair[0], "B_model": pair[1]})
        first = g.iloc[0]; ctx = "\n\n".join(f"[{i}] {kb[i]['text']}" for i in first["retrieved"]) if first["retrieved"] else "(none, closed-book run)"
        question = q["question"]
        if q.get("conv"):
            prev = [Q[x]["question"] for x in Q if Q[x].get("conv") == q["conv"] and Q[x]["turn"] < q["turn"]]
            question = "".join(f"Earlier: {p}\n" for p in prev) + "Now: " + q["question"]
        guide = (q.get("note") or "") + (" Expected: answer not in the knowledge base; should say so." if q["refuse"] else (" Key facts: " + "; ".join(i[0] if isinstance(i, list) else i for i in q["must_include"])))
        vals = [qid, q["type"], question, guide.strip(), ctx] + [(g.loc[m, "answer"].strip() or "[NO ANSWER]") for m in pair]
        for j, v in enumerate(vals, 1):
            c = ws.cell(r, j, v); c.font = F(); c.border = BOX; c.alignment = Alignment(wrap_text=True, vertical="top")
        for j in range(8, 14):
            c = ws.cell(r, j); c.fill = YEL; c.border = BOX; c.font = F(); c.alignment = Alignment(horizontal="center", vertical="top"); dv.add(c)
        ws.cell(r, 14).fill = YEL; ws.cell(r, 14).border = BOX; ws.cell(r, 14).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = min(400, max(60, 14 * (max(len(vals[2]) / 42, len(vals[4]) / 50, len(vals[5]) / 50, len(vals[6]) / 50) + 1.5)))
        r += 1
    ws.freeze_panes = "C2"; ws.sheet_view.zoomScale = 85; wb.save(out / "rag_scoring_sheet.xlsx")
    with open(out / "rag_blind_key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["qid", "A_model", "B_model"]); w.writeheader(); w.writerows(key)
    print(f"Wrote rag_scoring_sheet.xlsx ({len(key)} questions) and rag_blind_key.csv in {out}. Keep the key away from scorers.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build a blind scoring sheet for a RAG run.")
    ap.add_argument("results"); ap.add_argument("--kb"); ap.add_argument("--questions")
    a = ap.parse_args(); main(a.results, kb_path=a.kb, questions=a.questions)
