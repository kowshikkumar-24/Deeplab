#!/usr/bin/env python3
"""DeepLab Phase 4: RAG experiment. For each question, retrieve documents from the synthetic knowledge base,
ask each model to answer using only that context, and log answers plus timing. Resumable per question/conversation.
  --mode rag     (default) answer from retrieved context
  --mode closed  no context at all (shows what the model makes up without the knowledge base)"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "eval")); sys.path.insert(0, str(HERE))
from run_eval import chat, unload, ps_snapshot, MemSampler, OLLAMA, DEFAULT_MODELS   # noqa: E402
from retriever import BM25, load_kb   # noqa: E402
import httpx   # noqa: E402

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REFUSAL = "I could not find that in the knowledge base."
SYS_RAG = ("You are an assistant for Marina Mart, an online retailer. Answer the question using only the information in the "
           "provided context. Cite the document id in square brackets, for example [DOC-03]. If the context does not contain "
           f"the answer, reply exactly: {REFUSAL} Do not use outside knowledge.")
SYS_CLOSED = "You are an assistant for Marina Mart, an online retailer. Answer the question. If you do not know, say so."

def build_query(turns, i, history_turns):
    prev = [t["question"] for t in turns[max(0, i - history_turns):i]]
    return " ".join(prev + [turns[i]["question"]])

def context_block(hits):
    return "\n\n".join(f"[{d['id']}] {d['title']}: {d['text']}" for d, _ in hits)

def units(questions):
    """Group into units: single questions, or whole conversations (turns in order)."""
    out, seen = [], {}
    for q in questions:
        if q.get("conv"):
            if q["conv"] not in seen: seen[q["conv"]] = []; out.append(seen[q["conv"]])
            seen[q["conv"]].append(q)
        else: out.append([q])
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--kb", default=str(HERE / "kb.jsonl")); ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    ap.add_argument("--mode", choices=["rag", "closed"], default="rag")
    ap.add_argument("--k", type=int, default=3, help="documents retrieved per question")
    ap.add_argument("--history-turns", type=int, default=2, help="earlier user turns added to the retrieval query")
    ap.add_argument("--min-score", type=float, default=None, help="optional guardrail: if the best BM25 score is below this, send no context")
    ap.add_argument("--limit", type=int); ap.add_argument("--run-id", default=datetime.now().strftime("rag_%Y%m%d_%H%M"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--num-ctx", type=int, default=4096); ap.add_argument("--num-predict", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2); ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--cooldown", type=float, default=3.0)
    a = ap.parse_args()

    bm = BM25(load_kb(a.kb)); questions = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    us = units(questions)
    if a.limit: us = us[:a.limit]
    options = {"temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "num_ctx": a.num_ctx, "num_predict": a.num_predict}
    system = SYS_RAG if a.mode == "rag" else SYS_CLOSED
    run_dir = Path(a.out) / a.run_id; run_dir.mkdir(parents=True, exist_ok=True); res_path = run_dir / "results.jsonl"
    done = {}
    if res_path.exists():
        for l in open(res_path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("ok"): done.setdefault((r["model"], r["qid"]), r)
    try: version = httpx.get(f"{OLLAMA}/api/version", timeout=10).json().get("version")
    except Exception: sys.exit(f"Cannot reach Ollama at {OLLAMA}. Is it running?")
    (run_dir / "meta.json").write_text(json.dumps({"run_id": a.run_id, "mode": a.mode, "models": a.models, "options": options,
        "k": a.k, "history_turns": a.history_turns, "min_score": a.min_score, "system_prompt": system, "ollama_version": version,
        "n_questions": sum(len(u) for u in us), "started": datetime.now().isoformat(timespec="seconds")}, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(len(u) for u in us) * len(a.models); n = 0; fails = 0
    print(f"Run {a.run_id} ({a.mode}): {sum(len(u) for u in us)} questions x {len(a.models)} models. Output: {run_dir}")

    for model in a.models:
        for m in a.models: unload(m)
        time.sleep(2); first = not any(k[0] == model for k in done)
        for turns in us:
            history = []   # (question, model answer) of this conversation
            for i, q in enumerate(turns):
                n += 1
                if (model, q["id"]) in done:
                    history.append((q["question"], done[(model, q["id"])]["answer"])); continue
                if a.mode == "rag":
                    hits = bm.search(build_query(turns, i, a.history_turns), a.k)
                    use = hits if (a.min_score is None or hits[0][1] >= a.min_score) else []
                    ctx = context_block(use) if use else "(no relevant documents were found)"
                    user = f"Context:\n{ctx}\n\nQuestion: {q['question']}"
                else:
                    hits, user = [], q["question"]
                msgs = [{"role": "system", "content": system}]
                for hq, ha in history: msgs += [{"role": "user", "content": hq}, {"role": "assistant", "content": ha or REFUSAL}]
                msgs.append({"role": "user", "content": user})
                s = MemSampler(); s.start()
                rec = {"run_id": a.run_id, "ts": datetime.now().isoformat(timespec="seconds"), "model": model, "qid": q["id"], "type": q["type"],
                       "conv": q.get("conv"), "turn": q.get("turn"), "cold_start": first,
                       "retrieved": [d["id"] for d, _ in hits], "scores": [sc for _, sc in hits]}
                try:
                    rec.update(chat(model, msgs, options, timeout=a.timeout)); rec["ok"] = True; fails = 0
                    if first: rec["ps"] = ps_snapshot()
                    first = False
                except Exception as e:
                    rec.update({"ok": False, "error": str(e)[:300], "answer": ""}); fails += 1
                rec.update(s.finish())
                with open(res_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{n}/{total}] {model} {q['id']} " + (f"{rec['wall_s']:.1f}s" + (" TRUNCATED" if rec["truncated"] else "") if rec["ok"] else f"FAILED {rec['error'][:60]}"), flush=True)
                history.append((q["question"], rec.get("answer", "")))
                if fails >= 5: sys.exit("5 failures in a row; stopping. Re-run the same command to resume.")
                time.sleep(a.cooldown)
        unload(model)
    print(f"Done. Next: python rag/rag_metrics.py {res_path}")

if __name__ == "__main__":
    main()
