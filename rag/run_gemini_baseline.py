import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "kb.jsonl"
Q_PATH = ROOT / "questions.jsonl"
MAIN_RESULTS = ROOT / "results" / "rag_main" / "results.jsonl"
OUT_DIR = ROOT / "results" / "rag_gemini"
OUT_JSONL = OUT_DIR / "results.jsonl"
OUT_SUMMARY = OUT_DIR / "summary.md"

PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-4-hydrogen")
MODELS = [PRIMARY_MODEL, "gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]
# Deduplicate while preserving order
MODELS = list(dict.fromkeys(MODELS))
DELAY_S = float(os.environ.get("GEMINI_DELAY_S", "4"))

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question ONLY using the "
    "provided context documents. Cite the document IDs like [DOC-01] when used. "
    "If the context does not contain the answer, respond: "
    "'I could not find that in the knowledge base.'"
)


def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_context(retrieved_ids, kb_map):
    blocks = []
    for item in retrieved_ids:
        doc_id = item.get("id") if isinstance(item, dict) else item
        doc = kb_map.get(doc_id)
        if doc:
            text = doc.get("text") or doc.get("content") or doc.get("body") or str(doc)
            blocks.append(f"[{doc_id}] {text}")
    return "\n\n".join(blocks)


def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("ERROR: Set $env:GEMINI_API_KEY before running.")

    client = genai.Client(api_key=api_key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    kb_map = {
        (row.get("id") or row.get("doc_id")): row
        for row in load_jsonl(KB_PATH)
        if row.get("id") or row.get("doc_id")
    }
    q_rows = load_jsonl(Q_PATH)

    retrieved_map = {}
    for row in load_jsonl(MAIN_RESULTS):
        qid = row.get("qid")
        if qid and qid not in retrieved_map:
            retrieved_map[qid] = row.get("retrieved", [])

    # Resume: keep already-successful rows
    existing = {}
    if OUT_JSONL.exists():
        for row in load_jsonl(OUT_JSONL):
            if row.get("ok"):
                existing[row["qid"]] = row

    ordered = sorted(
        q_rows,
        key=lambda r: (
            str(r.get("conv") or ""),
            int(r.get("turn") or 0),
            str(r.get("qid") or r.get("id") or ""),
        ),
    )

    conv_history = defaultdict(list)
    results = []

    print(f"Resuming with fallback order {MODELS}: {len(existing)} done, {len(ordered)-len(existing)} left...")
    for i, q in enumerate(ordered, 1):
        qid = q.get("qid") or q.get("id")
        q_text = q.get("question") or q.get("prompt") or q.get("query") or ""
        q_type = q.get("type", "")
        conv = q.get("conv")
        turn = q.get("turn")

        if qid in existing:
            rec = existing[qid]
            results.append(rec)
            if conv:
                conv_history[conv].append((q_text, rec["answer"]))
            print(f"[{i:02d}/{len(ordered)}] {qid} (cached ok=True, {rec.get('model')})")
            continue

        retrieved = retrieved_map.get(qid, [])
        context = format_context(retrieved, kb_map)
        user_prompt = f"Context:\n{context}\n\nQuestion: {q_text}" if context else q_text

        contents = []
        if conv:
            for prev_q, prev_a in conv_history[conv]:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prev_q)]))
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=prev_a)]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        ok, answer, err, prompt_tokens, eval_tokens, wall_s, used_model = (
            False, "", None, None, None, 0.0, PRIMARY_MODEL
        )
        for m in MODELS:
            for wait_s in (0, 10, 20):
                if wait_s:
                    print(f"    retrying {m} on {qid} in {wait_s}s...")
                    time.sleep(wait_s)
                t0 = time.perf_counter()
                try:
                    resp = client.models.generate_content(
                        model=m,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=0.0,
                        ),
                    )
                    answer = (resp.text or "").strip()
                    if resp.usage_metadata:
                        prompt_tokens = resp.usage_metadata.prompt_token_count
                        eval_tokens = resp.usage_metadata.candidates_token_count
                    ok = True
                    err = None
                    used_model = m
                    wall_s = round(time.perf_counter() - t0, 3)
                    break
                except Exception as e:
                    wall_s = round(time.perf_counter() - t0, 3)
                    err = str(e)
                    if not any(k in err for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                        break  # e.g., 404 model not found — move to next model immediately
            if ok:
                break

        if conv and ok:
            conv_history[conv].append((q_text, answer))

        rec = {
            "run_id": "rag_gemini",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model": used_model,
            "qid": qid,
            "type": q_type,
            "conv": conv,
            "turn": turn,
            "retrieved": retrieved,
            "wall_s": wall_s,
            "prompt_tokens": prompt_tokens,
            "eval_tokens": eval_tokens,
            "answer_chars": len(answer),
            "answer": answer,
            "ok": ok,
            "error": err,
        }
        results.append(rec)
        # Save incrementally so progress is never lost
        with open(OUT_JSONL, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{i:02d}/{len(ordered)}] {qid} ({wall_s:.2f}s) ok={ok} model={used_model}")
        time.sleep(DELAY_S)

    latencies = [r["wall_s"] for r in results if r["ok"]]
    ok_count = sum(1 for r in results if r["ok"])
    model_counts = defaultdict(int)
    for r in results:
        if r["ok"]:
            model_counts[r["model"]] += 1

    summary_lines = [
        f"# Gemini Baseline Summary",
        "",
        f"- Questions run: {len(results)}",
        f"- Successful: {ok_count}/{len(results)}",
        f"- Models used: {dict(model_counts)}",
        f"- Median latency: {statistics.median(latencies):.2f} s" if latencies else "- Median latency: n/a",
        f"- Mean latency: {statistics.mean(latencies):.2f} s" if latencies else "- Mean latency: n/a",
        f"- Total prompt tokens: {sum(r['prompt_tokens'] or 0 for r in results)}",
        f"- Total output tokens: {sum(r['eval_tokens'] or 0 for r in results)}",
        "",
        f"Saved full output to `{OUT_JSONL}`.",
    ]
    OUT_SUMMARY.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\nDone! Wrote {OUT_JSONL} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
