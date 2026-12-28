import json
import os
import statistics
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "kb.jsonl"
Q_PATH = ROOT / "questions.jsonl"
MAIN_RESULTS = ROOT / "results" / "rag_main" / "results.jsonl"
OUT_DIR = ROOT / "results" / "rag_fixes_15"
OUT_JSONL = OUT_DIR / "results.jsonl"
OUT_SUMMARY = OUT_DIR / "summary.md"

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODELS = [
    m.strip()
    for m in os.environ.get("FIX_MODELS", "llama3.2:3b,deepseek-r1:1.5b").split(",")
    if m.strip()
]

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer ONLY using the provided context documents. "
    "Cite document IDs like [DOC-01] when used. "
    "If the question contains a false premise or wrong assumption, explicitly correct it "
    "using the context before answering. "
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


def ollama_chat(model: str, messages: list):
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0},
    }).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    kb_map = {
        (r.get("id") or r.get("doc_id")): r
        for r in load_jsonl(KB_PATH)
        if r.get("id") or r.get("doc_id")
    }
    q_rows = load_jsonl(Q_PATH)

    retrieved_map = {}
    for r in load_jsonl(MAIN_RESULTS):
        qid = r.get("qid")
        if qid and qid not in retrieved_map:
            retrieved_map[qid] = r.get("retrieved", [])

    # Target: 3 false-premise (F*) + 12 follow-up (C*) = 15 items
    target_rows = [
        q for q in q_rows
        if str(q.get("qid") or q.get("id") or "").startswith(("F", "C"))
    ]
    ordered = sorted(
        target_rows,
        key=lambda r: (
            str(r.get("conv") or ""),
            int(r.get("turn") or 0),
            str(r.get("qid") or r.get("id") or ""),
        ),
    )

    results = []
    for model in MODELS:
        conv_topic = {}
        conv_history = defaultdict(list)
        print(f"\n=== Running {len(ordered)} F/C items on {model} ===")

        for i, q in enumerate(ordered, 1):
            qid = q.get("qid") or q.get("id")
            q_text = q.get("question") or q.get("prompt") or q.get("query") or ""
            q_type = q.get("type", "")
            conv = q.get("conv")
            turn = int(q.get("turn") or 0)

            # Follow-up question rewriting
            effective_q = q_text
            if conv and turn > 1 and conv in conv_topic:
                effective_q = f"[Context topic from earlier turns: {conv_topic[conv]}] {q_text}"

            retrieved = retrieved_map.get(qid, [])
            context = format_context(retrieved, kb_map)
            user_msg = f"Context:\n{context}\n\nQuestion: {effective_q}" if context else effective_q

            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            if conv:
                for prev_u, prev_a in conv_history[conv]:
                    messages.append({"role": "user", "content": prev_u})
                    messages.append({"role": "assistant", "content": prev_a})
            messages.append({"role": "user", "content": user_msg})

            t0 = time.perf_counter()
            ok, answer, err, eval_tokens = False, "", None, None
            try:
                data = ollama_chat(model, messages)
                answer = (data.get("message", {}).get("content") or "").strip()
                eval_tokens = data.get("eval_count")
                ok = True
            except Exception as e:
                err = str(e)
            wall_s = round(time.perf_counter() - t0, 3)

            if conv and ok:
                conv_history[conv].append((q_text, answer))
                prev_topics = conv_topic.get(conv, "")
                conv_topic[conv] = (prev_topics + " | " + q_text)[:240] if prev_topics else q_text[:240]

            results.append({
                "model": model,
                "qid": qid,
                "type": q_type,
                "conv": conv,
                "turn": turn,
                "rewritten_question": effective_q,
                "wall_s": wall_s,
                "eval_tokens": eval_tokens,
                "answer": answer,
                "ok": ok,
                "error": err,
            })
            print(f"[{i:02d}/{len(ordered)}] {qid} ({wall_s:.2f}s) ok={ok}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = ["# 15-Item Fixes Re-Run Summary (3 False-Premise + 12 Follow-Up)", ""]
    for model in MODELS:
        rows = [r for r in results if r["model"] == model]
        ok_rows = [r for r in rows if r["ok"]]
        lats = [r["wall_s"] for r in ok_rows]
        lines.extend([
            f"## {model}",
            f"- Successful: {len(ok_rows)}/{len(rows)}",
            f"- Median latency: {statistics.median(lats):.2f} s" if lats else "- Median latency: n/a",
            f"- Mean latency: {statistics.mean(lats):.2f} s" if lats else "- Mean latency: n/a",
            "",
        ])
    OUT_SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT_JSONL} and {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
