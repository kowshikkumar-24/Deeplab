#!/usr/bin/env python3
"""A chatbot that answers from your own documents (RAG) using a local Ollama model.
Use it as a library in your app:
    from rag_chat import RagBot
    bot = RagBot("rag/my_kb.jsonl", model="llama3.2:3b", org="Your Company")
    result = bot.ask("What is the return policy?", history=[])   # history: [{"role": "user"|"assistant", "content": "..."}]
or try it in the terminal:
    python rag/rag_chat.py --kb rag/my_kb.jsonl --model llama3.2:3b
    python rag/rag_chat.py --kb rag/my_kb.jsonl --ask "What is the return policy?"      (one question)
This is retrieval, not training: the model's weights do not change. It reads the retrieved documents with every question."""
import argparse, re, sys
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "eval")); sys.path.insert(0, str(HERE))
from run_eval import chat          # noqa: E402  streaming Ollama call that also records timing
from retriever import BM25, load_kb  # noqa: E402

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REFUSAL = "I could not find that in the knowledge base."
CORRECTION_RULE = (" If the question assumes something that the context contradicts, say so politely and give the correct information from the context.")

def system_prompt(org, correction_rule):
    return (f"You are an assistant for {org}. Answer the question using only the information in the provided context. "
            "Cite the document id in square brackets, for example [DOC-003]. If the context does not contain the answer, reply exactly: "
            f"{REFUSAL} Do not use outside knowledge." + (CORRECTION_RULE if correction_rule else ""))

class RagBot:
    def __init__(self, kb_path, model="llama3.2:3b", k=3, history_turns=2, num_ctx=4096, num_predict=1024,
                 temperature=0.2, seed=42, org="the organisation", correction_rule=False, keep_alive="10m"):
        self.docs = load_kb(kb_path); self.bm = BM25(self.docs); self.by_id = {d["id"]: d for d in self.docs}
        self.model, self.k, self.history_turns, self.keep_alive = model, k, history_turns, keep_alive
        self.options = {"temperature": temperature, "top_p": 0.9, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict}
        self.system = system_prompt(org, correction_rule)

    def ask(self, question, history=None):
        history = history or []
        prev = [m["content"] for m in history if m["role"] == "user"][-self.history_turns:]
        hits = self.bm.search(" ".join(prev + [question]), self.k)      # earlier questions help short follow-ups find the right document
        ctx = "\n\n".join(f"[{d['id']}] {d['title']}: {d['text']}" for d, _ in hits)
        msgs = [{"role": "system", "content": self.system}] + [{"role": m["role"], "content": m["content"]} for m in history]
        msgs.append({"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"})
        r = chat(self.model, msgs, self.options, keep_alive=self.keep_alive)
        ans = r["answer"].strip(); cited = list(dict.fromkeys(re.findall(r"DOC-\d+", ans))); got = [d["id"] for d, _ in hits]
        flags = []
        if not ans: flags.append("empty_answer" + (" (cut off at the token limit)" if r["truncated"] else ""))
        elif REFUSAL.rstrip(".") in ans and len(ans) > len(REFUSAL) + 25: flags.append("refusal_sentence_mixed_with_answer")
        if ans and REFUSAL.rstrip(".") not in ans and not cited: flags.append("no_citation")
        if [c for c in cited if c not in got]: flags.append("cites_document_that_was_not_retrieved")
        return {"answer": ans, "sources": [{"id": d["id"], "title": d["title"], "score": s, "cited": d["id"] in cited, "text": d["text"]} for d, s in hits],
                "flags": flags, "latency_s": r["wall_s"], "tokens_per_sec": r["tokens_per_sec"], "truncated": r["truncated"], "thinking": r["thinking"]}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", default=str(HERE / "kb.jsonl")); ap.add_argument("--model", default="llama3.2:3b")
    ap.add_argument("--org", default="the organisation"); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--correction-rule", action="store_true", help="add the (untested) rule that corrects wrong assumptions in questions")
    ap.add_argument("--ask", help="ask one question and exit")
    a = ap.parse_args(); bot = RagBot(a.kb, a.model, k=a.k, org=a.org, correction_rule=a.correction_rule)
    history = []
    def turn(q):
        r = bot.ask(q, history); print("\nAnswer:", r["answer"] or "(empty)")
        print("Sources:", ", ".join(f"{s['id']} ({s['title']}){' *' if s['cited'] else ''}" for s in r["sources"]), "  (* = cited)")
        if r["flags"]: print("Flags:", ", ".join(r["flags"]))
        print(f"Time: {r['latency_s']} s\n"); history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"]}])
    if a.ask: turn(a.ask); return
    print(f"Chat with {len(bot.docs)} document chunks using {a.model}. Type 'quit' to stop.")
    while True:
        try: q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt): break
        if q.lower() in ("quit", "exit", ""): break
        turn(q)

if __name__ == "__main__":
    main()
