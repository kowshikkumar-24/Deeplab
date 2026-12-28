"""Offline self-test: checks the logic WITHOUT Ollama (uses a fake model). Run: python app\\selftest.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
config.STATE_FILE = os.path.join(tempfile.mkdtemp(), "state.json")
from llmutil import split_think, answer_status, trim_history, est_tokens
import requests

ok = 0
def check(name, cond):
    global ok
    print(("PASS  " if cond else "FAIL  ") + name)
    ok += bool(cond)
    if not cond: check.failed.append(name)
check.failed = []

# 1. think-tag handling
check("closed <think> removed", split_think("<think>hmm</think>Final.") == ("Final.", False))
check("unclosed <think> flagged as truncated", split_think("<think>still thinking...") == ("", True))
check("plain text untouched", split_think("Hello") == ("Hello", False))

check("empty answer + done_reason=length flagged (new Ollama keeps thinking outside the text)", answer_status("", "length", 400) == ("", True))
check("old rows: empty answer + 400 tokens flagged", answer_status("", None, 400) == ("", True))
check("empty answer but stopped normally is NOT flagged", answer_status("", "stop", 10) == ("", False))

# 2. token budget
sysmsg = "You are helpful."
hist = []
for i in range(10):
    hist += [{"role": "user", "content": "q" * 600}, {"role": "assistant", "content": "a" * 600}]
t, est, was = trim_history(sysmsg, hist, extra="x" * 300)
budget = config.OPTIONS["num_ctx"] - config.OPTIONS["num_predict"] - config.SAFETY_MARGIN
check("long history is trimmed to fit num_ctx", was and est <= budget)
check("trimmed history keeps user/assistant pairs", len(t) % 2 == 0 and (not t or t[0]["role"] == "user"))
short, _, was2 = trim_history(sysmsg, hist[:2])
check("short history untouched", not was2 and len(short) == 2)

# 3. chatbot API with a fake model
from fastapi.testclient import TestClient
import chatbot
calls = []
def fake(model_key, messages, timeout=0):
    calls.append((model_key, messages))
    last = messages[-1]["content"]
    if model_key == "deepseek" and "REASONFOREVER" in last:
        return {"content": "<think>endless", "prompt_tokens": 50, "output_tokens": 400, "done_reason": "length", "load_s": 0, "total_s": 1}
    if model_key == "deepseek":
        return {"content": "<think>x</think>It is 14 days. [refund_policy.txt]", "prompt_tokens": 120, "output_tokens": 30, "done_reason": "stop", "load_s": 0, "total_s": 1}
    return {"content": "Hello there.", "prompt_tokens": 20, "output_tokens": 5, "done_reason": "stop", "load_s": 0, "total_s": 1}
chatbot.chat_ollama = fake
c = TestClient(chatbot.app)

r = c.post("/chat", json={"session_id": "s1", "model": "llama", "message": "Hi"}).json()
check("llama reply returned with token counts", r["reply"] == "Hello there." and r["prompt_tokens"] == 20)
r = c.post("/chat", json={"session_id": "s1", "model": "llama", "message": "Again"}).json()
check("history is sent on 2nd turn", len(calls[-1][1]) == 4)
r = c.post("/chat", json={"session_id": "s2", "model": "deepseek", "message": "REASONFOREVER"}).json()
check("truncated reasoning gives clear message + flag", r["reasoning_truncated"] and "reasoning" in r["reply"])
check("failed turn is NOT stored in history", c.get("/history/s2").json() == [])
r = c.post("/chat", json={"session_id": "s3", "model": "deepseek", "message": "How many days for a refund?", "use_kb": True}).json()
check("RAG: sources returned", "refund_policy.txt" in r["sources"])
check("RAG: context injected into prompt", "CONTEXT:" in calls[-1][1][-1]["content"] and config.GROUNDED_SYSTEM == calls[-1][1][0]["content"])
check("RAG: history stores plain question (not context)", c.get("/history/s3").json()[0]["content"] == "How many days for a refund?")
check("RAG: think text stripped from reply", "<think>" not in r["reply"])
# 3b. regression: the two validation FAILs (delivery accuracy + follow-up handling), offline
c.post("/chat", json={"session_id": "s6", "model": "llama", "message": "How long does delivery to Madurai take?", "use_kb": True})
ctx = calls[-1][1][-1]["content"]
check("FIX 1: Madurai prompt contains the 'within Tamil Nadu' rule (3 to 5 working days)", "3 to 5 working days within Tamil Nadu" in ctx)
check("FIX 1: Madurai prompt also contains the 'outside Tamil Nadu' rule, so the model can choose", "outside Tamil Nadu takes 6 to 9 working days" in ctx)
c.post("/chat", json={"session_id": "s7", "model": "llama", "message": "What is the express delivery fee?", "use_kb": True})
c.post("/chat", json={"session_id": "s7", "model": "llama", "message": "Is it available in Madurai?", "use_kb": True})
msgs = calls[-1][1]
check("FIX 2: express follow-up retrieves 'Chennai only'", "in Chennai only" in msgs[-1]["content"])
check("FIX 2: express follow-up sends the earlier question in the history", msgs[1]["content"] == "What is the express delivery fee?")
c.post("/chat", json={"session_id": "s8", "model": "llama", "message": "How many days of paid leave do I get?", "use_kb": True})
c.post("/chat", json={"session_id": "s8", "model": "llama", "message": "How many can I carry over?", "use_kb": True})
check("FIX 2: paid-leave follow-up retrieves the carry-over rule", "up to 6 days can be carried over" in calls[-1][1][-1]["content"])
check("FIX 2/1: grounded prompt tells the model to resolve follow-ups and match cities to regions",
      "follow-up" in config.GROUNDED_SYSTEM and "geographic" in config.GROUNDED_SYSTEM and config.ABSTAIN_TEXT in config.GROUNDED_SYSTEM)
n = len(calls)
r = c.post("/chat", json={"session_id": "s4", "model": "llama", "message": "Can I pay with cryptocurrency?", "use_kb": True}).json()
check("RAG: no relevant text -> abstains without calling model", r["abstained"] and len(calls) == n)
check("bad model name -> HTTP 400", c.post("/chat", json={"model": "gpt", "message": "x"}).status_code == 400)
def boom(*a, **k): raise requests.exceptions.ConnectionError()
chatbot.chat_ollama = boom
check("Ollama down -> HTTP 503", c.post("/chat", json={"session_id": "s5", "message": "x"}).status_code == 503)
chatbot.chat_ollama = fake
st = c.get("/stats").json()
check("/stats reports tokens and settings", st["llama"]["avg_prompt_tokens"] is not None and st["settings"]["num_ctx"] == config.OPTIONS["num_ctx"])
import importlib, json
saved = json.load(open(config.STATE_FILE, encoding="utf-8"))
check("history saved to disk (survives restart)", "s1" in saved["histories"])
print(f"\n{ok} checks passed, {len(check.failed)} failed")
sys.exit(1 if check.failed else 0)
