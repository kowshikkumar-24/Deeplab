import re
import requests
from config import OLLAMA_BASE, MODELS, OPTIONS, MAX_HISTORY_TURNS, SAFETY_MARGIN

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S)

def split_think(text):
    """Remove DeepSeek <think> blocks. Returns (final_answer, reasoning_truncated).
    reasoning_truncated=True when the model ran out of tokens while still thinking
    (an unclosed <think>), so the real answer never appeared."""
    text = text or ""
    answer = _THINK_CLOSED.sub("", text)
    truncated = False
    if "<think>" in answer:
        truncated = True
        answer = answer.split("<think>")[0]
    return answer.strip(), truncated

def answer_status(raw, done_reason=None, tokens=None):
    """Final answer + whether DeepSeek's reasoning was cut off.
    Newer Ollama versions keep the thinking OUTSIDE the text, so a cut-off shows up as an EMPTY answer
    with done_reason == "length" (older result rows: tokens >= 399). Both cases are flagged."""
    answer, cut = split_think(raw)
    if not answer and not cut:
        try:
            reason = None if done_reason is None or done_reason != done_reason else str(done_reason)
        except Exception:
            reason = None
        if reason == "length" or (not reason and tokens is not None and tokens == tokens and float(tokens) >= 399):
            cut = True
    return answer, cut

def est_tokens(s):
    """Cheap, slightly pessimistic estimate (Tamil and code use more tokens per character)."""
    return len(s) // 3 + 4

def trim_history(system, history, extra=""):
    """Drop the oldest turns until system + history + extra + answer budget fit in num_ctx.
    history = list of {"role","content"}; returns (trimmed_history, estimated_prompt_tokens, was_trimmed)."""
    budget = OPTIONS["num_ctx"] - OPTIONS["num_predict"] - SAFETY_MARGIN
    hist = list(history[-MAX_HISTORY_TURNS * 2:])
    trimmed = len(hist) < len(history)
    # Ensure trimmed window never starts on a dangling assistant turn (e.g. from corrupted state)
    while hist and hist[0].get("role") != "user":
        hist = hist[1:]
        trimmed = True
    if len(hist) % 2 == 1:
        hist = hist[:-1]
        trimmed = True
    def total():
        return est_tokens(system) + est_tokens(extra) + sum(est_tokens(m["content"]) for m in hist)
    while hist and total() > budget:
        hist = hist[2:]            # drop one user+assistant pair
        trimmed = True
    return hist, total(), trimmed

def chat_ollama(model_key, messages, timeout=1800):
    r = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODELS[model_key], "messages": messages,
        "stream": False, "options": OPTIONS}, timeout=timeout)
    r.raise_for_status()
    d = r.json()
    return {
        "content": d["message"]["content"],
        "prompt_tokens": d.get("prompt_eval_count"),
        "output_tokens": d.get("eval_count"),
        "done_reason": d.get("done_reason"),          # "length" = hit num_predict
        "load_s": round(d.get("load_duration", 0) / 1e9, 2),
        "total_s": round(d.get("total_duration", 0) / 1e9, 2),
    }
