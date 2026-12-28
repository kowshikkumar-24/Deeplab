import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from config import (
    MODELS,
    OPTIONS,
    DEFAULT_SYSTEM,
    GROUNDED_SYSTEM,
    ABSTAIN_TEXT,
    RAG_TOP_K,
    RAG_MIN_SCORE,
    STATE_FILE,
)
from llmutil import answer_status, trim_history, chat_ollama

app = FastAPI(title="Local LLM Chatbot")

lock = threading.Lock()


def _load():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, encoding="utf-8") as f:
                d = json.load(f)
            return d.get("histories", {}), d.get("timings", [])
        except Exception:
            pass
    return {}, []


histories, timings = _load()


def _save():
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(
            {"histories": histories, "timings": timings},
            f,
            ensure_ascii=False,
        )
    os.replace(tmp, STATE_FILE)


class ChatRequest(BaseModel):
    session_id: str = "default"
    model: str = "llama"
    message: str
    system_prompt: str = DEFAULT_SYSTEM
    use_kb: bool = False


def _last_valid_user_question(history):
    """Return the most recent user message that did NOT result in an abstention."""
    for i in range(len(history) - 1, -1, -1):
        m = history[i]
        if m.get("role") == "user":
            if i + 1 < len(history) and history[i + 1].get("role") == "assistant":
                if ABSTAIN_TEXT.lower() in history[i + 1].get("content", "").lower():
                    continue
            return m.get("content", "")
    return None


def retrieve(retriever, message, history):
    """Search the current message and combine it with the previous non-abstained user question.
    Only chunks scoring at or above RAG_MIN_SCORE are kept so irrelevant context is excluded."""
    hits = [h for h in retriever.search(message, RAG_TOP_K) if h["score"] >= RAG_MIN_SCORE]

    prev_q = _last_valid_user_question(history)
    if not prev_q:
        return hits

    combined = [
        h for h in retriever.search(f"{prev_q} {message}", RAG_TOP_K)
        if h["score"] >= RAG_MIN_SCORE
    ]

    seen = {h["chunk_id"] for h in combined}
    return combined + [h for h in hits if h["chunk_id"] not in seen]


@app.post("/chat")
def chat(req: ChatRequest):

    if req.model not in MODELS:
        raise HTTPException(
            400,
            f"model must be one of {list(MODELS)}",
        )

    clean_message = (req.message or "").strip()
    if not clean_message:
        raise HTTPException(
            400,
            "message must not be empty",
        )

    with lock:
        history = histories.setdefault(req.session_id, [])

        sources = []
        context = ""
        abstained = False

        system = req.system_prompt
        question = clean_message

        # Knowledge-base retrieval
        if req.use_kb:
            from rag import get_retriever

            hits = retrieve(
                get_retriever(),
                clean_message,
                history,
            )

            # Filter strictly by RAG_MIN_SCORE (defense in depth)
            hits = [h for h in hits if h["score"] >= RAG_MIN_SCORE]

            if not hits:
                abstained = True
            else:
                context = "\n".join(
                    f"[{h['source']}] {h['text']}"
                    for h in hits
                )

                sources = sorted({
                    h["source"] for h in hits
                })

                system = GROUNDED_SYSTEM

                question = (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION: {clean_message}"
                )

        # No relevant knowledge-base result
        if abstained:
            history += [
                {"role": "user", "content": clean_message},
                {"role": "assistant", "content": ABSTAIN_TEXT},
            ]

            _save()

            return {
                "reply": ABSTAIN_TEXT,
                "model": MODELS[req.model],
                "response_seconds": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "done_reason": "abstained",
                "reasoning_truncated": False,
                "history_trimmed": False,
                "abstained": True,
                "sources": [],
            }

        # Prepare conversation history
        trimmed_hist, est, was_trimmed = trim_history(
            system,
            history,
            extra=question,
        )

        messages = (
            [{"role": "system", "content": system}]
            + trimmed_hist
            + [{"role": "user", "content": question}]
        )

        # Call Ollama
        start = time.time()

        try:
            res = chat_ollama(req.model, messages)

        except requests.exceptions.ConnectionError:
            raise HTTPException(
                503,
                "Ollama is not running. Start it and try again.",
            )

        except requests.exceptions.Timeout:
            raise HTTPException(
                504,
                "The model took too long to respond.",
            )

        except Exception as e:
            raise HTTPException(
                500,
                f"Unexpected error: {e}",
            )

        elapsed = round(time.time() - start, 2)

        # Process model response
        answer, think_cut = answer_status(
            res["content"],
            res["done_reason"],
            res["output_tokens"],
        )

        if not answer:
            if think_cut:
                reply = (
                    "(The model used all its tokens while reasoning "
                    "and gave no final answer. Ask a shorter question "
                    "or raise num_predict in config.py.)"
                )
            else:
                reply = "(The model returned an empty answer.)"

        else:
            reply = answer

            history += [
                {"role": "user", "content": clean_message},
                {"role": "assistant", "content": answer},
            ]

        # Detect a model-generated RAG refusal
        model_abstained = (
            bool(req.use_kb)
            and ABSTAIN_TEXT.lower() in reply.lower()
        )

        timings.append({
            "model": req.model,
            "seconds": elapsed,
            "prompt_tokens": res["prompt_tokens"],
            "output_tokens": res["output_tokens"],
        })

        _save()

        return {
            "reply": reply,
            "model": MODELS[req.model],
            "response_seconds": elapsed,
            "prompt_tokens": res["prompt_tokens"],
            "output_tokens": res["output_tokens"],
            "done_reason": res["done_reason"],
            "reasoning_truncated": think_cut,
            "history_trimmed": was_trimmed,
            "abstained": model_abstained,
            "sources": [] if model_abstained else sources,
        }


@app.get("/history/{session_id}")
def get_history(session_id: str):
    return histories.get(session_id, [])


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    with lock:
        histories.pop(session_id, None)
        _save()

    return {"cleared": session_id}


@app.get("/stats")
def stats():
    out = {}

    for m in MODELS:
        t = [
            x for x in timings
            if x["model"] == m
        ]

        def avg(k):
            values = [
                x[k] for x in t
                if x.get(k) is not None
            ]

            return (
                round(sum(values) / len(values), 1)
                if values else None
            )

        out[m] = {
            "requests": len(t),
            "avg_seconds": avg("seconds"),
            "avg_prompt_tokens": avg("prompt_tokens"),
            "avg_output_tokens": avg("output_tokens"),
        }

    out["settings"] = OPTIONS

    return out
