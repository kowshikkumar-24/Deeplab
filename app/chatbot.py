import time
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OLLAMA = "http://localhost:11434/api/chat"
MODELS = {"llama": "llama3.1:8b", "deepseek": "deepseek-r1:8b"}

app = FastAPI(title="Local LLM Chatbot")
histories = {}          # session_id -> list of messages
timings = []            # response-time log

class ChatRequest(BaseModel):
    session_id: str = "default"
    model: str = "llama"                       # "llama" or "deepseek"
    message: str
    system_prompt: str = "You are a helpful business assistant."

@app.post("/chat")
def chat(req: ChatRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"model must be one of {list(MODELS)}")
    history = histories.setdefault(req.session_id, [])
    history.append({"role": "user", "content": req.message})
    messages = [{"role": "system", "content": req.system_prompt}] + history

    start = time.time()
    try:
        r = requests.post(OLLAMA, json={
            "model": MODELS[req.model], "messages": messages, "stream": False,
            "options": {"temperature": 0.3, "num_ctx": 2048, "num_predict": 400},
        }, timeout=1800)
        r.raise_for_status()
        reply = r.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        history.pop()
        raise HTTPException(503, "Ollama is not running. Start it and try again.")
    except requests.exceptions.Timeout:
        history.pop()
        raise HTTPException(504, "The model took too long to respond.")
    except Exception as e:
        history.pop()
        raise HTTPException(500, f"Unexpected error: {e}")

    elapsed = round(time.time() - start, 2)
    history.append({"role": "assistant", "content": reply})
    timings.append({"model": req.model, "seconds": elapsed})
    return {"reply": reply, "model": MODELS[req.model], "response_seconds": elapsed}

@app.get("/history/{session_id}")
def get_history(session_id: str):
    return histories.get(session_id, [])

@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    histories.pop(session_id, None)
    return {"cleared": session_id}

@app.get("/stats")
def stats():
    out = {}
    for m in MODELS:
        t = [x["seconds"] for x in timings if x["model"] == m]
        out[m] = {"requests": len(t), "avg_seconds": round(sum(t) / len(t), 2) if t else None}
    return out