"""Drop-in FastAPI router for the RAG chatbot. In your app:
    from rag.rag_router import router
    app.include_router(router)
Settings come from environment variables: RAG_KB (path to your knowledge base, default rag/my_kb.jsonl), RAG_MODEL (default llama3.2:3b),
RAG_ORG (organisation name in the prompt). Conversation history is kept in memory per session_id, so it resets when the server restarts."""
import os, sys, time
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
sys.path.insert(0, str(Path(__file__).parent))
from rag_chat import RagBot   # noqa: E402

router = APIRouter(prefix="/rag", tags=["rag"])
_bots, _sessions = {}, {}

class ChatIn(BaseModel):
    session_id: str
    message: str
    model: str | None = None

def _bot(model):
    key = model or os.environ.get("RAG_MODEL", "llama3.2:3b")
    if key not in _bots:
        kb = os.environ.get("RAG_KB", str(Path(__file__).parent / "my_kb.jsonl"))
        if not Path(kb).exists(): raise HTTPException(500, f"Knowledge base not found: {kb}. Run ingest_docs.py first.")
        _bots[key] = RagBot(kb, key, org=os.environ.get("RAG_ORG", "the organisation"))
    return _bots[key]

@router.post("/chat")
def rag_chat(body: ChatIn):
    if not body.message.strip(): raise HTTPException(400, "Empty message")
    bot = _bot(body.model); hist = _sessions.setdefault(body.session_id, [])
    t0 = time.perf_counter()
    try: r = bot.ask(body.message, hist)
    except Exception as e: raise HTTPException(502, f"Model call failed: {str(e)[:200]}")
    hist.extend([{"role": "user", "content": body.message}, {"role": "assistant", "content": r["answer"]}])
    del hist[:-20]                                    # keep the last 10 exchanges
    r.pop("thinking", None)                           # never show the model's reasoning text to users
    r["total_s"] = round(time.perf_counter() - t0, 2)
    return r

@router.post("/reset/{session_id}")
def reset(session_id: str):
    _sessions.pop(session_id, None); return {"status": "cleared"}
