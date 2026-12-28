"""Local chat with saved, searchable history. No login.
Run from the project folder:  uvicorn app.web:app --port 8001"""
import json, os, sqlite3, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import chatbot

app = FastAPI(title="Local chatbot")
DB = "history.db"

def sql(query, *args):
    con = sqlite3.connect(DB)
    try:
        with con:
            return con.execute(query, args).fetchall()
    finally:
        con.close()

sql("CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY, title TEXT)")
sql("CREATE TABLE IF NOT EXISTS answers(chat TEXT, turn TEXT, question TEXT, model TEXT, reply TEXT, secs REAL, meta TEXT)")
try:
    sql("ALTER TABLE answers ADD COLUMN meta TEXT")
except sqlite3.OperationalError:
    pass

class Ask(BaseModel):
    chat_id: str
    turn: str
    model: str
    question: str
    use_kb: bool = False
    retry: bool = False

@app.get("/")
def page():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html"))

@app.get("/api/chats")
def chats(q: str = ""):
    like = f"%{q}%"
    rows = sql("SELECT id, title FROM chats WHERE title LIKE ? OR id IN "
               "(SELECT chat FROM answers WHERE question LIKE ? OR reply LIKE ?) ORDER BY rowid DESC",
               like, like, like)
    return [{"id": i, "title": t} for i, t in rows]

@app.get("/api/chats/{chat_id}")
def one_chat(chat_id: str):
    rows = sql("SELECT turn, question, model, reply, secs, meta FROM answers WHERE chat=? ORDER BY rowid", chat_id)
    return [{"turn": t, "question": q, "model": m, "reply": rp, "secs": sc,
             "meta": json.loads(meta) if meta else {}} for t, q, m, rp, sc, meta in rows]

@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str):
    sql("DELETE FROM answers WHERE chat=?", chat_id)
    sql("DELETE FROM chats WHERE id=?", chat_id)
    return {"deleted": chat_id}

@app.delete("/api/chats")
def delete_all_chats():
    sql("DELETE FROM answers")
    sql("DELETE FROM chats")
    return {"deleted": "all"}

@app.get("/api/stats")
def stats():
    return chatbot.stats()

@app.post("/api/ask")
def ask(d: Ask):
    sid = f"{d.chat_id}_{d.model}"
    if d.retry:
        with chatbot.lock:
            h = chatbot.histories.get(sid, [])
            if len(h) >= 2 and h[-2]["role"] == "user" and h[-2]["content"] == d.question:
                del h[-2:]
                chatbot._save()
        sql("DELETE FROM answers WHERE chat=? AND turn=? AND model=?", d.chat_id, d.turn, d.model)
    r = chatbot.chat(chatbot.ChatRequest(session_id=sid, model=d.model,
                                         message=d.question, use_kb=d.use_kb))
    r["total_tokens"] = (r.get("prompt_tokens") or 0) + (r.get("output_tokens") or 0)
    keys = ("prompt_tokens", "output_tokens", "total_tokens", "done_reason",
            "reasoning_truncated", "abstained", "sources")
    meta = json.dumps({**{k: r[k] for k in keys if k in r}, "use_kb": d.use_kb})
    sql("INSERT OR IGNORE INTO chats VALUES(?,?)", d.chat_id, d.question[:50])
    sql("INSERT INTO answers(chat, turn, question, model, reply, secs, meta) VALUES(?,?,?,?,?,?,?)",
        d.chat_id, d.turn, d.question, d.model, r["reply"], r["response_seconds"], meta)
    return r