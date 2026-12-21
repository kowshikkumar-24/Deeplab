# DeepLab - Phase 3: Local LLM Chatbot (Llama vs DeepSeek)

FastAPI chatbot that talks to local models through Ollama.

## Features
- Model selection: Llama 3.1 8B or DeepSeek-R1 8B
- Text input and output (web page at `/`)
- Conversation history per session (last 10 messages kept)
- Configurable system prompt
- API integration: `POST /chat`, `GET/DELETE /history/{session_id}`, `GET /stats`
- Error handling: Ollama down (503), timeout (504), bad model (400)
- Response-time monitoring: `response_seconds` in every reply and `/stats`

## Setup
1. Install Ollama and run: `ollama pull llama3.1:8b` and `ollama pull deepseek-r1:8b`
2. `python -m venv .venv` then activate it
3. `pip install -r requirements.txt`

## Run
```
cd app
python -m uvicorn chatbot:app --reload
```
Open http://127.0.0.1:8000 (chat page) or http://127.0.0.1:8000/docs (API).

## Known model limitations (for validation)
- DeepSeek shows its reasoning first, so it is slower (about 3x) and needs a larger token limit (set to 1500).
- Llama is faster but gives shorter, less deep answers.
- Both run on CPU at about 4 tokens/second, so replies take 20-100 seconds.
