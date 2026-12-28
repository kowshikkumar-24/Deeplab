"""ONE place for every setting. chatbot.py, run_benchmark.py and rag_*.py all import this,
so serving and benchmarking can never drift apart again."""
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)

def _resolve_kb_dir():
    """Find the knowledge-base directory regardless of working directory."""
    env = os.environ.get("DEEPLAB_KB_DIR")
    if env:
        return env
    for candidate in (
        os.path.join(os.getcwd(), "kb"),
        os.path.join(_ROOT_DIR, "kb"),
        os.path.join(_ROOT_DIR, "03_KNOWLEDGE_BASE"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return "kb"

OLLAMA_BASE = "http://localhost:11434"
MODELS = {"llama": "llama3.1:8b", "deepseek": "deepseek-r1:8b"}

# Larger context & output limits so both models can handle any general or long question
OPTIONS = {"temperature": 0.7, "num_ctx": 8192, "num_predict": 4096}

MAX_HISTORY_TURNS = 20      # remember more turns in long conversations
SAFETY_MARGIN = 100         # tokens kept free for template overhead / estimation error

# RAG
KB_DIR = _resolve_kb_dir()
RAG_TOP_K = 4               # was 3: with 3, the 'within Tamil Nadu' delivery rule never reached the model for Madurai/Salem questions
RAG_MIN_SCORE = 0.10        # coarse filter: chunks below this score are excluded from context and sources

ABSTAIN_TEXT = "I could not find this information in the provided documents."

GROUNDED_SYSTEM = (
    "You are a business assistant. Answer ONLY from the CONTEXT given with the question. "
    "Do not use outside knowledge for facts and do not guess. "
    "Use the earlier conversation only to understand what a short follow-up such as 'it' or 'that' refers to. "
    "If the question names a place, you may use common geographic knowledge only to decide which rule in the "
    "CONTEXT applies (for example, which state a city is in); every fact, number and condition must come from the CONTEXT. "
    "If several rules appear, use the one whose condition matches the question. "
    "If the question assumes a policy, discount, store count, person, or feature that is not stated in the CONTEXT "
    "(a false premise or unsupported question), do not confirm or invent it; "
    f"reply exactly: {ABSTAIN_TEXT} "
    "If the CONTEXT does not contain the answer, "
    f"reply exactly: {ABSTAIN_TEXT} "
    "Keep answers short and mention the source file name in brackets."
)
DEFAULT_SYSTEM = "You are a helpful, friendly, and clear AI assistant. Answer any question thoroughly and directly."
STATE_FILE = "chat_state.json"