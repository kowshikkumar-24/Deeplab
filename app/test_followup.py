"""Follow-up retrieval check. Real retriever, no Ollama. Run from the project folder: python app\\test_followup.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chatbot import retrieve
from rag import get_retriever

CASES = [  # (previous question or None, message, text that must be in the retrieved context)
    (None, "How long does delivery to Madurai take?", "3 to 5 working days within Tamil Nadu"),
    (None, "How long does delivery to Madurai take?", "outside Tamil Nadu takes 6 to 9 working days"),
    (None, "How long does delivery to Delhi take?", "outside Tamil Nadu takes 6 to 9 working days"),
    ("What is the express delivery fee?", "Is it available in Madurai?", "in Chennai only"),
    ("How many days of paid leave do I get?", "How many can I carry over?", "up to 6 days can be carried over"),
    ("Tell me about Silver membership.", "And how do I upgrade it to Gold?", "Gold"),
    ("What is the express delivery fee?", "Who do I email about a billing problem?", "billing@"),
    ("What is the express delivery fee?", "Where is the head office?", "Coimbatore"),
]
failed = 0
for prev, msg, need in CASES:
    hits = retrieve(get_retriever(), msg, [{"role": "user", "content": prev}] if prev else [])
    ok = any(need.lower() in h["text"].lower() for h in hits)
    failed += not ok
    print("PASS " if ok else "FAIL ", msg)
print(f"{len(CASES) - failed} passed, {failed} failed")
sys.exit(1 if failed else 0)
