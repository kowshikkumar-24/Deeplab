import glob, os, re
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from config import KB_DIR

def _tok(text):
    out = []
    for w in re.findall(r"[a-z0-9@\.\-]+", text.lower()):
        w = w.strip(".-")
        if not w or w in ENGLISH_STOP_WORDS:
            continue
        if len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        out.append(w)
    return out

def load_chunks(kb_dir=KB_DIR):
    chunks = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.txt"))):
        name = os.path.basename(path)
        lines = [l.strip() for l in open(path, encoding="utf-8").read().splitlines() if l.strip()]
        if not lines:
            continue
        title, body = lines[0], lines[1:] or [""]
        # sliding window of 2 lines (overlap) so facts spanning two lines stay together
        for i in range(max(1, len(body) - 1)):
            chunks.append({"source": name, "chunk_id": f"{name}#{i}",
                           "text": title + ": " + " ".join(body[i:i + 2])})
    return chunks

class Retriever:
    def __init__(self, kb_dir=KB_DIR):
        self.chunks = load_chunks(kb_dir)
        if not self.chunks:
            raise RuntimeError(f"No .txt documents found in '{kb_dir}'")
        self.vec = TfidfVectorizer(tokenizer=_tok, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True,
                                   max_df=0.5)   # ignore words in most chunks (company name etc.)
        self.matrix = self.vec.fit_transform([c["text"] for c in self.chunks])

    def search(self, query, k=3, min_score=0.0):
        scores = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        order = scores.argsort()[::-1][:k]
        results = [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in order]
        if min_score > 0.0:
            results = [r for r in results if r["score"] >= min_score]
        return results

_retriever = None
def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
