"""Small pure-Python BM25 retriever (no extra packages). Each knowledge-base document is one chunk."""
import json, math, re
from collections import Counter

STOP = set("a an the of to in on for and or is are was were be been it its this that these those with by at as from what how when who which do does can i you my your we our if any there their they them have has had will would should about into than then also not no per me am so".split())

def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > 4 and w.endswith(suf): return w[:-len(suf)]
    return w

def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]

def load_kb(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(tokens(d["title"] + " " + d["title"] + " " + d["text"])) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query, k=3):
        q = tokens(query); scored = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t in c:
                    f = c[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scored.append((s, i))
        scored.sort(reverse=True)
        return [(self.docs[i], round(s, 3)) for s, i in scored[:k]]
