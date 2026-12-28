#!/usr/bin/env python3
"""Turn a folder of your own documents into a knowledge base file for the RAG chatbot.
  python rag/ingest_docs.py --src my_docs --out rag/my_kb.jsonl
Reads .txt and .md files (and .pdf if the optional pypdf package is installed). Each file is cut into short chunks;
each chunk becomes one knowledge-base entry with an id such as DOC-001 that the chatbot cites."""
import argparse, json, re, sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def read_file(p):
    if p.suffix.lower() == ".pdf":
        try: from pypdf import PdfReader
        except ImportError: print(f"  skipped {p.name}: install pypdf to read PDFs (pip install pypdf)"); return None
        return "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8", errors="replace")

def title_of(text, p):
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return (m.group(1).strip() if m else p.stem.replace("_", " ").replace("-", " ")).strip()

def chunks(text, size, overlap):
    paras = [re.sub(r"^#+\s*", "", re.sub(r"\s+", " ", x).strip()) for x in re.split(r"\n\s*\n", text) if x.strip()]
    words_of = lambda s: s.split()
    out, cur = [], []
    for para in paras:
        w = words_of(para)
        while len(w) > size:                       # very long paragraph: cut it
            if cur: out.append(cur); cur = []
            out.append(w[:size]); w = w[size - overlap:]
        if len(cur) + len(w) > size and cur:
            out.append(cur); cur = cur[-overlap:] if overlap else []
        cur = cur + w
    if cur: out.append(cur)
    return [" ".join(c) for c in out if len(c) >= 8]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True, help="folder with your documents"); ap.add_argument("--out", default="rag/my_kb.jsonl")
ap.add_argument("--chunk-words", type=int, default=120); ap.add_argument("--overlap", type=int, default=20)
a = ap.parse_args()
files = sorted(p for p in Path(a.src).rglob("*") if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf"))
if not files: sys.exit(f"No .txt, .md or .pdf files found in {a.src}")
n = 0; rows = []
for p in files:
    text = read_file(p)
    if not text or not text.strip(): continue
    title = title_of(text, p); cs = chunks(text, a.chunk_words, a.overlap)
    for i, c in enumerate(cs, 1):
        n += 1; rows.append({"id": f"DOC-{n:03d}", "title": title, "source": str(p.relative_to(a.src)), "chunk": i, "text": c})
    print(f"  {p.name}: {len(cs)} chunks")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
wl = [len(r["text"].split()) for r in rows]
print(f"Wrote {len(rows)} chunks from {len(files)} files to {a.out} (average {sum(wl)/max(len(wl),1):.0f} words, longest {max(wl, default=0)}).")
if wl and max(wl) > 200: print("Warning: some chunks are long. Three long chunks may not fit the 4,096-token context. Use a smaller --chunk-words.")
