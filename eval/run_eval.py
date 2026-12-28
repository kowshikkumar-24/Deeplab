#!/usr/bin/env python3
"""DeepLab Phase 2 benchmark. Runs every prompt through each model with identical settings
and logs latency, tokens/s, load time, RAM and reasoning time to results/<run_id>/results.jsonl.
Resumable: re-run with the same --run-id to continue after an interruption."""
import argparse, hashlib, json, os, platform, sys, threading, time
from datetime import datetime
from pathlib import Path
import httpx, psutil

if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODELS = ["llama3.2:3b", "deepseek-r1:1.5b"]
SYSTEM = "You are a helpful business assistant."
GB = 1024 ** 3

def ollama_rss():
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            if "ollama" in (p.info["name"] or "").lower() and p.info["memory_info"]:
                total += p.info["memory_info"].rss
        except (psutil.NoSuchProcess, psutil.AccessDenied): pass
    return total

class MemSampler(threading.Thread):
    """Samples system-used RAM and Ollama process RSS while a request runs."""
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.stop_evt = interval, threading.Event()
        self.base = psutil.virtual_memory().used
        self.peak_sys = self.base; self.peak_rss = 0
    def run(self):
        while not self.stop_evt.is_set():
            self.peak_sys = max(self.peak_sys, psutil.virtual_memory().used)
            self.peak_rss = max(self.peak_rss, ollama_rss())
            self.stop_evt.wait(self.interval)
    def finish(self):
        self.stop_evt.set(); self.join(timeout=2)
        return {"ram_before_gb": round(self.base / GB, 2), "peak_system_ram_gb": round(self.peak_sys / GB, 2),
                "peak_ollama_rss_gb": round(self.peak_rss / GB, 2)}

def split_think(text):
    """Returns (thinking, answer) for <think>...</think> style output."""
    if "</think>" in text:
        a, b = text.split("</think>", 1); return a.replace("<think>", "").strip(), b.strip()
    if "<think>" in text: return text.replace("<think>", "").strip(), ""
    return "", text.strip()

def chat(model, messages, options, keep_alive="10m", timeout=600):
    payload = {"model": model, "messages": messages, "stream": True, "options": options, "keep_alive": keep_alive}
    t0 = time.perf_counter(); t_first = t_answer = None
    think_parts, content_parts, final = [], [], {}
    with httpx.Client(timeout=httpx.Timeout(timeout, connect=10)) as c:
        with c.stream("POST", f"{OLLAMA}/api/chat", json=payload) as r:
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}: {r.read().decode('utf-8', 'replace')[:200]}")
            for line in r.iter_lines():
                if not line: continue
                d = json.loads(line)
                if d.get("error"): raise RuntimeError(d["error"])
                m = d.get("message") or {}
                th, ct = m.get("thinking") or "", m.get("content") or ""
                now = time.perf_counter()
                if (th or ct) and t_first is None: t_first = now
                if th: think_parts.append(th)
                if ct:
                    content_parts.append(ct)
                    if t_answer is None and split_think("".join(content_parts))[1]: t_answer = now
                if d.get("done"): final = d
    wall = time.perf_counter() - t0
    inline_think, answer = split_think("".join(content_parts))
    thinking = ("".join(think_parts) + inline_think).strip()
    ev, ed = final.get("eval_count") or 0, (final.get("eval_duration") or 0) / 1e9
    tc, ac = len(thinking), len(answer)
    return {"wall_s": round(wall, 2), "load_s": round((final.get("load_duration") or 0) / 1e9, 2),
            "first_token_s": round(t_first - t0, 2) if t_first else None,
            "time_to_answer_s": round(t_answer - t0, 2) if t_answer else None,
            "prompt_tokens": final.get("prompt_eval_count"), "eval_tokens": ev,
            "tokens_per_sec": round(ev / ed, 2) if ed else None,
            "thinking_chars": tc, "answer_chars": ac,
            "thinking_tokens_est": round(ev * tc / (tc + ac)) if (tc + ac) and ev else 0,
            "done_reason": final.get("done_reason"), "truncated": final.get("done_reason") == "length",
            "answer": answer, "thinking": thinking}

def unload(model):
    try: httpx.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30)
    except Exception: pass

def ps_snapshot():
    try:
        return [{"name": m.get("name"), "size_gb": round(m.get("size", 0) / GB, 2),
                 "size_vram_gb": round(m.get("size_vram", 0) / GB, 2), "context": m.get("context_length")}
                for m in httpx.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", [])]
    except Exception: return []

def build_messages(p, system):
    msgs = p["messages"] if "messages" in p else [{"role": "user", "content": p["prompt"]}]
    return ([{"role": "system", "content": system}] if system else []) + msgs

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--prompts", default=str(Path(__file__).parent / "prompts.jsonl"))
    ap.add_argument("--categories", nargs="*", help="only these categories (quote names with spaces)")
    ap.add_argument("--limit", type=int, help="only the first N prompts (smoke test)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--run-id", default=datetime.now().strftime("run_%Y%m%d_%H%M"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--num-predict", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--cooldown", type=float, default=3.0, help="seconds to pause between requests")
    ap.add_argument("--no-system", action="store_true", help="omit the system prompt")
    a = ap.parse_args()

    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    if a.categories: prompts = [p for p in prompts if p["category"] in a.categories]
    if a.limit: prompts = prompts[:a.limit]
    options = {"temperature": a.temperature, "top_p": a.top_p, "seed": a.seed,
               "num_ctx": a.num_ctx, "num_predict": a.num_predict}
    system = None if a.no_system else SYSTEM

    run_dir = Path(a.out) / a.run_id; run_dir.mkdir(parents=True, exist_ok=True)
    res_path = run_dir / "results.jsonl"
    done = set()
    if res_path.exists():
        for l in open(res_path, encoding="utf-8"):
            r = json.loads(l)
            if r.get("ok"): done.add((r["model"], r["prompt_id"], r["repeat"]))
    try: version = httpx.get(f"{OLLAMA}/api/version", timeout=10).json().get("version")
    except Exception: sys.exit(f"Cannot reach Ollama at {OLLAMA}. Is it running?")
    meta = {"run_id": a.run_id, "started": datetime.now().isoformat(timespec="seconds"), "models": a.models,
            "options": options, "system_prompt": system, "ollama_version": version, "n_prompts": len(prompts),
            "repeats": a.repeats, "prompts_sha256": hashlib.sha256(open(a.prompts, "rb").read()).hexdigest()[:16],
            "host": {"platform": platform.platform(), "cpu": platform.processor(),
                     "logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / GB, 1)}}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Run {a.run_id}: {len(prompts)} prompts x {len(a.models)} models x {a.repeats} repeat(s). Output: {run_dir}")

    total = len(prompts) * len(a.models) * a.repeats; n = 0; fails = 0
    for model in a.models:
        for m in a.models: unload(m)
        time.sleep(2)
        first = not any(k[0] == model for k in done)   # first request of this model = cold start
        for rep in range(a.repeats):
            for p in prompts:
                n += 1
                if (model, p["id"], rep) in done: continue
                sampler = MemSampler(); sampler.start()
                rec = {"run_id": a.run_id, "ts": datetime.now().isoformat(timespec="seconds"), "model": model,
                       "prompt_id": p["id"], "category": p["category"], "repeat": rep, "cold_start": first}
                try:
                    rec.update(chat(model, build_messages(p, system), options, timeout=a.timeout)); rec["ok"] = True; fails = 0
                    if first: rec["ps"] = ps_snapshot()
                    first = False
                except Exception as e:
                    rec.update({"ok": False, "error": str(e)[:300]}); fails += 1
                rec.update(sampler.finish())
                with open(res_path, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                status = (f"{rec['wall_s']:.1f}s {rec['tokens_per_sec']} tok/s" + (" TRUNCATED" if rec["truncated"] else "")) if rec["ok"] else f"FAILED {rec['error'][:60]}"
                print(f"[{n}/{total}] {model} {p['id']} {status}", flush=True)
                if fails >= 5: sys.exit("5 failures in a row; stopping. Fix the problem and re-run with the same --run-id.")
                time.sleep(a.cooldown)
        unload(model)
    print(f"Done. Next: python eval/metrics.py {res_path}")

if __name__ == "__main__":
    main()
