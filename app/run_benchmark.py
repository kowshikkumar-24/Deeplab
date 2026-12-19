import csv
import json
import os
import re
import sys
import psutil
import requests

URL = "http://localhost:11434/api/generate"
model = sys.argv[1]
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
out_file = "results/results_" + model.replace(":", "_").replace(".", "_") + ".csv"

OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 400}
FIELDS = ["id", "category", "model", "load_s", "total_s", "tokens",
          "tokens_per_sec", "ram_mb", "json_valid", "response"]

def ollama_ram_mb():
    total = 0
    for p in psutil.process_iter(["name", "memory_info"]):
        if "ollama" in (p.info["name"] or "").lower():
            total += p.info["memory_info"].rss
    return round(total / 1024 / 1024)

def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.replace("```json", "").replace("```", "").strip()

done = set()
if os.path.exists(out_file):
    with open(out_file, encoding="utf-8-sig") as f:
        done = {row["id"] for row in csv.DictReader(f)}

with open("prompts/prompts.csv", encoding="utf-8-sig") as f:
    prompts = list(csv.DictReader(f))
if limit:
    prompts = prompts[:limit]

new_file = not os.path.exists(out_file)
with open(out_file, "a", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
    for p in prompts:
        if p["id"] in done:
            continue
        print(f"[{p['id']}/{len(prompts)}] {p['category']} ...", flush=True)
        try:
            r = requests.post(URL, json={
                "model": model, "prompt": p["prompt"],
                "stream": False, "options": OPTIONS}, timeout=1800).json()
            tokens = r["eval_count"]
            speed = tokens / (r["eval_duration"] / 1e9)
            answer = r["response"]
            valid = ""
            if p["category"] == "json":
                try:
                    json.loads(clean(answer)); valid = "yes"
                except Exception:
                    valid = "no"
            w.writerow({"id": p["id"], "category": p["category"], "model": model,
                        "load_s": round(r["load_duration"] / 1e9, 2),
                        "total_s": round(r["total_duration"] / 1e9, 2),
                        "tokens": tokens, "tokens_per_sec": round(speed, 1),
                        "ram_mb": ollama_ram_mb(), "json_valid": valid,
                        "response": answer})
        except Exception as e:
            print("   ERROR:", e)
            w.writerow({"id": p["id"], "category": p["category"], "model": model,
                        "response": "ERROR: " + str(e)})
        f.flush()
print("Finished. Results in", out_file)