import csv
import requests

URL = "http://localhost:11434/api/generate"
MODELS = ["llama3.1:8b", "deepseek-r1:8b"]
PROMPT = "In three sentences, explain why customer retention might fall."

rows = []
for model in MODELS:
    print(f"Running {model} ...")
    r = requests.post(URL, json={
        "model": model,
        "prompt": PROMPT,
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": 2048,
            "num_predict": 300,
        },
    }, timeout=1200).json()

    tokens = r["eval_count"]
    speed = tokens / (r["eval_duration"] / 1e9)
    rows.append({
        "model": model,
        "load_s": round(r["load_duration"] / 1e9, 2),
        "total_s": round(r["total_duration"] / 1e9, 2),
        "tokens": tokens,
        "tokens_per_sec": round(speed, 1),
    })
    print(r["response"][:300])
    print()

print("===== RESULTS =====")
for row in rows:
    print(row)

with open("results/demo_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("Saved to results/demo_results.csv")