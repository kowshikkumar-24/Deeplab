import requests

URL = "http://localhost:11434/api/generate"
MODELS = ["llama3.1:8b", "deepseek-r1:8b"]
PROMPT = "Explain a complex business problem: falling customer retention."

def run(model, prompt):
    r = requests.post(URL, json={
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096},
    }, timeout=600).json()

    tokens = r["eval_count"]
    gen_seconds = r["eval_duration"] / 1e9
    print(f"\n===== {model} =====")
    print(r["response"][:600])
    print("\n--- stats ---")
    print(f"Model load time : {r['load_duration'] / 1e9:.2f} s")
    print(f"Total time      : {r['total_duration'] / 1e9:.2f} s")
    print(f"Tokens generated: {tokens}")
    print(f"Speed           : {tokens / gen_seconds:.1f} tokens/sec")

for m in MODELS:
    run(m, PROMPT)