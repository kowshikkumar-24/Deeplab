import glob
import re
import pandas as pd

files = sorted(glob.glob("results/results_*.csv"))
dfs = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
df = pd.concat(dfs, ignore_index=True)
df["response"] = df["response"].fillna("")

# DeepSeek writes <think>...</think> first; remove it for reading and scoring
def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()

df["answer"] = df["response"].apply(strip_think)
df["cut_off"] = df["tokens"] >= 399          # hit the 400-token cap
df["no_final_answer"] = df["answer"].str.len() < 5

rows = []
for model, g in df.groupby("model"):
    j = g[g["category"] == "json"]
    rows.append({
        "model": model,
        "prompts": len(g),
        "avg_tokens_per_sec": round(g["tokens_per_sec"].mean(), 1),
        "avg_total_s": round(g["total_s"].mean(), 1),
        "load_s_first_run": g["load_s"].max(),
        "max_ram_mb": g["ram_mb"].max(),
        "cut_off_answers": int(g["cut_off"].sum()),
        "empty_final_answers": int(g["no_final_answer"].sum()),
        "json_valid": f"{(j['json_valid'] == 'yes').sum()}/{len(j)}",
        "errors": int(g["response"].str.startswith("ERROR").sum()),
    })
summary = pd.DataFrame(rows)
print(summary.T.to_string(header=False))
summary.to_csv("results/summary.csv", index=False)

# Scoring sheet: one row per prompt, both answers side by side
prompts = pd.read_csv("prompts/prompts.csv", encoding="utf-8-sig")
sheet = prompts.copy()
for model, g in df.groupby("model"):
    tag = model.split(":")[0].split("-")[0]       # llama3.1 -> llama3.1, deepseek-r1 -> deepseek
    m = g.set_index("id")["answer"]
    sheet[f"{tag}_answer"] = sheet["id"].map(m)
    sheet[f"{tag}_score"] = ""
sheet["notes"] = ""
sheet.to_csv("results/scoring_sheet.csv", index=False, encoding="utf-8-sig")
print("\nSaved results/summary.csv and results/scoring_sheet.csv")