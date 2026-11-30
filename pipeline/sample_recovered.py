import json
import random

random.seed(42)

with open("data/train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

recovered = [r for r in rows if r.get("source") == "r1_recovered_concept"]
valid_recovered = [r for r in recovered if r["id"] not in ["recovered_gen_r1_0067", "recovered_gen_r1_0365", "recovered_gen_r1_0390", "recovered_gen_r1_0530"]]

sampled = random.sample(valid_recovered, 3)
for idx, r in enumerate(sampled):
    print(f"=== SAMPLE {idx+1} ({r['id']}) ===")
    print("PROMPT:")
    print(r["prompt"])
    print("\nRESPONSE:")
    print(r["response"])
