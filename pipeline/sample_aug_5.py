import json
import random

random.seed(123)

with open("data/train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

aug = [r for r in rows if r.get("source") in ["augmentation_r1", "augmentation_r1_batch2", "augmentation_r1_batch3"]]
sampled = random.sample(aug, 5)

for idx, r in enumerate(sampled):
    print(f"=== RAW AUGMENTATION SAMPLE {idx+1} ({r['id']} | source={r.get('source')}) ===")
    print("PROMPT:")
    print(r["prompt"])
    print("\nRESPONSE:")
    print(r["response"][:500] + ("..." if len(r["response"]) > 500 else ""))
