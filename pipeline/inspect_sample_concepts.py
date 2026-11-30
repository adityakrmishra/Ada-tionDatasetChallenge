import json

with open("data/generated_r1.jsonl", "r", encoding="utf-8") as f:
    rows = {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}

ids = ["gen_r1_0032", "gen_r1_0038", "gen_r1_0137", "gen_r1_0179", "gen_r1_0193", "gen_r1_0229", "gen_r1_0290", "gen_r1_0449", "gen_r1_0533"]
for i in ids:
    r = rows[i]
    print(f"{i} PROMPT: {r['prompt']}")
    print(f"RESPONSE:\n{r['response'][:200]}...")
