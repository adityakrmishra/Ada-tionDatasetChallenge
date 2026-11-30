import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from verifier.sandbox import run_code_sandboxed

v4 = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
t300 = {r["row_idx"]: r for r in v4 if r.get("source") == "targeted_r2_300"}

for idx in [16, 24, 28, 65, 140]:
    r = t300[idx]
    res = run_code_sandboxed(r["code"], "", timeout=2)
    print(f"ROW{idx} ({r['bug_category']}) | sandbox status={res['status']} rc={res['return_code']} stdout={res['stdout']!r}")
    print("PROMPT:\n" + r["prompt"])
    print("\n--- EXTRACTED CODE BY WEAK VERIFIER ---\n" + r["code"])
    print("\n--- FULL COMPLETION ---\n" + r["response"])
