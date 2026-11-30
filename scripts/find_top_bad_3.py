import sys, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from verifier.sandbox import run_code_sandboxed

v4_rows = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
t300 = [r for r in v4_rows if r.get("source") == "targeted_r2_300"]

suspects = []
for r in t300:
    idx = r["row_idx"]
    code = r["code"]
    resp = r["response"]
    if any(w in code.lower() for w in ["galat", "buggy", "wrong", "# bug", "doesn't work", "nahi chalega"]):
        suspects.append(("BUGGY_CODE_EXTRACTED", idx, r))
    res = run_code_sandboxed(code, "", timeout=2)
    out = res["stdout"].strip()
    if idx in (2, 10, 14, 16, 24, 26, 28, 36):
        print(f"=== ROW {idx} ({r['bug_category']}) | weak stdout={out!r} ===")
        print("PROMPT:", r["prompt"])
        print("--- EXTRACTED WEAK CODE ---")
        print(code)
        print("--- FULL COMPLETION ---")
        print(resp)

print(f"\nFound {len(suspects)} rows where extracted weak code itself contains buggy markers:")
for tag, idx, r in suspects[:5]:
    print(f"  Row {idx} ({tag}):\n{r['code'][:300]}\n---")
