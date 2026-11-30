import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

d = json.load(open(PROJECT_ROOT / "scratch_bad_examples.json", encoding="utf-8"))
print("Summary:", d["categories_summary"])
print(f"Total mismatches in file: {len(d['mismatches'])}")
for i, m in enumerate(d["mismatches"]):
    print(f"\n=== MISMATCH {i+1}: row_idx={m['row_idx']} ===")
    print("Call:", m["call"])
    print("Comment expected:", repr(m["comment_expected"]))
    print("Actual stdout:", repr(m["actual_stdout"]))
    print("Status:", m["status"], "Stderr:", repr(m["stderr"][:150]))
    print("Prompt:", m["prompt"][:300])
    print("Code:\n" + m["code"][:500])

print("\n=== WRONG BLOCK SAMPLES ===")
for i, w in enumerate(d["wrong_block_samples"][:3]):
    print(f"\n--- Wrong block sample {i+1}: row_idx={w['row_idx']} ---")
    print("Prompt:", w["prompt"][:250])
    print("Extracted weak_code:\n" + w["weak_code"][:400])
    print("Full resp tail:\n" + w["resp"][-400:])
