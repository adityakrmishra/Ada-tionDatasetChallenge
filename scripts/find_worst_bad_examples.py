"""Find clearest bad examples among the 247 weak-pass rows."""

import sys
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from verifier.sandbox import run_code_sandboxed

v4_rows = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
t300_rows = [r for r in v4_rows if r.get("source") == "targeted_r2_300"]

bad = {
    "buggy_or_incomplete_extracted": [],
    "decorative_print_or_no_call": [],
    "pure_english_off_format": [],
    "broken_logic_when_called": [],
}

for r in t300_rows:
    idx = r["row_idx"]
    p = r["prompt"]
    resp = r["response"]
    code = r["code"]

    m_exp = re.search(r"Expected[:\s]+['\"]?([^'\"\n,]+)['\"]?", p, re.I)
    res = run_code_sandboxed(code, "", timeout=3)
    stdout = res["stdout"].strip()

    if stdout == "":
        bad["decorative_print_or_no_call"].append((idx, "EMPTY_STDOUT (bare def, function never invoked)", p[:180], code[:220]))
    elif "Result:" in stdout or "Output:" in stdout or "Sorted" in stdout:
        bad["decorative_print_or_no_call"].append((idx, f"DECORATIVE_PRINT: stdout={stdout!r}", p[:180], code[:250]))

    py_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", resp, flags=re.DOTALL)
    if len(py_blocks) >= 2:
        b0 = py_blocks[0]
        if any(w in b0.lower() for w in ["bug", "galat", "wrong", "fail", "infinite loop", "error"]):
            bad["buggy_or_incomplete_extracted"].append((idx, f"FIRST_BLOCK_IS_BUGGY_OR_WARNING ({len(py_blocks)} blocks)", p[:180], b0[:300], resp[-300:]))

    hinglish_words = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai", "arre", "yaar"]
    if not any(w in resp.lower() for w in hinglish_words) and ("```dart" in resp.lower() or "flutter" in resp.lower() or "nlp" in p.lower() or "json.parse" in resp.lower()):
        bad["pure_english_off_format"].append((idx, "PURE_ENGLISH_NO_HINGLISH_OFF_DOMAIN", p[:180], resp[:300]))

    if m_exp and stdout:
        exp_str = m_exp.group(1).strip()
        if exp_str and exp_str not in stdout and len(stdout.splitlines()) == 1:
            bad["broken_logic_when_called"].append((idx, f"Expected={exp_str!r} vs Actual stdout={stdout!r}", p, code, resp))

for k, items in bad.items():
    print(f"\n{k} ({len(items)})")
    for item in items[:5]:
        print("  -> Row", item[0], "|", item[1])
        print("     Prompt snippet:", repr(item[2][:180]))
        print("     Detail:", repr(item[3][:250]))

Path("scratch_worst_3.json").write_text(json.dumps(bad, indent=2, ensure_ascii=False), encoding="utf-8")
