"""Inspect weak-pass rows in detail to find concrete bad examples (bugs, mismatches, bare defs, non-Hinglish, etc.)."""

import sys
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import pandas as pd
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_900 import extract_tcs_robust

def main():
    v4_rows = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
    t300_rows = [r for r in v4_rows if r.get("source") == "targeted_r2_300"]
    print(f"Inspecting all {len(t300_rows)} targeted_r2_300 weak-pass rows...")

    hinglish_words = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai", "arre", "yaar", "tumhara", "mera", "kyunki", "chalo", "matlab"]

    categories = {
        "bare_def_empty_stdout": [],
        "pure_english_no_hinglish": [],
        "no_fixed_code_header": [],
        "commented_output_mismatch": [],
        "hardcoded_or_trivial": [],
        "multiple_code_blocks_wrong_block": [],
        "non_debug_conceptual_answer": [],
    }

    for r in t300_rows:
        idx = r["row_idx"]
        prompt = r["prompt"]
        resp = r["response"]
        code = r["code"]

        valid_c, _, err_c = extract_and_validate_fixed_code(resp)
        if not valid_c:
            categories["no_fixed_code_header"].append((idx, err_c))

        if not any(w in resp.lower() for w in hinglish_words):
            categories["pure_english_no_hinglish"].append(idx)

        res = run_code_sandboxed(code, "", timeout=3)
        stdout = res["stdout"].strip()
        if stdout == "":
            categories["bare_def_empty_stdout"].append((idx, code[:200]))

        py_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", resp, flags=re.DOTALL)
        if len(py_blocks) > 1 and "# FIXED_CODE" not in py_blocks[0]:
            categories["multiple_code_blocks_wrong_block"].append((idx, len(py_blocks), py_blocks[0][:120], py_blocks[-1][:120]))

        expected_lines = []
        actual_lines = stdout.splitlines()
        print_comment_lines = re.findall(r"print\((.+?)\)\s*#\s*(?:Output|Expected|Returns|Result)?[:\s]*([^\n]+)", code, flags=re.I)
        if print_comment_lines and len(actual_lines) == len(print_comment_lines):
            for (call, exp), act in zip(print_comment_lines, actual_lines):
                exp_clean = exp.strip()
                # Strip parenthetical notes like "1 (No IndexError)" before comparing
                if exp_clean != act.strip() and not exp_clean.startswith(act.strip()):
                    categories["commented_output_mismatch"].append((idx, call, exp_clean, act.strip(), code))

        if "error" not in prompt.lower() and "galat" not in prompt.lower() and "bug" not in prompt.lower() and "fix" not in prompt.lower():
            categories["non_debug_conceptual_answer"].append((idx, prompt[:150]))

    for k, v in categories.items():
        print(f"\n[{k}]: {len(v)} rows")
        for item in v[:3]:
            print("  Sample:", str(item)[:250])

    print("\n=== CHECKING INLINE PRINT COMMENT MISMATCHES / LOGIC BUGS ===")
    mismatches = []
    for r in t300_rows:
        idx = r["row_idx"]
        resp = r["response"]
        code = r["code"]
        p1 = re.findall(r"print\((.+?)\)\s*#\s*(?:Output|Expected|Returns|Result)[:\s]*([^\n]+)", resp, flags=re.I)
        if p1:
            non_print_lines = [l for l in code.splitlines() if not l.lstrip().startswith("print(")]
            clean_fn = "\n".join(non_print_lines)
            for call, exp in p1:
                exp_val = exp.strip().split("  ")[0].strip()
                harness = f"{clean_fn}\nprint({call})"
                res = run_code_sandboxed(harness, "", timeout=2)
                if res["status"] != "PASS" or (res["stdout"].strip() != exp_val and not exp_val.startswith(res["stdout"].strip())):
                    mismatches.append({
                        "row_idx": idx,
                        "call": call,
                        "comment_expected": exp_val,
                        "actual_stdout": res["stdout"].strip(),
                        "stderr": res["stderr"].strip(),
                        "status": res["status"],
                        "prompt": r["prompt"],
                        "resp": resp,
                        "code": code,
                    })
                    break
    print(f"Found {len(mismatches)} rows with print-comment execution/output mismatches!")
    Path("scratch_bad_examples.json").write_text(json.dumps({
        "categories_summary": {k: len(v) for k, v in categories.items()},
        "bare_def_samples": [r for r in t300_rows if any(r["row_idx"] == x[0] for x in categories["bare_def_empty_stdout"])][:5],
        "pure_english_samples": [r for r in t300_rows if r["row_idx"] in categories["pure_english_no_hinglish"]][:5],
        "wrong_block_samples": [r for r in t300_rows if any(r["row_idx"] == x[0] for x in categories["multiple_code_blocks_wrong_block"])][:5],
        "mismatches": mismatches[:10],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
