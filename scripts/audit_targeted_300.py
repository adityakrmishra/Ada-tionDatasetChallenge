"""Read-only audit of data/targeted_r2_300_raw.csv (dataset 0baae1ea-dde6-4626-834d-703b2f615f79)."""

import sys
import json
import ast
import re
from pathlib import Path
from collections import Counter
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_900 import normalize_tc, extract_tcs_robust, extract_func_defs
from pipeline.stage3_verify_targeted_300 import extract_python_func_and_code, classify_category


def main():
    raw_path = config.DATA_DIR / "targeted_r2_300_raw.csv"
    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    print(f"Loaded {len(df)} rows from {raw_path}")
    print(f"Columns: {df.columns.tolist()}")

    v4_rows = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
    v4_t300_idx = {r["row_idx"]: r for r in v4_rows if r.get("source") == "targeted_r2_300"}
    print(f"Rows from targeted_r2_300 currently in final_v4.jsonl: {len(v4_t300_idx)}")

    strict_pass_a = []
    strict_pass_b = []
    strict_fails = []
    fail_reasons = Counter()

    weak_pass_indices = set(v4_t300_idx.keys())
    weak_pass_strict_fail = []

    weak_analysis = Counter()

    for idx in range(len(df)):
        row_num = idx + 1
        prompt = str(df.iloc[idx][p_col]).strip()
        resp = str(df.iloc[idx][r_col]).strip()

        valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
        tcs = extract_tcs_robust(resp)

        passed_strict = False
        fail_cat = None
        fail_reason = None

        if not valid_c:
            fail_cat = "Contract Error"
            fail_reason = err_c
        elif len(tcs) < 2:
            fail_cat = "Missing Test Cases"
            fail_reason = f"Only {len(tcs)} test cases extracted"
        else:
            # Path A: execute script directly with stdin
            res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
            if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
                passed_strict = True
                strict_pass_a.append({"row_idx": row_num, "prompt": prompt, "resp": resp, "code": code_c, "tcs": tcs})
            else:
                # Path B: invoke named function via test harness
                func_names, clean_code = extract_func_defs(code_c)
                if func_names:
                    main_func = func_names[0]
                    res_b = []
                    for tc in tcs:
                        inp = tc["input"]
                        if inp.startswith(main_func + "(") or "print(" in inp or "=" in inp:
                            harness = f"{clean_code}\n{inp}" if "print(" in inp else f"{clean_code}\nprint({inp})"
                        else:
                            harness = f"{clean_code}\nprint({main_func}({inp}))"
                        r = run_code_sandboxed(code=harness, test_input="", timeout=3, language="python")
                        res_b.append(r)

                    if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_b, tcs)):
                        passed_strict = True
                        strict_pass_b.append({"row_idx": row_num, "prompt": prompt, "resp": resp, "code": code_c, "tcs": tcs})
                    else:
                        mismatches = [(r, tc) for r, tc in zip(res_b, tcs) if not (r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"])]
                        r_fail, tc_fail = mismatches[0]
                        fail_cat = "Execution / Output Mismatch"
                        fail_reason = f"Path A stdout={res_a[0]['stdout'].strip()!r}, Path B Expected={tc_fail['expected_output']!r}, Got={r_fail['stdout'].strip()!r}, Stderr={r_fail['stderr'].strip()[:80]!r}"
                else:
                    fail_cat = "Script Style (No Function Def)"
                    fail_reason = "Script defines no top-level function"

        if not passed_strict:
            fail_reasons[fail_cat] += 1
            strict_fails.append({"row_idx": row_num, "category": fail_cat, "reason": fail_reason, "prompt": prompt, "resp": resp})
            if row_num in weak_pass_indices:
                weak_pass_strict_fail.append({
                    "row_idx": row_num,
                    "category": fail_cat,
                    "reason": fail_reason,
                    "prompt": prompt,
                    "resp": resp,
                    "weak_code": v4_t300_idx[row_num]["code"],
                    "bug_category": v4_t300_idx[row_num]["bug_category"],
                })

        if row_num in weak_pass_indices:
            weak_code = v4_t300_idx[row_num]["code"]
            if "# FIXED_CODE" in resp:
                weak_analysis["has_#FIXED_CODE_anywhere"] += 1
            if "```json" in resp.lower():
                weak_analysis["has_json_block"] += 1
            if "print(" not in weak_code and "assert " not in weak_code:
                weak_analysis["no_call_in_code_block (bare def!)"] += 1
            if "buggy" in weak_code.lower() or "galat" in weak_code.lower():
                weak_analysis["weak_code_may_be_buggy_example"] += 1
            hinglish_words = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai", "arre", "yaar", "tumhara", "mera", "kyunki"]
            if not any(w in resp.lower() for w in hinglish_words):
                weak_analysis["weak_pass_non_hinglish_pure_english"] += 1

    print("STRICT VERIFICATION AUDIT (EXACT stage3_verify_debug_900.py STANDARD)")
    print(f"Total rows:           {len(df)}")
    print(f"Strict Path A PASS:   {len(strict_pass_a)}")
    print(f"Strict Path B PASS:   {len(strict_pass_b)}")
    print(f"TOTAL STRICT PASS:    {len(strict_pass_a) + len(strict_pass_b)}")
    print(f"Strict FAIL:          {len(strict_fails)}")
    print("\nStrict Failure Reasons Breakdown:")
    for k, v in fail_reasons.most_common():
        print(f"  - {k:35s}: {v}")

    print("\nWeak-Pass Diagnostic Flags (out of 247):")
    for k, v in weak_analysis.most_common():
        print(f"  - {k:45s}: {v}")

    audit_out = {
        "strict_pass_count": len(strict_pass_a) + len(strict_pass_b),
        "strict_fail_count": len(strict_fails),
        "fail_reasons": dict(fail_reasons),
        "weak_analysis": dict(weak_analysis),
        "weak_pass_strict_fail_samples": weak_pass_strict_fail[:20],
    }
    out_path = PROJECT_ROOT / "scratch_audit_300.json"
    out_path.write_text(json.dumps(audit_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved detailed samples -> {out_path}")


if __name__ == "__main__":
    main()
