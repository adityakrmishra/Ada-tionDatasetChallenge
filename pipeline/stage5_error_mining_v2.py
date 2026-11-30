"""Stage 5: Active Learning Error Mining on Held-Out Probe Set (50 rows)."""

import sys
import json
import re
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client, log_run
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_pilot_v2 import extract_func_defs


def extract_best_code(text: str) -> tuple[bool, str, str]:
    valid, code, err = extract_and_validate_fixed_code(text)
    if valid and code:
        return True, code, ""
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        for b in blocks:
            b_clean = b.strip()
            try:
                compile(b_clean, "<string>", "exec")
                return True, b_clean, "Extracted from generic python fence"
            except Exception:
                pass
    return False, "", "No valid python code block found"


def run_error_mining():
    print("STAGE 5: ACTIVE LEARNING ERROR MINING ON PROBE SET (50 rows)")

    probe_path = config.DATA_DIR / "probe_set.jsonl"
    with open(probe_path, "r", encoding="utf-8") as f:
        probes = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(probes)} held-out probe rows from {probe_path}")

    client = get_adaption_client()

    results = []
    failure_by_cat = Counter()
    total_debug = 0
    passed_debug = 0
    failed_debug = 0

    system_instruction = (
        "You are CodeSaathi, an expert Python debugging mentor who speaks natural Indian college Hinglish. "
        "When given buggy Python code, explain the bug clearly in Hinglish, then provide the corrected Python 3 code "
        "inside a fenced ```python block. Wrap your solution in a named function and print only the raw computed result."
    )

    for i, probe in enumerate(probes):
        pid = probe.get("id")
        row_type = probe.get("row_type", "debug")
        cat = probe.get("bug_category", "unknown")
        buggy = probe.get("buggy_code", "")
        tcs = probe.get("test_cases", [])

        if row_type != "debug":
            continue

        total_debug += 1
        prompt = (
            f"Bhai yeh code fix kardo, Hinglish mein samjhao:\n```python\n{buggy}\n```\n"
            f"Provide the complete corrected Python code. Print only the exact computed value."
        )

        try:
            resp = client.responses.create(
                model="deepseek-v4-flash",
                input=prompt,
                instructions=system_instruction,
                temperature=0.2,
                max_output_tokens=1024,
            )

            out_text = resp.get("output_text", "") if isinstance(resp, dict) else getattr(resp, "output_text", "")
            valid_c, code_c, err_c = extract_best_code(out_text)

            if not valid_c:
                passed = False
                fail_reason = f"No valid code: {err_c}"
            else:
                # Path A: execute script directly with stdin
                res_a = [run_code_sandboxed(code=code_c, test_input=tc.get("input", ""), timeout=3, language="python") for tc in tcs]
                if all(r["status"] == "PASS" and r["stdout"].strip() == tc.get("expected_output", "") for r, tc in zip(res_a, tcs)):
                    passed = True
                    fail_reason = ""
                else:
                    # Path B: invoke named function via test harness
                    func_names, clean_code = extract_func_defs(code_c)
                    if func_names:
                        main_func = func_names[0]
                        res_b = []
                        for tc in tcs:
                            inp = tc.get("input", "")
                            if inp.startswith(main_func + "(") or "print(" in inp or "=" in inp:
                                harness = f"{clean_code}\n{inp}" if "print(" in inp else f"{clean_code}\nprint({inp})"
                            else:
                                harness = f"{clean_code}\nprint({main_func}({inp}))"
                            r = run_code_sandboxed(code=harness, test_input="", timeout=3, language="python")
                            res_b.append(r)

                        if all(r["status"] == "PASS" and r["stdout"].strip() == tc.get("expected_output", "") for r, tc in zip(res_b, tcs)):
                            passed = True
                            fail_reason = ""
                        else:
                            passed = False
                            mismatches = [(r, tc) for r, tc in zip(res_b, tcs) if not (r["status"] == "PASS" and r["stdout"].strip() == tc.get("expected_output", ""))]
                            r_fail, tc_fail = mismatches[0]
                            fail_reason = f"Expected: {tc_fail.get('expected_output', '')!r}, Got: {r_fail['stdout'].strip()!r}"
                    else:
                        passed = False
                        r_first = res_a[0] if res_a else {"stdout": "", "stderr": ""}
                        fail_reason = f"Mismatch: Got {r_first['stdout'].strip()!r} (Stderr: {r_first['stderr'][:40]!r})"

            if passed:
                passed_debug += 1
                status = "PASS"
            else:
                failed_debug += 1
                failure_by_cat[cat] += 1
                status = "FAIL"

            results.append({
                "id": pid,
                "category": cat,
                "status": status,
                "fail_reason": fail_reason,
            })
            print(f"[{total_debug}/40] Probe {pid:<28} | Cat: {cat:<20} | Status: {status} {'(' + fail_reason[:40] + ')' if fail_reason else ''}")

        except Exception as e:
            failed_debug += 1
            failure_by_cat[cat] += 1
            results.append({
                "id": pid,
                "category": cat,
                "status": "FAIL",
                "fail_reason": f"API Error: {e}",
            })
            print(f"[{total_debug}/40] Probe {pid:<28} | Cat: {cat:<20} | Status: FAIL (API Error: {e})")

    print("STAGE 5: ERROR MINING RESULTS SUMMARY:")
    print(f"  Total Debug Probes Evaluated:   {total_debug}")
    print(f"  Passed Execution:               {passed_debug} ({passed_debug/total_debug*100:.1f}%)")
    print(f"  Failed Execution:               {failed_debug} ({failed_debug/total_debug*100:.1f}%)")
    print("\nTOP FAILURE CLUSTERS BY BUG CATEGORY:")

    ranked_failures = []
    for cat, cnt in failure_by_cat.most_common():
        pct = (cnt / failed_debug * 100) if failed_debug > 0 else 0
        ranked_failures.append({
            "category": cat,
            "failed_count": cnt,
            "failure_share": round(pct, 1),
        })
        print(f"  - {cat:<24}: {cnt} failures ({pct:.1f}% of failures)")

    analysis_path = config.DATA_DIR / "failure_analysis_r1.json"
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(ranked_failures, f, indent=2)
    print(f"Saved failure analysis -> {analysis_path}")

    log_run(
        stage="stage5_error_mining",
        params={"probes": total_debug},
        result={"passed": passed_debug, "failed": failed_debug, "ranked_failures": ranked_failures},
        cost=0.0,
    )

    return ranked_failures


if __name__ == "__main__":
    run_error_mining()
