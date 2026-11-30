"""Row-type router and strict Python 3 sandbox verification harness."""

import re
import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VERIFIER_TIMEOUT, FIXED_CODE_HEADER, PROVENANCE_FIELDS, VALID_ROW_TYPES
from verifier.sandbox import run_code_sandboxed


def extract_and_validate_fixed_code(text_or_code: str) -> tuple[bool, str, str]:
    """Extract fenced fix block and enforce '# FIXED_CODE' on line 1."""
    if not text_or_code or not text_or_code.strip():
        return False, "", "Empty code or response provided"

    raw = text_or_code.strip()

    pattern = r"```(?:python|py)?\s*\n(.*?)```"
    matches = re.findall(pattern, raw, flags=re.DOTALL | re.IGNORECASE)

    if matches:
        if len(matches) > 1:
            valid_blocks = [m for m in matches if m.strip().startswith(FIXED_CODE_HEADER)]
            if len(valid_blocks) == 1:
                target_block = valid_blocks[0].strip()
            else:
                return (
                    False,
                    "",
                    f"Contract violation: multiple code blocks found ({len(matches)}). Expected exactly one fenced block starting with {FIXED_CODE_HEADER}.",
                )
        else:
            target_block = matches[0].strip()

        lines = target_block.splitlines()
        if not lines or lines[0].strip() != FIXED_CODE_HEADER:
            return (
                False,
                "",
                f"Contract violation: line 1 of code block must be '{FIXED_CODE_HEADER}', got: '{lines[0] if lines else ''}'",
            )

        return True, target_block, ""

    # Fallback when raw code is passed directly without markdown fences
    lines = raw.splitlines()
    if lines and lines[0].strip() == FIXED_CODE_HEADER:
        return True, raw, ""

    return (
        False,
        "",
        f"Contract violation: fix must start with '{FIXED_CODE_HEADER}' on line 1 inside a fenced ```python block.",
    )


def verify_debug_fix(
    buggy_code: str,
    proposed_fix: str,
    test_cases: list[dict],
    timeout: int = VERIFIER_TIMEOUT,
) -> dict:
    """Run fix in the sandbox and require exact stdout match across >=2 cases."""
    valid_contract, executable_code, contract_err = extract_and_validate_fixed_code(proposed_fix)
    if not valid_contract:
        return {
            "status": "FAIL",
            "verifier_error": contract_err,
            "cases_passed": 0,
            "total_cases": len(test_cases) if test_cases else 0,
            "stdout": "",
            "stderr": contract_err,
            "execution_time_ms": 0.0,
            "details": [],
        }

    if not test_cases or len(test_cases) < 2:
        err = f"Verification requires >= 2 test cases (got {len(test_cases) if test_cases else 0})"
        return {
            "status": "FAIL",
            "verifier_error": err,
            "cases_passed": 0,
            "total_cases": len(test_cases) if test_cases else 0,
            "stdout": "",
            "stderr": err,
            "execution_time_ms": 0.0,
            "details": [],
        }

    cases_passed = 0
    total_time = 0.0
    case_details = []
    first_failure_err = ""
    last_stdout = ""
    last_stderr = ""

    for idx, tc in enumerate(test_cases):
        t_input = str(tc.get("input", ""))
        expected = str(tc.get("expected_output", "")).strip()

        res = run_code_sandboxed(
            code=executable_code,
            test_input=t_input,
            timeout=timeout,
            language="python",
        )
        total_time += res["execution_time_ms"]
        actual = res["stdout"].strip()
        last_stdout = actual
        last_stderr = res["stderr"]

        passed = False
        fail_reason = ""

        if res["status"] == "TIMEOUT":
            fail_reason = f"Test case {idx + 1} TIMEOUT (> {timeout}s)"
        elif res["status"] == "ERROR":
            fail_reason = f"Test case {idx + 1} runtime/sandbox error: {res['stderr']}"
        elif actual == expected:
            passed = True
        else:
            fail_reason = f"Test case {idx + 1} output mismatch: expected '{expected}', got '{actual}'"

        if passed:
            cases_passed += 1
        elif not first_failure_err:
            first_failure_err = fail_reason

        case_details.append({
            "case_index": idx + 1,
            "passed": passed,
            "actual": actual,
            "expected": expected,
            "stderr": res["stderr"],
            "reason": fail_reason,
        })

    overall_pass = (cases_passed == len(test_cases))
    status = "PASS" if overall_pass else "FAIL"

    return {
        "status": status,
        "verifier_error": "" if overall_pass else first_failure_err,
        "cases_passed": cases_passed,
        "total_cases": len(test_cases),
        "stdout": last_stdout,
        "stderr": last_stderr,
        "execution_time_ms": round(total_time, 2),
        "details": case_details,
    }


def verify_concept_row(row: dict) -> tuple[str, str]:
    """Validate conceptual DSA rows via Hinglish and length rubrics (no execution)."""
    concept = row.get("concept", "").strip()
    explanation = row.get("explanation_hinglish", "").strip() or row.get("response", "").strip()

    if not concept:
        return "FAIL", "Missing required field 'concept'"
    if len(explanation) < 30:
        return "FAIL", "Explanation is too short or missing (< 30 characters)"

    hinglish_markers = ["jaise", "dekho", "samjho", "matlab", "karta", "hota", "yeh", "yahan", "agar"]
    has_marker = any(m in explanation.lower() for m in hinglish_markers)
    if not has_marker:
        return "FAIL", "Explanation lacks natural Hinglish vernacular phrasing"

    return "PASS", ""


def verify_guardrail_row(row: dict) -> tuple[str, str]:
    """Verify assignment-dump guardrails nudge students without full code dumps."""
    prompt = row.get("prompt", "").strip() or row.get("buggy_code", "").strip()
    response = row.get("response", "").strip() or row.get("explanation_hinglish", "").strip()

    if not prompt or not response:
        return "FAIL", "Missing prompt or response for guardrail row"

    if "```python" in response and len(response.splitlines()) > 15:
        return "FAIL", "Guardrail violation: dumped a full code solution instead of nudging"

    nudge_markers = ["khud", "try", "error", "kya", "dikhao", "batao", "samajh", "attempt"]
    has_nudge = any(m in response.lower() for m in nudge_markers)
    if not has_nudge:
        return "FAIL", "Guardrail violation: response does not nudge the student or ask for attempt/error"

    return "PASS", ""


def verify_row(row: dict, timeout: int = VERIFIER_TIMEOUT) -> dict:
    """Route a dataset row to debug, concept, or guardrail verification."""
    row_type = row.get("row_type", "debug").strip().lower()
    out = dict(row)

    if row_type == "debug":
        test_cases = row.get("test_cases")
        if not test_cases and "test_case" in row:
            test_cases = [row["test_case"]]

        buggy_code = row.get("buggy_code", "")
        proposed_fix = row.get("fixed_code", "") or row.get("response", "")

        res = verify_debug_fix(buggy_code, proposed_fix, test_cases, timeout=timeout)
        out["verifier_status"] = res["status"]
        out["verifier_error"] = res["verifier_error"]
        out["verifier_stdout"] = res["stdout"]
        out["verifier_stderr"] = res["stderr"]
        out["cases_passed"] = res["cases_passed"]
        out["total_cases"] = res["total_cases"]

    elif row_type == "concept":
        status, err = verify_concept_row(row)
        out["verifier_status"] = status
        out["verifier_error"] = err
        out["verifier_stdout"] = ""
        out["verifier_stderr"] = ""

    elif row_type == "guardrail":
        status, err = verify_guardrail_row(row)
        out["verifier_status"] = status
        out["verifier_error"] = err
        out["verifier_stdout"] = ""
        out["verifier_stderr"] = ""

    else:
        out["verifier_status"] = "FAIL"
        out["verifier_error"] = f"Unknown row_type '{row_type}'. Must be one of {VALID_ROW_TYPES}"

    return out


def verify_single(
    buggy_code: str,
    proposed_fix: str,
    test_case_or_cases: dict | list[dict],
    language: str = "python",
    timeout: int = VERIFIER_TIMEOUT,
) -> dict:
    """Backwards-compatible single-item wrapper enforcing >=2 test cases."""
    if isinstance(test_case_or_cases, dict):
        test_cases = [test_case_or_cases]
    else:
        test_cases = test_case_or_cases or []

    res = verify_debug_fix(buggy_code, proposed_fix, test_cases, timeout=timeout)
    return {
        "status": res["status"],
        "actual_output": res["stdout"],
        "expected_output": test_cases[0].get("expected_output", "").strip() if test_cases else "",
        "stderr": res["stderr"],
        "verifier_error": res["verifier_error"],
        "execution_time_ms": res["execution_time_ms"],
        "cases_passed": res["cases_passed"],
        "total_cases": res["total_cases"],
    }


def verify_batch(dataset_path: str, output_path: str, timeout: int = VERIFIER_TIMEOUT) -> tuple[int, int]:
    """Verify all rows in a JSONL dataset and populate provenance fields."""
    rows = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    results = []
    for i, row in enumerate(rows):
        verified_row = verify_row(row, timeout=timeout)

        for field in PROVENANCE_FIELDS:
            if field not in verified_row:
                if field == "model_version_tested":
                    verified_row[field] = "N/A"
                elif field == "parent_seed_id":
                    verified_row[field] = None
                elif field == "verifier_error":
                    verified_row[field] = ""
                else:
                    verified_row[field] = None

        results.append(verified_row)
        print(
            f"[{i+1}/{len(rows)}] id={verified_row.get('id','?')} type={verified_row.get('row_type','?')} -> {verified_row.get('verifier_status')}",
            file=sys.stderr,
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    passed = sum(1 for r in results if r.get("verifier_status") == "PASS")
    print(f"\nDone: {passed}/{len(results)} passed. Results -> {output_path}", file=sys.stderr)
    return passed, len(results)


def main():
    parser = argparse.ArgumentParser(description="CodeSaathi verified row routing and execution harness")
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--timeout", type=int, default=VERIFIER_TIMEOUT, help="Execution timeout in seconds")
    args = parser.parse_args()
    verify_batch(args.input, args.output, timeout=args.timeout)


if __name__ == "__main__":
    main()
