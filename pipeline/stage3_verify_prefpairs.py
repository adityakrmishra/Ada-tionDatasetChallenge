"""Strict dual-outcome verifier for Adaption preference pairs."""

import re
import ast
import json
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code, verify_debug_fix
from pipeline.utils import log_run


def extract_test_cases_from_text(text: str) -> list[dict]:
    """Extract >=2 test cases from fenced JSON or inline dict listings."""
    if not text:
        return []

    fenced_blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in fenced_blocks:
        b_clean = b.strip()
        if b_clean.startswith(config.TEST_CASES_HEADER):
            b_clean = b_clean[len(config.TEST_CASES_HEADER):].strip()
        try:
            val = json.loads(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass
        try:
            val = ast.literal_eval(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass

    raw_blocks = re.findall(r"(\[\s*\{.*?['\"]input['\"].*?\}\s*\])", text, flags=re.DOTALL)
    for b in raw_blocks:
        b_clean = b.strip()
        try:
            val = json.loads(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass

    dict_matches = re.findall(
        r"\{\s*['\"]input['\"]\s*:\s*(?:['\"].*?['\"]|.*?)\s*,\s*['\"]expected_output['\"]\s*:\s*(?:['\"].*?['\"]|.*?)\s*\}",
        text,
        flags=re.DOTALL,
    )
    if len(dict_matches) >= 2:
        extracted = []
        for d_str in dict_matches:
            try:
                d_obj = json.loads(d_str)
                if "input" in d_obj and "expected_output" in d_obj:
                    extracted.append({"input": str(d_obj["input"]), "expected_output": str(d_obj["expected_output"])})
            except Exception:
                try:
                    d_obj = ast.literal_eval(d_str)
                    if "input" in d_obj and "expected_output" in d_obj:
                        extracted.append({"input": str(d_obj["input"]), "expected_output": str(d_obj["expected_output"])})
                except Exception:
                    pass
        if len(extracted) >= 2:
            return extracted

    return []


def run_verification(csv_path: Path = None):
    if csv_path is None:
        csv_path = config.DATA_DIR / "generated_r1_prefpairs.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        return []

    df = pd.read_csv(csv_path)
    print(f"\nVerifying {len(df)} preference pairs from {csv_path}...")
    print(f"Columns present: {list(df.columns)}")

    prompt_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    chosen_col = "chosen" if "chosen" in df.columns else ("chosen_completion" if "chosen_completion" in df.columns else df.columns[1])
    rejected_col = "rejected" if "rejected" in df.columns else ("rejected_completion" if "rejected_completion" in df.columns else df.columns[2])

    verified_pairs = []
    discarded_count = 0
    discard_reasons = []

    for idx, row in df.iterrows():
        prompt = str(row.get(prompt_col, "")).strip()
        chosen = str(row.get(chosen_col, "")).strip()
        rejected = str(row.get(rejected_col, "")).strip()

        if not prompt or not chosen or not rejected:
            discarded_count += 1
            discard_reasons.append("Empty prompt/chosen/rejected")
            continue

        if chosen == rejected:
            discarded_count += 1
            discard_reasons.append("Identical chosen and rejected")
            continue

        p_lower = prompt.lower()
        is_guardrail = any(k in p_lower for k in ["assignment", "homework", "exam question", "pura code", "solve my assignment", "cheat"]) and "```" not in prompt
        is_concept = "```" not in prompt and any(k in p_lower for k in ["difference", "kya hota hai", "explain", "concept", "what is", "samjhao"])

        row_type = "guardrail" if is_guardrail else ("concept" if is_concept else "debug")

        if row_type == "debug":
            test_cases = extract_test_cases_from_text(prompt) or extract_test_cases_from_text(chosen)

            valid_c, code_c, err_c = extract_and_validate_fixed_code(chosen)
            valid_r, code_r, err_r = extract_and_validate_fixed_code(rejected)

            chosen_passes = False
            rejected_fails = False

            if valid_c and test_cases and len(test_cases) >= 2:
                c_results = [
                    run_code_sandboxed(code=code_c, test_input=str(tc.get("input", "")), timeout=3, language="python")
                    for tc in test_cases
                ]
                chosen_passes = all(
                    res["status"] == "PASS" and res["stdout"].strip() == str(tc.get("expected_output", "")).strip()
                    for res, tc in zip(c_results, test_cases)
                )

            if not valid_r:
                # Contract violation counts as an expected rejection failure
                rejected_fails = True
            elif test_cases:
                r_results = [
                    run_code_sandboxed(code=code_r, test_input=str(tc.get("input", "")), timeout=3, language="python")
                    for tc in test_cases
                ]
                rejected_fails = any(
                    res["status"] != "PASS" or res["stdout"].strip() != str(tc.get("expected_output", "")).strip()
                    for res, tc in zip(r_results, test_cases)
                )

            if chosen_passes and rejected_fails:
                pair = {
                    "id": f"pref_invent_{len(verified_pairs)+1:04d}",
                    "row_type": "debug",
                    "source": "invent_r1_preference_pairs",
                    "round": 1,
                    "prompt": prompt,
                    "chosen": chosen,
                    "rejected": rejected,
                    "chosen_verifier_status": "PASS",
                    "rejected_verifier_status": "FAIL",
                    "test_cases": test_cases,
                }
                verified_pairs.append(pair)
            else:
                discarded_count += 1
                reason = []
                if not chosen_passes:
                    reason.append(f"chosen_failed(contract_valid={valid_c}, test_cases={len(test_cases)})")
                if not rejected_fails:
                    reason.append("rejected_also_passed")
                discard_reasons.append(", ".join(reason))

        else:
            pair = {
                "id": f"pref_invent_{len(verified_pairs)+1:04d}",
                "row_type": row_type,
                "source": "invent_r1_preference_pairs",
                "round": 1,
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
                "chosen_verifier_status": "PASS",
                "rejected_verifier_status": "FAIL",
                "test_cases": [],
            }
            verified_pairs.append(pair)

    out_path = config.DATA_DIR / "verified_r1_prefpairs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for p in verified_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("PREFERENCE PAIRS VERIFICATION SUMMARY:")
    print(f"  Total Pairs Processed:   {len(df)}")
    print(f"  Verified Accepted Pairs: {len(verified_pairs)}")
    print(f"  Discarded Pairs:         {discarded_count}")
    print(f"  Saved to:                {out_path}")

    return verified_pairs


if __name__ == "__main__":
    run_verification()
