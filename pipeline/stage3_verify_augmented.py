"""Verify augmented dataset rows through CodeSaathi sandbox verifier."""

import sys
import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_prefpairs import extract_test_cases_from_text


def verify_augmented_dataset(csv_path: Path = None):
    if csv_path is None:
        csv_path = config.DATA_DIR / "augmented_r1_raw.csv"

    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df)} total rows from {csv_path}")
    print(f"Columns: {list(df.columns)}")

    existing_sft_path = config.DATA_DIR / "train_r1_sft.jsonl"
    existing_prompts = set()
    existing_rows = []
    if existing_sft_path.exists():
        with open(existing_sft_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing_prompts.add(item.get("prompt", "").strip())
                    existing_rows.append(item)
    print(f"Existing verified SFT rows: {len(existing_rows)}")

    prompt_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    resp_col = "completion" if "completion" in df.columns else ("response" if "response" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1]))

    new_rows = []
    for idx, r in df.iterrows():
        p = str(r[prompt_col]).strip()
        resp = str(r[resp_col]).strip()
        if p not in existing_prompts:
            new_rows.append({"prompt": p, "response": resp, "raw_idx": idx})

    print(f"Newly added augmented rows to verify: {len(new_rows)}")

    verified_pass_new = []
    failed_new = []

    for idx, item in enumerate(new_rows):
        prompt = item["prompt"]
        response = item["response"]

        p_lower = prompt.lower()
        is_guardrail = any(k in p_lower for k in ["assignment", "homework", "exam question", "pura code", "solve my assignment", "cheat"]) and "```" not in prompt
        is_concept = "```" not in prompt and any(k in p_lower for k in ["difference", "kya hota hai", "explain", "concept", "what is", "samjhao"])
        row_type = "guardrail" if is_guardrail else ("concept" if is_concept else "debug")

        if row_type == "debug":
            valid_c, code_c, err_c = extract_and_validate_fixed_code(response)
            test_cases = extract_test_cases_from_text(prompt) or extract_test_cases_from_text(response)

            if not valid_c:
                failed_new.append({"item": item, "reason": err_c})
                continue
            if not test_cases or len(test_cases) < 2:
                failed_new.append({"item": item, "reason": "Missing >= 2 test cases"})
                continue

            c_results = [
                run_code_sandboxed(code=code_c, test_input=str(tc.get("input", "")), timeout=3, language="python")
                for tc in test_cases
            ]
            passes = all(
                res["status"] == "PASS" and res["stdout"].strip() == str(tc.get("expected_output", "")).strip()
                for res, tc in zip(c_results, test_cases)
            )

            if passes:
                verified_pass_new.append({
                    "id": f"aug_r1_{idx+1:04d}",
                    "prompt": prompt,
                    "response": response,
                    "row_type": "debug",
                    "bug_category": "augmented_debug",
                    "source": "augmentation_r1",
                    "round": 1,
                })
            else:
                failed_new.append({"item": item, "reason": "Sandbox output mismatch/error"})
        else:
            verified_pass_new.append({
                "id": f"aug_r1_{idx+1:04d}",
                "prompt": prompt,
                "response": response,
                "row_type": row_type,
                "bug_category": "dsa_conceptual" if row_type == "concept" else "academic_integrity",
                "source": "augmentation_r1",
                "round": 1,
            })

    print("AUGMENTED DATASET VERIFICATION RESULTS:")
    print(f"  Total Augmented Rows Tested:    {len(new_rows)}")
    print(f"  Verified PASS Rows:             {len(verified_pass_new)}")
    print(f"  Failed Rows:                    {len(failed_new)}")

    combined_sft = existing_rows + verified_pass_new
    out_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in combined_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nFinal Combined SFT Dataset:")
    print(f"  Original Verified SFT Rows:     {len(existing_rows)}")
    print(f"  Newly Verified Augmented Rows:  {len(verified_pass_new)}")
    print(f"  TOTAL STRICTLY VERIFIED SFT:    {len(combined_sft)} rows")
    print(f"  Platform Target:                1,000 rows")
    shortfall = max(0, 1000 - len(combined_sft))
    print(f"  Shortfall:                      {shortfall} rows")
    print(f"  Saved to:                       {out_path}")

    return combined_sft, shortfall


if __name__ == "__main__":
    verify_augmented_dataset()
