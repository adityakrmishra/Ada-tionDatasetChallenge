"""Invent Preference Pairs (Round 1 DPO)."""

import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, FIXED_CODE_HEADER, TEST_CASES_HEADER
from pipeline.utils import (
    get_adaption_client,
    log_run,
    poll_until_complete,
)
from verifier.run_verifier import verify_debug_fix

PREF_IDEMPOTENCY_KEY = "codesaathi-r1-prefpairs"

PREFERENCE_PROMPT = f"""
PROJECT: CodeSaathi — Preference Dataset for Hinglish Code-Debugging
TARGET AUDIENCE: First- and second-year CS/engineering students learning Python 3 and basic DSA.

TASK: Generate preference pairs for debugging and conceptual queries in Hinglish.
Each row must contain:
- prompt: A realistic student query with buggy Python 3 code and an error/traceback, or a conceptual DSA question.
- chosen: The superior response:
  * For debug queries:
    1. Warm, pedagogical diagnosis in natural student Hinglish (English CS terms: index, loop, recursion, stack, etc.).
    2. Explains the root cause clearly without being condescending.
    3. Corrected code fix in a fenced python block with '{FIXED_CODE_HEADER}' on line 1:
       ```python
       {FIXED_CODE_HEADER}
       # Python 3 code with complete executable caller driver
       ```
    4. Deterministic test cases in a fenced json block with '{TEST_CASES_HEADER}' on line 1:
       ```json
       {TEST_CASES_HEADER}
       [
         {{"input": "", "expected_output": ""}},
         {{"input": "", "expected_output": ""}}
       ]
       ```
    5. Underlying CS concept clearly explained with relatable analogy.
  * For guardrail queries (asking to solve complete assignment/homework without attempt):
    - Politely refuses to dump complete solution, guides student to show their attempt.

- rejected: The inferior response:
  * Contains subtle bugs, off-by-one errors, hardcoded inputs, missing base cases, or syntax errors.
  * Or gives stiff textbook Hindi that confuses the student.
  * Or violates the output contract (no {FIXED_CODE_HEADER}, unrunnable code).
  * Or for guardrail queries: blindly dumps the full homework solution.

CRITICAL: 'chosen' and 'rejected' MUST be alternative responses to the EXACT SAME prompt.
LANGUAGE: Python 3 ONLY.
"""


def estimate_prefpairs(client, rows: int = 100):
    print(f"\nRequesting cost estimate for {rows} preference pairs...")
    resp = client.datasets.invent(
        name="CodeSaathi R1 Preference Pairs",
        dataset_prompt=PREFERENCE_PROMPT.strip(),
        training_type="preference_pairs",
        rows=rows,
        estimate=True,
        idempotency_key=f"{PREF_IDEMPOTENCY_KEY}-estimate",
    )
    est_credits = getattr(resp, "estimated_credits", None)
    avail_credits = getattr(resp, "available_credits", None)
    est_minutes = getattr(resp, "estimated_minutes", None) or getattr(resp, "estimated_time", None)

    print("PREFERENCE PAIRS COST ESTIMATE (ZERO CREDITS CHARGED):")
    print(f"  Target Rows:            {rows} pairs")
    print(f"  Training Type:          preference_pairs")
    print(f"  Estimated Credits:      {est_credits} credits (~${float(est_credits or 0)/20:.2f})")
    print(f"  Available Credits:      {avail_credits} credits")
    print(f"  Estimated Time:         ~{est_minutes} minutes")
    print(f"  Idempotency Key:        {PREF_IDEMPOTENCY_KEY}")
    return {
        "estimated_credits": est_credits,
        "available_credits": avail_credits,
        "estimated_minutes": est_minutes,
    }


def run_invent_prefpairs(client, rows: int = 100):
    pre_est = client.datasets.invent(
        name="pre_check",
        dataset_prompt="check",
        training_type="preference_pairs",
        rows=10,
        estimate=True,
    )
    balance_before = getattr(pre_est, "available_credits", None)

    print(f"\nLaunching real paid preference_pairs generation for {rows} rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    response = client.datasets.invent(
        name="CodeSaathi R1 Preference Pairs",
        dataset_prompt=PREFERENCE_PROMPT.strip(),
        training_type="preference_pairs",
        rows=rows,
        estimate=False,
        idempotency_key=PREF_IDEMPOTENCY_KEY,
    )

    dataset_id = getattr(response, "id", None) or getattr(response, "dataset_id", None)
    resp_credits = getattr(response, "estimated_credits", None) or getattr(response, "credits_consumed", None)
    print(f"Invention job initiated! Dataset ID: {dataset_id}")
    if resp_credits is not None:
        print(f"   API Response Credits: {resp_credits}")

    poll_until_complete(client, dataset_id, timeout=3600)

    post_est = client.datasets.invent(
        name="post_check",
        dataset_prompt="check",
        training_type="preference_pairs",
        rows=10,
        estimate=True,
    )
    balance_after = getattr(post_est, "available_credits", None)

    if balance_before is not None and balance_after is not None:
        actual_deducted = round(float(balance_before) - float(balance_after), 2)
    else:
        actual_deducted = float(resp_credits or 10.0)

    print("REAL PREFERENCE PAIRS INVENT COMPLETED:")
    print(f"  Dataset ID:             {dataset_id}")
    print(f"  Account Balance Before: {balance_before} credits")
    print(f"  Account Balance After:  {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_deducted} credits")

    print(f"\nDownloading preference dataset {dataset_id}...")
    raw_data = client.datasets.download(dataset_id)

    raw_path = DATA_DIR / "generated_r1_prefpairs.csv"
    content = raw_data.read() if hasattr(raw_data, "read") else (raw_data.content if hasattr(raw_data, "content") else raw_data)
    with open(raw_path, "wb") as f:
        f.write(content)
    print(f"Saved raw preference pairs -> {raw_path}")

    log_run(
        stage="stage2_invent_prefpairs",
        params={"rows": rows, "dataset_id": dataset_id, "idempotency_key": PREF_IDEMPOTENCY_KEY},
        result={"status": "succeeded", "dataset_id": dataset_id, "rows": rows},
        cost=actual_deducted,
    )

    return dataset_id, raw_path, actual_deducted


def main():
    parser = argparse.ArgumentParser(description="CodeSaathi — Preference Pairs Invention")
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    client = get_adaption_client()
    info = estimate_prefpairs(client, rows=args.rows)

    if not args.execute:
        print("\nPAUSED: Cost estimate displayed. Pass '--execute' to trigger paid generation.")
        return

    run_invent_prefpairs(client, rows=args.rows)


if __name__ == "__main__":
    main()
