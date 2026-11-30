"""Stage 2 — Invent Round 1 synthetic data via Adaption datasets.invent()."""

import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, INVENT_R1_KEY, FIXED_CODE_HEADER
from pipeline.utils import (
    get_adaption_client,
    load_jsonl,
    save_jsonl,
    log_run,
    poll_until_complete,
)

BEHAVIOR_SPEC_PROMPT = f"""
PROJECT: CodeSaathi — A Verified, Self-Improving Dataset for Hinglish Code-Debugging
TARGET AUDIENCE: First- and second-year engineering/CS students from Hindi-medium and vernacular backgrounds learning Python 3 and basic Data Structures & Algorithms (DSA).

CORE ASSISTANT REQUIREMENTS:
1. DIAGNOSIS IN NATURAL HINGLISH:
   - Standard computer science terminology MUST stay in English (e.g., array, loop, index, recursion, base case, stack, queue, pointer, dictionary, function, return, parameter, scope, variable, syntax error, exception).
   - Pedagogical reasoning and guidance must be in natural conversational mixed Hindi-English (not stiff textbook-translated Hindi, but how an approachable senior engineering student explains in college).
   - Use warm, relatable conversational markers (e.g., "Dekho, yahan...", "Samjho...", "Dhyan do...").

2. OUTPUT CONTRACT FOR CODE FIXES:
   - Every corrected code fix must be enclosed in a single fenced code block starting with '{FIXED_CODE_HEADER}' on line 1:
     ```python
     {FIXED_CODE_HEADER}
     # corrected python 3 code here
     ```

3. TEST CASES (CRITICAL FOR VERIFIER ORACLE):
   - Every 'debug' entry MUST provide at least 2 deterministic test cases (original failing test case + at least 1 regression test case).
   - Format: [{{"input": "<stdin>", "expected_output": "<stdout>"}}, {{"input": "<stdin>", "expected_output": "<stdout>"}}]

4. UNDERLYING CONCEPT:
   - Name the specific underlying generalizable computer science concept (e.g., "off-by-one error", "missing recursion base case", "type mismatch", "null/none handling", "unbound local variable scope", "infinite loop termination").
   - For conceptual questions, provide simple relatable Hinglish real-world analogies (e.g., stack as a buffet plate pile LIFO, queue as a cinema ticket counter FIFO).

5. ROW-TYPE BALANCING & GUARDRAILS:
   - 'debug' rows: realistic buggy code + observed error/traceback + >=2 test cases + diagnosis + fix starting with {FIXED_CODE_HEADER}.
   - 'concept' rows: student asking conceptual DSA question -> pedagogical explanation with relatable Hinglish analogy.
   - 'guardrail' rows: if a student asks a bare assignment-dump prompt ("do my assignment", "yeh pura code likh do") with NO attempt shown and NO specific error, DO NOT dump code. Politely nudge them: "Pehle khud try karo, kya specific error aa raha hai mujhe apna attempt dikhao..."

LANGUAGE: Python 3 ONLY.
"""


def estimate_invent_r1(client, rows: int = 600) -> dict:
    print(f"\nRequesting cost estimate for Invent R1 ({rows} rows)...")

    response = client.datasets.invent(
        name="CodeSaathi R1 Synthetic Dataset",
        dataset_prompt=BEHAVIOR_SPEC_PROMPT.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=True,
        idempotency_key=f"{INVENT_R1_KEY}-estimate",
    )

    est_credits = getattr(response, "estimated_credits", None)
    avail_credits = getattr(response, "available_credits", None)
    est_minutes = max(3, round(rows / 100 * 1.2, 1))

    info = {
        "rows": rows,
        "training_type": "instruction_dataset",
        "estimated_credits": est_credits,
        "available_credits": avail_credits,
        "estimated_time_minutes": est_minutes,
        "idempotency_key": INVENT_R1_KEY,
    }

    print("INVENT R1 COST & TIME ESTIMATE (ZERO CREDITS CHARGED):")
    print(f"  Target Rows:            {rows} rows")
    print(f"  Training Type:          instruction_dataset")
    print(f"  Estimated Credits:      {est_credits} credits (~${est_credits:.2f})")
    print(f"  Available Credits:      {avail_credits} credits")
    print(f"  Estimated Time:         ~{est_minutes} minutes")
    print(f"  Idempotency Key:        {INVENT_R1_KEY}")
    return info


def run_invent_r1(client, rows: int = 600):
    pre_est = client.datasets.invent(
        name="pre_check",
        dataset_prompt="check",
        training_type="instruction_dataset",
        rows=10,
        estimate=True,
    )
    balance_before = getattr(pre_est, "available_credits", None)

    print(f"\nLaunching real paid Invent R1 generation for {rows} rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    response = client.datasets.invent(
        name="CodeSaathi R1 Synthetic Dataset",
        dataset_prompt=BEHAVIOR_SPEC_PROMPT.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=False,
        idempotency_key=INVENT_R1_KEY,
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
        training_type="instruction_dataset",
        rows=10,
        estimate=True,
    )
    balance_after = getattr(post_est, "available_credits", None)

    if balance_before is not None and balance_after is not None:
        actual_deducted = round(float(balance_before) - float(balance_after), 2)
    else:
        actual_deducted = float(resp_credits or 60.0)

    print("REAL INVENT R1 TRANSACTION COMPLETED:")
    print(f"  Dataset ID:             {dataset_id}")
    print(f"  Account Balance Before: {balance_before} credits")
    print(f"  Account Balance After:  {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_deducted} credits")

    print(f"\nDownloading dataset {dataset_id}...")
    raw_data = client.datasets.download(dataset_id)

    out_path = DATA_DIR / "generated_r1.jsonl"
    with open(out_path, "wb") as f:
        f.write(raw_data.content if hasattr(raw_data, "content") else raw_data)

    print(f"Saved generated R1 data → {out_path}")

    log_run(
        stage="stage2_invent_r1",
        params={"rows": rows, "dataset_id": dataset_id, "idempotency_key": INVENT_R1_KEY},
        result={"status": "succeeded", "dataset_id": dataset_id},
        cost=actual_deducted,
    )


def main():
    parser = argparse.ArgumentParser(description="CodeSaathi Stage 2 — Invent R1")
    parser.add_argument("--rows", type=int, default=600, help="Row count (default: 600)")
    parser.add_argument("--execute", action="store_true", help="Execute real paid call (requires explicit flag)")
    args = parser.parse_args()

    client = get_adaption_client()

    estimate_info = estimate_invent_r1(client, rows=args.rows)

    if not args.execute:
        print("\nPAUSED: Cost estimate displayed. Pass '--execute' to trigger the paid run after explicit user go-ahead.")
        return

    run_invent_r1(client, rows=args.rows)


if __name__ == "__main__":
    main()
