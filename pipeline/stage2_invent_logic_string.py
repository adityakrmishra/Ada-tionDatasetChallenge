"""Retargeted Focused Debug Generation (300 rows: 50% logic_error + 50% string_manipulation)."""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import (
    get_adaption_client,
    log_run,
    poll_until_complete,
)

BATCH_ROWS = 300
IDEMPOTENCY_KEY = "codesaathi-r2-logic-string-300"

LOGIC_STRING_SPEC = f"""
You are generating a dataset of realistic, high-quality Python 3 debugging interactions in natural Indian college Hinglish (Hindi written in Roman script mixed with standard English programming terms like 'list', 'loop', 'index', 'recursion', 'function', 'stack', 'dictionary').

CRITICAL DOMAIN RESTRICTION:
- Every single example MUST be a Python 3 DSA / programming debugging problem.
- DO NOT generate general knowledge, biology, math word problems, literature, psychology, or non-programming questions.
- Every row must represent a student sharing buggy code and an assistant providing a verified fix.

DISTRIBUTION ACROSS 2 CORE PYTHON DSA BUG CATEGORIES (50/50 SPLIT):
Evenly distribute examples (50% each) across ONLY these 2 specific bug types:
1. logic_error (50%): Flawed algorithm logic, inverted boolean or inequality conditions (< vs >, <= vs <, and vs or), wrong accumulator initialization (0 instead of float('inf') or nums[0]), faulty binary search bounds updating, misplaced loop flag/counter updates, returning wrong value.
2. string_manipulation (50%): In-place string mutation TypeError (s[i] = 'a'), string slicing off-by-one (s[start:end:step]), palindrome/anagram/substring logic bugs, split() vs split(' ') whitespace handling bugs, character frequency map errors, ord()/chr() ASCII manipulation bugs.

SCHEMA CONTRACT FOR EVERY ROW:

1. PROMPT (Student):
- Written in authentic, natural Hinglish of an Indian engineering student asking for help (e.g., "Bhai mera code IndexError de raha hai...", "Yaar recursion mein infinite loop kyu ho raha hai?").
- MUST include the student's buggy Python code inside a fenced code block:
  ```python
  <buggy Python 3 code>
  ```
- MUST include the specific error message, traceback, or incorrect behavior observed.

2. COMPLETION (Assistant):
- Warm, encouraging, pedagogical tone in natural Hinglish (using conversational words like 'arre bhai', 'dekho', 'samjho', 'tension mat lo', 'jaise').
- Step 1: Clear explanation of the root cause in simple language.
- Step 2: The underlying computer science concept explained with a relatable real-world analogy.
- Step 3: The corrected Python 3 code inside a fenced block with '{config.FIXED_CODE_HEADER}' on line 1:
  ```python
  {config.FIXED_CODE_HEADER}
  # Clean, robust, bug-free Python 3 code
  ```
  CRITICAL FUNCTION WRAPPER CONTRACT:
  * Always implement the fix inside a named Python function (e.g. `def solve(...)`, `def fix(...)`, or domain-appropriate name like `def reverse_words(s):`, `def binary_search(arr, target):`).
  * The function MUST accept input parameters and return the computed value.
  * At the end of the code, include a single print call of the function on a sample input: e.g. `print(solve(...))`
  * DO NOT write bare procedural scripts without a `def` function statement! Every solution MUST be wrapped in a function.

  CRITICAL STDOUT CONTRACT FOR FIXED CODE:
  * The code MUST print ONLY the raw return value or exact computed result to stdout.
  * ABSOLUTELY NO decorative labels, NO 'print(f"Result: {{x}}")', NO multi-case banners, NO explanatory text inside print().
  * BAD:  print(f"Sorted list is: {{res}}")  <-- FORBIDDEN! Breaks automated sandbox verifier!
  * BAD:  print("Output:", ans)             <-- FORBIDDEN!
  * GOOD: print(res)                        <-- CORRECT! Prints only the exact raw value.

- Step 4: Deterministic test cases inside a fenced json block with '{config.TEST_CASES_HEADER}' on line 1:
  ```json
  {config.TEST_CASES_HEADER}
  [
    {{"input": "<exact raw argument or stdin for case 1>", "expected_output": "<exact raw stdout>"}},
    {{"input": "<exact raw argument or stdin for case 2>", "expected_output": "<exact raw stdout>"}}
  ]
  ```
  * MUST include at least 2 deterministic test cases (Case 1: the original failing case; Case 2: an edge case or regression test).
  * 'expected_output' must EXACTLY match the raw standard output produced by the fixed code, character-for-character.
"""


def estimate_batch(client, rows: int = BATCH_ROWS):
    print(f"\nRequesting cost estimate for {rows}-row logic_error + string_manipulation debug batch...")
    resp = client.datasets.invent(
        name=f"CodeSaathi Focused Debug Logic String {rows}",
        dataset_prompt=LOGIC_STRING_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=True,
    )
    est_credits = getattr(resp, "estimated_credits_consumed", None) or getattr(resp, "estimated_credits", None)
    avail_credits = getattr(resp, "available_credits", None)
    est_minutes = getattr(resp, "estimated_minutes", None) or getattr(resp, "estimated_time", None)

    print("LOGIC + STRING DEBUG BATCH COST ESTIMATE:")
    print(f"  Target Rows:            {rows} rows (50% logic_error + 50% string_manipulation)")
    print(f"  Estimated Credits:      {est_credits} credits (~${float(est_credits or 0)/20:.2f})")
    print(f"  Estimated Time:         ~{est_minutes} minutes")
    print(f"  Available Credits:      {avail_credits} credits")
    return est_credits


def run_batch(client, rows: int = BATCH_ROWS):
    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)

    print(f"\nLaunching Focused Logic + String Debug Generation for {rows} rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    resp = client.datasets.invent(
        name=f"CodeSaathi Focused Debug Logic String {rows}",
        dataset_prompt=LOGIC_STRING_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=False,
        idempotency_key=IDEMPOTENCY_KEY,
    )

    dataset_id = getattr(resp, "id", None) or getattr(resp, "dataset_id", None)
    print(f"Invention job initiated! Dataset ID: {dataset_id}")

    poll_until_complete(client, dataset_id, timeout=7200)

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    actual_credits = float(rows) * 0.1
    if balance_before is not None and balance_after is not None:
        actual_credits = round(float(balance_before) - float(balance_after), 2)

    print("LOGIC + STRING GENERATION COMPLETED:")
    print(f"  Dataset ID:             {dataset_id}")
    print(f"  Balance Before:         {balance_before} credits")
    print(f"  Balance After:          {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_credits} credits")

    print(f"\nDownloading dataset {dataset_id}...")
    raw_data = client.datasets.download(dataset_id)
    raw_path = config.DATA_DIR / f"debug_logic_string_{rows}_raw.csv"
    content = raw_data.read() if hasattr(raw_data, "read") else (raw_data.content if hasattr(raw_data, "content") else raw_data)
    with open(raw_path, "wb") as f:
        f.write(content)
    print(f"Saved raw data -> {raw_path}")

    log_run(
        stage="stage2_invent_logic_string",
        params={"rows": rows, "dataset_id": dataset_id, "idempotency_key": IDEMPOTENCY_KEY},
        result={"status": "succeeded", "dataset_id": dataset_id, "rows": rows},
        cost=actual_credits,
    )

    return dataset_id, raw_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Execute real paid batch call (~30 credits)")
    parser.add_argument("--rows", type=int, default=BATCH_ROWS, help="Number of rows (default: 300)")
    args = parser.parse_args()

    client = get_adaption_client()

    if not args.execute:
        estimate_batch(client, rows=args.rows)
        print("\nTo execute this batch run:")
        print(f"  python pipeline/stage2_invent_logic_string.py --rows {args.rows} --execute")
    else:
        run_batch(client, rows=args.rows)


if __name__ == "__main__":
    main()
