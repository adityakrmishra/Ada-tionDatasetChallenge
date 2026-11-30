"""Step 3: Targeted Supplementary Batch Specification & Execution (300 rows)."""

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
IDEMPOTENCY_KEY = "codesaathi-targeted-r2-300"

TARGETED_300_SPEC = f"""
You are generating a dataset of realistic, high-quality Python 3 debugging interactions in natural Indian college Hinglish (Hindi written in Roman script mixed with standard English programming terms like 'list', 'loop', 'index', 'string', 'recursion', 'function', 'stack', 'dictionary', 'logic').

CRITICAL DOMAIN RESTRICTION:
- Every single example MUST be a Python 3 DSA / programming debugging problem.
- DO NOT generate general knowledge, biology, math word problems, literature, psychology, or non-programming questions.
- Every row must represent a student sharing buggy code and an assistant providing a verified fix.

FOCUSED TARGETING ON 2 EMPIRICAL FAILURE CLUSTERS (50/50 SPLIT):
Distribute the 300 examples evenly across ONLY these two high-failure categories:

1. logic_error (50% / ~150 examples):
   - Flawed algorithm logic: incorrect conditional statements (`and` vs `or`, inverted inequalities `<` vs `>`, `<=`, `>=`).
   - Inverted accumulation: wrong initial accumulator values (e.g. initializing min with 0 instead of infinity, product with 0 instead of 1).
   - Misplaced loop state: updating flags/counters inside the wrong loop block or resetting tracking variables prematurely.
   - Return value errors: returning boolean True/False inverted, returning element index instead of element value, returning intermediate state.
   - Two-pointer / Binary search logic bugs: wrong pointer increment/decrement (`left = mid` instead of `mid + 1`), faulty convergence checks.
   - Sorting and comparator logic: ascending vs descending inverted, unstable tie-breaking in custom key lambdas.

2. string_manipulation (50% / ~150 examples):
   - String immutability violations: attempting in-place assignment like `s[i] = 'a'`, `s.append()`, or treating string as a mutable array.
   - Slicing and indexing errors: incorrect start/stop/step in `s[::-1]`, off-by-one substring boundaries in palindrome or sliding window problems.
   - String sanitization and formatting: improper handling of spaces, non-alphanumeric filtering (`isalnum()`), case sensitivity (`lower()`, `upper()`).
   - Anagram, frequency, and pattern matching: faulty character count comparison, missing duplicate character tracking in substrings.
   - Character conversion / ASCII operations: bugs in `ord()` and `chr()` arithmetic (e.g. Caesar cipher shifts, digit-to-char conversion).
   - Splitting and joining errors: incorrect delimiter in `.split()` or `"".join()`, mishandling trailing/leading whitespace.

SCHEMA CONTRACT FOR EVERY ROW:

1. PROMPT (Student):
- Written in authentic, natural Hinglish of an Indian engineering student asking for help (e.g., "Bhai mera string reverse function galat output de raha hai...", "Yaar is logic mein check kyu fail ho raha hai?").
- MUST include the student's buggy Python code inside a fenced code block:
  ```python
  <buggy Python 3 code>
  ```
- MUST include the specific error message, traceback, or incorrect behavior observed (e.g. 'Expected True but got False', 'TypeError: 'str' object does not support item assignment').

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
  * Always implement the fix inside a named Python function (e.g. `def solve(...)`, `def reverse_string(s):`, `def check_palindrome(s):`, `def max_subarray(nums):`).
  * The function MUST accept input parameters and return the computed value.
  * At the end of the code, include a single print call of the function on a sample input: e.g. `print(solve(...))`
  * DO NOT write bare procedural scripts without a `def` function statement! Every solution MUST be wrapped in a function.

  CRITICAL STDOUT CONTRACT FOR FIXED CODE:
  * The code MUST print ONLY the raw return value or exact computed result to stdout.
  * ABSOLUTELY NO decorative labels, NO 'print(f"Result: {{x}}")', NO multi-case banners, NO explanatory text inside print().
  * BAD:  print(f"Reversed string: {{res}}")  <-- FORBIDDEN! Breaks automated sandbox verifier!
  * BAD:  print("Output:", ans)               <-- FORBIDDEN!
  * GOOD: print(res)                          <-- CORRECT! Prints only the exact raw value.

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


def estimate_targeted_batch(client, rows: int = BATCH_ROWS):
    print(f"\nRequesting cost estimate for {rows}-row targeted batch (logic_error + string_manipulation)...")
    resp = client.datasets.invent(
        name=f"CodeSaathi Targeted Supplementary {rows}",
        dataset_prompt=TARGETED_300_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=True,
    )
    est_credits = getattr(resp, "estimated_credits_consumed", None) or getattr(resp, "estimated_credits", None)
    avail_credits = getattr(resp, "available_credits", None)
    est_minutes = getattr(resp, "estimated_minutes", None) or getattr(resp, "estimated_time", None)

    print("TARGETED SUPPLEMENTARY BATCH COST ESTIMATE:")
    print(f"  Target Rows:            {rows} rows (150 logic_error + 150 string_manipulation)")
    print(f"  Estimated Credits:      {est_credits} credits (~${float(est_credits or 0)/20:.2f})")
    print(f"  Estimated Time:         ~{est_minutes} minutes")
    print(f"  Available Credits:      {avail_credits} credits")
    return est_credits


def run_targeted_batch(client, rows: int = BATCH_ROWS):
    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)

    print(f"\nLaunching Targeted Supplementary Generation for {rows} rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    resp = client.datasets.invent(
        name=f"CodeSaathi Targeted Supplementary {rows}",
        dataset_prompt=TARGETED_300_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=False,
        idempotency_key=IDEMPOTENCY_KEY,
    )

    dataset_id = getattr(resp, "id", None) or getattr(resp, "dataset_id", None)
    print(f"Invention job initiated! Dataset ID: {dataset_id}")

    poll_until_complete(client, dataset_id, timeout=3600)

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    actual_credits = float(rows) * 0.1
    if balance_before is not None and balance_after is not None:
        actual_credits = round(float(balance_before) - float(balance_after), 2)

    print("TARGETED GENERATION COMPLETED:")
    print(f"  Dataset ID:             {dataset_id}")
    print(f"  Balance Before:         {balance_before} credits")
    print(f"  Balance After:          {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_credits} credits")

    print(f"\nDownloading dataset {dataset_id}...")
    raw_data = client.datasets.download(dataset_id)
    raw_path = config.DATA_DIR / f"targeted_r2_{rows}_raw.csv"
    content = raw_data.read() if hasattr(raw_data, "read") else (raw_data.content if hasattr(raw_data, "content") else raw_data)
    with open(raw_path, "wb") as f:
        f.write(content)
    print(f"Saved raw data -> {raw_path}")

    log_run(
        stage="stage2_invent_targeted_300",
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
        estimate_targeted_batch(client, rows=args.rows)
        print("\nTo execute this full batch run:")
        print(f"  python pipeline/stage2_invent_targeted_300.py --rows {args.rows} --execute")
    else:
        run_targeted_batch(client, rows=args.rows)


if __name__ == "__main__":
    main()
