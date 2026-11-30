"""Stage 6: Targeted Round 2 Invent (Active Learning)."""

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

TARGET_ROWS = 300
IDEMPOTENCY_KEY = "codesaathi-r2-targeted-invent-300"

R2_TARGETED_SPEC = f"""
You are generating a specialized Round 2 dataset of Python 3 debugging interactions in natural Indian college student Hinglish (Hindi in Roman script mixed with English programming terms).

ACTIVE LEARNING TARGET FOCUS:
This round specifically targets 5 subtle, high-failure Python semantic traps discovered during model probing:

1. variable_scope & scope_error:
   - UnboundLocalError when attempting to read/modify an outer or global variable without `global` or `nonlocal`.
   - Modifying loop variables inside functions, shadowed variable names.
   - Closure variable capture in list comprehensions or lambda functions.

2. infinite_loop:
   - While loop where loop counter or pointer is not updated inside the body.
   - Flawed termination condition (e.g. `while x != 0:` with float division, or `while ptr.next:` on cyclic structures).
   - Off-by-one boundary preventing loop termination.

3. mutable_default_arg:
   - Functions defined with `def add_item(val, items=[])` or `def record(key, cache={{}})` where state persists across calls.
   - Proper fix: `items=None` followed by `if items is None: items = []`.

4. shallow_vs_deep_copy:
   - Modifying a 2D matrix or nested dictionary expecting `.copy()` or list slicing `[:]` to provide independence, accidentally mutating the original structure.
   - Proper fix: `copy.deepcopy()` or list comprehension deep duplication.

5. string_immutability:
   - TypeError when attempting `s[i] = char`.
   - Swapping characters in a string in-place.
   - String concatenation in tight loops vs `''.join()`.

SCHEMA CONTRACT FOR EVERY ROW:

1. PROMPT (Student):
- Written in authentic, natural Hinglish of an Indian engineering student (e.g., "Yaar while loop terminate kyu nahi ho raha?", "Bhai function call ke beech mein list purani values kyu yaad rakh raha hai?").
- MUST include the student's buggy Python 3 code inside a fenced code block:
  ```python
  <buggy Python 3 code>
  ```
- MUST include the specific error message, traceback, or symptom observed.

2. COMPLETION (Assistant):
- Warm, pedagogical Hinglish explanation.
- Step 1: Root cause analysis of why Python behaves this way.
- Step 2: Clear conceptual explanation with relatable analogy.
- Step 3: Fixed code inside fenced python block with '{config.FIXED_CODE_HEADER}' on line 1:
  ```python
  {config.FIXED_CODE_HEADER}
  # Corrected Python 3 solution
  ```
  CRITICAL FUNCTION WRAPPER CONTRACT:
  * Always implement the fix inside a named Python function (e.g. `def solve(...)`, `def safe_append(...)`).
  * The function MUST take the input arguments and return the result.
  * At the end of the code, include a single print call of the function on a sample input: e.g. `print(solve(...))`.
  * DO NOT write bare procedural scripts without a `def` function statement!

  CRITICAL STDOUT CONTRACT FOR FIXED CODE:
  * Print ONLY the raw return value or exact computed result to stdout.
  * ABSOLUTELY NO decorative labels, NO 'print(f"Result: {{x}}")', NO multi-case banners.
  * GOOD: print(res)

- Step 4: Deterministic test cases inside fenced json block with '{config.TEST_CASES_HEADER}' on line 1:
  ```json
  {config.TEST_CASES_HEADER}
  [
    {{"input": "<exact raw argument or stdin for case 1>", "expected_output": "<exact raw stdout>"}},
    {{"input": "<exact raw argument or stdin for case 2>", "expected_output": "<exact raw stdout>"}}
  ]
  ```
  * At least 2 deterministic test cases.
  * 'expected_output' must EXACTLY match the raw stdout produced by the fixed code.
"""


def estimate_r2(client, rows: int = TARGET_ROWS):
    print(f"\nRequesting cost estimate for {rows}-row targeted Round 2 Invent...")
    resp = client.datasets.invent(
        name=f"CodeSaathi Targeted R2 ({rows} rows)",
        dataset_prompt=R2_TARGETED_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=True,
    )
    est_credits = getattr(resp, "estimated_credits_consumed", None) or getattr(
        resp, "estimated_credits", None
    )
    avail_credits = getattr(resp, "available_credits", None)
    print("STAGE 6: TARGETED ROUND 2 INVENT COST ESTIMATE:")
    print(f"  Target Rows:            {rows} rows (Targeted Bug Categories)")
    print(
        f"  Estimated Credits:      {est_credits} credits (~${float(est_credits or 0) / 20:.2f} USD)"
    )
    print(f"  Available Credits:      {avail_credits} credits")
    return est_credits


def run_r2(client, rows: int = TARGET_ROWS):
    pre_invent = client.datasets.invent(
        name="pre_check",
        dataset_prompt="check",
        training_type="instruction_dataset",
        rows=10,
        estimate=True,
    )
    balance_before = getattr(pre_invent, "available_credits", None)

    print(f"\nLaunching Targeted Round 2 Generation for {rows} rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    resp = client.datasets.invent(
        name=f"CodeSaathi Targeted R2 ({rows} rows)",
        dataset_prompt=R2_TARGETED_SPEC.strip(),
        training_type="instruction_dataset",
        rows=rows,
        estimate=False,
        idempotency_key=IDEMPOTENCY_KEY,
    )

    dataset_id = getattr(resp, "id", None) or getattr(resp, "dataset_id", None)
    print(f"Invention job initiated! Dataset ID: {dataset_id}")

    poll_until_complete(client, dataset_id, timeout=3600)

    post_invent = client.datasets.invent(
        name="post_check",
        dataset_prompt="check",
        training_type="instruction_dataset",
        rows=10,
        estimate=True,
    )
    balance_after = getattr(post_invent, "available_credits", None)

    actual_credits = float(rows) * 0.1
    if balance_before is not None and balance_after is not None:
        actual_credits = round(float(balance_before) - float(balance_after), 2)

    print("TARGETED ROUND 2 GENERATION COMPLETED:")
    print(f"  Dataset ID:             {dataset_id}")
    print(f"  Balance Before:         {balance_before} credits")
    print(f"  Balance After:          {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_credits} credits")

    print(f"\nDownloading dataset {dataset_id}...")
    raw_data = client.datasets.download(dataset_id)
    raw_path = config.DATA_DIR / f"generated_r2_{rows}_raw.csv"
    content = (
        raw_data.read()
        if hasattr(raw_data, "read")
        else (raw_data.content if hasattr(raw_data, "content") else raw_data)
    )
    with open(raw_path, "wb") as f:
        f.write(content)
    print(f"Saved raw data -> {raw_path}")

    log_run(
        stage="stage6_invent_r2",
        params={
            "rows": rows,
            "dataset_id": dataset_id,
            "idempotency_key": IDEMPOTENCY_KEY,
        },
        result={"status": "succeeded", "dataset_id": dataset_id, "rows": rows},
        cost=actual_credits,
    )

    return dataset_id, raw_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--execute", action="store_true", help="Execute real paid call (~30 credits)"
    )
    parser.add_argument(
        "--rows", type=int, default=TARGET_ROWS, help="Number of rows (default: 300)"
    )
    args = parser.parse_args()

    client = get_adaption_client()

    if not args.execute:
        estimate_r2(client, rows=args.rows)
    else:
        run_r2(client, rows=args.rows)


if __name__ == "__main__":
    main()
