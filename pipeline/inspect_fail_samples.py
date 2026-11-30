import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code

with open('data/verified_r1.jsonl', 'r', encoding='utf-8') as f:
    rows = [json.loads(line) for line in f if line.strip()]

fail_debug = [
    r for r in rows
    if r.get('row_type') == 'debug'
    and r.get('verifier_status') == 'FAIL'
    and 'output mismatch' in r.get('verifier_error', '')
]

print(f"Total output mismatch failures: {len(fail_debug)}")

for idx, r in enumerate(fail_debug[:5]):
    print(f"SAMPLE {idx+1}: ID={r['id']} | Category={r.get('bug_category')}")
    print("PROMPT:")
    print(r.get('prompt')[:300])
    print("\nFIXED_CODE:")
    print(r.get('fixed_code'))
    print("\nTEST_CASES:")
    tcs = r.get('test_cases', [])
    print(json.dumps(tcs, indent=2))

    valid, extracted, err = extract_and_validate_fixed_code(r.get('fixed_code'))
    print(f"\nContract Valid: {valid} (err: {err})")

    if valid and tcs:
        for c_idx, tc in enumerate(tcs[:2]):
            res = run_code_sandboxed(extracted, test_input=str(tc.get('input', '')), timeout=3)
            print(f"\n--- Execution on Test Case {c_idx+1} ---")
            print("  Test Input:     ", repr(tc.get('input', '')))
            print("  Expected Output:", repr(tc.get('expected_output', '')))
            print("  Actual Stdout:  ", repr(res['stdout']))
            print("  Actual Stderr:  ", repr(res['stderr']))
            print("  Return Code:    ", res['return_code'])
            print("  Match?:         ", res['stdout'].strip() == str(tc.get('expected_output', '')).strip())

    print("\nVERIFIER_ERROR RECORDED:")
    print(r.get('verifier_error'))
    print()
