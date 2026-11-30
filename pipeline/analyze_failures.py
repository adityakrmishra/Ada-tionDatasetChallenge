import json
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from verifier.sandbox import run_code_sandboxed

def main():
    with open('data/verified_r1.jsonl', 'r', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]

    debug_rows = [r for r in rows if r['row_type'] == 'debug']
    fail_rows = [r for r in debug_rows if r['verifier_status'] == 'FAIL']
    pass_rows = [r for r in debug_rows if r['verifier_status'] == 'PASS']

    print(f"Total Debug Rows: {len(debug_rows)}")
    print(f"  PASS: {len(pass_rows)} ({len(pass_rows)/len(debug_rows)*100:.2f}%)")
    print(f"  FAIL: {len(fail_rows)} ({len(fail_rows)/len(debug_rows)*100:.2f}%)")

    buckets = {
        'missing_test_cases': [],
        'contract_violation': [],
        'wrong_output_empty_stdout': [],
        'wrong_output_nonempty_stdout': [],
        'exception_raised': [],
        'timeout': [],
    }

    for r in fail_rows:
        err = r.get('verifier_error', '')
        tcs = r.get('test_cases', [])
        if len(tcs) < 2 or 'requires >= 2 test cases' in err:
            buckets['missing_test_cases'].append(r)
        elif 'Contract violation' in err:
            buckets['contract_violation'].append(r)
        elif 'output mismatch' in err:
            if "got ''" in err:
                buckets['wrong_output_empty_stdout'].append(r)
            else:
                buckets['wrong_output_nonempty_stdout'].append(r)
        elif 'runtime' in err.lower() or 'exception' in err.lower() or 'error' in err.lower():
            buckets['exception_raised'].append(r)
        elif 'timeout' in err.lower():
            buckets['timeout'].append(r)

    print("\nDetailed Bucket Counts:")
    for k, v in buckets.items():
        print(f"  {k}: {len(v)}")

    print("DETAILED SAMPLES ANALYSIS")

    inspect_set = [
        ("SAMPLE 1: Empty Stdout - Function without driver/caller", buckets['wrong_output_empty_stdout'][0]),
        ("SAMPLE 2: Non-Empty Stdout - Hardcoded dataset failing on generalized test", buckets['wrong_output_nonempty_stdout'][0]),
        ("SAMPLE 3: Non-Empty Stdout - Hallucinated descriptive prose as expected output", buckets['wrong_output_nonempty_stdout'][1]),
        ("SAMPLE 4: Non-Empty Stdout - Interactive input() prompt polluting stdout", buckets['wrong_output_nonempty_stdout'][2]),
        ("SAMPLE 5: Exception Raised - Type / Attribute error during execution", buckets['exception_raised'][0]),
    ]

    for label, r in inspect_set:
        print(f"{label} (ID: {r['id']})")
        print(f"Category: {r.get('bug_category')}")
        print(f"Prompt:\n{r.get('prompt')}")
        print(f"\nFixed Code:\n{r.get('fixed_code')}")
        print(f"\nTest Cases:")
        for idx, tc in enumerate(r.get('test_cases', [])):
            print(f"  TC {idx+1}: input={repr(tc.get('input'))} | expected={repr(tc.get('expected_output'))}")

        tc1 = r.get('test_cases', [{}])[0]
        res1 = run_code_sandboxed(r.get('fixed_code', ''), test_input=str(tc1.get('input', '')), language='python')
        print(f"\nActual Execution TC1:")
        print(f"  return_code: {res1['return_code']}")
        print(f"  stdout: {repr(res1['stdout'])}")
        print(f"  stderr: {repr(res1['stderr'])}")
        print(f"Verifier Error Recorded: {r.get('verifier_error')}")

if __name__ == '__main__':
    main()
