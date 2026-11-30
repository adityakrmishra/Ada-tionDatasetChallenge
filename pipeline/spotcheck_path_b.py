import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
from verifier.sandbox import run_code_sandboxed
from pipeline.stage3_verify_debug_pilot_v2 import extract_func_defs

p = Path("data/debug_pilot_150_verified.jsonl")
rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
path_b_rows = [r for r in rows if r.get("invocation_path") == "path_b"]
print(f"Total path_b rows in verified: {len(path_b_rows)}")

for i, r in enumerate(path_b_rows[:3]):
    print(f"PATH B EXAMPLE {i+1} (ID: {r['id']}, Original Row: {r['row_idx']})")
    code = r["code"]
    tcs = r["test_cases"]
    func_names, clean_code = extract_func_defs(code)
    main_func = func_names[0] if func_names else None
    print("FIXED CODE:")
    print(code)
    print("\nFUNCTION IDENTIFIED:", main_func)
    print("\nTEST CASES AND HARNESS EVALUATION:")
    for j, tc in enumerate(tcs):
        inp = tc["input"]
        expected = tc["expected_output"]
        if inp.startswith(main_func + "(") or "print(" in inp or "=" in inp:
            harness = f"{clean_code}\n{inp}" if "print(" in inp else f"{clean_code}\nprint({inp})"
            arg_constructed = inp
        else:
            harness = f"{clean_code}\nprint({main_func}({inp}))"
            arg_constructed = f"{main_func}({inp})"

        res = run_code_sandboxed(code=harness, test_input="", timeout=3, language="python")
        actual_stdout = res["stdout"].strip()
        is_exact_match = (actual_stdout == expected)
        print(f"  Test Case {j+1}:")
        print(f"    Raw Input:           {inp!r}")
        print(f"    Harness Invocation:  {arg_constructed!r}")
        print(f"    Expected Output:     {expected!r}")
        print(f"    Actual Stdout:       {actual_stdout!r}")
        print(f"    Exact String Match:  {is_exact_match}")
        print(f"    Status:              {res['status']}, Stderr: {res['stderr']!r}")
    print()
