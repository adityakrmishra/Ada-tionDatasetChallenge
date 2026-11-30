import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import ast
import json
import re
from collections import Counter
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code

def normalize_tc(d):
    if not isinstance(d, dict):
        return None
    inp, out = None, None
    for k, v in d.items():
        k_low = k.lower().strip()
        if k_low.startswith("input") or k_low in ("test_input", "inputs", "stdin", "args", "arg", "parameters"):
            inp = v
            break
    for k, v in d.items():
        k_low = k.lower().strip()
        if k_low in ("expected_output", "output", "expected", "expected_result", "target_output", "result"):
            out = v
            break
    if inp is not None and out is not None:
        return {"input": str(inp).strip(), "expected_output": str(out).strip()}
    return None

def extract_tcs(text):
    if not text:
        return []
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in fenced:
        lines = [l for l in b.splitlines() if not l.strip().startswith("#")]
        b_clean = "\n".join(lines).strip()
        for loader in [json.loads, ast.literal_eval]:
            try:
                val = loader(b_clean)
                if isinstance(val, list):
                    normed = [normalize_tc(x) for x in val]
                    normed = [x for x in normed if x is not None]
                    if len(normed) >= 2:
                        return normed
            except Exception:
                pass
    return []

def extract_func_defs(code):
    try:
        tree = ast.parse(code)
    except Exception:
        return None, None
    func_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    def_nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.ClassDef, ast.Assign))]
    clean_code = ast.unparse(def_nodes)
    return func_names, clean_code

df = pd.read_csv("data/debug_pilot_150_raw.csv")
p_col = "prompt" if "prompt" in df.columns else df.columns[0]
r_col = "completion" if "completion" in df.columns else df.columns[1]

pass_a_rows = []
pass_b_rows = []
failures = []

for idx in range(len(df)):
    prompt = str(df.iloc[idx][p_col])
    resp = str(df.iloc[idx][r_col])
    valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
    tcs = extract_tcs(resp)
    if not valid_c:
        failures.append({"row_idx": idx+1, "category": "Contract Error", "reason": err_c, "code": code_c, "tcs": tcs, "prompt": prompt})
        continue
    if len(tcs) < 2:
        failures.append({"row_idx": idx+1, "category": "Missing Test Cases", "reason": "< 2 test cases", "code": code_c, "tcs": tcs, "prompt": prompt})
        continue

    # Path A: execute script directly with stdin
    res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
    if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
        pass_a_rows.append({"row_idx": idx+1, "path": "path_a", "code": code_c, "tcs": tcs, "prompt": prompt, "resp": resp})
        continue

    # Path B: invoke named function via test harness
    func_names, clean_code = extract_func_defs(code_c)
    passed_b = False
    fail_detail = ""
    if func_names:
        main_func = func_names[0]
        res_b = []
        for tc in tcs:
            inp = tc["input"]
            if inp.startswith(main_func + "(") or "print(" in inp or "=" in inp:
                harness = f"{clean_code}\n{inp}" if "print(" in inp else f"{clean_code}\nprint({inp})"
            else:
                harness = f"{clean_code}\nprint({main_func}({inp}))"
            r = run_code_sandboxed(code=harness, test_input="", timeout=3, language="python")
            res_b.append(r)
        if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_b, tcs)):
            passed_b = True
            pass_b_rows.append({"row_idx": idx+1, "path": "path_b", "code": code_c, "tcs": tcs, "prompt": prompt, "resp": resp})
        else:
            first_fail = [(r, tc) for r, tc in zip(res_b, tcs) if not (r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"])][0]
            fail_detail = f"Expected: {first_fail[1]['expected_output']!r}, Got: {first_fail[0]['stdout'].strip()!r}"
            if first_fail[0]["stderr"]:
                fail_detail += f" (Error: {first_fail[0]['stderr'].strip()!r})"
            failures.append({"row_idx": idx+1, "category": "Logic / Output Mismatch", "reason": fail_detail, "code": code_c, "tcs": tcs, "prompt": prompt})
    else:
        failures.append({"row_idx": idx+1, "category": "Script Style (No Function Def)", "reason": "No top-level function defined; cannot invoke with dynamic args", "code": code_c, "tcs": tcs, "prompt": prompt})

print(f"PILOT DUAL-PATH RE-VERIFICATION SUMMARY:")
print(f"  Total Candidates Tested:        {len(df)}")
print(f"  Passed via Path A (as-is):      {len(pass_a_rows)} ({len(pass_a_rows)/len(df)*100:.2f}%)")
print(f"  Passed via Path B (harness):    {len(pass_b_rows)} ({len(pass_b_rows)/len(df)*100:.2f}%)")
print(f"  TOTAL VERIFIED PASSES:          {len(pass_a_rows) + len(pass_b_rows)} ({(len(pass_a_rows)+len(pass_b_rows))/len(df)*100:.2f}%)")
print(f"  Failed Both Paths:              {len(failures)} ({len(failures)/len(df)*100:.2f}%)")

cat_counts = Counter(f["category"] for f in failures)
print("\nBREAKDOWN OF THE 81 REMAINING FAILURES:")
for cat, cnt in cat_counts.items():
    print(f"  - {cat:<32}: {cnt} rows ({cnt/len(failures)*100:.1f}%)")

print("\n3 RAW EXAMPLES OF ROWS THAT STILL FAIL AFTER BOTH FIXES:")
for idx, f in enumerate(failures[:3]):
    print(f"\n--- FAILURE EXAMPLE {idx+1} (Row #{f['row_idx']} | Category: {f['category']}) ---")
    print(f"Reason: {f['reason']}")
    print("PROMPT:")
    print(f['prompt'][:250] + ("..." if len(f['prompt']) > 250 else ""))
    print("FIXED CODE:")
    print(f['code'])
    print("TEST CASES:")
    for tc in f['tcs']:
        print(f"  Input: {tc['input']!r} -> Expected: {tc['expected_output']!r}")
