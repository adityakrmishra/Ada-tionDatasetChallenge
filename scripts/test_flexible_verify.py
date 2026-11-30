import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import re
import ast
from verifier.sandbox import run_code_sandboxed

def run():
    df = pd.read_csv('data/targeted_r2_300_raw.csv')
    p_col, r_col = df.columns[0], df.columns[1]

    def extract_python_func(resp):
        matches = re.findall(r'```(?:python|py)?\s*\n(.*?)```', resp, flags=re.DOTALL)
        for m in matches:
            if 'FIXED_CODE' in m and 'def ' in m:
                return m.strip()
        for m in matches:
            if 'def ' in m:
                return m.strip()
        return None

    def extract_tests_from_text(resp):
        tests = []
        p1 = re.findall(r'print\((.+?)\)\s*#\s*(?:(?:Output|Expected|Returns|Result)[:\s]+)?([^\n(]+)', resp, re.I)
        for call, exp in p1:
            exp_clean = exp.strip().strip('`').strip('"').strip("'")
            if exp_clean:
                tests.append((call.strip(), exp_clean))
        return tests

    total_with_tests = 0
    total_passed = 0
    details = []

    for idx in range(len(df)):
        resp = str(df.iloc[idx][r_col])
        prompt = str(df.iloc[idx][p_col])
        code = extract_python_func(resp)
        tests = extract_tests_from_text(resp)

        if code and len(tests) >= 1:
            total_with_tests += 1
            all_case_pass = True
            for call, exp in tests[:2]:
                harness = f"{code}\nprint({call})"
                res = run_code_sandboxed(harness, "", timeout=2)
                if not (res["status"] == "PASS" and res["stdout"].strip() == exp):
                    all_case_pass = False
                    break
            if all_case_pass:
                total_passed += 1
                if total_passed <= 5:
                    details.append((idx, tests[0], code[:80]))

    print(f"Total rows in targeted batch: {len(df)}")
    print(f"Rows with extracted function + tests: {total_with_tests}")
    print(f"STRICT SANDBOX EXECUTION PASSES: {total_passed} ({total_passed/len(df)*100:.1f}%)")
    print("\nSample passed rows:")
    for idx, tc, c in details:
        print(f"  Row {idx}: Test={tc} | Code={c}...")

if __name__ == '__main__':
    run()
