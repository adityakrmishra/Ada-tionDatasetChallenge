import pandas as pd
import json
import re
import ast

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
        return {"input": str(inp), "expected_output": str(out)}
    return None

def extract_tcs(text):
    if not text:
        return []
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    for b in fenced:
        b_clean = b.strip()
        if "# TEST_CASES" in b_clean:
            b_clean = re.sub(r"#.*", "", b_clean).strip()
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

df = pd.read_csv("data/debug_pilot_150_raw.csv")
p_col = "prompt" if "prompt" in df.columns else df.columns[0]
r_col = "completion" if "completion" in df.columns else df.columns[1]

for idx in [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15]:
    resp = str(df.iloc[idx][r_col])
    tcs = extract_tcs(resp)
    print(f"Row {idx+1}:")
    for tc_idx, tc in enumerate(tcs[:2]):
        print(f"  TC {tc_idx+1}: input={repr(tc['input'][:75])} | expected={repr(tc['expected_output'][:50])}")
