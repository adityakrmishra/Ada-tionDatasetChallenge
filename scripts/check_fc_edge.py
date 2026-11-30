import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from verifier.run_verifier import extract_and_validate_fixed_code
from verifier.sandbox import run_code_sandboxed

df = pd.read_csv("data/targeted_r2_300_raw.csv")
for i in range(len(df)):
    p = str(df.iloc[i][df.columns[0]])
    r = str(df.iloc[i][df.columns[1]])
    ok, code, _ = extract_and_validate_fixed_code(r)
    if ok and (i in [12, 20, 21] or "print(f" in code):
        res = run_code_sandboxed(code, "", timeout=2)
        print(f"=== ROW {i+1} | stdout={res['stdout'].strip()!r} | stderr={res['stderr'].strip()!r} ===")
        print("PROMPT:", p[:250])
        print("CODE:\n" + code[:450])
