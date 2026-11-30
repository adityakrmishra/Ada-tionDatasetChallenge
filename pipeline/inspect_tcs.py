import pandas as pd
import json
import re

df = pd.read_csv('data/generated_r1.csv')
print(f"Total rows in CSV: {len(df)}")

for idx in [0, 1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]:
    comp = str(df['enhanced_completion'].iloc[idx])
    prompt = str(df['enhanced_prompt'].iloc[idx])
    print(f"\n=== ROW {idx} ===")
    print("PROMPT:", prompt[:100].replace('\n', ' '))

    fenced = re.findall(r'```(?:json)?\s*\n(\[.*?\])\s*```', comp, flags=re.DOTALL)
    if fenced:
        print(f"  [Found Fenced JSON] ({len(fenced)} blocks)")
        try:
            parsed = json.loads(fenced[0])
            print(f"    -> Parsed {len(parsed)} test cases: {parsed[0] if parsed else '[]'}")
        except Exception as e:
            print(f"    -> JSON decode error: {e}")
            print(f"    -> Raw: {fenced[0][:150]}")
    else:
        raw = re.findall(r'(\[\s*\{.*?\"input\".*?\}\s*\])', comp, flags=re.DOTALL)
        if raw:
            print(f"  [Found Raw Bracket JSON] ({len(raw)} blocks)")
            try:
                parsed = json.loads(raw[0])
                print(f"    -> Parsed {len(parsed)} test cases: {parsed[0] if parsed else '[]'}")
            except Exception as e:
                print(f"    -> JSON decode error: {e}")
        else:
            print("  [No JSON Array found] Searching for headings or keywords:")
            for line in comp.splitlines():
                if any(w in line.lower() for w in ['test', 'input', 'expected', 'case']):
                    print("    Line:", line[:120])
