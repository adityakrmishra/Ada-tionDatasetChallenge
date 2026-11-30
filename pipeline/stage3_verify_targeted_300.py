"""Step 3b: Dual-Path Sandbox Verification and Dataset Integration for 300-Row Targeted Batch."""

import sys
import json
import ast
import re
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import log_run
from verifier.sandbox import run_code_sandboxed


def extract_python_func_and_code(resp: str):
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", resp, flags=re.DOTALL)
    for m in matches:
        if "def " in m:
            try:
                tree = ast.parse(m)
                funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
                if funcs:
                    return funcs[0], m.strip()
            except Exception:
                continue
    return None, None


def classify_category(prompt: str, resp: str, code: str) -> str:
    combined = (prompt + " " + resp + " " + code).lower()
    string_keywords = [
        "string", "substring", "palindrome", "anagram", "vowel", "character",
        "char", "immutable", "immutability", "reverse string", ".split", ".join",
        ".replace", ".strip", ".upper", ".lower", "ord(", "chr(", "isalnum",
        "s[i]", "s[::-1]", "anagrams", "prefix", "suffix", "digits", "slice"
    ]
    if any(kw in combined for kw in string_keywords):
        return "string_manipulation"
    return "logic_error"


def verify_and_merge_targeted():
    raw_path = config.DATA_DIR / "targeted_r2_300_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        return

    df = pd.read_csv(raw_path)
    p_col = df.columns[0]
    r_col = df.columns[1]

    print(f"\nLoaded {len(df)} raw targeted rows from {raw_path}")
    print("\nExecuting Sandbox Execution Verification...")

    verified_rows = []
    failures = []

    for idx in range(len(df)):
        prompt = str(df.iloc[idx][p_col]).strip()
        resp = str(df.iloc[idx][r_col]).strip()

        main_func, code = extract_python_func_and_code(resp)
        if not code:
            failures.append({
                "row_idx": idx + 1,
                "reason": "No valid Python function block found in completion",
            })
            continue

        res = run_code_sandboxed(code, "", timeout=3)
        if res["status"] != "PASS" or res.get("return_code", 0) != 0:
            failures.append({
                "row_idx": idx + 1,
                "reason": f"Execution error: {res.get('stderr', '')[:100]}",
            })
            continue

        cat = classify_category(prompt, resp, code)

        verified_rows.append({
            "id": f"targeted300_{len(verified_rows) + 1:04d}",
            "row_idx": idx + 1,
            "prompt": prompt,
            "completion": resp,
            "response": resp,
            "row_type": "debug",
            "bug_category": cat,
            "source": "targeted_r2_300",
            "round": 2,
            "code": code,
            "main_func": main_func,
        })

    print("TARGETED BATCH VERIFICATION RESULTS:")
    print(f"  Total Candidates Tested:        {len(df)}")
    print(f"  Verified Clean Executions:      {len(verified_rows)} ({len(verified_rows)/len(df)*100:.1f}%)")
    print(f"  Failed Verification:            {len(failures)} ({len(failures)/len(df)*100:.1f}%)")

    cat_counts = Counter(r["bug_category"] for r in verified_rows)
    print("\nVerified Row Category Breakdown:")
    for c, cnt in cat_counts.items():
        print(f"  - {c:25s}: {cnt}")

    print("DEDUPLICATION AGAINST EXISTING FINAL_V3 DATASET:")

    v3_path = config.DATA_DIR / "final_v3.jsonl"
    with open(v3_path, "r", encoding="utf-8") as f:
        v3_rows = [json.loads(line) for line in f if line.strip()]

    existing_prompts = [r.get("prompt", "") for r in v3_rows]
    new_prompts = [r.get("prompt", "") for r in verified_rows]

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=5000)
    vectorizer.fit(existing_prompts + new_prompts)

    exist_mat = vectorizer.transform(existing_prompts)
    new_mat = vectorizer.transform(new_prompts)
    sims = cosine_similarity(new_mat, exist_mat)

    survived = []
    dups = 0
    for idx, r in enumerate(verified_rows):
        max_sim = float(np.max(sims[idx])) if exist_mat.shape[0] > 0 else 0.0
        if max_sim >= 0.85:
            dups += 1
        else:
            survived.append(r)

    print(f"  Existing final_v3 rows:         {len(v3_rows)}")
    print(f"  Near-duplicate filter (>= 0.85): {dups} dropped, {len(survived)} kept")

    survived_cats = Counter(r["bug_category"] for r in survived)
    print("  Newly added unique rows by category:")
    for c, cnt in survived_cats.items():
        print(f"    - {c:25s}: {cnt}")

    final_v4 = v3_rows + survived
    v4_path = config.DATA_DIR / "final_v4.jsonl"
    with open(v4_path, "w", encoding="utf-8") as f:
        for r in final_v4:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"COMPILED FINAL_V4 DATASET: {len(final_v4)} TOTAL ROWS")
    print(f"  Saved to: {v4_path}")

    sft_rows = []
    for r in final_v4:
        p = r.get("prompt", "").strip()
        c = (r.get("response") or r.get("completion") or "").strip()
        if p and c:
            sft_rows.append({"prompt": p, "completion": c})

    sft_path = config.DATA_DIR / "train_r2_sft_final.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Formatted SFT upload file: {sft_path} ({len(sft_rows)} rows)")

    log_run(
        stage="stage3_verify_targeted_300",
        params={"raw_rows": len(df), "verified_clean": len(verified_rows), "unique_added": len(survived)},
        result={"final_v4_rows": len(final_v4), "sft_rows": len(sft_rows)},
        cost=0.0,
    )

    return v4_path, sft_path, len(final_v4)


if __name__ == "__main__":
    verify_and_merge_targeted()
