"""Audit final_v3 / targeted_r2_300 and rebuild final_v4.jsonl + train_r2_sft_final.jsonl."""

import sys
import json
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
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_900 import extract_tcs_robust, extract_func_defs


def strict_verify_targeted_300():
    raw_path = config.DATA_DIR / "targeted_r2_300_raw.csv"
    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    strict_passed = []
    fail_cats = Counter()

    for idx in range(len(df)):
        prompt = str(df.iloc[idx][p_col]).strip()
        resp = str(df.iloc[idx][r_col]).strip()

        valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
        tcs = extract_tcs_robust(resp)

        if not valid_c:
            fail_cats["Contract Error"] += 1
            continue
        if len(tcs) < 2:
            fail_cats["Missing Test Cases (<2 JSON)"] += 1
            continue

        # Path A: execute script directly with stdin
        res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
        if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
            strict_passed.append((idx + 1, "path_a", prompt, resp, code_c, tcs))
            continue

        # Path B: invoke named function via test harness
        func_names, clean_code = extract_func_defs(code_c)
        if func_names:
            main_func = func_names[0]
            res_b = []
            for tc in tcs:
                inp = tc["input"]
                if inp.startswith(main_func + "(") or "print(" in inp or "=" in inp:
                    harness = f"{clean_code}\n{inp}" if "print(" in inp else f"{clean_code}\nprint({inp})"
                else:
                    harness = f"{clean_code}\nprint({main_func}({inp}))"
                res_b.append(run_code_sandboxed(code=harness, test_input="", timeout=3, language="python"))
            if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_b, tcs)):
                strict_passed.append((idx + 1, "path_b", prompt, resp, code_c, tcs))
                continue
            fail_cats["Execution / Output Mismatch"] += 1
        else:
            fail_cats["Script Style (No Function Def)"] += 1

    return len(df), strict_passed, fail_cats


def scan_meta_and_quality_247():
    v4_old = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
    t300 = [r for r in v4_old if r.get("source") == "targeted_r2_300"]

    meta_prompts = [r["row_idx"] for r in t300 if "adopt the persona" in r["prompt"].lower() or "create a prompt" in r["prompt"].lower() or "**the prompt:**" in r["response"].lower()]
    try_except_bugs = [r["row_idx"] for r in t300 if "except " in r["code"] and ("# bug" in r["code"].lower() or "error occurred" in r["code"].lower())]
    dart_or_js = [r["row_idx"] for r in t300 if "```dart" in r["response"].lower() or "chrome.storage" in r["prompt"].lower() or "flutter" in r["prompt"].lower()]

    print(f"\nAdditional Quality Scan of the 247 weak-pass rows:")
    print(f"  - Leaked meta-prompts ('Adopt the persona' / 'create a prompt'): {len(meta_prompts)} rows -> {meta_prompts[:10]}")
    print(f"  - Swallowed own IndexError/bug inside try/except: {len(try_except_bugs)} rows -> {try_except_bugs[:10]}")
    print(f"  - Non-Python/Flutter/JS/Dart contamination: {len(dart_or_js)} rows -> {dart_or_js[:10]}")


def audit_v3_and_rebuild():
    total_raw, strict_passed, fail_cats = strict_verify_targeted_300()
    print(f"STRICT RE-VERIFICATION OF 300 RAW ROWS (dataset 0baae1ea):")
    print(f"  Total Tested:      {total_raw}")
    print(f"  Strict Verified:   {len(strict_passed)}")
    print(f"  Strict Failures:   {total_raw - len(strict_passed)} -> {dict(fail_cats)}")

    scan_meta_and_quality_247()

    v3_path = config.DATA_DIR / "final_v3.jsonl"
    r1_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    v3_rows = [json.loads(l) for l in open(v3_path, encoding="utf-8") if l.strip()]
    r1_rows = [json.loads(l) for l in open(r1_path, encoding="utf-8") if l.strip()]

    v3_debug = [r for r in v3_rows if r.get("row_type") == "debug"]
    v3_has_fc = sum(1 for r in v3_debug if extract_and_validate_fixed_code(r.get("response") or r.get("completion", ""))[0])
    v3_has_tcs = sum(1 for r in v3_debug if len(extract_tcs_robust(r.get("response") or r.get("completion", ""))) >= 2)
    print(f"\nSanity Check on final_v3.jsonl ({len(v3_rows)} rows, {len(v3_debug)} debug):")
    print(f"  - Debug rows with valid # FIXED_CODE block: {v3_has_fc}/{len(v3_debug)}")
    print(f"  - Debug rows with >=2 JSON test cases:      {v3_has_tcs}/{len(v3_debug)}")

    def text_of(r):
        return (r.get("prompt", "") + " " + (r.get("response") or r.get("completion") or "")).strip()

    r1_ids = {r.get("id") for r in r1_rows}
    new_vs_r1 = [r for r in v3_rows if r.get("id") not in r1_ids]
    print(f"\nDedup Audit against original 1,032 R1 rows:")
    print(f"  Original R1 rows retained in final_v3: {len(v3_rows) - len(new_vs_r1)} / {len(r1_rows)}")
    print(f"  Non-R1 rows in final_v3 (verified_r2): {len(new_vs_r1)}")
    print(f"  New strict-verified 0baae1ea rows:     {len(strict_passed)}")

    vec = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    r1_texts = [text_of(r) for r in r1_rows]
    new_texts = [text_of(r) for r in new_vs_r1]
    mat = vec.fit_transform(r1_texts + new_texts)
    sim = cosine_similarity(mat[len(r1_texts):], mat[:len(r1_texts)])
    max_sims = np.max(sim, axis=1)
    dups_95 = int(sum(max_sims >= 0.95))
    dups_90 = int(sum(max_sims >= 0.90))
    print(f"  Near-duplicates vs 1,032 R1 rows (cosine >= 0.95): {dups_95}")
    print(f"  Near-duplicates vs 1,032 R1 rows (cosine >= 0.90): {dups_90}")
    print(f"  Max cosine similarity observed vs 1,032 R1 rows:   {float(np.max(max_sims)):.4f}")

    final_v4 = v3_rows
    v4_texts = [text_of(r) for r in final_v4]
    vec_v4 = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    mat_v4 = vec_v4.fit_transform(v4_texts)
    sim_v4 = cosine_similarity(mat_v4, mat_v4)
    np.fill_diagonal(sim_v4, 0.0)
    int_95 = int(sum(np.max(sim_v4, axis=1) >= 0.95))
    int_90 = int(sum(np.max(sim_v4, axis=1) >= 0.90))
    print(f"  Internal near-dups inside rebuilt final_v4 (>=0.95): {int_95} rows")
    print(f"  Internal near-dups inside rebuilt final_v4 (>=0.90): {int_90} rows")

    v4_path = config.DATA_DIR / "final_v4.jsonl"
    sft_path = config.DATA_DIR / "train_r2_sft_final.jsonl"

    with open(v4_path, "w", encoding="utf-8") as f:
        for r in final_v4:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sft_rows = []
    for r in final_v4:
        p = r.get("prompt", "").strip()
        c = (r.get("response") or r.get("completion") or "").strip()
        if p and c:
            sft_rows.append({"prompt": p, "completion": c})

    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rt_counts = Counter(r.get("row_type") for r in final_v4)
    cat_counts = Counter(str(r.get("bug_category")) for r in final_v4)
    src_counts = Counter(r.get("source") for r in final_v4)

    print("REBUILT STRICT DATASET COMPOSITION (final_v4.jsonl & train_r2_sft_final.jsonl):")
    print(f"  Total Rows:          {len(final_v4)} (SFT pairs: {len(sft_rows)})")
    print(f"  Row Types:           {dict(rt_counts)}")
    print(f"  Sources:             {dict(src_counts)}")
    print(f"  Bug Categories:      {dict(cat_counts)}")
    print(f"  logic_error count:   {cat_counts.get('logic_error', 0)}")
    print(f"  string_manip count:  {cat_counts.get('string_manipulation', 0)}")


if __name__ == "__main__":
    audit_v3_and_rebuild()
