"""Strict Dual-Path Verification & Deduplication for Logic+String 300-Row Batch."""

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
from verifier.run_verifier import extract_and_validate_fixed_code


def normalize_tc(d: dict) -> dict | None:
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


def extract_tcs_robust(text: str) -> list[dict]:
    if not text:
        return []
    matches = re.findall(r"```([a-zA-Z0-9_-]*)\s*\n(.*?)```", text, flags=re.DOTALL)
    for tag, body in matches:
        if tag.lower() in ("json", "") or "[" in body:
            lines = [l for l in body.splitlines() if not l.strip().startswith("#")]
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


def extract_func_defs(code: str):
    try:
        tree = ast.parse(code)
    except Exception:
        return None, None
    func_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    def_nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom, ast.ClassDef, ast.Assign))]
    clean_code = ast.unparse(def_nodes)
    return func_names, clean_code


def classify_logic_vs_string(prompt: str, resp: str, code: str) -> str:
    """Heuristic split between string_manipulation and logic_error categories."""
    text = (prompt + "\n" + code).lower()
    string_signals = [
        "string", "substring", "palindrome", "anagram", "vowel", "character",
        "immutable", "immutability", "slicing", "slice", ".split", ".join",
        ".replace", ".strip", ".upper", ".lower", "ord(", "chr(", "isalnum",
        "isalpha", "isdigit", "s[::-1]", "s[i]", "prefix", "suffix", "ascii",
    ]
    if any(sig in text for sig in string_signals):
        return "string_manipulation"
    return "logic_error"


def has_hinglish(text: str) -> bool:
    hinglish_words = [
        "dekho", "hai", "karo", "hota", "yeh", "karein", "kaise",
        "samjho", "bhai", "arre", "yaar", "tumhara", "mera", "kyunki",
        "chalo", "matlab", "samajh", "apna", "tera", "uska", "karna",
    ]
    low = text.lower()
    return any(w in low for w in hinglish_words)


def run_strict_verify_and_dedup():
    raw_path = config.DATA_DIR / "debug_logic_string_300_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        return

    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    print(f"\nLoaded {len(df)} raw rows from {raw_path}")
    print("\nExecuting Strict Dual-Path Sandbox Verification (exact 900-batch logic)...")

    pass_a_rows = []
    pass_b_rows = []
    failures = []
    non_hinglish_count = 0

    for idx in range(len(df)):
        prompt = str(df.iloc[idx][p_col]).strip()
        resp = str(df.iloc[idx][r_col]).strip()

        if not has_hinglish(resp):
            non_hinglish_count += 1

        valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
        tcs = extract_tcs_robust(resp)

        if not valid_c:
            failures.append({
                "row_idx": idx + 1,
                "category": "Contract Error",
                "reason": err_c,
                "prompt": prompt,
            })
            continue

        if len(tcs) < 2:
            failures.append({
                "row_idx": idx + 1,
                "category": "Missing Test Cases",
                "reason": f"Only {len(tcs)} test cases extracted",
                "prompt": prompt,
            })
            continue

        cat = classify_logic_vs_string(prompt, resp, code_c)

        # Path A: execute script directly with stdin
        res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
        if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
            pass_a_rows.append({
                "id": f"logic_str_300_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                "row_idx": idx + 1,
                "invocation_path": "path_a",
                "prompt": prompt,
                "response": resp,
                "completion": resp,
                "row_type": "debug",
                "bug_category": cat,
                "source": "debug_logic_string_300",
                "round": 2,
                "code": code_c,
                "test_cases": tcs,
            })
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

                r = run_code_sandboxed(code=harness, test_input="", timeout=3, language="python")
                res_b.append(r)

            if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_b, tcs)):
                pass_b_rows.append({
                    "id": f"logic_str_300_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                    "row_idx": idx + 1,
                    "invocation_path": "path_b",
                    "prompt": prompt,
                    "response": resp,
                    "completion": resp,
                    "row_type": "debug",
                    "bug_category": cat,
                    "source": "debug_logic_string_300",
                    "round": 2,
                    "code": code_c,
                    "test_cases": tcs,
                })
            else:
                mismatches = [(r, tc) for r, tc in zip(res_b, tcs) if not (r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"])]
                r_fail, tc_fail = mismatches[0]
                fail_detail = f"Expected: {tc_fail['expected_output']!r}, Got: {r_fail['stdout'].strip()!r}"
                failures.append({
                    "row_idx": idx + 1,
                    "category": "Execution / Output Mismatch",
                    "reason": fail_detail,
                    "prompt": prompt,
                })
        else:
            failures.append({
                "row_idx": idx + 1,
                "category": "Script Style (No Function Def)",
                "reason": "Script defines no top-level function",
                "prompt": prompt,
            })

    total_candidates = len(df)
    total_passed = len(pass_a_rows) + len(pass_b_rows)
    all_new_verified = pass_a_rows + pass_b_rows

    print("LOGIC + STRING 300-ROW STRICT VERIFICATION RESULTS:")
    print(f"  Total Candidates Tested:        {total_candidates}")
    print(f"  Passed via Path A (as-is):      {len(pass_a_rows)} ({len(pass_a_rows)/total_candidates*100:.2f}%)")
    print(f"  Passed via Path B (harness):    {len(pass_b_rows)} ({len(pass_b_rows)/total_candidates*100:.2f}%)")
    print(f"  TOTAL STRICT VERIFIED PASSES:   {total_passed} ({total_passed/total_candidates*100:.2f}%)")
    print(f"  Failed Both Paths:              {len(failures)} ({len(failures)/total_candidates*100:.2f}%)")
    print(f"  Non-Hinglish Completions (all): {non_hinglish_count}/{total_candidates}")
    fail_cat_counts = Counter(f["category"] for f in failures)
    print("\nFailure Breakdown:")
    for fc, fcnt in fail_cat_counts.most_common():
        print(f"  - {fc:<32}: {fcnt}")

    if not all_new_verified:
        print("\n0 rows passed strict verification. Stopping before deduplication.")
        log_run(
            stage="stage3_verify_logic_string",
            params={"tested": total_candidates, "passed": 0},
            result={"unique_new": 0, "failures": dict(fail_cat_counts), "non_hinglish": non_hinglish_count},
            cost=0.0,
        )
        return 0, Counter()

    print("SEMANTIC DEDUPLICATION VS 1,032 R1 ROWS + 112 EXISTING R2 ROWS:")

    with open(config.DATA_DIR / "train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
        r1_rows = [json.loads(line) for line in f if line.strip()]
    with open(config.DATA_DIR / "final_v3.jsonl", "r", encoding="utf-8") as f:
        v3_rows = [json.loads(line) for line in f if line.strip()]
    r2_in_v3 = [r for r in v3_rows if r.get("source") == "targeted_r2"]

    all_prior = r1_rows + r2_in_v3
    print(f"  Original R1 Rows:               {len(r1_rows)}")
    print(f"  Existing R2 Rows in final_v3:   {len(r2_in_v3)}")
    print(f"  Total Prior Reference Rows:     {len(all_prior)}")

    def row_text(r):
        return (r.get("prompt", "") + " " + (r.get("response") or r.get("completion") or "")).strip()

    prior_texts = [row_text(r) for r in all_prior]
    new_texts = [row_text(r) for r in all_new_verified]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(prior_texts + new_texts)

    prior_vecs = tfidf_matrix[:len(prior_texts)]
    new_vecs = tfidf_matrix[len(prior_texts):]
    sim_vs_prior = cosine_similarity(new_vecs, prior_vecs)
    sim_internal = cosine_similarity(new_vecs, new_vecs)

    max_vs_prior = np.max(sim_vs_prior, axis=1)
    dups_prior_95 = int(sum(max_vs_prior >= 0.95))
    dups_prior_90 = int(sum(max_vs_prior >= 0.90))

    # Match 0.90 dedup threshold from stage3_verify_debug_900.py
    unique_new_rows = []
    kept_indices = []
    dropped_prior_90 = 0
    dropped_internal_90 = 0

    for idx, r in enumerate(all_new_verified):
        if max_vs_prior[idx] >= 0.90:
            dropped_prior_90 += 1
            continue
        if any(sim_internal[idx, k] >= 0.90 for k in kept_indices):
            dropped_internal_90 += 1
            continue
        kept_indices.append(idx)
        unique_new_rows.append(r)

    unique_cats = Counter(r["bug_category"] for r in unique_new_rows)
    non_hinglish_survivors = sum(1 for r in unique_new_rows if not has_hinglish(r["response"]))

    print(f"  Near-Dups vs Prior (>= 0.95):   {dups_prior_95}")
    print(f"  Near-Dups vs Prior (>= 0.90):   {dropped_prior_90}")
    print(f"  Internal Near-Dups (>= 0.90):   {dropped_internal_90}")
    print(f"  TRUE UNIQUE VERIFIED YIELD:     {len(unique_new_rows)} ({len(unique_new_rows)/total_candidates*100:.2f}%)")
    print(f"    - logic_error:                {unique_cats.get('logic_error', 0)}")
    print(f"    - string_manipulation:        {unique_cats.get('string_manipulation', 0)}")
    print(f"  Non-Hinglish Among Survivors:   {non_hinglish_survivors}/{len(unique_new_rows)}")

    out_verified_path = config.DATA_DIR / "verified_logic_string_300.jsonl"
    with open(out_verified_path, "w", encoding="utf-8") as f:
        for r in unique_new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved strictly-verified unique survivors -> {out_verified_path}")

    log_run(
        stage="stage3_verify_logic_string",
        params={"tested": total_candidates, "passed": total_passed, "unique_new": len(unique_new_rows)},
        result={
            "pass_a": len(pass_a_rows),
            "pass_b": len(pass_b_rows),
            "unique_new": len(unique_new_rows),
            "logic_error": unique_cats.get("logic_error", 0),
            "string_manipulation": unique_cats.get("string_manipulation", 0),
            "failures": dict(fail_cat_counts),
        },
        cost=0.0,
    )

    return len(unique_new_rows), unique_cats


if __name__ == "__main__":
    run_strict_verify_and_dedup()
