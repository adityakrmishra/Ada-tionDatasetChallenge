"""Stage 7: Dual-Path Sandbox Verification for Targeted Round 2 Data."""

import sys
import json
from pathlib import Path
from collections import Counter
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import log_run
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_pilot_v2 import extract_func_defs, extract_tcs_robust


def run_verify_r2():
    raw_path = config.DATA_DIR / "generated_r2_300_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        return

    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    print(f"\nLoaded {len(df)} raw Round 2 rows from {raw_path}")
    print("\nExecuting Dual-Path Sandbox Verification...")

    pass_a_rows = []
    pass_b_rows = []
    failures = []

    for idx in range(len(df)):
        prompt = str(df.iloc[idx][p_col]).strip()
        resp = str(df.iloc[idx][r_col]).strip()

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

        # Path A: execute script directly with stdin
        res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
        if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
            pass_a_rows.append({
                "id": f"r2_targeted_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                "row_idx": idx + 1,
                "invocation_path": "path_a",
                "prompt": prompt,
                "completion": resp,
                "response": resp,
                "row_type": "debug",
                "source": "targeted_r2",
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
                    "id": f"r2_targeted_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                    "row_idx": idx + 1,
                    "invocation_path": "path_b",
                    "prompt": prompt,
                    "completion": resp,
                    "response": resp,
                    "row_type": "debug",
                    "source": "targeted_r2",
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

    print("STAGE 7: ROUND 2 BATCH VERIFICATION RESULTS:")
    print(f"  Total Candidates Tested:        {total_candidates}")
    print(f"  Passed via Path A (as-is):      {len(pass_a_rows)} ({len(pass_a_rows)/total_candidates*100:.2f}%)")
    print(f"  Passed via Path B (harness):    {len(pass_b_rows)} ({len(pass_b_rows)/total_candidates*100:.2f}%)")
    print(f"  TOTAL STRICT VERIFIED PASSES:   {total_passed} ({total_passed/total_candidates*100:.2f}%)")
    print(f"  Failed Both Paths:              {len(failures)} ({len(failures)/total_candidates*100:.2f}%)")

    print("SEMANTIC DEDUPLICATION AGAINST EXISTING 1,032 TRAINING ROWS:")

    with open(config.DATA_DIR / "train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
        existing_sft = [json.loads(line) for line in f if line.strip()]

    prior_texts = [r["prompt"] + " " + r.get("response", r.get("completion", "")) for r in existing_sft]
    new_texts = [r["prompt"] + " " + r["response"] for r in all_new_verified]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_texts = prior_texts + new_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    prior_vecs = tfidf_matrix[:len(prior_texts)]
    new_vecs = tfidf_matrix[len(prior_texts):]
    sim_matrix = cosine_similarity(new_vecs, prior_vecs)

    unique_r2_rows = []
    dropped_dupes = 0
    for idx, r in enumerate(all_new_verified):
        max_sim = max(sim_matrix[idx]) if len(prior_texts) > 0 else 0.0
        if max_sim >= 0.90:
            dropped_dupes += 1
        else:
            unique_r2_rows.append(r)

    print(f"  Semantic Duplicates Dropped:    {dropped_dupes}")
    print(f"  Unique Verified Round 2 Rows:   {len(unique_r2_rows)}")
    print(f"  True Empirical Unique Yield:    {len(unique_r2_rows)/total_candidates*100:.2f}%")

    out_r2_path = config.DATA_DIR / "verified_r2.jsonl"
    with open(out_r2_path, "w", encoding="utf-8") as f:
        for r in unique_r2_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved verified Round 2 data -> {out_r2_path}")

    log_run(
        stage="stage7_verify_r2",
        params={"tested": total_candidates, "passed": total_passed, "unique": len(unique_r2_rows)},
        result={"unique_passes": len(unique_r2_rows), "yield_rate": len(unique_r2_rows)/total_candidates},
        cost=0.0,
    )

    return total_passed, len(unique_r2_rows)


if __name__ == "__main__":
    run_verify_r2()
