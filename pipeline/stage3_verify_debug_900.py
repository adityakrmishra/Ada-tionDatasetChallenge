"""Step 3 & 4: Dual-Path Verification, Deduplication, and Dataset Merge for 900-Row Batch."""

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


def run_verify_and_merge():
    raw_path = config.DATA_DIR / "debug_full_900_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        return

    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    print(f"\nLoaded {len(df)} raw rows from {raw_path}")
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
                "id": f"batch900_dbg_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                "row_idx": idx + 1,
                "invocation_path": "path_a",
                "prompt": prompt,
                "response": resp,
                "row_type": "debug",
                "bug_category": "focused_900_debug",
                "source": "debug_full_900",
                "round": 1,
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
                    "id": f"batch900_dbg_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                    "row_idx": idx + 1,
                    "invocation_path": "path_b",
                    "prompt": prompt,
                    "response": resp,
                    "row_type": "debug",
                    "bug_category": "focused_900_debug",
                    "source": "debug_full_900",
                    "round": 1,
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

    print("900-ROW BATCH VERIFICATION RESULTS:")
    print(f"  Total Candidates Tested:        {total_candidates}")
    print(f"  Passed via Path A (as-is):      {len(pass_a_rows)} ({len(pass_a_rows)/total_candidates*100:.2f}%)")
    print(f"  Passed via Path B (harness):    {len(pass_b_rows)} ({len(pass_b_rows)/total_candidates*100:.2f}%)")
    print(f"  TOTAL STRICT VERIFIED PASSES:   {total_passed} ({total_passed/total_candidates*100:.2f}%)")
    print(f"  Failed Both Paths:              {len(failures)} ({len(failures)/total_candidates*100:.2f}%)")

    print("SEMANTIC DEDUPLICATION AGAINST ALL EXISTING DEBUG ROWS:")

    with open(config.DATA_DIR / "train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
        existing_sft = [json.loads(line) for line in f if line.strip()]

    existing_debug = [r for r in existing_sft if r.get("row_type") == "debug"]

    pilot_path = config.DATA_DIR / "debug_pilot_150_verified.jsonl"
    pilot_debug = []
    if pilot_path.exists():
        with open(pilot_path, "r", encoding="utf-8") as f:
            pilot_debug = [json.loads(line) for line in f if line.strip()]

    all_prior_debug = existing_debug + pilot_debug
    print(f"  Prior Baseline Debug Rows:      {len(existing_debug)}")
    print(f"  Prior Pilot Debug Rows:         {len(pilot_debug)}")
    print(f"  Total Prior Debug Rows:         {len(all_prior_debug)}")

    prior_texts = [r["prompt"] + " " + r.get("response", "") for r in all_prior_debug]
    new_texts = [r["prompt"] + " " + r["response"] for r in all_new_verified]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_texts = prior_texts + new_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    prior_vecs = tfidf_matrix[:len(prior_texts)]
    new_vecs = tfidf_matrix[len(prior_texts):]
    sim_matrix = cosine_similarity(new_vecs, prior_vecs)

    unique_new_rows = []
    dropped_dupes = 0
    for idx, r in enumerate(all_new_verified):
        max_sim = max(sim_matrix[idx]) if len(prior_texts) > 0 else 0.0
        if max_sim >= 0.90:
            dropped_dupes += 1
        else:
            unique_new_rows.append(r)

    print(f"  Semantic Duplicates Dropped:    {dropped_dupes}")
    print(f"  Unique Verified New Rows:       {len(unique_new_rows)}")
    print(f"  True Empirical Unique Yield:    {len(unique_new_rows)/total_candidates*100:.2f}%")

    print("STEP 4: FINAL DATASET COMPOSITION CONFIRMATION:")

    concept_rows = [r for r in existing_sft if r.get("row_type") == "concept"]
    guardrail_rows = [r for r in existing_sft if r.get("row_type") == "guardrail"]

    final_debug_rows = existing_debug + pilot_debug + unique_new_rows
    final_debug_count = len(final_debug_rows)
    concept_count = len(concept_rows)
    guardrail_count = len(guardrail_rows)
    grand_total = final_debug_count + concept_count + guardrail_count

    print(f"  Final Verified Debug Rows:      {final_debug_count}")
    print(f"  Verified Concept Mentoring Rows:{concept_count}")
    print(f"  Verified Guardrail Rows:        {guardrail_count}")
    print(f"  GRAND TOTAL TRAINING ROWS:      {grand_total}")
    print(f"  Platform Requirement (>= 1,000):{'PASSED' if grand_total >= 1000 else 'FAILED'}")

    final_dataset = final_debug_rows + concept_rows + guardrail_rows
    out_final_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    with open(out_final_path, "w", encoding="utf-8") as f:
        for r in final_dataset:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved complete verified dataset ({grand_total} rows) -> {out_final_path}")

    log_run(
        stage="stage3_verify_debug_900",
        params={"tested": total_candidates, "passed": total_passed, "unique_new": len(unique_new_rows)},
        result={"final_debug": final_debug_count, "concept": concept_count, "guardrail": guardrail_count, "grand_total": grand_total},
        cost=0.0,
    )

    return grand_total, final_debug_count, concept_count, guardrail_count


if __name__ == "__main__":
    run_verify_and_merge()
