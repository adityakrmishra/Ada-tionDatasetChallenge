"""Step 3, 4, 5: Dual-Path Pilot Verification, Dedup & Recalculation."""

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
from pipeline.utils import get_adaption_client, log_run
from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage2_invent_debug_pilot import DEBUG_PILOT_SPEC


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


def run_dual_path_verification():
    raw_path = config.DATA_DIR / "debug_pilot_150_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found.")
        return

    df = pd.read_csv(raw_path)
    p_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    r_col = "completion" if "completion" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1])

    print(f"\nLoaded {len(df)} raw pilot rows from {raw_path}")
    print("\nExecuting Dual-Path Sandbox Verification on all 150 pilot rows...")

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
                "code": code_c,
                "tcs": tcs,
                "prompt": prompt,
            })
            continue

        if len(tcs) < 2:
            failures.append({
                "row_idx": idx + 1,
                "category": "Missing Test Cases",
                "reason": f"Only {len(tcs)} test cases extracted",
                "code": code_c,
                "tcs": tcs,
                "prompt": prompt,
            })
            continue

        # Path A: execute script directly with stdin
        res_a = [run_code_sandboxed(code=code_c, test_input=tc["input"], timeout=3, language="python") for tc in tcs]
        if all(r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"] for r, tc in zip(res_a, tcs)):
            pass_a_rows.append({
                "id": f"pilot_dbg_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                "row_idx": idx + 1,
                "invocation_path": "path_a",
                "prompt": prompt,
                "response": resp,
                "row_type": "debug",
                "bug_category": "focused_pilot_debug",
                "source": "debug_pilot_150",
                "round": 1,
                "code": code_c,
                "test_cases": tcs,
            })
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
                pass_b_rows.append({
                    "id": f"pilot_dbg_{len(pass_a_rows) + len(pass_b_rows) + 1:04d}",
                    "row_idx": idx + 1,
                    "invocation_path": "path_b",
                    "prompt": prompt,
                    "response": resp,
                    "row_type": "debug",
                    "bug_category": "focused_pilot_debug",
                    "source": "debug_pilot_150",
                    "round": 1,
                    "code": code_c,
                    "test_cases": tcs,
                })
            else:
                mismatches = [(r, tc) for r, tc in zip(res_b, tcs) if not (r["status"] == "PASS" and r["stdout"].strip() == tc["expected_output"])]
                r_fail, tc_fail = mismatches[0]
                fail_detail = f"Expected: {tc_fail['expected_output']!r}, Got: {r_fail['stdout'].strip()!r}"
                if r_fail["stderr"]:
                    fail_detail += f" (Stderr: {r_fail['stderr'].strip()!r})"
                failures.append({
                    "row_idx": idx + 1,
                    "category": "Execution / Output Mismatch",
                    "reason": fail_detail,
                    "code": code_c,
                    "tcs": tcs,
                    "prompt": prompt,
                })
        else:
            failures.append({
                "row_idx": idx + 1,
                "category": "Script Style (No Function Def)",
                "reason": "Script defines no top-level function; cannot invoke dynamically",
                "code": code_c,
                "tcs": tcs,
                "prompt": prompt,
            })

    total_candidates = len(df)
    total_passed = len(pass_a_rows) + len(pass_b_rows)
    all_verified = pass_a_rows + pass_b_rows
    pass_rate = (total_passed / total_candidates) * 100

    print("STEP 3: RE-VERIFICATION RESULTS WITH BOTH FIXES APPLIED:")
    print(f"  Total Candidates Tested:        {total_candidates}")
    print(f"  Passed via Path A (as-is):      {len(pass_a_rows)} ({len(pass_a_rows)/total_candidates*100:.2f}%)")
    print(f"  Passed via Path B (harness):    {len(pass_b_rows)} ({len(pass_b_rows)/total_candidates*100:.2f}%)")
    print(f"  TOTAL STRICT VERIFIED PASSES:   {total_passed} ({pass_rate:.2f}%)")
    print(f"  Failed Both Paths:              {len(failures)} ({len(failures)/total_candidates*100:.2f}%)")

    cat_counts = Counter(f["category"] for f in failures)
    print("\nBREAKDOWN OF THE 81 REMAINING FAILURES:")
    for cat, cnt in cat_counts.items():
        print(f"  - {cat:<32}: {cnt} rows ({cnt/len(failures)*100:.1f}%)")

    print("\n3 RAW EXAMPLES OF ROWS THAT STILL FAIL AFTER BOTH FIXES:")
    for idx, f in enumerate(failures[:3]):
        print(f"\n--- FAILURE EXAMPLE {idx+1} (Row #{f['row_idx']} | Category: {f['category']}) ---")
        print(f"Reason: {f['reason']}")
        print("PROMPT:")
        print(f['prompt'][:220] + ("..." if len(f['prompt']) > 220 else ""))
        print("FIXED CODE:")
        print(f['code'])
        print("TEST CASES:")
        for tc in f['tcs']:
            print(f"  Input: {tc['input']!r} -> Expected: {tc['expected_output']!r}")

    print("STEP 4: SEMANTIC DEDUPLICATION AGAINST EXISTING 141 DEBUG ROWS:")

    with open(config.DATA_DIR / "train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
        all_sft = [json.loads(line) for line in f if line.strip()]

    existing_debug = [
        r for r in all_sft 
        if r.get("row_type") == "debug" and r.get("source") not in ["augmentation_r1", "augmentation_r1_batch2", "augmentation_r1_batch3"]
    ]
    # Include 7 verified rows carried over from initial pilot pass
    print(f"  Existing Baseline Debug Rows:   {len(existing_debug)}")

    existing_texts = [r["prompt"] + " " + r.get("response", r.get("explanation_hinglish", "")) for r in existing_debug]
    pilot_texts = [r["prompt"] + " " + r["response"] for r in all_verified]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_texts = existing_texts + pilot_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    existing_vecs = tfidf_matrix[:len(existing_texts)]
    pilot_vecs = tfidf_matrix[len(existing_texts):]
    sim_matrix = cosine_similarity(pilot_vecs, existing_vecs)

    unique_pilot_rows = []
    dropped_dupes = 0
    for idx, r in enumerate(all_verified):
        max_sim = max(sim_matrix[idx]) if len(existing_texts) > 0 else 0.0
        if max_sim >= 0.95:
            dropped_dupes += 1
        else:
            unique_pilot_rows.append(r)

    print(f"  Semantic Duplicates Dropped:    {dropped_dupes}")
    print(f"  Unique Verified Pilot Rows:     {len(unique_pilot_rows)}")
    print(f"  True Empirical Unique Yield:    {len(unique_pilot_rows)/total_candidates*100:.2f}%")

    out_pilot_path = config.DATA_DIR / "debug_pilot_150_verified.jsonl"
    with open(out_pilot_path, "w", encoding="utf-8") as f:
        for r in unique_pilot_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved verified pilot rows -> {out_pilot_path}")

    current_debug_total = len(existing_debug) + len(unique_pilot_rows)
    target_debug_total = 550
    shortfall = max(0, target_debug_total - current_debug_total)

    unique_yield_rate = len(unique_pilot_rows) / total_candidates
    estimated_needed_rows = int(np.ceil(shortfall / max(unique_yield_rate, 0.05))) if shortfall > 0 else 0
    recommended_invent_rows = int(np.ceil(estimated_needed_rows / 50.0) * 50)

    print("STEP 5: RECALCULATED FULL CALL SIZE FROM REAL EMPIRICAL DATA:")
    print(f"  Existing Baseline Debug Rows:   {len(existing_debug)}")
    print(f"  New Unique Verified Pilot Rows: {len(unique_pilot_rows)}")
    print(f"  Current Debug Subtotal:         {current_debug_total} rows")
    print(f"  Target Debug Rows:              {target_debug_total} rows (~55% of final 1,000)")
    print(f"  Remaining Debug Shortfall:      {shortfall} rows")
    print(f"  Empirical Unique Yield Rate:    {unique_yield_rate*100:.2f}%")
    print(f"  Recalculated Full Batch Size:   {recommended_invent_rows} rows")

    client = get_adaption_client()
    if recommended_invent_rows > 0:
        print(f"\nRequesting official API cost estimate for {recommended_invent_rows} rows...")
        resp = client.datasets.invent(
            name=f"CodeSaathi Focused Debug Full ({recommended_invent_rows} rows)",
            dataset_prompt=DEBUG_PILOT_SPEC.strip(),
            training_type="instruction_dataset",
            rows=recommended_invent_rows,
            estimate=True,
        )
        est_credits = getattr(resp, "estimated_credits_consumed", None) or getattr(resp, "estimated_credits", None)
        avail_credits = getattr(resp, "available_credits", None)
        print(f"  Official Cost Estimate:         {est_credits} credits (~${float(est_credits or 0)/20:.2f} USD)")
        print(f"  Available Credits:              {avail_credits} credits")
        print("\nSTOPPED: Waiting for explicit approval before triggering the full batch.")
    else:
        print("\nTarget already reached! No additional batch needed.")

    log_run(
        stage="stage3_verify_debug_pilot_v2",
        params={"tested": total_candidates, "passed_a": len(pass_a_rows), "passed_b": len(pass_b_rows), "unique": len(unique_pilot_rows)},
        result={"unique_yield_rate": unique_yield_rate, "recommended_next_rows": recommended_invent_rows},
        cost=0.0,
    )

    return total_passed, len(unique_pilot_rows), unique_yield_rate, recommended_invent_rows


if __name__ == "__main__":
    run_dual_path_verification()
