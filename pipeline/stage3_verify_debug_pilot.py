"""Step 3 & 4: Verify Debug Pilot & Dedup Against Existing Debug Rows."""

import sys
import json
from pathlib import Path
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
from pipeline.stage3_verify_prefpairs import extract_test_cases_from_text
from pipeline.stage2_invent_debug_pilot import DEBUG_PILOT_SPEC


def run_verification():
    raw_path = config.DATA_DIR / "debug_pilot_150_raw.csv"
    if not raw_path.exists():
        print(f"Error: {raw_path} not found. Run stage2_invent_debug_pilot.py --execute first.")
        return

    df = pd.read_csv(raw_path)
    print(f"\nLoaded {len(df)} raw pilot rows from {raw_path}")

    prompt_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    resp_col = "completion" if "completion" in df.columns else ("response" if "response" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1]))

    verified_pass_rows = []
    discarded_contract = 0
    discarded_test_cases = 0
    discarded_exec_fail = 0

    print("\nExecuting isolated Python 3 sandbox verification on all 150 pilot rows...")

    for idx, row in df.iterrows():
        p = str(row[prompt_col]).strip()
        resp = str(row[resp_col]).strip()

        valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
        if not valid_c:
            discarded_contract += 1
            continue

        test_cases = extract_test_cases_from_text(resp) or extract_test_cases_from_text(p)
        if not test_cases or len(test_cases) < 2:
            discarded_test_cases += 1
            continue

        results = [
            run_code_sandboxed(code=code_c, test_input=str(tc.get("input", "")), timeout=3, language="python")
            for tc in test_cases
        ]

        passes = all(
            res["status"] == "PASS" and res["stdout"].strip() == str(tc.get("expected_output", "")).strip()
            for res, tc in zip(results, test_cases)
        )

        if passes:
            verified_pass_rows.append({
                "id": f"pilot_dbg_{len(verified_pass_rows)+1:04d}",
                "prompt": p,
                "response": resp,
                "row_type": "debug",
                "bug_category": "focused_pilot_debug",
                "source": "debug_pilot_150",
                "round": 1,
                "test_cases": test_cases,
                "fixed_code": code_c,
            })
        else:
            discarded_exec_fail += 1

    total_tested = len(df)
    pass_count = len(verified_pass_rows)
    pass_rate = pass_count / total_tested * 100

    print("STEP 3: PILOT VERIFICATION RESULTS (RAW EMPIRICAL YIELD):")
    print(f"  Total Candidates Tested:    {total_tested}")
    print(f"  Verified PASS (Strict):     {pass_count} ({pass_rate:.2f}%)")
    print(f"  Discarded (Contract Err):   {discarded_contract}")
    print(f"  Discarded (< 2 Test Cases): {discarded_test_cases}")
    print(f"  Discarded (Execution Fail): {discarded_exec_fail}")

    print("\nStep 4: Checking semantic dedup against existing 134 genuine debug rows...")
    with open(config.DATA_DIR / "train_r1_sft_verified.jsonl", "r", encoding="utf-8") as f:
        all_sft = [json.loads(line) for line in f if line.strip()]

    existing_debug = [
        r for r in all_sft 
        if r.get("row_type") == "debug" and r.get("source") not in ["augmentation_r1", "augmentation_r1_batch2", "augmentation_r1_batch3"]
    ]
    print(f"  Existing Genuine Debug Rows: {len(existing_debug)}")

    existing_texts = [r["prompt"] + " " + r.get("response", r.get("explanation_hinglish", "")) for r in existing_debug]
    pilot_texts = [r["prompt"] + " " + r["response"] for r in verified_pass_rows]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_texts = existing_texts + pilot_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    existing_vecs = tfidf_matrix[:len(existing_texts)]
    pilot_vecs = tfidf_matrix[len(existing_texts):]
    sim_matrix = cosine_similarity(pilot_vecs, existing_vecs)

    unique_pilot_rows = []
    dropped_dupes = 0
    for idx, r in enumerate(verified_pass_rows):
        max_sim = max(sim_matrix[idx]) if len(existing_texts) > 0 else 0.0
        if max_sim >= 0.95:
            dropped_dupes += 1
        else:
            unique_pilot_rows.append(r)

    print(f"  Semantic Duplicates Dropped: {dropped_dupes}")
    print(f"  Unique Verified Pilot Rows:  {len(unique_pilot_rows)}")

    out_pilot_path = config.DATA_DIR / "debug_pilot_150_verified.jsonl"
    with open(out_pilot_path, "w", encoding="utf-8") as f:
        for r in unique_pilot_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved verified pilot rows -> {out_pilot_path}")

    current_debug_total = len(existing_debug) + len(unique_pilot_rows)
    target_debug_total = 550
    shortfall = max(0, target_debug_total - current_debug_total)

    unique_pass_rate = len(unique_pilot_rows) / total_tested
    estimated_needed_rows = int(np.ceil(shortfall / max(unique_pass_rate, 0.05))) if shortfall > 0 else 0
    recommended_invent_rows = int(np.ceil(estimated_needed_rows / 50.0) * 50)

    print("STEP 5: RECALCULATED FULL CALL SIZE FROM REAL EMPIRICAL DATA:")
    print(f"  Existing Genuine Debug Rows: {len(existing_debug)}")
    print(f"  Pilot Unique Verified Rows:  {len(unique_pilot_rows)}")
    print(f"  Current Debug Subtotal:      {current_debug_total} rows")
    print(f"  Target Debug Rows:           {target_debug_total} rows (~55% of final 1,000)")
    print(f"  Remaining Debug Shortfall:   {shortfall} rows")
    print(f"  Empirical Unique Pass Rate:  {unique_pass_rate*100:.2f}%")
    print(f"  Recalculated Invent Target:  {recommended_invent_rows} rows")

    client = get_adaption_client()
    if recommended_invent_rows > 0:
        print(f"\nRequesting official cost estimate for {recommended_invent_rows} full-batch rows...")
        resp = client.datasets.invent(
            name=f"CodeSaathi Focused Debug Full ({recommended_invent_rows} rows)",
            dataset_prompt=DEBUG_PILOT_SPEC.strip(),
            training_type="instruction_dataset",
            rows=recommended_invent_rows,
            estimate=True,
        )
        est_credits = getattr(resp, "estimated_credits_consumed", None) or getattr(resp, "estimated_credits", None)
        avail_credits = getattr(resp, "available_credits", None)
        print(f"  Official Cost Estimate:      {est_credits} credits (~${float(est_credits or 0)/20:.2f} USD)")
        print(f"  Available Credits:           {avail_credits} credits")
        print("\nSTOPPED: Waiting for explicit approval before triggering the full batch.")
    else:
        print("\nTarget already reached! No additional batch needed.")

    log_run(
        stage="stage3_verify_debug_pilot",
        params={"tested": total_tested, "passed": pass_count, "unique": len(unique_pilot_rows)},
        result={"unique_pass_rate": unique_pass_rate, "recommended_next_rows": recommended_invent_rows},
        cost=0.0,
    )

    return pass_count, len(unique_pilot_rows), unique_pass_rate, recommended_invent_rows


if __name__ == "__main__":
    run_verification()
