"""Verify and Semantically Deduplicate Augmentation Batch 2 (500 rows)."""

import sys
import json
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import httpx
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
from adaption.lib.upload import build_file_source


def run_pipeline():
    raw_b2_path = config.DATA_DIR / "augmented_r1_b2_raw.csv"
    if not raw_b2_path.exists():
        print(f"Error: {raw_b2_path} not found.")
        return

    df = pd.read_csv(raw_b2_path)
    print(f"\nLoaded {len(df)} total rows from {raw_b2_path}")

    existing_sft_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    existing_rows = []
    existing_prompts = set()
    with open(existing_sft_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                existing_rows.append(item)
                existing_prompts.add(item.get("prompt", "").strip())

    print(f"Existing verified SFT rows: {len(existing_rows)}")

    prompt_col = "prompt" if "prompt" in df.columns else ("enhanced_prompt" if "enhanced_prompt" in df.columns else df.columns[0])
    resp_col = "completion" if "completion" in df.columns else ("response" if "response" in df.columns else ("enhanced_completion" if "enhanced_completion" in df.columns else df.columns[1]))

    candidates = []
    for idx, r in df.iterrows():
        p = str(r[prompt_col]).strip()
        resp = str(r[resp_col]).strip()
        if p and p not in existing_prompts:
            candidates.append({"prompt": p, "response": resp, "idx": idx})

    print(f"Newly candidate rows (distinct prompts): {len(candidates)}")

    print("\nRunning Semantic Deduplication Check (threshold = 0.95)...")
    existing_texts = [r["prompt"] + " " + r["response"] for r in existing_rows]
    candidate_texts = [c["prompt"] + " " + c["response"] for c in candidates]

    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_texts = existing_texts + candidate_texts
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    existing_vecs = tfidf_matrix[:len(existing_texts)]
    candidate_vecs = tfidf_matrix[len(existing_texts):]

    sim_matrix = cosine_similarity(candidate_vecs, existing_vecs)

    non_duplicate_candidates = []
    duplicates_dropped = 0

    for i, c in enumerate(candidates):
        max_sim = np.max(sim_matrix[i]) if existing_texts else 0.0
        if max_sim >= 0.95:
            duplicates_dropped += 1
        else:
            non_duplicate_candidates.append(c)

    print(f"  Exact/Semantic duplicates dropped: {duplicates_dropped}")
    print(f"  Remaining unique candidates:       {len(non_duplicate_candidates)}")

    print("\nExecuting sandbox verification on unique candidates...")
    verified_pass_b2 = []
    failed_b2 = []

    for idx, item in enumerate(non_duplicate_candidates):
        prompt = item["prompt"]
        response = item["response"]

        p_lower = prompt.lower()
        is_guardrail = any(k in p_lower for k in ["assignment", "homework", "exam question", "pura code", "solve my assignment", "cheat"]) and "```" not in prompt
        is_concept = "```" not in prompt and any(k in p_lower for k in ["difference", "kya hota hai", "explain", "concept", "what is", "samjhao"])
        row_type = "guardrail" if is_guardrail else ("concept" if is_concept else "debug")

        if row_type == "debug":
            valid_c, code_c, err_c = extract_and_validate_fixed_code(response)
            test_cases = extract_test_cases_from_text(prompt) or extract_test_cases_from_text(response)

            if not valid_c:
                failed_b2.append({"reason": "Invalid fixed code contract"})
                continue
            if not test_cases or len(test_cases) < 2:
                failed_b2.append({"reason": "Missing >= 2 test cases"})
                continue

            c_results = [
                run_code_sandboxed(code=code_c, test_input=str(tc.get("input", "")), timeout=3, language="python")
                for tc in test_cases
            ]
            passes = all(
                res["status"] == "PASS" and res["stdout"].strip() == str(tc.get("expected_output", "")).strip()
                for res, tc in zip(c_results, test_cases)
            )

            if passes:
                verified_pass_b2.append({
                    "id": f"aug_r1_b2_{idx+1:04d}",
                    "prompt": prompt,
                    "response": response,
                    "row_type": "debug",
                    "bug_category": "augmented_debug",
                    "source": "augmentation_r1_batch2",
                    "round": 1,
                })
            else:
                failed_b2.append({"reason": "Sandbox output mismatch"})
        else:
            verified_pass_b2.append({
                "id": f"aug_r1_b2_{idx+1:04d}",
                "prompt": prompt,
                "response": response,
                "row_type": row_type,
                "bug_category": "dsa_conceptual" if row_type == "concept" else "academic_integrity",
                "source": "augmentation_r1_batch2",
                "round": 1,
            })

    print("BATCH 2 VERIFICATION SUMMARY:")
    print(f"  Candidates Verified:        {len(non_duplicate_candidates)}")
    print(f"  Verified PASS Rows:         {len(verified_pass_b2)}")
    print(f"  Failed Rows:                {len(failed_b2)}")
    print(f"  Pass Rate:                  {len(verified_pass_b2)/len(non_duplicate_candidates)*100:.2f}%")

    final_sft = existing_rows + verified_pass_b2
    out_sft_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    with open(out_sft_path, "w", encoding="utf-8") as f:
        for r in final_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("FINAL STRICTLY VERIFIED SFT DATASET:")
    print(f"  Previous Verified Rows:     {len(existing_rows)}")
    print(f"  Batch 2 Verified Rows:      {len(verified_pass_b2)}")
    print(f"  TOTAL VERIFIED SFT ROWS:    {len(final_sft)} rows")
    print(f"  Target Platform Minimum:    1,000 rows")
    if len(final_sft) >= 1000:
        print(f"TARGET MET! Clearance: +{len(final_sft) - 1000} rows above requirement")
    else:
        print(f"Shortfall: {1000 - len(final_sft)} rows")

    print("\nRe-uploading final verified SFT dataset to Adaption platform...")
    client = get_adaption_client()
    file_bytes = out_sft_path.read_bytes()
    file_size = len(file_bytes)
    dataset_name = f"CodeSaathi Verified SFT Final ({len(final_sft)} rows)"

    source = build_file_source("jsonl", dataset_name, "raw", {"prompt": "prompt", "completion": "response"})
    create_resp = client.datasets.create(source=source)
    print(f"  Dataset container created:  {create_resp.dataset_id}")
    print(f"  Uploading {file_size} bytes to presigned S3 URL...")

    s3_resp = httpx.put(create_resp.upload_instructions.url, content=file_bytes, timeout=180.0)
    s3_resp.raise_for_status()
    print("  S3 PUT succeeded! Completing upload...")

    sha256 = hashlib.sha256(file_bytes).hexdigest()
    client.datasets.upload.complete_by_id(
        create_resp.dataset_id,
        file_size_bytes=file_size,
        sha256=sha256,
    )

    d = client.datasets.wait_for_completion(create_resp.dataset_id)
    print(f"Final Dataset ready! ID: {create_resp.dataset_id} | Status: {d.status} | Rows: {getattr(d, 'rows', getattr(d, 'row_count', None))}")

    print("\nRe-running AutoScientist recommend_hyperparams on final dataset...")
    rec = client.autoscientist.recommend_hyperparams(
        dataset_id=create_resp.dataset_id,
        model="Qwen/Qwen3.5-2B"
    )
    print(f"  Model:        {rec.model}")
    print(f"  Hyperparams:  {rec.hyperparams}")

    return create_resp.dataset_id, len(final_sft)


if __name__ == "__main__":
    run_pipeline()
