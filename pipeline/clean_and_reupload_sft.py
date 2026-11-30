"""Apply Strict Rubric Check to Recovered Rows and Update Verified SFT Dataset."""

import sys
import json
import hashlib
from pathlib import Path
import httpx
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client
from verifier.run_verifier import verify_concept_row, verify_guardrail_row
from adaption.lib.upload import build_file_source


def clean_and_reupload():
    sft_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    with open(sft_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(rows)} total rows from {sft_path}")

    with open(config.DATA_DIR / "verified_r1.jsonl", "r", encoding="utf-8") as f:
        r1_verified = [json.loads(line) for line in f if line.strip()]
    r1_pass_ids = {r["id"] for r in r1_verified if r.get("verifier_status") == "PASS"}

    passed_rows = []
    dropped_count = 0
    drop_reasons = []

    for r in rows:
        rt = r.get("row_type", "debug")
        if r.get("source") == "r1_recovered_concept":
            orig_id = r["id"].replace("recovered_", "")
            if orig_id in r1_pass_ids:
                dropped_count += 1
                drop_reasons.append((r["id"], "ID overlap with verified_r1 PASS"))
                continue

            test_r = dict(r)
            if "concept" not in test_r or not test_r["concept"]:
                test_r["concept"] = test_r.get("bug_category", "dsa_conceptual").replace("_", " ").title()
            test_r["explanation_hinglish"] = test_r.get("response", "")

            if rt == "guardrail":
                st, err = verify_guardrail_row(test_r)
            else:
                st, err = verify_concept_row(test_r)

            if st != "PASS":
                dropped_count += 1
                drop_reasons.append((r["id"], f"Rubric FAIL: {err}"))
                continue

            r["concept"] = test_r["concept"]
            passed_rows.append(r)
        else:
            passed_rows.append(r)

    print(f"\nAudit complete: Dropped {dropped_count} rows.")
    for d_id, rsn in drop_reasons:
        print(f"  - Dropped {d_id}: {rsn}")

    print(f"\nFinal Validated Row Count: {len(passed_rows)}")

    type_counts = Counter(r.get("row_type") for r in passed_rows)
    print("FINAL STRICT ROW TYPE COMPOSITION:")
    for rt, cnt in type_counts.items():
        print(f"  {rt:<12}: {cnt} rows ({cnt/len(passed_rows)*100:.1f}%)")
    print(f"  Total Rows  : {len(passed_rows)}")

    with open(sft_path, "w", encoding="utf-8") as f:
        for r in passed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nSaved verified dataset -> {sft_path}")

    print("\nUploading verified SFT dataset to Adaption platform...")
    client = get_adaption_client()
    file_bytes = sft_path.read_bytes()
    file_size = len(file_bytes)
    dataset_name = f"CodeSaathi Verified SFT Final Clean ({len(passed_rows)} rows)"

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
    dataset_rows = getattr(d, "rows", getattr(d, "row_count", None))
    print(f"Final Dataset ready! ID: {create_resp.dataset_id} | Status: {d.status} | Rows: {dataset_rows}")

    print("\nRunning AutoScientist recommend_hyperparams on final dataset...")
    rec = client.autoscientist.recommend_hyperparams(
        dataset_id=create_resp.dataset_id,
        model="Qwen/Qwen3.5-2B"
    )
    print(f"  Model:        {rec.model}")
    print(f"  Hyperparams:  {rec.hyperparams}")

    meta = {
        "dataset_id": create_resp.dataset_id,
        "rows": dataset_rows,
        "status": d.status,
        "model": rec.model,
        "row_type_breakdown": dict(type_counts),
        "hyperparams": rec.hyperparams.model_dump() if hasattr(rec.hyperparams, "model_dump") else str(rec.hyperparams),
    }
    meta_path = config.DATA_DIR / "latest_verified_sft_dataset.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")

    return create_resp.dataset_id, dataset_rows, type_counts


if __name__ == "__main__":
    clean_and_reupload()
