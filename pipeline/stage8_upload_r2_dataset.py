"""Stage 8: Upload Final Verified Round 2 Dataset (1,321 rows)."""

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
from pipeline.utils import get_adaption_client, log_run
from adaption.lib.upload import build_file_source


def upload_r2_dataset():
    sft_path = config.DATA_DIR / "train_r2_sft_final.jsonl"
    with open(sft_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded {len(rows)} total rows from {sft_path}")
    if len(rows) < 1000:
        raise ValueError(f"Dataset has {len(rows)} rows, but platform requires >= 1,000.")

    print(f"\nUploading verified R2 SFT dataset ({len(rows)} rows) to Adaption...")
    client = get_adaption_client()
    file_bytes = sft_path.read_bytes()
    file_size = len(file_bytes)
    dataset_name = f"CodeSaathi Verified SFT Round 2 ({len(rows)} rows)"

    source = build_file_source("jsonl", dataset_name, "raw", {"prompt": "prompt", "completion": "completion"})
    create_resp = client.datasets.create(source=source)
    print(f"  Dataset container created:  {create_resp.dataset_id}")
    print(f"  Uploading {file_size} bytes ({file_size/1024/1024:.2f} MB) to presigned S3 URL...")

    s3_resp = httpx.put(create_resp.upload_instructions.url, content=file_bytes, timeout=180.0)
    s3_resp.raise_for_status()
    print("  S3 PUT succeeded! Completing upload...")

    sha256 = hashlib.sha256(file_bytes).hexdigest()
    client.datasets.upload.complete_by_id(
        create_resp.dataset_id,
        file_size_bytes=file_size,
        sha256=sha256,
    )

    print(f"Waiting for platform processing on dataset {create_resp.dataset_id}...")
    d = client.datasets.wait_for_completion(create_resp.dataset_id)
    dataset_rows = getattr(d, "rows", getattr(d, "row_count", None))
    print(f"Round 2 Dataset ready! ID: {create_resp.dataset_id} | Status: {d.status} | Rows: {dataset_rows}")

    print("\nRunning AutoScientist recommend_hyperparams on final dataset...")
    rec = client.autoscientist.recommend_hyperparams(
        dataset_id=create_resp.dataset_id,
        model="Qwen/Qwen3.5-2B"
    )
    print(f"  Model:        {rec.model}")
    print(f"  Hyperparams:  {rec.hyperparams}")

    meta = {
        "dataset_id": create_resp.dataset_id,
        "rows": dataset_rows or len(rows),
        "status": d.status,
        "model": rec.model,
        "hyperparams": rec.hyperparams.model_dump() if hasattr(rec.hyperparams, "model_dump") else str(rec.hyperparams),
    }
    meta_path = config.DATA_DIR / "latest_r2_sft_dataset.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")

    log_run(
        stage="stage8_upload_r2_dataset",
        params={"dataset_id": create_resp.dataset_id, "rows": len(rows)},
        result={"status": d.status, "dataset_id": create_resp.dataset_id},
        cost=0.0,
    )

    return create_resp.dataset_id, len(rows)


if __name__ == "__main__":
    upload_r2_dataset()
