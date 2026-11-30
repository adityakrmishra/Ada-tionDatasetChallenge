"""Step 4: Merge final_v3.jsonl + strictly-verified logic+string rows -> final_v5.jsonl,."""

import sys
import json
import hashlib
from pathlib import Path
from collections import Counter
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client, log_run
from adaption.lib.upload import build_file_source


def build_and_prepare_v5(min_yield: int = 40):
    v3_path = config.DATA_DIR / "final_v3.jsonl"
    new_path = config.DATA_DIR / "verified_logic_string_300.jsonl"

    with open(v3_path, "r", encoding="utf-8") as f:
        v3_rows = [json.loads(line) for line in f if line.strip()]
    with open(new_path, "r", encoding="utf-8") as f:
        new_rows = [json.loads(line) for line in f if line.strip()]

    print(f"Loaded final_v3.jsonl:              {len(v3_rows)} rows (UNTOUCHED)")
    print(f"Loaded verified_logic_string_300:   {len(new_rows)} strictly-verified unique rows")

    if len(new_rows) < min_yield:
        raise RuntimeError(f"Yield {len(new_rows)} < {min_yield}; aborting Step 4 per user instructions.")

    final_v5 = v3_rows + new_rows
    v5_path = config.DATA_DIR / "final_v5.jsonl"
    with open(v5_path, "w", encoding="utf-8") as f:
        for r in final_v5:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sft_rows = []
    for r in final_v5:
        p = r.get("prompt", "").strip()
        c = (r.get("response") or r.get("completion") or "").strip()
        if p and c:
            sft_rows.append({"prompt": p, "completion": c})

    sft_path = config.DATA_DIR / "train_v5_sft.jsonl"
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rt_counts = Counter(r.get("row_type") for r in final_v5)
    cat_counts = Counter(str(r.get("bug_category")) for r in final_v5)

    print(f"COMPILED final_v5.jsonl ({len(final_v5)} TOTAL ROWS):")
    print(f"  Row Types:     {dict(rt_counts)}")
    print(f"  logic_error:   {cat_counts.get('logic_error', 0)}")
    print(f"  string_manip:  {cat_counts.get('string_manipulation', 0)}")
    print(f"  Saved to:      {v5_path}")
    print(f"  SFT upload:    {sft_path} ({len(sft_rows)} pairs)")

    print(f"\nUploading {sft_path.name} ({len(sft_rows)} rows) to Adaption...")
    client = get_adaption_client()
    file_bytes = sft_path.read_bytes()
    file_size = len(file_bytes)
    dataset_name = f"CodeSaathi Verified SFT V5 ({len(sft_rows)} rows)"

    source = build_file_source("jsonl", dataset_name, "raw", {"prompt": "prompt", "completion": "completion"})
    create_resp = client.datasets.create(source=source)
    print(f"  Dataset container created: {create_resp.dataset_id}")

    s3_resp = httpx.put(create_resp.upload_instructions.url, content=file_bytes, timeout=180.0)
    s3_resp.raise_for_status()

    sha256 = hashlib.sha256(file_bytes).hexdigest()
    client.datasets.upload.complete_by_id(
        create_resp.dataset_id,
        file_size_bytes=file_size,
        sha256=sha256,
    )

    d = client.datasets.wait_for_completion(create_resp.dataset_id)
    dataset_rows = getattr(d, "rows", getattr(d, "row_count", None))
    print(f"Dataset uploaded & indexed! ID: {create_resp.dataset_id} | Status: {d.status} | Rows: {dataset_rows}")

    meta = {
        "dataset_id": create_resp.dataset_id,
        "rows": dataset_rows or len(sft_rows),
        "status": d.status,
        "model": "Qwen/Qwen3.5-2B",
        "row_type_breakdown": dict(rt_counts),
        "bug_category_breakdown": dict(cat_counts),
    }
    meta_path = config.DATA_DIR / "latest_v5_sft_dataset.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    log_run(
        stage="stage8_build_final_v5",
        params={"dataset_id": create_resp.dataset_id, "rows": len(sft_rows), "added": len(new_rows)},
        result={"status": d.status, "final_v5_rows": len(final_v5)},
        cost=0.0,
    )

    print("PREPARED AUTOSCIENTIST CALL (NOT EXECUTED — WAITING FOR GO-AHEAD):")
    print("client.autoscientist.create(")
    print(f'    dataset_id="{create_resp.dataset_id}",')
    print('    model="Qwen/Qwen3.5-2B",')
    print('    training_method="instruction"')
    print(")")


if __name__ == "__main__":
    build_and_prepare_v5()
