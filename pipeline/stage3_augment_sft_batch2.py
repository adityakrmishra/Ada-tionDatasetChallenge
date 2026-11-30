"""Standalone Augmentation Batch 2 (500 rows)."""

import sys
import json
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import (
    get_adaption_client,
    log_run,
    poll_until_complete,
)

SOURCE_DATASET_ID = "bfcbf928-df7a-4f82-b0d1-8653e952f98c"
AUGMENT_IDEMPOTENCY_KEY_B2 = "codesaathi-r1-augment-500-b2"


def estimate_augment_b2(client, domain_rows: int = 500):
    print(f"\nRequesting standalone augment estimate for {domain_rows} domain rows (Batch 2)...")
    resp = client.datasets.augment(
        dataset_id=SOURCE_DATASET_ID,
        domain_rows=domain_rows,
        estimate=True,
    )
    est_credits = getattr(resp, "estimated_credits_consumed", None)
    est_minutes = getattr(resp, "estimated_minutes", None)
    print("STANDALONE AUGMENTATION BATCH 2 COST ESTIMATE:")
    print(f"  Source Dataset ID:      {SOURCE_DATASET_ID} (773 verified rows)")
    print(f"  Target Added Rows:      {domain_rows} domain rows")
    print(f"  Estimated Credits:      {est_credits} credits (~${float(est_credits or 0)/20:.2f})")
    print(f"  Estimated Time:         ~{est_minutes} minutes")
    return est_credits


def run_augment_b2(client, domain_rows: int = 500):
    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)

    print(f"\nLaunching standalone augmentation Batch 2 for {domain_rows} domain rows...")
    print(f"   Account Balance Before: {balance_before} credits")

    resp = client.datasets.augment(
        dataset_id=SOURCE_DATASET_ID,
        domain_rows=domain_rows,
        estimate=False,
        idempotency_key=AUGMENT_IDEMPOTENCY_KEY_B2,
    )

    new_dataset_id = getattr(resp, "dataset_id", None)
    print(f"Augmentation job initiated! New Dataset ID: {new_dataset_id}")

    poll_until_complete(client, new_dataset_id, timeout=3600)

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    actual_deducted = 6.0
    if balance_before is not None and balance_after is not None:
        actual_deducted = round(float(balance_before) - float(balance_after), 2)

    print("STANDALONE AUGMENTATION BATCH 2 COMPLETED:")
    print(f"  Augmented Dataset ID:   {new_dataset_id}")
    print(f"  Account Balance Before: {balance_before} credits")
    print(f"  Account Balance After:  {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {actual_deducted} credits")

    print(f"\nDownloading augmented dataset {new_dataset_id}...")
    raw_data = client.datasets.download(new_dataset_id)
    raw_path = config.DATA_DIR / "augmented_r1_b2_raw.csv"
    content = raw_data.read() if hasattr(raw_data, "read") else (raw_data.content if hasattr(raw_data, "content") else raw_data)
    with open(raw_path, "wb") as f:
        f.write(content)
    print(f"Saved augmented Batch 2 data -> {raw_path}")

    log_run(
        stage="stage3_augment_sft_batch2",
        params={"domain_rows": domain_rows, "source_dataset_id": SOURCE_DATASET_ID, "new_dataset_id": new_dataset_id},
        result={"status": "succeeded", "new_dataset_id": new_dataset_id},
        cost=actual_deducted,
    )

    return new_dataset_id, raw_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    client = get_adaption_client()
    estimate_augment_b2(client, domain_rows=args.rows)

    if not args.execute:
        print("\nPAUSED: Cost estimate displayed. Pass '--execute' to trigger.")
        return

    run_augment_b2(client, domain_rows=args.rows)


if __name__ == "__main__":
    main()
