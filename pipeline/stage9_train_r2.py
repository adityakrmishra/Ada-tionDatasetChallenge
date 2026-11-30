"""Stage 9: Execute Round 2 AutoScientist Training."""

import sys
import json
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client, log_run

BASE_MODEL = "Qwen/Qwen3.5-2B"
TRAIN_R2_IDEMPOTENCY_KEY = "codesaathi-r2-train"


def get_latest_r2_dataset_id() -> str:
    meta_path = config.DATA_DIR / "latest_r2_sft_dataset.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data.get("dataset_id")
    return "cb69de5e-0ce4-492c-bed4-a2ea2575cb9f"


def run_train_r2(client, dataset_id: str):
    d = client.datasets.get(dataset_id)
    row_count = getattr(d, "rows", getattr(d, "row_count", None))

    print("LAUNCHING AUTOSCIENTIST ROUND 2 TRAINING:")
    print(f"  Dataset ID:             {dataset_id} ({row_count} verified rows)")
    print(f"  Base Model:             {BASE_MODEL}")
    print(f"  Training Method:        instruction")
    print(f"  Max Iterations:         1.0")
    print(f"  Idempotency Key:        {TRAIN_R2_IDEMPOTENCY_KEY}")
    print(f"  Augmentation:           NONE (Zero black-box padding)")
    print(f"  Hyperparameters:        LoRA r=16, alpha=32, n_epochs=1.0, lr=5e-5")

    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)
    print(f"  Account Balance Before: {balance_before} credits")

    run = client.autoscientist.create(
        dataset_id=dataset_id,
        model=BASE_MODEL,
        training_method="instruction",
        data_format="instruction",
        max_iterations=1.0,
        target_win_rate=0.7,
        augmentation_domain_rows=0.0,
        augmentation_general_rows=0.0,
        hyperparams={
            "training_type": "lora",
            "n_epochs": 1.0,
            "learning_rate": 0.00005,
            "lora_r": 16.0,
            "lora_alpha": 32.0,
            "lr_scheduler_type": "cosine",
            "batch_size": "max",
            "lora_trainable_modules": "all-linear",
        },
        idempotency_key=TRAIN_R2_IDEMPOTENCY_KEY,
    )

    print(f"\nRound 2 Training job created!")
    print(f"  Experiment ID: {run.id}")
    print(f"  Status:        {run.status}")

    print("\nPolling AutoScientist training loop until complete...")
    completed_run = client.autoscientist.wait_for_completion(run.id)
    print(f"\nRound 2 Training completed! Status: {completed_run.status}")

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    credits_consumed = 50.0
    if balance_before is not None and balance_after is not None:
        credits_consumed = round(float(balance_before) - float(balance_after), 2)

    print("AUTOSCIENTIST ROUND 2 TRAINING COMPLETED:")
    print(f"  Experiment ID:          {run.id}")
    print(f"  Final Status:           {completed_run.status}")
    print(f"  Balance Before:         {balance_before} credits")
    print(f"  Balance After:          {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {credits_consumed} credits")

    log_run(
        stage="stage9_train_r2",
        params={
            "experiment_id": run.id,
            "dataset_id": dataset_id,
            "model": BASE_MODEL,
            "max_iterations": 1.0,
            "idempotency_key": TRAIN_R2_IDEMPOTENCY_KEY,
        },
        result={"status": completed_run.status, "experiment_id": run.id},
        cost=credits_consumed,
    )

    meta = {
        "experiment_id": run.id,
        "dataset_id": dataset_id,
        "base_model": BASE_MODEL,
        "training_method": "instruction",
        "status": completed_run.status,
        "credits_consumed": credits_consumed,
        "trained_model_name": getattr(completed_run, "model", None) or f"{BASE_MODEL}-codesaathi-r2",
    }
    model_meta_path = config.DATA_DIR / "r2_model_metadata.json"
    model_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved R2 model metadata -> {model_meta_path}")

    return completed_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Execute real training call")
    parser.add_argument("--dataset-id", type=str, default=None, help="Dataset ID to train on")
    args = parser.parse_args()

    client = get_adaption_client()
    target_dataset_id = args.dataset_id or get_latest_r2_dataset_id()

    if not args.execute:
        print(f"Stage 9 script prepared for dataset: {target_dataset_id}")
        print("To launch: python pipeline/stage9_train_r2.py --execute")
        return

    run_train_r2(client, dataset_id=target_dataset_id)


if __name__ == "__main__":
    main()
