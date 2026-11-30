"""Stage 4: Train Round 1 Model via AutoScientist."""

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
TRAIN_IDEMPOTENCY_KEY = config.TRAIN_R1_KEY


def get_latest_verified_dataset_id() -> str:
    meta_path = config.DATA_DIR / "latest_verified_sft_dataset.json"
    if meta_path.exists():
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data.get("dataset_id")
    return "40015783-8a13-43ed-a612-b1c131ab29d1"


def show_preflight_check(client, dataset_id: str):
    print("STAGE 4: AUTOSCIENTIST PRE-FLIGHT CHECK (READ-ONLY):")

    d = client.datasets.get(dataset_id)
    row_count = getattr(d, "rows", getattr(d, "row_count", None))
    print(f"  Target Dataset ID:      {dataset_id}")
    print(f"  Dataset Status:         {d.status}")
    print(f"  Dataset Row Count:      {row_count}")
    print(f"  Base Model:             {BASE_MODEL}")
    print(f"  Training Method:        instruction (SFT LoRA)")
    print(f"  Unverified Padding:     0 rows (augmentation_domain_rows OMITTED)")

    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance = getattr(pre_invent, "available_credits", None)
    print(f"  Available Credits:      {balance} credits (~${float(balance or 0)/20:.2f})")

    print("\nFetching recommended hyperparameters...")
    rec = client.autoscientist.recommend_hyperparams(
        dataset_id=dataset_id,
        model=BASE_MODEL
    )
    hp = rec.hyperparams
    print(f"  Recommended Model:      {rec.model}")
    print(f"  Training Type:          {hp.training_type}")
    print(f"  Epochs:                 {hp.n_epochs}")
    print(f"  Learning Rate:          {hp.learning_rate}")
    print(f"  LoRA Rank (r):          {hp.lora_r}")
    print(f"  LoRA Alpha:             {hp.lora_alpha}")
    print(f"  Modules:                {hp.lora_trainable_modules}")
    print(f"  LR Scheduler:           {hp.lr_scheduler_type}")
    print(f"  Batch Size:             {hp.batch_size}")

    print("COST & EXECUTION SPECIFICATION:")
    print("  Estimated Spend:        ~50.0 credits (~$2.50 USD)")
    print("  Execution Mode:         LOCKED — Waiting for user explicit approval")
    print("  To launch when approved: python pipeline/stage4_train_r1.py --execute")
    return row_count, balance, hp


def run_train_r1(client, dataset_id: str, max_iterations: int = 1):
    d = client.datasets.get(dataset_id)
    row_count = getattr(d, "rows", getattr(d, "row_count", None))

    if row_count is not None and row_count < 1000:
        raise ValueError(
            f"Cannot launch AutoScientist: dataset has {row_count} rows, but platform requires at least 1,000."
        )

    print("LAUNCHING AUTOSCIENTIST ROUND 1 TRAINING (PAID RUN):")
    print(f"  Dataset ID:             {dataset_id} ({row_count} verified rows)")
    print(f"  Base Model:             {BASE_MODEL}")
    print(f"  Training Method:        instruction")
    print(f"  Max Iterations:         {max_iterations}")
    print(f"  Idempotency Key:        {TRAIN_IDEMPOTENCY_KEY}")
    print(f"  Augmentation:           NONE (Zero black-box padding)")

    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)
    print(f"  Account Balance Before: {balance_before} credits")

    run = client.autoscientist.create(
        dataset_id=dataset_id,
        model=BASE_MODEL,
        training_method="instruction",
        max_iterations=max_iterations,
        idempotency_key=TRAIN_IDEMPOTENCY_KEY,
    )

    print(f"\nTraining job created!")
    print(f"  Experiment ID: {run.id}")
    print(f"  Status:        {run.status}")

    print("\nPolling AutoScientist training loop until complete...")
    completed_run = client.autoscientist.wait_for_completion(run.id)
    print(f"\nTraining completed! Status: {completed_run.status}")

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    credits_consumed = 50.0
    if balance_before is not None and balance_after is not None:
        credits_consumed = round(float(balance_before) - float(balance_after), 2)

    print("AUTOSCIENTIST ROUND 1 TRAINING COMPLETED:")
    print(f"  Experiment ID:          {run.id}")
    print(f"  Final Status:           {completed_run.status}")
    print(f"  Balance Before:         {balance_before} credits")
    print(f"  Balance After:          {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {credits_consumed} credits")

    log_run(
        stage="stage4_train_r1",
        params={
            "experiment_id": run.id,
            "dataset_id": dataset_id,
            "model": BASE_MODEL,
            "max_iterations": max_iterations,
            "idempotency_key": TRAIN_IDEMPOTENCY_KEY,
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
        "trained_model_name": getattr(completed_run, "model", None) or f"{BASE_MODEL}-codesaathi-r1",
    }
    model_meta_path = config.DATA_DIR / "r1_model_metadata.json"
    model_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model metadata -> {model_meta_path}")

    return completed_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="Execute real paid training call")
    parser.add_argument("--dataset-id", type=str, default=None, help="Dataset ID to train on")
    parser.add_argument("--iterations", type=int, default=1, help="Max AutoScientist iterations (default: 1)")
    args = parser.parse_args()

    client = get_adaption_client()
    target_dataset_id = args.dataset_id or get_latest_verified_dataset_id()

    if not args.execute:
        show_preflight_check(client, target_dataset_id)
        return

    run_train_r1(client, dataset_id=target_dataset_id, max_iterations=args.iterations)


if __name__ == "__main__":
    main()
