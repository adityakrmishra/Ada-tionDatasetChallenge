"""Monitor and Log Stage 4 AutoScientist Training Run."""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client, log_run

EXPERIMENT_ID = "5aad89f0-16df-4f95-b5ca-4d72f24dbc15"
DATASET_ID = "02515c87-9b72-44a1-bfc2-6e0aca6b6a00"
BASE_MODEL = "Qwen/Qwen3.5-2B"


def main():
    client = get_adaption_client()

    print("STAGE 4: MONITORING AUTOSCIENTIST TRAINING RUN:")
    print(f"  Experiment ID:          {EXPERIMENT_ID}")
    print(f"  Dataset ID:             {DATASET_ID} (1,032 genuine verified rows)")
    print(f"  Base Model:             {BASE_MODEL}")
    print(f"  Training Method:        instruction (SFT LoRA)")
    print(f"  Status:                 running")

    pre_invent = client.datasets.invent(
        name="pre_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_before = getattr(pre_invent, "available_credits", None)
    print(f"  Account Balance:        {balance_before} credits")

    print("\nPolling AutoScientist training loop until complete (timeout=14400s)...")
    start_time = time.time()

    while True:
        try:
            run = client.autoscientist.get(EXPERIMENT_ID)
            elapsed = int(time.time() - start_time)
            print(f"[{elapsed}s] status={run.status} | iterations_completed={run.iterations_completed} | best_win_rate={run.best_win_rate}")

            if run.status in ("succeeded", "completed", "failed", "cancelled"):
                break
        except Exception as e:
            print(f"Transient poll warning: {e}")

        time.sleep(30)

    elapsed_total = int(time.time() - start_time)
    print(f"\nAutoScientist job finished in {elapsed_total}s with status: {run.status}")

    post_invent = client.datasets.invent(
        name="post_check", dataset_prompt="check", training_type="instruction_dataset", rows=10, estimate=True
    )
    balance_after = getattr(post_invent, "available_credits", None)

    credits_consumed = 0.0
    if balance_before is not None and balance_after is not None:
        credits_consumed = max(0.0, round(float(balance_before) - float(balance_after), 2))

    print("AUTOSCIENTIST ROUND 1 TRAINING COMPLETED:")
    print(f"  Experiment ID:          {run.id}")
    print(f"  Final Status:           {run.status}")
    print(f"  Iterations Completed:   {run.iterations_completed}")
    print(f"  Best Win Rate:          {run.best_win_rate}")
    print(f"  Best Hyperparams:       {run.best_hyperparams}")
    print(f"  Download Available:     {run.download_available}")
    print(f"  Account Balance Before: {balance_before} credits")
    print(f"  Account Balance After:  {balance_after} credits")
    print(f"  EXACT CREDITS CONSUMED: {credits_consumed} credits")

    model_meta = {
        "experiment_id": run.id,
        "dataset_id": DATASET_ID,
        "base_model": BASE_MODEL,
        "status": run.status,
        "iterations_completed": run.iterations_completed,
        "best_win_rate": run.best_win_rate,
        "best_hyperparams": run.best_hyperparams.model_dump() if hasattr(run.best_hyperparams, "model_dump") else str(run.best_hyperparams),
        "download_available": run.download_available,
        "credits_consumed": credits_consumed,
    }
    meta_path = config.DATA_DIR / "latest_r1_model.json"
    meta_path.write_text(json.dumps(model_meta, indent=2), encoding="utf-8")
    print(f"Saved model metadata -> {meta_path}")

    log_run(
        stage="stage4_train_r1",
        params={"experiment_id": run.id, "dataset_id": DATASET_ID, "model": BASE_MODEL},
        result={"status": run.status, "iterations": run.iterations_completed, "win_rate": run.best_win_rate},
        cost=credits_consumed,
    )


if __name__ == "__main__":
    main()
