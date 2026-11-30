"""Stage 9c: Train V5 Model via AutoScientist (Default Iterative Search)."""

import sys
import json
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client, log_run

DATASET_ID = "eda6876e-2c9d-4c1a-b298-c70488b4ecef"
BASE_MODEL = "Qwen/Qwen3.5-2B"
IDEMPOTENCY_KEY = f"codesaathi-v5-train-{int(time.time())}"


def launch_and_poll_v5():
    client = get_adaption_client()

    print("LAUNCHING AUTOSCIENTIST V5 TRAINING (DEFAULT SEARCH):")
    print(f"  Dataset ID:             {DATASET_ID}")
    print(f"  Base Model:             {BASE_MODEL}")
    print(f"  Training Method:        instruction")
    print(f"  Hyperparameters:        DEFAULT AUTOSCIENTIST SEARCH (no forced dict)")
    print(f"  Idempotency Key:        {IDEMPOTENCY_KEY}")

    t_start = time.time()
    run = client.autoscientist.create(
        dataset_id=DATASET_ID,
        model=BASE_MODEL,
        training_method="instruction",
        idempotency_key=IDEMPOTENCY_KEY,
    )

    exp_id = run.id
    print(f"\nTraining job created! Experiment ID: {exp_id}")
    print(f"  Initial Status: {run.status}")

    meta_path = config.DATA_DIR / "v5_model_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "experiment_id": exp_id,
                "dataset_id": DATASET_ID,
                "base_model": BASE_MODEL,
                "training_method": "instruction",
                "status": run.status,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nPolling AutoScientist training loop until completion...")
    last_status = run.status
    poll_interval = 25

    while True:
        time.sleep(poll_interval)
        elapsed = time.time() - t_start
        if elapsed > 7200:
            raise TimeoutError(f"AutoScientist V5 timed out after 7200s for {exp_id}")
        try:
            cur_run = client.autoscientist.get(exp_id)
            cur_status = cur_run.status

            if cur_status != last_status:
                print(f"  [{int(elapsed)}s] Status change: {last_status} -> {cur_status}")
                last_status = cur_status
            else:
                print(f"  [{int(elapsed)}s] Status: {cur_status}")

            if cur_status in ("succeeded", "completed"):
                print(f"\nV5 Training SUCCEEDED in {int(elapsed)}s ({elapsed/60:.2f} mins)!")
                break
            elif cur_status in ("failed", "cancelled", "error"):
                err = getattr(cur_run, "error", None)
                raise RuntimeError(f"AutoScientist V5 ended with status={cur_status}: {err}")
        except RuntimeError:
            raise
        except Exception as e:
            print(f"[{int(elapsed)}s] Transient polling error (retrying): {e}")

    elapsed_total = time.time() - t_start
    final_run = client.autoscientist.get(exp_id)

    log_run(
        stage="stage9c_train_v5",
        params={
            "experiment_id": exp_id,
            "dataset_id": DATASET_ID,
            "model": BASE_MODEL,
            "elapsed_seconds": int(elapsed_total),
        },
        result={
            "status": final_run.status,
            "experiment_id": exp_id,
            "iterations_completed": getattr(final_run, "iterations_completed", None),
            "best_win_rate": getattr(final_run, "best_win_rate", None),
        },
        cost=0.0,
    )

    meta = {
        "experiment_id": exp_id,
        "dataset_id": DATASET_ID,
        "base_model": BASE_MODEL,
        "training_method": "instruction",
        "status": final_run.status,
        "elapsed_seconds": int(elapsed_total),
        "elapsed_minutes": round(elapsed_total / 60, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")

    return exp_id, elapsed_total, final_run


if __name__ == "__main__":
    launch_and_poll_v5()
