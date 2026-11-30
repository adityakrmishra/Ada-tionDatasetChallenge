"""Shared utilities for the CodeSaathi pipeline."""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RUN_LOGS_DIR, ADAPTION_API_KEY


def get_adaption_client():
    from adaption import Adaption
    if not ADAPTION_API_KEY:
        raise EnvironmentError(
            "ADAPTION_API_KEY not set. Export it before running the pipeline."
        )
    return Adaption(api_key=ADAPTION_API_KEY)


def load_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Skipping malformed JSON at {path}:{lineno}: {e}")
    return rows


def save_jsonl(data: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} rows → {path}")


def log_run(stage: str, params: dict, result: dict, cost: float | None = None) -> float:
    RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUN_LOGS_DIR / "run_log.jsonl"

    running_total = 0.0
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        prev = json.loads(line)
                        running_total += float(prev.get("credits_consumed", 0.0) or 0.0)
                    except Exception:
                        pass

    actual_cost = float(cost or 0.0)
    running_total += actual_cost

    entry = {
        "stage": stage,
        "idempotency_key": params.get("idempotency_key", "N/A"),
        "credits_consumed": actual_cost,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "running_total_credits_spent": round(running_total, 2),
        "params": params,
        "result": result,
    }
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    print(f"Logged stage={stage} | Credits spent: {actual_cost} | Running total: {round(running_total, 2)} → {log_path}")
    return running_total


def poll_until_complete(client, dataset_id: str, timeout: int = 3600, poll_interval: int = 15):
    """Poll an Adaption dataset or job until terminal status or timeout."""
    start = time.time()
    while True:
        elapsed = time.time() - start
        if elapsed > timeout:
            raise TimeoutError(
                f"Polling timed out after {timeout}s for dataset_id={dataset_id}"
            )
        try:
            status = client.datasets.get_status(dataset_id)
            state = getattr(status, "status", None) or status.get("status", "unknown")
            print(f"[{elapsed:.0f}s] dataset_id={dataset_id}  status={state}")

            if state in ("complete", "completed", "done", "succeeded"):
                print(f"Dataset {dataset_id} completed in {elapsed:.0f}s")
                return status
            if state in ("failed", "error", "cancelled"):
                raise RuntimeError(f"Dataset {dataset_id} ended with status={state}: {status}")
        except (TimeoutError, RuntimeError):
            raise
        except Exception as e:
            print(f"[{elapsed:.0f}s] Transient polling error (retrying): {e}")

        time.sleep(poll_interval)
