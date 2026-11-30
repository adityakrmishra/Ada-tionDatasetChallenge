"""Central configuration for CodeSaathi pipeline and verifier."""

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    load_dotenv(dotenv_path=_env_path, override=True)

ADAPTION_API_KEY = os.environ.get("ADAPTION_API_KEY")

DATA_DIR = PROJECT_ROOT / "data"
SEEDS_DIR = DATA_DIR / "seeds"
RUN_LOGS_DIR = PROJECT_ROOT / "run_logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
SEEDS_DIR.mkdir(parents=True, exist_ok=True)
RUN_LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Spec override: Python 3 only, 3s wall-clock cap per test case
VERIFIER_TIMEOUT = 3
MAX_OUTPUT_BYTES = 10 * 1024
MEMORY_LIMIT_MB = 256

FIXED_CODE_HEADER = "# FIXED_CODE"
TEST_CASES_HEADER = "# TEST_CASES"

VALID_ROW_TYPES = {"debug", "concept", "guardrail"}
PROVENANCE_FIELDS = [
    "id",
    "row_type",
    "bug_category",
    "source",
    "license",
    "round",
    "verifier_status",
    "verifier_error",
    "model_version_tested",
    "parent_seed_id",
]

INVENT_R1_KEY = "codesaathi-r1-invent"
INVENT_R2_KEY = "codesaathi-r2-invent"
TRAIN_R1_KEY = "codesaathi-r1-train"
TRAIN_R2_KEY = "codesaathi-r2-train"

DEDUP_COSINE_THRESHOLD = 0.95
CREDIT_BUDGET = 250  # USD

FINAL_MODEL_VERSION = "v5"
FINAL_EXPERIMENT_ID = "3290d119-0f7a-4678-adeb-649b9612f782"
FINAL_DATASET_ID = "eda6876e-2c9d-4c1a-b298-c70488b4ecef"
FINAL_DATASET_PATH = DATA_DIR / "final_v5.jsonl"
BASE_MODEL_NAME = "Qwen/Qwen3.5-2B"
BASE_MODEL_DIR = DATA_DIR / "models" / "base_qwen3.5_2b"
FINAL_ADAPTER_DIR = DATA_DIR / "models" / "v5_model_fixed"
FINAL_MODEL_METADATA_PATH = DATA_DIR / "latest_model.json"
