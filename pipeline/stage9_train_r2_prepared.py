"""Stage 9: conservative Round 2 AutoScientist training spec (prepared only)."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STAGE_9_SPEC = {
    "model": "Qwen/Qwen3.5-2B",
    "training_method": "instruction",
    "max_iterations": 1.0,
    "target_win_rate": 0.7,
    "augmentation_domain_rows": 0.0,
    "augmentation_general_rows": 0.0,
    "hyperparams": {
        "training_type": "lora",
        "n_epochs": 1.0,
        "learning_rate": 0.00005,
        "lora_r": 16.0,
        "lora_alpha": 32.0,
        "lr_scheduler_type": "cosine",
        "batch_size": "max",
        "lora_trainable_modules": "k_proj,up_proj,o_proj,q_proj,down_proj,v_proj,gate_proj",
    }
}

def print_prepared_call(dataset_id="<PENDING_FINAL_DATASET_ID>"):
    print("PREPARED AUTOSCIENTIST CALL FOR ROUND 2 (UNEXECUTED)")
    print("client.autoscientist.create(")
    print(f"    dataset_id='{dataset_id}',")
    print(f"    model='{STAGE_9_SPEC['model']}',")
    print(f"    training_method='{STAGE_9_SPEC['training_method']}',")
    print(f"    max_iterations={STAGE_9_SPEC['max_iterations']},")
    print(f"    target_win_rate={STAGE_9_SPEC['target_win_rate']},")
    print(f"    augmentation_domain_rows={STAGE_9_SPEC['augmentation_domain_rows']},")
    print(f"    augmentation_general_rows={STAGE_9_SPEC['augmentation_general_rows']},")
    print("    hyperparams={")
    for k, v in STAGE_9_SPEC["hyperparams"].items():
        val_repr = f"'{v}'" if isinstance(v, str) else str(v)
        print(f"        '{k}': {val_repr},")
    print("    }")
    print(")")

if __name__ == "__main__":
    print_prepared_call()
