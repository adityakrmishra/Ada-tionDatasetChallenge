"""Process V5 Model Checkpoint and Package for Kaggle."""

import sys
import json
import subprocess
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client
from safetensors.torch import load_file, save_file


def get_v5_exp_id() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    meta_path = config.DATA_DIR / "v5_model_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta["experiment_id"]


def process_and_package_v5(exp_id: str | None = None):
    if not exp_id:
        exp_id = get_v5_exp_id()

    client = get_adaption_client()
    print(f"PROCESSING V5 EXPERIMENT: {exp_id}")

    run = client.autoscientist.get(exp_id)
    print(f"Status: {run.status}")
    if run.status not in ("succeeded", "completed"):
        print(f"Experiment {exp_id} is not yet succeeded (current: {run.status}). Waiting...")
        run = client.autoscientist.wait_for_completion(exp_id)
        print(f"Completed! Final status: {run.status}")

    raw_dir = config.DATA_DIR / "models" / "v5_model" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = raw_dir / f"{exp_id}.tgz"

    print(f"\nDownloading model artifact for {exp_id}...")
    resp = client.autoscientist.download(exp_id)
    content = resp.read() if hasattr(resp, "read") else resp.content

    with open(tgz_path, "wb") as f:
        f.write(content)
    print(f"  Downloaded {len(content)} bytes ({len(content)/(1024*1024):.2f} MB) -> {tgz_path}")

    # bsdtar supports zstd-compressed archives on Windows
    print("\nExtracting archive with tar.exe...")
    subprocess.run(["tar", "-xf", str(tgz_path), "-C", str(raw_dir)], check=True)

    extracted_files = list(raw_dir.glob("*"))
    print(f"  Extracted {len(extracted_files) - 1} files:")
    for ef in extracted_files:
        if ef.name != tgz_path.name:
            print(f"    - {ef.name} ({ef.stat().st_size} bytes)")

    # Rename .language_model. keys to match PEFT LoRA layout
    fixed_dir = config.DATA_DIR / "models" / "v5_model_fixed"
    fixed_dir.mkdir(parents=True, exist_ok=True)

    safetensors_path = raw_dir / "adapter_model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"{safetensors_path} not found in extracted archive.")

    print("\nInspecting and fixing safetensors weight keys...")
    tensors = load_file(str(safetensors_path))
    fixed_tensors = {}
    renamed_count = 0

    for k, v in tensors.items():
        if ".language_model." in k:
            new_k = k.replace(".language_model.", ".")
            fixed_tensors[new_k] = v
            renamed_count += 1
        else:
            fixed_tensors[k] = v

    print(f"  Total keys in adapter:                {len(tensors)}")
    print(f"  Keys renamed (.language_model. -> .): {renamed_count}")

    fixed_safetensors_path = fixed_dir / "adapter_model.safetensors"
    save_file(fixed_tensors, str(fixed_safetensors_path))
    print(f"  Saved fixed safetensors -> {fixed_safetensors_path}")

    for fname in [
        "adapter_config.json",
        "trainer_state.json",
        "README.md",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ]:
        src = raw_dir / fname
        if src.exists():
            dst = fixed_dir / fname
            dst.write_bytes(src.read_bytes())
            print(f"  Copied {fname} to fixed directory")

    zip_path = PROJECT_ROOT / "codesaathi_v5_kaggle_data.zip"
    print(f"\nPackaging {zip_path}...")

    probe_path = config.DATA_DIR / "probe_set.jsonl"
    holdout_path = config.DATA_DIR / "eval_holdout.jsonl"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(fixed_dir.iterdir()):
            if f.is_file():
                z.write(str(f), arcname=f"v5_lora_adapter/{f.name}")
        z.write(str(probe_path), arcname="probe_set.jsonl")
        z.write(str(holdout_path), arcname="eval_holdout.jsonl")

    zip_size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"Created {zip_path} ({zip_size_mb:.2f} MB)")
    print("  Zip contents:")
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            print(f"    - {info.filename} ({info.file_size} bytes)")

    trainer_state_file = fixed_dir / "trainer_state.json"
    train_loss, eval_loss, global_step = "N/A", "N/A", "N/A"
    if trainer_state_file.exists():
        state = json.loads(trainer_state_file.read_text(encoding="utf-8"))
        global_step = state.get("global_step", "N/A")
        for entry in reversed(state.get("log_history", [])):
            if "loss" in entry and train_loss == "N/A":
                train_loss = round(entry["loss"], 4)
            if "eval_loss" in entry and eval_loss == "N/A":
                eval_loss = round(entry["eval_loss"], 4)
            if train_loss != "N/A" and eval_loss != "N/A":
                break

    best_hp = getattr(run, "best_hyperparams", None) or {}
    if hasattr(best_hp, "model_dump"):
        best_hp = best_hp.model_dump()
    elif not isinstance(best_hp, dict) and hasattr(best_hp, "__dict__"):
        best_hp = vars(best_hp)

    meta_path = config.DATA_DIR / "v5_model_metadata.json"
    meta_elapsed = {}
    if meta_path.exists():
        meta_elapsed = json.loads(meta_path.read_text(encoding="utf-8"))

    summary = {
        "experiment_id": exp_id,
        "dataset_id": getattr(run, "dataset_id", None),
        "status": run.status,
        "elapsed_seconds": meta_elapsed.get("elapsed_seconds", "N/A"),
        "elapsed_minutes": meta_elapsed.get("elapsed_minutes", "N/A"),
        "iterations_completed": getattr(run, "iterations_completed", "N/A"),
        "best_win_rate": getattr(run, "best_win_rate", "N/A"),
        "lora_r": best_hp.get("lora_r", "N/A"),
        "lora_alpha": best_hp.get("lora_alpha", "N/A"),
        "epochs": best_hp.get("n_epochs", "N/A"),
        "learning_rate": best_hp.get("learning_rate", "N/A"),
        "lora_dropout": best_hp.get("lora_dropout", "N/A"),
        "weight_decay": best_hp.get("weight_decay", "N/A"),
        "max_grad_norm": best_hp.get("max_grad_norm", "N/A"),
        "global_step": global_step,
        "train_loss": train_loss,
        "eval_loss": eval_loss,
        "total_keys": len(tensors),
        "renamed_keys": renamed_count,
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_size_mb, 2),
        "all_best_hyperparams": best_hp,
    }

    summary_path = config.DATA_DIR / "v5_model_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("V5 TRAINING & PACKAGING SUMMARY:")
    for k, v in summary.items():
        if k != "all_best_hyperparams":
            print(f"  {k:25s}: {v}")
    return summary


if __name__ == "__main__":
    process_and_package_v5()
