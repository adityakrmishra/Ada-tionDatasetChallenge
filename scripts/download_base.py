import os
import sys
import time
from huggingface_hub import snapshot_download

def download():
    repo_id = "Qwen/Qwen3.5-2B"
    target_dir = os.path.abspath("data/models/base_qwen3.5_2b")
    os.makedirs(target_dir, exist_ok=True)
    print(f"Starting download of {repo_id} to {target_dir}...")
    t0 = time.time()

    res = snapshot_download(
        repo_id=repo_id,
        local_dir=target_dir,
        max_workers=4,
        resume_download=True
    )
    dt = time.time() - t0
    print(f"\nDownload completed successfully in {dt:.1f}s ({dt/60:.2f} min)!")
    print(f"Model files in: {res}")

    total_size = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, files in os.walk(target_dir)
        for f in files
    )
    print(f"Total downloaded size: {total_size / (1024*1024):.2f} MB ({total_size / (1024*1024*1024):.2f} GB)")

if __name__ == "__main__":
    download()
