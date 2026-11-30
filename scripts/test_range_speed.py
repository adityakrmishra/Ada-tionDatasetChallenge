import time
import httpx

url = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/model.safetensors-00001-of-00001.safetensors"

headers = {"Range": "bytes=0-31457280"}

print("Testing 30MB download throughput from HF CDN for model weights...")
t0 = time.time()
with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as r:
    print(f"Status: {r.status_code}")
    total_bytes = 0
    for chunk in r.iter_bytes(chunk_size=1024*1024):
        total_bytes += len(chunk)
dt = time.time() - t0
size_mb = total_bytes / (1024 * 1024)
speed_mb_s = size_mb / dt if dt > 0 else 0
print(f"Downloaded {size_mb:.2f} MB in {dt:.2f}s => {speed_mb_s:.2f} MB/s")
est_full_time = 4337.52 / speed_mb_s if speed_mb_s > 0 else 0
print(f"Estimated time for full 4.24 GB: {est_full_time:.1f}s ({est_full_time/60:.2f} minutes)")
