import os
import sys
import time
import json
import httpx
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
load_dotenv()

def cleanup_test_stack(client):
    headers = {"Authorization": f"Bearer {client.api_key}"}
    try:
        r = httpx.get("https://api.prod.adaptionlabs.ai/api/v1/stacks", headers=headers)
        print("Existing stacks:", r.status_code, r.text)
        data = r.json().get("data", [])
        for stack in data:
            stack_id = stack.get("id")
            print(f"Deleting test stack {stack_id}...")
            del_r = httpx.delete(f"https://api.prod.adaptionlabs.ai/api/v1/stacks/{stack_id}", headers=headers)
            print(f"Delete {stack_id}: {del_r.status_code} {del_r.text}")
    except Exception as e:
        print(f"Cleanup error: {e}")

def inspect_sdk_and_api(client):
    print("\n=== INSPECTING ADAPTION SDK FOR STACKS / SERVING / DEPLOY ===")
    print("Client attributes:", [a for a in dir(client) if not a.startswith("_")])
    for attr in ["autoscientist", "datasets", "responses"]:
        obj = getattr(client, attr, None)
        if obj:
            print(f"client.{attr} methods:", [m for m in dir(obj) if not m.startswith("_")])

    headers = {"Authorization": f"Bearer {client.api_key}"}
    for route in ["/api/v1/openapi.json", "/api/v1/docs", "/openapi.json"]:
        r = httpx.get(f"https://api.prod.adaptionlabs.ai{route}", headers=headers)
        print(f"{route}: {r.status_code}")

def test_trainer_state():
    print("\n=== STEP 4: INSPECTING TRAINER_STATE.JSON ===")
    path = "data/models/r1_model/trainer_state.json"
    if not os.path.exists(path):
        print("trainer_state.json not found!")
        return
    with open(path, "r", encoding="utf-8") as f:
        ts = json.load(f)
    print("Keys:", list(ts.keys()))
    for k in ["num_train_epochs", "max_steps", "global_step", "total_flos", "train_batch_size", "best_metric", "best_model_checkpoint"]:
        print(f"  {k}: {ts.get(k)}")

    logs = ts.get("log_history", [])
    print(f"Total log_history entries: {len(logs)}")
    if logs:
        print("First log entry:", json.dumps(logs[0], indent=2))
        print("Last log entry:", json.dumps(logs[-1], indent=2))
        epochs_logged = [x.get("epoch") for x in logs if "epoch" in x]
        print(f"Logged epochs count: {len(epochs_logged)}, min: {min(epochs_logged) if epochs_logged else None}, max: {max(epochs_logged) if epochs_logged else None}")

def test_hf_speed():
    print("\n=== STEP 2: TEST HUGGINGFACE DOWNLOAD SPEED ===")
    hf_token = os.environ.get("HF_TOKEN")
    print(f"HF_TOKEN present: {'YES (len=' + str(len(hf_token)) + ')' if hf_token else 'NO'}")

    url = "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/tokenizer.json"
    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    t0 = time.time()
    try:
        r = httpx.get(url, headers=headers, follow_redirects=True, timeout=30.0)
        dt = time.time() - t0
        size_bytes = len(r.content)
        size_mb = size_bytes / (1024 * 1024)
        speed_mb_s = size_mb / dt if dt > 0 else 0
        print(f"Downloaded tokenizer.json ({size_mb:.2f} MB) in {dt:.2f}s => {speed_mb_s:.2f} MB/s (Status: {r.status_code})")
    except Exception as e:
        print(f"Error testing HF download: {e}")

if __name__ == "__main__":
    from pipeline.utils import get_adaption_client
    c = get_adaption_client()
    cleanup_test_stack(c)
    inspect_sdk_and_api(c)
    test_trainer_state()
    test_hf_speed()
