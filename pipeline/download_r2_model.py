import sys
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import get_adaption_client

EXPERIMENT_ID = "ad6df4a3-3598-4e25-a3e6-e7c8d42cc182"
MODEL_DIR = config.DATA_DIR / "models" / "r2_model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TGZ_PATH = MODEL_DIR / f"{EXPERIMENT_ID}.tgz"

client = get_adaption_client()
print(f"Downloading model artifact for Round 2 experiment {EXPERIMENT_ID}...")

resp = client.autoscientist.download(EXPERIMENT_ID)
content = resp.read() if hasattr(resp, "read") else resp.content

with open(TGZ_PATH, "wb") as f:
    f.write(content)

print(f"Downloaded {len(content)} bytes to {TGZ_PATH}")

print("Extracting tarball...")
with tarfile.open(TGZ_PATH, "r:gz") as tar:
    tar.extractall(path=MODEL_DIR)
    for member in tar.getmembers():
        print(f"  - {member.name} ({member.size} bytes)")

print("Round 2 Model Download and Extraction complete!")
