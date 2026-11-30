import httpx
import json

def check_models():
    repos = [
        "Qwen/Qwen3.5-2B",
        "togethercomputer/Qwen3.5-2B",
        "Qwen/Qwen2.5-3B",
        "Qwen/Qwen2.5-1.5B"
    ]
    for repo in repos:
        r = httpx.get(f"https://huggingface.co/api/models/{repo}")
        print(f"Repo {repo}: {r.status_code}")
        if r.status_code == 200:
            data = r.json()
            siblings = [s["rfilename"] for s in data.get("siblings", [])]
            print(f"  Files count: {len(siblings)}")
            safetensors = [s for s in siblings if s.endswith(".safetensors")]
            print(f"  Safetensors: {safetensors}")

if __name__ == "__main__":
    check_models()
