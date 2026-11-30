import httpx

r = httpx.get("https://huggingface.co/api/models/Qwen/Qwen3.5-2B")
data = r.json()
for s in data.get("siblings", []):
    if s["rfilename"].endswith(".safetensors"):
        print(s["rfilename"])
        head_r = httpx.head(f"https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/{s['rfilename']}", follow_redirects=True)
        size_bytes = int(head_r.headers.get("content-length", 0))
        print(f"Size: {size_bytes} bytes ({size_bytes / (1024*1024):.2f} MB / {size_bytes / (1024*1024*1024):.2f} GB)")
