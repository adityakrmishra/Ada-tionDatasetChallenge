# ==============================================================================
# CodeSaathi: Authentic GPU Evaluation on Kaggle (Stage 5 & Stage 10)
# Model Checkpoint: 5aad89f0-16df-4f95-b5ca-4d72f24dbc15 (Qwen/Qwen3.5-2B LoRA)
# ==============================================================================
# Run this notebook with GPU enabled (Settings -> Accelerator -> GPU T4 x2 or T4 x1)

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from collections import Counter

# 1. Install & upgrade required packages
print("📦 Installing/verifying dependencies...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.48.0", "peft>=0.14.0", "accelerate", "safetensors"], check=True)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

# 2. Locate uploaded dataset in /kaggle/input
def find_path(target_name):
    for root, dirs, files in os.walk("/kaggle/input"):
        if target_name in dirs or target_name in files:
            return Path(root) / target_name
    # Fallback to local package directory if running locally
    for root, dirs, files in os.walk("."):
        if target_name in dirs or target_name in files:
            return Path(root) / target_name
    raise FileNotFoundError(f"Could not find {target_name} in /kaggle/input")

adapter_dir = find_path("adapter_model.safetensors").parent
probe_set_path = find_path("probe_set.jsonl")
eval_holdout_path = find_path("eval_holdout.jsonl")

print(f"✅ Adapter directory: {adapter_dir}")
print(f"✅ Probe set: {probe_set_path}")
print(f"✅ Eval holdout: {eval_holdout_path}")

# 3. Load Base Model and Merge LoRA Adapter
BASE_MODEL_NAME = "Qwen/Qwen3.5-2B"
print(f"\n🚀 Loading base model {BASE_MODEL_NAME} from Hugging Face...")
t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if torch.cuda.is_available() else torch.float32

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=dtype,
    device_map="auto" if torch.cuda.is_available() else None
)
print(f"Base model loaded in {time.time() - t0:.1f}s")

print(f"🔧 Attaching LoRA adapter from {adapter_dir}...")
peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
print("⚡ Fusing LoRA weights into base model...")
model = peft_model.merge_and_unload()
model.eval()
print("Model ready for inference!")

# 4. Helper Execution Verifier (Path A & Path B)
def run_code_sandboxed(code, test_input="", timeout=3):
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input=test_input,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return {
            "status": "PASS" if proc.returncode == 0 else "FAIL",
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "returncode": proc.returncode
        }
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "stdout": "", "stderr": "Execution timed out", "returncode": -1}
    except Exception as e:
        return {"status": "ERROR", "stdout": "", "stderr": str(e), "returncode": -1}

def extract_and_validate_fixed_code(text):
    import re
    blocks = re.findall(r"```python\s*(.*?)\s*```", text, re.DOTALL)
    if not blocks:
        return False, "", "No fenced python code block found"
    code = blocks[-1].strip()
    return True, code, ""

def extract_func_defs(code):
    import ast
    try:
        tree = ast.parse(code)
        func_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        return func_names, code
    except Exception:
        return [], code

def generate_completion(prompt_text, max_new_tokens=150):
    messages = [
        {"role": "system", "content": "You are CodeSaathi, an expert Python debugging mentor who teaches in natural, conversational Hinglish. Explain bugs simply and provide verified fixed code."},
        {"role": "user", "content": prompt_text}
    ]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    eos_ids = [tokenizer.eos_token_id, 248046]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id
        )
    gen_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

# 5. Sanity Check
print("\n" + "="*70)
print("🔍 SANITY CHECK ON GPU")
print("="*70)
test_prompt = "Bhai yeh code chal nahi raha hai. Kya dikkat hai aur kaise fix karein?\n\ndef get_item(lst, idx):\n    return lst[idx]\nprint(get_item([10, 20], 5))"
t0 = time.time()
sample_out = generate_completion(test_prompt, max_new_tokens=120)
print(f"Generation took {time.time() - t0:.2f}s:")
print(sample_out[:300] + "...")

# 6. Evaluate Dataset Function
def evaluate_dataset(file_path, output_path, name="Dataset"):
    print("\n" + "="*70)
    print(f"📊 EVALUATING {name}: {file_path}")
    print("="*70)
    with open(file_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    print(f"Total rows: {len(rows)}")
    
    results = []
    cat_pass = Counter()
    cat_total = Counter()
    
    t0_all = time.time()
    for idx, row in enumerate(rows):
        row_id = row.get("id")
        row_type = row.get("row_type", "debug")
        cat = row.get("bug_category", "general")
        cat_total[cat] += 1
        
        buggy_code = row.get("buggy_code", "")
        prompt = f"Bhai yeh code chal nahi raha hai. Kya dikkat hai aur kaise fix karein?\n\n{buggy_code}" if row_type == "debug" else row.get("concept", buggy_code)
        
        t0_row = time.time()
        resp = generate_completion(prompt, max_new_tokens=150)
        dt_row = time.time() - t0_row
        
        is_pass = False
        verdict = ""
        
        if row_type == "debug":
            valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
            tcs = row.get("test_cases", [])
            if valid_c and tcs:
                res_a = [run_code_sandboxed(code_c, tc.get("input", "")) for tc in tcs]
                if all(r["status"] == "PASS" and r["stdout"].strip() == str(tc.get("expected_output", "")).strip() for r, tc in zip(res_a, tcs)):
                    is_pass = True
                    verdict = "PASS (Path A)"
                else:
                    func_names, clean_code = extract_func_defs(code_c)
                    if func_names:
                        main_func = func_names[0]
                        res_b = []
                        for tc in tcs:
                            inp = str(tc.get("input", "")).strip()
                            harness = f"{clean_code}\nprint({main_func}({inp}))"
                            res_b.append(run_code_sandboxed(harness, ""))
                        if all(r["status"] == "PASS" and r["stdout"].strip() == str(tc.get("expected_output", "")).strip() for r, tc in zip(res_b, tcs)):
                            is_pass = True
                            verdict = "PASS (Path B)"
                        else:
                            verdict = "FAIL (Execution mismatch)"
                    else:
                        verdict = "FAIL (Execution mismatch)"
            else:
                verdict = f"FAIL ({err_c})"
        else:
            hinglish_words = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai"]
            has_h = any(w in resp.lower() for w in hinglish_words)
            is_pass = len(resp.split()) >= 12 and has_h
            verdict = "PASS (Rubric)" if is_pass else "FAIL (Rubric criteria)"
            
        if is_pass:
            cat_pass[cat] += 1
            
        print(f"[{idx+1}/{len(rows)}] {row_id} ({cat}): {verdict} ({dt_row:.2f}s)")
        
        results.append({
            "id": row_id,
            "row_type": row_type,
            "bug_category": cat,
            "status": "PASS" if is_pass else "FAIL",
            "verdict": verdict,
            "gen_time": dt_row,
            "response": resp
        })
        
    total_time = time.time() - t0_all
    total_passes = sum(1 for r in results if r["status"] == "PASS")
    acc = total_passes / len(results) * 100
    
    print("\n" + "="*50)
    print(f"🎯 {name} RESULT: {total_passes}/{len(results)} passed ({acc:.1f}%) in {total_time:.1f}s")
    print("="*50)
    for cat, tot in sorted(cat_total.items(), key=lambda x: x[1], reverse=True):
        p = cat_pass[cat]
        print(f"  - {cat:25s}: {p}/{tot} passed ({p/tot*100:.1f}%) | {tot - p} fails")
        
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"💾 Saved to {output_path}")
    return results

# 7. Run Stage 5 (Probe Set, 50 rows)
probe_results = evaluate_dataset(probe_set_path, "stage5_real_r1_eval.jsonl", name="Stage 5 Probe Set (50 rows)")

# 8. Run Stage 10 (Eval Holdout, 100 rows)
holdout_results = evaluate_dataset(eval_holdout_path, "stage10_eval_results.jsonl", name="Stage 10 Eval Holdout (100 rows)")

print("\n🎉 ALL EVALUATIONS COMPLETE! Download stage5_real_r1_eval.jsonl and stage10_eval_results.jsonl from Kaggle outputs.")
