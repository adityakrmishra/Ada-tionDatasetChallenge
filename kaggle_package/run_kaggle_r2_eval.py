# ==============================================================================
# CodeSaathi: Round 2 GPU Evaluation on Kaggle (Stage 10 Holdout Benchmark)
# Model Checkpoint: ad6df4a3-3598-4e25-a3e6-e7c8d42cc182 (Qwen/Qwen3.5-2B LoRA R2)
# Trained on: 1,321 Verified Rows (+194 string_manipulation, +53 logic_error)
# ==============================================================================
# Run this notebook with GPU enabled (Settings -> Accelerator -> GPU T4 x1 or x2)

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

# 2. Locate Data & Adapter Files
KAGGLE_INPUT_DIR = Path("/kaggle/input")
WORKING_DIR = Path("/kaggle/working")

possible_adapter_paths = [
    WORKING_DIR / "r2_lora_adapter",
    KAGGLE_INPUT_DIR / "r2_lora_adapter",
    KAGGLE_INPUT_DIR / "codesaathi-r2-data" / "r2_lora_adapter",
    KAGGLE_INPUT_DIR / "codesaathi-r2-kaggle-data" / "r2_lora_adapter",
    KAGGLE_INPUT_DIR / "codesaathi-data" / "r2_lora_adapter",
]

adapter_dir = None
for p in possible_adapter_paths:
    if p.exists() and (p / "adapter_model.safetensors").exists():
        adapter_dir = p
        break

if not adapter_dir:
    for root, dirs, files in os.walk("/kaggle"):
        if "adapter_model.safetensors" in files and "r2" in root.lower():
            adapter_dir = Path(root)
            break

print(f"🎯 Using R2 LoRA Adapter from: {adapter_dir}")

possible_holdout_paths = [
    WORKING_DIR / "data" / "eval_holdout.jsonl",
    KAGGLE_INPUT_DIR / "data" / "eval_holdout.jsonl",
    KAGGLE_INPUT_DIR / "codesaathi-r2-data" / "data" / "eval_holdout.jsonl",
    KAGGLE_INPUT_DIR / "codesaathi-r2-kaggle-data" / "data" / "eval_holdout.jsonl",
    KAGGLE_INPUT_DIR / "codesaathi-data" / "data" / "eval_holdout.jsonl",
]

eval_holdout_path = None
for p in possible_holdout_paths:
    if p.exists():
        eval_holdout_path = p
        break

if not eval_holdout_path:
    for root, dirs, files in os.walk("/kaggle"):
        if "eval_holdout.jsonl" in files:
            eval_holdout_path = Path(root) / "eval_holdout.jsonl"
            break

print(f"🎯 Using Eval Holdout from: {eval_holdout_path}")

# 3. Load Base Model and Merge R2 LoRA
BASE_MODEL_NAME = "Qwen/Qwen3.5-2B"
print(f"\n📥 Loading Base Model: {BASE_MODEL_NAME} from Hugging Face...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=torch_dtype,
    device_map="auto" if torch.cuda.is_available() else None,
    trust_remote_code=True
)

print(f"🔄 Merging R2 LoRA weights from {adapter_dir}...")
peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
model = peft_model.merge_and_unload()
model.eval()
print("✅ R2 Model successfully fused and ready for evaluation!")

# 4. Helper Sandbox Runner
def run_code_sandboxed(code: str, test_input: str, timeout: int = 3) -> dict:
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        f_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, f_path],
            input=test_input,
            text=True,
            capture_output=True,
            timeout=timeout
        )
        return {"status": "PASS" if proc.returncode == 0 else "FAIL", "stdout": proc.stdout, "stderr": proc.stderr}
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "stdout": "", "stderr": "Execution timeout"}
    except Exception as e:
        return {"status": "FAIL", "stdout": "", "stderr": str(e)}
    finally:
        try:
            os.remove(f_path)
        except Exception:
            pass

def extract_and_validate_fixed_code(text: str):
    import re
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    for m in matches:
        if "# FIXED_CODE" in m or "def " in m:
            lines = m.strip().splitlines()
            code_lines = [l for l in lines if l.strip() != "# FIXED_CODE"]
            return True, "\n".join(code_lines).strip(), ""
    return False, "", "No valid python code found"

def extract_func_defs(code: str):
    import ast
    try:
        tree = ast.parse(code)
        func_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        return func_names, code
    except Exception:
        return [], code

def generate_completion(prompt_text, max_new_tokens=220):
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

# 5. Sanity Check on GPU
print("\n" + "="*70)
print("🔍 SANITY CHECK ON GPU (R2 MERGED MODEL)")
print("="*70)
test_prompt = "Bhai, mera string reverse karne ka code crash ho raha hai TypeError se. Ye dekho:\ndef rev(s):\n    s[0] = 'a'\n    return s\nprint(rev('hello'))"
t0 = time.time()
sample_out = generate_completion(test_prompt, max_new_tokens=150)
print(f"Generation took {time.time() - t0:.2f}s:")
print(sample_out[:350] + "...")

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
        if row_type == "debug":
            prompt = f"Bhai yeh code chal nahi raha hai. Kya dikkat hai aur kaise fix karein?\n\n{buggy_code}"
        elif row_type == "concept":
            concept_title = row.get("concept", buggy_code)
            prompt = f"Bhai, {concept_title} ka concept simple Hinglish mein samjha do ek relatable analogy ke saath."
        else:
            prompt = row.get("prompt", buggy_code)
        
        t0_row = time.time()
        resp = generate_completion(prompt, max_new_tokens=220)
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
            hinglish_words = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai", "namaste", "samajh", "aata"]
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

# 7. Run Stage 10 Evaluation on Holdout Set (100 rows)
holdout_results = evaluate_dataset(eval_holdout_path, str(WORKING_DIR / "stage10_r2_eval_results.jsonl"), name="Stage 10 R2 Eval Holdout (100 rows)")

print("\n🎉 R2 EVALUATION COMPLETE! Download stage10_r2_eval_results.jsonl from Kaggle outputs.")
