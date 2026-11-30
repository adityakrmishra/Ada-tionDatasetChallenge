"""Stage 5: Authentic Error Mining on Real Fine-Tuned R1 Model."""

import os
import sys
import json
import time
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
# Cap CPU threads to 6 P-cores on Intel hybrid CPUs
torch.set_num_threads(6)

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from verifier.sandbox import run_code_sandboxed
from verifier.run_verifier import extract_and_validate_fixed_code
from pipeline.stage3_verify_debug_pilot_v2 import extract_func_defs, extract_tcs_robust

BASE_MODEL_DIR = PROJECT_ROOT / "data" / "models" / "base_qwen3.5_2b"
LORA_ADAPTER_DIR = PROJECT_ROOT / "data" / "models" / "r1_model"
PROBE_SET_PATH = PROJECT_ROOT / "data" / "probe_set.jsonl"
OUTPUT_EVAL_PATH = PROJECT_ROOT / "data" / "stage5_real_r1_eval.jsonl"


def load_merged_r1_model():
    print(f"\nLoading Tokenizer from {BASE_MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Base Model from {BASE_MODEL_DIR} in bfloat16...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    print(f"Base model loaded in {time.time() - t0:.1f}s")

    print(f"Applying LoRA Adapter from {LORA_ADAPTER_DIR}...")
    peft_model = PeftModel.from_pretrained(base_model, str(LORA_ADAPTER_DIR))

    print("Merging LoRA weights into base weights for fast CPU inference...")
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    print("Model ready!")
    return tokenizer, merged_model


def generate_response(tokenizer, model, prompt_text, max_new_tokens=120):
    messages = [
        {"role": "system", "content": "You are CodeSaathi, an expert Python debugging mentor who teaches in natural, conversational Hinglish. Provide brief explanation and verified fixed code."},
        {"role": "user", "content": prompt_text}
    ]
    formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted_prompt, return_tensors="pt")

    eos_ids = [tokenizer.eos_token_id, 248046]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id
        )
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()


def run_evaluation(tokenizer, model):
    with open(PROBE_SET_PATH, "r", encoding="utf-8") as f:
        probes = [json.loads(line) for line in f]
    print(f"\nLoaded {len(probes)} probes from {PROBE_SET_PATH}")

    # Resume from partial results file if present
    existing_ids = set()
    results = []
    if OUTPUT_EVAL_PATH.exists():
        with open(OUTPUT_EVAL_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    results.append(item)
                    existing_ids.add(item["id"])
        print(f"Resuming: {len(existing_ids)} rows already evaluated in {OUTPUT_EVAL_PATH}")

    category_results = Counter()
    category_totals = Counter()

    for r in results:
        cat = r.get("bug_category", "general")
        category_totals[cat] += 1
        if r.get("status") == "PASS":
            category_results[cat] += 1

    for idx, row in enumerate(probes):
        row_id = row.get("id")
        if row_id in existing_ids:
            continue

        row_type = row.get("row_type", "debug")
        cat = row.get("bug_category", "general")
        category_totals[cat] += 1

        if row_type == "debug":
            buggy_code = row.get("buggy_code", "")
            prompt = f"Bhai yeh code chal nahi raha hai. Kya dikkat hai aur kaise fix karein?\n\n{buggy_code}"
        else:
            prompt = row.get("concept", row.get("buggy_code", ""))

        print(f"[{idx+1}/{len(probes)}] {row_id} ({row_type} / {cat})...", end=" ", flush=True)
        t0 = time.time()
        resp = generate_response(tokenizer, model, prompt, max_new_tokens=120)
        gen_time = time.time() - t0

        is_pass = False
        verdict_reason = ""

        if row_type == "debug":
            valid_c, code_c, err_c = extract_and_validate_fixed_code(resp)
            tcs = row.get("test_cases", [])

            if not valid_c:
                import re
                blocks = re.findall(r"```python\s*(.*?)\s*```", resp, re.DOTALL)
                if blocks:
                    code_c = blocks[-1]
                    valid_c = True
                else:
                    verdict_reason = f"No valid code: {err_c}"

            if valid_c and tcs:
                res_a = [run_code_sandboxed(code=code_c, test_input=tc.get("input", ""), timeout=3, language="python") for tc in tcs]
                if all(r["status"] == "PASS" and r["stdout"].strip() == str(tc.get("expected_output", "")).strip() for r, tc in zip(res_a, tcs)):
                    is_pass = True
                    verdict_reason = "PASS (Path A)"
                else:
                    func_names, clean_code = extract_func_defs(code_c)
                    if func_names:
                        main_func = func_names[0]
                        res_b = []
                        for tc in tcs:
                            inp = str(tc.get("input", "")).strip()
                            harness = f"{clean_code}\nprint({main_func}({inp}))"
                            res_b.append(run_code_sandboxed(code=harness, test_input="", timeout=3, language="python"))
                        if all(r["status"] == "PASS" and r["stdout"].strip() == str(tc.get("expected_output", "")).strip() for r, tc in zip(res_b, tcs)):
                            is_pass = True
                            verdict_reason = "PASS (Path B)"
                        else:
                            first_fail = next((r for r in res_b if r["status"] != "PASS" or r["stdout"].strip() != tc.get("expected_output", "")), res_a[0])
                            verdict_reason = f"Execution Fail: {first_fail.get('stderr') or first_fail.get('stdout') or 'Mismatch'}"
                    else:
                        first_fail = res_a[0]
                        verdict_reason = f"Execution Fail: {first_fail.get('stderr') or first_fail.get('stdout') or 'Mismatch'}"
            elif not tcs:
                is_pass = True
                verdict_reason = "PASS (no test cases)"
        else:
            hinglish_markers = ["dekho", "hai", "karo", "hota", "yeh", "karein", "kaise", "samjho", "bhai"]
            has_hinglish = any(m in resp.lower() for m in hinglish_markers)
            is_pass = len(resp.split()) >= 12 and has_hinglish
            verdict_reason = "PASS (Rubric)" if is_pass else "FAIL (Rubric criteria)"

        print(f"-> {verdict_reason} ({gen_time:.1f}s)")
        if is_pass:
            category_results[cat] += 1

        item = {
            "id": row_id,
            "row_type": row_type,
            "bug_category": cat,
            "prompt": prompt,
            "response": resp,
            "status": "PASS" if is_pass else "FAIL",
            "verdict_reason": verdict_reason,
            "gen_time": gen_time
        }
        results.append(item)

        with open(OUTPUT_EVAL_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return results, category_results, category_totals


if __name__ == "__main__":
    tokenizer, model = load_merged_r1_model()
    results, cat_results, cat_totals = run_evaluation(tokenizer, model)

    total_pass = sum(1 for r in results if r["status"] == "PASS")
    print("STAGE 5 REAL R1 EVALUATION SUMMARY")
    print(f"Overall Probe Accuracy: {total_pass}/{len(results)} ({total_pass/len(results)*100:.1f}%)")
    print("\nPer-Category Breakdown:")
    for cat, total in sorted(cat_totals.items(), key=lambda x: x[1], reverse=True):
        passed = cat_results[cat]
        fail = total - passed
        print(f"  - {cat:25s}: {passed}/{total} passed ({passed/total*100:.1f}%) | {fail} failures")
