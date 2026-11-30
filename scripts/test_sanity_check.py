import os
import sys
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL_DIR = Path("data/models/base_qwen3.5_2b").resolve()
LORA_ADAPTER_DIR = Path("data/models/r1_model").resolve()

def main():
    print("STEP 1: LOADING & MERGING R1 LORA CHECKPOINT ONTO QWEN/QWEN3.5-2B")

    print(f"Loading Tokenizer from {BASE_MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(str(BASE_MODEL_DIR))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading Base Model from {BASE_MODEL_DIR} in bfloat16...")
    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        str(BASE_MODEL_DIR),
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    print(f"Base model loaded in {time.time() - t0:.1f}s")

    print(f"Applying LoRA Adapter from {LORA_ADAPTER_DIR}...")
    t0 = time.time()
    peft_model = PeftModel.from_pretrained(base_model, str(LORA_ADAPTER_DIR))
    print(f"LoRA adapter attached in {time.time() - t0:.1f}s")

    print("Merging LoRA adapter into base model weights...")
    t0 = time.time()
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    print(f"Merged and unloaded in {time.time() - t0:.1f}s")

    print("SANITY CHECK TEST PROMPT INFERENCE")
    prompt = (
        "Bhai yeh code chal nahi raha hai. Kya dikkat hai aur kaise fix karein?\n\n"
        "```python\n"
        "def get_item(lst, idx):\n"
        "    return lst[idx]\n"
        "print(get_item([10, 20], 5))\n"
        "```"
    )
    print(f"PROMPT:\n{prompt}\n")

    messages = [
        {"role": "system", "content": "You are CodeSaathi, an expert Python debugging mentor who teaches in natural, conversational Hinglish. Explain bugs simply and provide verified fixed code."},
        {"role": "user", "content": prompt}
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        formatted_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        formatted_prompt = f"System: {messages[0]['content']}\nUser: {messages[1]['content']}\nAssistant:"

    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    print("Generating response (CPU)...")
    t0 = time.time()
    with torch.no_grad():
        outputs = merged_model.generate(
            **inputs,
            max_new_tokens=180,
            temperature=0.2,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    gen_time = time.time() - t0
    gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    print(f"\nRAW RESPONSE ({gen_time:.1f}s, {len(gen_tokens)} tokens, {len(gen_tokens)/gen_time:.1f} tok/s):")
    print(response_text)

if __name__ == "__main__":
    main()
