"""Base vs V5 model comparator and local PEFT inference loader."""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BASE_MODEL_DIR,
    BASE_MODEL_NAME,
    FINAL_ADAPTER_DIR,
    FINAL_DATASET_ID,
    FINAL_EXPERIMENT_ID,
    FINAL_MODEL_VERSION,
    FIXED_CODE_HEADER,
)

V5_MODEL_INFO = {
    "version": FINAL_MODEL_VERSION,
    "experiment_id": FINAL_EXPERIMENT_ID,
    "dataset_id": FINAL_DATASET_ID,
    "adapter_dir": "data/models/v5_model_fixed",
    "base_model_dir": str(BASE_MODEL_DIR),
    "base_model_name": BASE_MODEL_NAME,
    "eval_holdout_score": "51%",
}

SAMPLE_BUGGY_CODE = """\
def sum_1_to_n(n):
    total = 0
    for i in range(1, n):   # BUG: range(1, n) excludes n
        total += i
    return total

print(sum_1_to_n(int(input())))
"""

SAMPLE_ERROR = "Failing test: input=5, expected 15, got 10"

SAMPLE_TEST_CASES = [
    {"input": "5", "expected_output": "15"},
    {"input": "1", "expected_output": "1"},
    {"input": "10", "expected_output": "55"},
]

CACHED_RESPONSES: dict[str, dict] = {
    "base": {
        "model_label": "Base Model (Qwen/Qwen3.5-2B, 17% Holdout)",
        "adapter_loaded": "None (adapter disabled / base weights only)",
        "explanation": (
            "The loop currently iterates `range(1, n)`. Let's adjust it to iterate over `range(0, n)` "
            "so all elements are included in the sum calculation."
        ),
        "fixed_code": (
            f"{FIXED_CODE_HEADER}\n"
            "def sum_1_to_n(n):\n"
            "    total = 0\n"
            "    for i in range(0, n):   # STILL WRONG: starts at 0, excludes n\n"
            "        total += i\n"
            "    return total\n\n"
            "print(sum_1_to_n(int(input())))\n"
        ),
        "concept": "off-by-one error",
        "row_type": "debug",
        "mode": "cached_preview",
    },
    "v5": {
        "model_label": f"CodeSaathi V5 (Locked Final — {FINAL_EXPERIMENT_ID[:8]}, 51% Holdout)",
        "adapter_loaded": "data/models/v5_model_fixed",
        "explanation": (
            "Arre bhai, yahan problem yeh hai ki Python ka `range(1, n)` upper bound `n` ko **exclude** "
            "karta hai (half-open interval `[1, n)`). Jab `n = 5` hota hai, loop sirf `1, 2, 3, 4` tak "
            "chalta hai aur `5` skip ho jata hai — isliye sum `10` mil raha hai instead of `15`.\n\n"
            "Fix simple hai: upper bound ko `n + 1` karo (`range(1, n + 1)`), jaise ek lift mein floor 1 "
            "se floor `n` tak sab floors cover karne hon toh button `n` ko include karna zaroori hai."
        ),
        "fixed_code": (
            f"{FIXED_CODE_HEADER}\n"
            "def sum_1_to_n(n):\n"
            "    total = 0\n"
            "    for i in range(1, n + 1):  # Include n in inclusive range\n"
            "        total += i\n"
            "    return total\n\n"
            "print(sum_1_to_n(int(input())))\n"
        ),
        "concept": "off-by-one loop boundary",
        "row_type": "debug",
        "mode": "cached_preview",
    },
}

_LOADED_PIPELINE: dict | None = None


def get_runtime_device_status() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "cuda_available": True,
                "device": "cuda:0",
                "device_name": torch.cuda.get_device_name(0),
                "vram_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024**2),
            }
    except Exception:
        pass
    return {
        "cuda_available": False,
        "device": "cpu",
        "device_name": "CPU",
        "vram_mb": 0,
    }


def load_v5_comparator_models():
    """Load Base Qwen3.5-2B + V5 LoRA adapter (CUDA fp16, 8-bit OOM fallback, or CPU)."""
    global _LOADED_PIPELINE
    if _LOADED_PIPELINE is not None:
        return _LOADED_PIPELINE

    if not FINAL_ADAPTER_DIR.exists() or not (FINAL_ADAPTER_DIR / "adapter_model.safetensors").exists():
        raise FileNotFoundError(
            f"Locked V5 adapter not found at {FINAL_ADAPTER_DIR}. "
            "Expected data/models/v5_model_fixed/adapter_model.safetensors."
        )

    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_source = str(BASE_MODEL_DIR) if BASE_MODEL_DIR.exists() else BASE_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    t_load0 = time.time()
    cuda_ok = torch.cuda.is_available()
    device = "cuda:0" if cuda_ok else "cpu"

    if cuda_ok:
        device_name = torch.cuda.get_device_name(0)
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_source,
                dtype=torch.float16,
                device_map="cuda:0",
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            precision_mode = "fp16"
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower() and not isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            gc.collect()
            torch.cuda.empty_cache()
            base_model = AutoModelForCausalLM.from_pretrained(
                model_source,
                quantization_config=BitsAndBytesConfig(load_in_8bit=True),
                device_map="cuda:0",
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
            precision_mode = "8-bit fallback"
    else:
        device_name = "CPU"
        precision_mode = "fp32"
        base_model = AutoModelForCausalLM.from_pretrained(
            model_source,
            dtype=torch.float32,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

    peft_model = PeftModel.from_pretrained(base_model, str(FINAL_ADAPTER_DIR))
    peft_model.eval()
    load_s = round(time.time() - t_load0, 2)

    _LOADED_PIPELINE = {
        "tokenizer": tokenizer,
        "model": peft_model,
        "device": device,
        "device_info": f"{device_name} ({precision_mode})",
        "load_time_s": load_s,
        "base_source": model_source,
        "adapter_dir": str(FINAL_ADAPTER_DIR),
    }
    return _LOADED_PIPELINE


def _parse_generated_response(raw_text: str) -> tuple[str, str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    fixed_code = ""
    if blocks:
        for blk in blocks:
            if blk.strip().startswith(FIXED_CODE_HEADER):
                fixed_code = blk.strip()
                break
        if not fixed_code:
            fixed_code = blocks[-1].strip()
    else:
        fixed_code = "# No fenced Python block generated by model"

    explanation = re.sub(r"```.*?```", "", raw_text, flags=re.DOTALL).strip()
    return explanation or raw_text, fixed_code


def _build_fixed_code_stopper(tokenizer, prompt_len: int):
    """Stop once a closing fence appears after '# FIXED_CODE' to avoid generating trailing test cases."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _FixedCodeStopCriteria(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs) -> bool:
            gen_ids = input_ids[0][prompt_len:]
            if len(gen_ids) < 20:
                return False
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if FIXED_CODE_HEADER not in text:
                return False
            after_header = text.split(FIXED_CODE_HEADER, 1)[1]
            return after_header.count("```") >= 1

    return StoppingCriteriaList([_FixedCodeStopCriteria()])


def generate_live_response(
    model_variant: str,
    buggy_code: str,
    error_msg: str,
    max_new_tokens: int = 420,
) -> dict:
    import torch

    bundle = load_v5_comparator_models()
    tokenizer = bundle["tokenizer"]
    peft_model = bundle["model"]
    device = bundle["device"]

    # Match user-only prompt format from train_v5_sft.jsonl (no system prompt)
    user_prompt = (
        f"Bhai, mera code run nahi ho raha hai aur bug aa raha hai. Please help me fix it:\n\n"
        f"```python\n{buggy_code.strip()}\n```\n"
        f"Error: {error_msg.strip()}"
    )
    messages = [{"role": "user", "content": user_prompt}]
    formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(formatted, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    eos_ids = [tokenizer.eos_token_id, 248046]  # 248046 = Qwen3.5 <|im_end|>
    stopper = _build_fixed_code_stopper(tokenizer, prompt_len)

    t0 = time.time()
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": 0.2,
        "top_p": 0.9,
        "do_sample": True,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
        "stopping_criteria": stopper,
    }
    if model_variant == "base":
        with peft_model.disable_adapter():
            with torch.no_grad():
                out = peft_model.generate(**inputs, **gen_kwargs)
    else:
        with torch.no_grad():
            out = peft_model.generate(**inputs, **gen_kwargs)

    dt = round(time.time() - t0, 2)
    gen_tokens = out[0][prompt_len:]
    raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    explanation, fixed_code = _parse_generated_response(raw_text)

    return {
        "model_label": "Base Model (Qwen/Qwen3.5-2B)" if model_variant == "base" else f"CodeSaathi V5 ({FINAL_EXPERIMENT_ID[:8]})",
        "adapter_loaded": "Disabled (Base weights)" if model_variant == "base" else "data/models/v5_model_fixed",
        "explanation": explanation,
        "fixed_code": fixed_code,
        "raw_response": raw_text,
        "concept": "live V5 inference" if model_variant != "base" else "live base baseline",
        "row_type": "debug",
        "generation_time_s": dt,
        "tokens_generated": int(len(gen_tokens)),
        "device_info": bundle["device_info"],
        "mode": "live_peft",
    }


def get_model_response(
    model_id: str,
    buggy_code: str,
    error_msg: str,
    language: str = "python",
    live: bool = False,
) -> dict:
    """Return Base or V5 response; maps legacy trained/r1/r2 tags to V5."""
    tag = model_id.split("/")[-1].lower() if "/" in model_id else model_id.lower()
    variant = "base" if tag == "base" else "v5"

    if live:
        return generate_live_response(variant, buggy_code, error_msg)

    return CACHED_RESPONSES[variant]


def format_hinglish_response(response: dict) -> str:
    lines = [
        f"**Adapter / Checkpoint:** `{response.get('adapter_loaded', 'N/A')}`",
        f"**Underlying Concept:** `{response.get('concept', 'N/A')}`",
    ]
    if response.get("mode") == "live_peft":
        lines.append(
            f"**Hardware & Timing:** `{response.get('device_info', 'GPU')}` — "
            f"`{response.get('generation_time_s', '?')}s` ({response.get('tokens_generated', '?')} tokens)"
        )
    lines.extend([
        "",
        "**Hinglish Diagnosis & Reasoning:**",
        response.get("explanation", ""),
        "",
    ])
    return "\n".join(lines)
