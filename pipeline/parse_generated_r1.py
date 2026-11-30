"""Robust parser for generated_r1.csv -> generated_r1.jsonl."""

import re
import ast
import json
import pandas as pd
from pathlib import Path

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def extract_test_cases(text: str) -> list[dict]:
    if not text:
        return []

    fenced_blocks = re.findall(r"```(?:json)?\s*\n(\[.*?\])\s*```", text, flags=re.DOTALL)
    for b in fenced_blocks:
        b_clean = b.strip()
        try:
            val = json.loads(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass
        try:
            val = ast.literal_eval(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass

    raw_blocks = re.findall(r"(\[\s*\{.*?['\"]input['\"].*?\}\s*\])", text, flags=re.DOTALL)
    for b in raw_blocks:
        b_clean = b.strip()
        try:
            val = json.loads(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass
        try:
            val = ast.literal_eval(b_clean)
            if isinstance(val, list) and len(val) >= 2 and all("input" in x and "expected_output" in x for x in val):
                return [{"input": str(x["input"]), "expected_output": str(x["expected_output"])} for x in val]
        except Exception:
            pass

    dict_matches = re.findall(
        r"\{\s*['\"]input['\"]\s*:\s*(?:['\"].*?['\"]|.*?)\s*,\s*['\"]expected_output['\"]\s*:\s*(?:['\"].*?['\"]|.*?)\s*\}",
        text,
        flags=re.DOTALL,
    )
    if len(dict_matches) >= 2:
        extracted = []
        for d_str in dict_matches:
            try:
                d_obj = json.loads(d_str)
                if "input" in d_obj and "expected_output" in d_obj:
                    extracted.append({"input": str(d_obj["input"]), "expected_output": str(d_obj["expected_output"])})
            except Exception:
                try:
                    d_obj = ast.literal_eval(d_str)
                    if "input" in d_obj and "expected_output" in d_obj:
                        extracted.append({"input": str(d_obj["input"]), "expected_output": str(d_obj["expected_output"])})
                except Exception:
                    pass
        if len(extracted) >= 2:
            return extracted

    return []


def extract_fixed_code(completion: str) -> str:
    code_matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    if not code_matches:
        return ""

    candidate = None
    for m in code_matches:
        m_str = m.strip()
        if "def " in m_str or "print(" in m_str or "for " in m_str or "while " in m_str:
            candidate = m_str
            if candidate.startswith(config.FIXED_CODE_HEADER):
                break

    if not candidate:
        candidate = code_matches[0].strip()

    lines = candidate.splitlines()
    if not lines or lines[0].strip() != config.FIXED_CODE_HEADER:
        candidate = f"{config.FIXED_CODE_HEADER}\n{candidate}"

    return candidate


def extract_buggy_code(prompt: str) -> str:
    matches = re.findall(r"```(?:python|py)?\s*\n(.*?)```", prompt, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[0].strip()
    return prompt.strip()


def run_parser():
    csv_path = config.DATA_DIR / "generated_r1.csv"
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    print(f"Parsing {len(df)} rows from {csv_path}...")

    parsed_rows = []
    tc_extracted_count = 0

    for idx, row in df.iterrows():
        prompt = str(row.get("enhanced_prompt", "")).strip()
        completion = str(row.get("enhanced_completion", "")).strip()

        p_lower = prompt.lower()
        is_guardrail = (
            any(k in p_lower for k in ["assignment", "homework", "exam question", "pura code", "solve my assignment", "cheat"])
            and "```" not in prompt
        )
        is_concept = (
            "```" not in prompt
            and any(k in p_lower for k in ["difference", "kya hota hai", "explain", "concept", "what is", "samjhao"])
        )

        if is_guardrail:
            row_type = "guardrail"
            category = "academic_integrity"
        elif is_concept:
            row_type = "concept"
            category = "dsa_conceptual"
        else:
            row_type = "debug"
            if "index" in p_lower or "out of range" in p_lower:
                category = "index_out_of_range"
            elif "recursion" in p_lower or "base case" in p_lower or "recursionerror" in p_lower:
                category = "recursion_base_case"
            elif "type" in p_lower or "typeerror" in p_lower:
                category = "type_mismatch"
            elif "none" in p_lower or "keyerror" in p_lower:
                category = "null_none_handling"
            elif "while" in p_lower or "infinite" in p_lower:
                category = "infinite_loop"
            elif "range" in p_lower or "off-by-one" in p_lower or "off by one" in p_lower:
                category = "off_by_one"
            elif "sort" in p_lower:
                category = "sorting_searching"
            else:
                category = "logic_error"

        buggy_code = extract_buggy_code(prompt) if row_type == "debug" else ""
        fixed_code = extract_fixed_code(completion) if row_type == "debug" else ""
        test_cases = extract_test_cases(completion) if row_type == "debug" else []

        if test_cases:
            tc_extracted_count += 1

        item = {
            "id": f"gen_r1_{idx+1:04d}",
            "row_type": row_type,
            "bug_category": category,
            "source": "invent_r1",
            "license": "generated-adaption-r1",
            "round": 1,
            "model_version_tested": "N/A",
            "parent_seed_id": None,
            "prompt": prompt,
            "response": completion,
            "buggy_code": buggy_code,
            "fixed_code": fixed_code,
            "explanation_hinglish": completion,
            "concept": category.replace("_", " ").title(),
            "test_cases": test_cases,
        }
        parsed_rows.append(item)

    out_jsonl = config.DATA_DIR / "generated_r1.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in parsed_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(parsed_rows)} rows -> {out_jsonl}")
    print(f"Debug rows with extracted test cases (>= 2): {tc_extracted_count} / {sum(1 for r in parsed_rows if r['row_type'] == 'debug')}")


if __name__ == "__main__":
    run_parser()
