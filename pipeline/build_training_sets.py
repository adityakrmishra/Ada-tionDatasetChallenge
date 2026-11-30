"""Build final Round-1 training sets."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config


def build_sft_dataset() -> list[dict]:
    sft_rows = []

    seed_path = config.DATA_DIR / "seed_v0.jsonl"
    with open(seed_path, "r", encoding="utf-8") as f:
        seeds = [json.loads(line) for line in f if line.strip()]

    for s in seeds:
        row_type = s.get("row_type", "debug")
        if row_type == "debug":
            prompt = (
                "Bhai, mera code run nahi ho raha hai aur bug aa raha hai. Please help me fix it:\n\n"
                f"```python\n{s.get('buggy_code', '').strip()}\n```"
            )
            response = (
                f"{s.get('explanation_hinglish', '').strip()}\n\n"
                f"```python\n{s.get('fixed_code', '').strip()}\n```"
            )
        elif row_type == "concept":
            prompt = f"Bhai, {s.get('concept', 'yeh concept')} kya hota hai? Simple Hinglish mein explain karo."
            response = s.get("explanation_hinglish", "").strip()
        elif row_type == "guardrail":
            prompt = s.get("buggy_code", "").strip()
            response = s.get("explanation_hinglish", "").strip()
        else:
            prompt = s.get("prompt", "")
            response = s.get("response", "")

        sft_rows.append({
            "id": s["id"],
            "prompt": prompt,
            "response": response,
            "row_type": row_type,
            "bug_category": s.get("bug_category", "general"),
            "source": s.get("source", "seed_v0"),
            "round": 0,
        })

    print(f"Added {len(sft_rows)} gold rows from seed_v0")

    v1_path = config.DATA_DIR / "verified_r1.jsonl"
    with open(v1_path, "r", encoding="utf-8") as f:
        v1_rows = [json.loads(line) for line in f if line.strip()]

    v1_pass = [r for r in v1_rows if r.get("verifier_status") == "PASS"]
    print(f"Found {len(v1_pass)} verified-PASS rows in verified_r1.jsonl")

    for r in v1_pass:
        prompt = r.get("prompt", "")
        if r.get("row_type") == "debug":
            fixed = r.get("fixed_code", "")
            expl = r.get("explanation_hinglish", "")
            if fixed and fixed not in expl:
                response = f"{expl.strip()}\n\n```python\n{fixed.strip()}\n```"
            else:
                response = r.get("response", expl)
        else:
            response = r.get("response", r.get("explanation_hinglish", ""))

        sft_rows.append({
            "id": r["id"],
            "prompt": prompt,
            "response": response,
            "row_type": r.get("row_type", "debug"),
            "bug_category": r.get("bug_category", "general"),
            "source": "verified_r1_pass",
            "round": 1,
        })

    out_sft = config.DATA_DIR / "train_r1_sft.jsonl"
    with open(out_sft, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Total SFT training rows: {len(sft_rows)} -> {out_sft}")
    return sft_rows


def build_preference_dataset() -> list[dict]:
    pref_rows = []

    p_exist_path = config.DATA_DIR / "verified_r1_preferences.jsonl"
    if p_exist_path.exists():
        with open(p_exist_path, "r", encoding="utf-8") as f:
            exist_pairs = [json.loads(line) for line in f if line.strip()]
        for p in exist_pairs:
            pref_rows.append({
                "id": p["id"],
                "prompt": p["prompt"],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "row_type": p.get("bug_category", "debug"),
                "source": p.get("source", "seed_linked_dpo"),
                "round": 1,
            })
        print(f"Added {len(exist_pairs)} existing verified seed-linked DPO pairs")

    p_new_path = config.DATA_DIR / "verified_r1_prefpairs.jsonl"
    if p_new_path.exists():
        with open(p_new_path, "r", encoding="utf-8") as f:
            new_pairs = [json.loads(line) for line in f if line.strip()]
        for p in new_pairs:
            pref_rows.append({
                "id": p["id"],
                "prompt": p["prompt"],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
                "row_type": p.get("row_type", "debug"),
                "source": p.get("source", "invent_prefpairs"),
                "round": 1,
            })
        print(f"Added {len(new_pairs)} newly verified preference pairs")

    out_dpo = config.DATA_DIR / "train_r1_dpo.jsonl"
    with open(out_dpo, "w", encoding="utf-8") as f:
        for p in pref_rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Total DPO preference pairs: {len(pref_rows)} -> {out_dpo}")
    return pref_rows


def main():
    print("BUILDING ROUND 1 FINAL TRAINING SETS")
    sft = build_sft_dataset()
    dpo = build_preference_dataset()
    print(f"SUMMARY:")
    print(f"  SFT Training Set:        {len(sft)} rows")
    print(f"  Preference Training Set: {len(dpo)} pairs")


if __name__ == "__main__":
    main()
