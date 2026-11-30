"""Stage 3 — Verify Round 1 generated data (Post-Parser Fix)."""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, PROVENANCE_FIELDS
from verifier.run_verifier import verify_row
from pipeline.utils import load_jsonl, save_jsonl, log_run


def match_parent_seed(row: dict, seeds: list[dict]) -> str | None:
    """Link generated row back to its matching seed_v0 ID when applicable."""
    p_text = (row.get("prompt", "") + " " + row.get("bug_category", "") + " " + row.get("concept", "")).lower()

    signatures = [
        ("quicksort", "qb_quicksort_015"),
        ("bitcount", "qb_bitcount_001"),
        ("bucketsort", "qb_bucketsort_002"),
        ("pascal", "qb_pascal_012"),
        ("powerset", "qb_powerset_014"),
        ("sieve", "qb_sieve_017"),
        ("sqrt", "qb_sqrt_018"),
        ("lcs", "qb_lcs_009"),
        ("longest common subsequence", "qb_lcs_009"),
        ("gcd", "qb_gcd_005"),
        ("factors", "qb_get_factors_006"),
        ("bubble_sort", "hc_dbg_sorting_searching_001"),
        ("binary_search", "hc_dbg_sorting_searching_002"),
        ("fibonacci", "hc_dbg_recursion_base_case_002"),
        ("factorial", "hc_dbg_recursion_base_case_001"),
        ("leap_year", "hc_dbg_logic_error_002"),
        ("palindrome", "hc_dbg_logic_error_001"),
        ("reverse_words", "hc_dbg_string_manipulation_001"),
        ("vowel", "hc_dbg_string_manipulation_002"),
        ("sum_1_to_n", "hc_dbg_off_by_one_001"),
        ("stack", "concept_001"),
        ("queue", "concept_002"),
        ("assignment", "guardrail_001"),
        ("homework", "guardrail_002"),
    ]

    for sig, sid in signatures:
        if sig in p_text:
            return sid

    return None


def build_strict_dpo_pairs(verified_rows: list[dict], seeds: list[dict]) -> tuple[list[dict], int]:
    """Pair verified fixes with genuine failing attempts for the same seed."""
    seeds_by_id = {s["id"]: s for s in seeds}
    pairs = []
    unpaired_count = 0
    pair_idx = 1

    for r in verified_rows:
        if r.get("verifier_status") == "FAIL":
            pid = r.get("parent_seed_id")
            gold_seed = seeds_by_id.get(pid) if pid else None

            if gold_seed and gold_seed.get("fixed_code"):
                pair = {
                    "id": f"dpo_r1_{pair_idx:04d}",
                    "parent_seed_id": pid,
                    "bug_category": r.get("bug_category", "general"),
                    "source": "verified_r1_seed_linked_dpo",
                    "round": 1,
                    "prompt": r.get("prompt") or r.get("buggy_code", ""),
                    "chosen": gold_seed.get("fixed_code") + "\n\n" + gold_seed.get("explanation_hinglish", ""),
                    "rejected": r.get("response") or r.get("fixed_code", ""),
                    "chosen_verifier_status": "PASS",
                    "rejected_verifier_status": "FAIL",
                    "rejected_error": r.get("verifier_error", ""),
                }
                pairs.append(pair)
                pair_idx += 1
            else:
                unpaired_count += 1
                r["dpo_status"] = "unpaired_negative"

    return pairs, unpaired_count


def main():
    print("STAGE 3 — Re-Verify Round 1 Generated Data (Post-Parser Fix)")

    seeds = load_jsonl(DATA_DIR / "seed_v0.jsonl")
    print(f"Loaded {len(seeds)} seed rows for linkage")

    input_path = DATA_DIR / "generated_r1.jsonl"
    rows = load_jsonl(input_path)
    print(f"Loaded {len(rows)} newly parsed rows from {input_path}")

    verified_rows = []
    pass_count = 0
    fail_count = 0
    row_type_stats = {"debug": {"PASS": 0, "FAIL": 0}, "concept": {"PASS": 0, "FAIL": 0}, "guardrail": {"PASS": 0, "FAIL": 0}}

    print("\nExecuting sandbox verification and schema checks...")
    for i, row in enumerate(rows):
        parent_id = match_parent_seed(row, seeds)
        row["parent_seed_id"] = parent_id

        v_row = verify_row(row, timeout=3)
        v_row["round"] = 1
        v_row["model_version_tested"] = "base"

        rt = v_row.get("row_type", "debug")
        st = v_row.get("verifier_status", "FAIL")

        if rt in row_type_stats and st in row_type_stats[rt]:
            row_type_stats[rt][st] += 1

        for field in PROVENANCE_FIELDS:
            if field not in v_row:
                v_row[field] = None

        verified_rows.append(v_row)
        if st == "PASS":
            pass_count += 1
        else:
            fail_count += 1

        if (i + 1) % 100 == 0 or (i + 1) == len(rows):
            print(f"   [{i + 1}/{len(rows)}] Verified -> Cumulative PASS: {pass_count}, FAIL: {fail_count}")

    output_path = DATA_DIR / "verified_r1.jsonl"
    save_jsonl(verified_rows, output_path)

    pairs, unpaired = build_strict_dpo_pairs(verified_rows, seeds)
    pref_path = DATA_DIR / "verified_r1_preferences.jsonl"
    save_jsonl(pairs, pref_path)

    total = len(verified_rows)
    pass_rate = round(pass_count / max(total, 1) * 100, 2)

    print("STAGE 3 RE-VERIFICATION SUMMARY (TRUE NUMBERS):")
    print(f"  Total Processed:           {total}")
    print(f"  Overall Verified PASS:     {pass_count} ({pass_rate}%)")
    print(f"  Overall Verified FAIL:     {fail_count} ({100 - pass_rate:.2f}%)")
    print(f"\n  Breakdown by row_type:")
    for rt, counts in row_type_stats.items():
        sub_total = counts['PASS'] + counts['FAIL']
        sub_pct = round(counts['PASS'] / max(sub_total, 1) * 100, 1)
        print(f"    - {rt:<10}: PASS={counts['PASS']} ({sub_pct}%), FAIL={counts['FAIL']} (Total: {sub_total})")
    print(f"\n  DPO Preference Pairing:")
    print(f"    - Genuine Same-Problem Seed-Linked Pairs: {len(pairs)}")
    print(f"    - Unpairable FAIL Rows (Excluded):        {unpaired}")
    print(f"  Local Compute Cost:        0.0 credits ($0.00)")

    log_run(
        stage="stage3_reverify_r1",
        params={"input_rows": total, "idempotency_key": "codesaathi-r1-reverify"},
        result={
            "total_rows": total,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "pass_rate_pct": pass_rate,
            "row_type_breakdown": row_type_stats,
            "legitimate_dpo_pairs": len(pairs),
            "unpaired_negatives": unpaired,
        },
        cost=0.0,
    )


if __name__ == "__main__":
    main()
