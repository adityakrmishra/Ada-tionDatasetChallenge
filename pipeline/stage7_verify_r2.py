"""Stage 7 — Verify Round 2 generated data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR
from pipeline.utils import load_jsonl, save_jsonl, log_run


def main():
    print("STAGE 7 — Verify Round 2")

    input_path = DATA_DIR / "generated_r2.jsonl"
    try:
        rows = load_jsonl(input_path)
        print(f"Loaded {len(rows)} rows from {input_path}")
    except FileNotFoundError:
        print(f"{input_path} not found — run stage6 first")
        sys.exit(1)

    try:
        from verifier.run_verifier import verify_single
    except ImportError:
        print("Verifier module not found.")
        sys.exit(1)

    pass_count = 0
    fail_count = 0
    error_count = 0
    verified_rows = []

    for i, row in enumerate(rows):
        print(f"\r Verifying {i + 1}/{len(rows)}...", end="", flush=True)

        buggy_code = row.get("buggy_code", "")
        fixed_code = row.get("fixed_code", "")
        test_case = row.get("test_case", {})
        language = row.get("language", "python")

        try:
            result = verify_single(
                buggy_code=buggy_code,
                proposed_fix=fixed_code,
                test_case=test_case,
                language=language,
            )
            status = result.get("status", "FAIL")
        except Exception as e:
            status = "ERROR"
            result = {"status": "ERROR", "error": str(e)}
            error_count += 1

        row["verifier"] = status.lower()
        row["round"] = 2
        row["verifier_details"] = result
        verified_rows.append(row)

        if status == "PASS":
            pass_count += 1
        elif status == "FAIL":
            fail_count += 1

    print()

    output_path = DATA_DIR / "verified_r2.jsonl"
    save_jsonl(verified_rows, output_path)

    total = len(verified_rows)
    print(f"Verification Summary (Round 2)")
    print(f"  Total:   {total}")
    print(f"  PASS:    {pass_count}  ({100 * pass_count / max(total, 1):.1f}%)")
    print(f"  FAIL:    {fail_count}  ({100 * fail_count / max(total, 1):.1f}%)")
    print(f"  ERROR:   {error_count}  ({100 * error_count / max(total, 1):.1f}%)")

    log_run(
        stage="stage7_verify_r2",
        params={"input_path": str(input_path), "total_rows": total},
        result={
            "output_path": str(output_path),
            "pass_count": pass_count,
            "fail_count": fail_count,
            "error_count": error_count,
            "pass_rate": round(pass_count / max(total, 1), 4),
        },
    )
    print("\nStage 7 complete.")


if __name__ == "__main__":
    main()
