"""Stage 1 — Prepare seed data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, SEEDS_DIR
from pipeline.utils import load_jsonl, save_jsonl, log_run


def deduplicate_by_code(rows: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for row in rows:
        code = row.get("buggy_code", "").strip()
        if code and code not in seen:
            seen.add(code)
            unique.append(row)
    removed = len(rows) - len(unique)
    if removed:
        print(f"Removed {removed} duplicate(s) by exact code match")
    return unique


def tag_row(row: dict, source: str) -> dict:
    row.setdefault("source", source)
    row.setdefault("round", 0)
    if source == "hand_written":
        row.setdefault("license", "Apache-2.0")
    elif source == "codenet":
        row.setdefault("license", "see_codenet")
    return row


def main():
    print("STAGE 1 — Prepare Seeds")

    all_rows: list[dict] = []

    hw_path = SEEDS_DIR / "hand_written_seeds.jsonl"
    try:
        hw = load_jsonl(hw_path)
        print(f"Loaded {len(hw)} hand-written seeds from {hw_path}")
        for row in hw:
            tag_row(row, "hand_written")
        all_rows.extend(hw)
    except FileNotFoundError:
        print(f"Required file not found: {hw_path}")
        sys.exit(1)

    cn_path = SEEDS_DIR / "codenet_filtered.jsonl"
    if cn_path.exists():
        cn = load_jsonl(cn_path)
        print(f"Loaded {len(cn)} CodeNet seeds from {cn_path}")
        for row in cn:
            tag_row(row, "codenet")
        all_rows.extend(cn)
    else:
        print(f"Optional CodeNet file not found, skipping: {cn_path}")

    print(f"\nTotal rows before dedup: {len(all_rows)}")
    deduped = deduplicate_by_code(all_rows)
    print(f"Total rows after dedup: {len(deduped)}")

    output_path = DATA_DIR / "seed_v0.jsonl"
    save_jsonl(deduped, output_path)

    log_run(
        stage="stage1_prepare_seeds",
        params={
            "hand_written_count": len([r for r in deduped if r.get("source") == "hand_written"]),
            "codenet_count": len([r for r in deduped if r.get("source") == "codenet"]),
        },
        result={
            "output_path": str(output_path),
            "total_rows": len(deduped),
        },
    )
    print("\nStage 1 complete.")


if __name__ == "__main__":
    main()
