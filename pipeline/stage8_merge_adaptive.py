"""Stage 8 — Merge & Adaptive Data with guardrail preservation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, DEDUP_COSINE_THRESHOLD
from pipeline.utils import (
    get_adaption_client,
    load_jsonl,
    save_jsonl,
    log_run,
    poll_until_complete,
)


def semantic_dedup(rows: list[dict], threshold: float = 0.95) -> list[dict]:
    if len(rows) <= 1:
        return rows

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np

    texts = []
    for row in rows:
        parts = [
            row.get("buggy_code", ""),
            row.get("fixed_code", ""),
            row.get("explanation_hinglish", ""),
        ]
        texts.append(" ".join(parts))

    print(f"Computing TF-IDF for {len(texts)} rows...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)

    print(f"Computing pairwise cosine similarity...")
    sim_matrix = cosine_similarity(tfidf_matrix)

    to_remove = set()
    for i in range(len(rows)):
        if i in to_remove:
            continue
        for j in range(i + 1, len(rows)):
            if j in to_remove:
                continue
            if sim_matrix[i, j] >= threshold:
                to_remove.add(j)

    deduped = [row for idx, row in enumerate(rows) if idx not in to_remove]
    removed = len(rows) - len(deduped)
    print(f"Semantic dedup removed {removed} near-duplicates (threshold={threshold})")
    return deduped


def identify_guardrail_rows(rows: list[dict]) -> list[dict]:
    guardrails = []
    for row in rows:
        explanation = row.get("explanation_hinglish", "").lower()
        category = row.get("category", "").lower()
        if any(
            keyword in explanation
            for keyword in [
                "assignment dump",
                "sirf copy paste",
                "assignment paste",
                "refuse",
                "just copying",
            ]
        ) or "guardrail" in category:
            guardrails.append(row)
    return guardrails


def main():
    print("STAGE 8 — Merge & Adaptive Data")

    client = get_adaption_client()

    r1_path = DATA_DIR / "verified_r1.jsonl"
    r2_path = DATA_DIR / "verified_r2.jsonl"

    try:
        r1_rows = load_jsonl(r1_path)
        print(f"Loaded {len(r1_rows)} rows from R1")
    except FileNotFoundError:
        print(f"{r1_path} not found — run stage3 first")
        sys.exit(1)

    try:
        r2_rows = load_jsonl(r2_path)
        print(f"Loaded {len(r2_rows)} rows from R2")
    except FileNotFoundError:
        print(f"{r2_path} not found — run stage7 first")
        sys.exit(1)

    merged = r1_rows + r2_rows
    print(f"\nMerged total: {len(merged)} rows")

    guardrail_rows = identify_guardrail_rows(merged)
    guardrail_codes = set(r.get("buggy_code", "").strip() for r in guardrail_rows)
    print(f"Identified {len(guardrail_rows)} guardrail rows")

    merge_path = DATA_DIR / "merged_r1r2.jsonl"
    save_jsonl(merged, merge_path)

    print("\nUploading merged dataset for Adaptive Data...")
    try:
        upload_result = client.datasets.upload(str(merge_path))
        dataset_id = getattr(upload_result, "id", None) or upload_result.get("id")
        print(f"Uploaded dataset ID: {dataset_id}")
    except Exception as e:
        print(f"Upload failed ({e}), skipping Adaptive Data step")
        adapted_rows = merged
        dataset_id = None

    if dataset_id:
        print("\nRunning Adaptive Data...")
        try:
            adapt_result = client.datasets.adapt(dataset_id=dataset_id)
            adapted_id = getattr(adapt_result, "id", None) or adapt_result.get("id")
            print(f"Adapted dataset ID: {adapted_id}")

            final_status = poll_until_complete(client, adapted_id)

            adapted_rows = client.datasets.download(adapted_id)
            if hasattr(adapted_rows, "to_list"):
                adapted_rows = adapted_rows.to_list()
            elif hasattr(adapted_rows, "data"):
                adapted_rows = adapted_rows.data
            print(f"Downloaded {len(adapted_rows)} adapted rows")
        except Exception as e:
            print(f"Adaptive Data failed ({e}), using merged data as-is")
            adapted_rows = merged

    print(f"\nRunning semantic dedup (threshold={DEDUP_COSINE_THRESHOLD})...")
    deduped = semantic_dedup(adapted_rows, threshold=DEDUP_COSINE_THRESHOLD)

    deduped_codes = set(r.get("buggy_code", "").strip() for r in deduped)
    missing_guardrails = [
        r for r in guardrail_rows if r.get("buggy_code", "").strip() not in deduped_codes
    ]

    if missing_guardrails:
        print(f"\n{len(missing_guardrails)} guardrail rows were removed — re-injecting...")
        deduped.extend(missing_guardrails)
        print(f"Re-injected {len(missing_guardrails)} guardrail rows")
    else:
        print(f"\nAll {len(guardrail_rows)}guardrail rows survived")

    for row in deduped:
        row.setdefault("provenance", {
            "source": row.get("source", "generated"),
            "round": row.get("round", "unknown"),
            "verifier": row.get("verifier", "unknown"),
            "deduped": True,
        })

    output_path = DATA_DIR / "final_v3.jsonl"
    save_jsonl(deduped, output_path)

    print(f"Merge & Adaptive Summary")
    print(f"  R1 rows:          {len(r1_rows)}")
    print(f"  R2 rows:          {len(r2_rows)}")
    print(f"  Merged:           {len(merged)}")
    print(f"  After adaptive:   {len(adapted_rows)}")
    print(f"  After dedup:      {len(deduped)}")
    print(f"  Guardrail rows:   {len(guardrail_rows)} (re-injected: {len(missing_guardrails)})")

    log_run(
        stage="stage8_merge_adaptive",
        params={
            "r1_count": len(r1_rows),
            "r2_count": len(r2_rows),
            "dedup_threshold": DEDUP_COSINE_THRESHOLD,
        },
        result={
            "output_path": str(output_path),
            "merged_count": len(merged),
            "adapted_count": len(adapted_rows),
            "final_count": len(deduped),
            "guardrails_preserved": len(guardrail_rows) - len(missing_guardrails),
            "guardrails_reinjected": len(missing_guardrails),
        },
    )
    print("\nStage 8 complete.")


if __name__ == "__main__":
    main()
