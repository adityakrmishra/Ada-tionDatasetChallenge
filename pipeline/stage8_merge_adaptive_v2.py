"""Stage 8: Adaptive Data Merge & Guardrail Preservation."""

import sys
import json
from pathlib import Path
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from pipeline.utils import log_run


def run_merge():
    print("STAGE 8: ADAPTIVE DATA MERGE & GUARDRAIL PRESERVATION")

    r1_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    r2_path = config.DATA_DIR / "verified_r2.jsonl"

    with open(r1_path, "r", encoding="utf-8") as f:
        r1_rows = [json.loads(line) for line in f if line.strip()]

    with open(r2_path, "r", encoding="utf-8") as f:
        r2_rows = [json.loads(line) for line in f if line.strip()]

    print(f"R1 Verified Rows: {len(r1_rows)}")
    print(f"R2 Verified Targeted: {len(r2_rows)}")

    all_candidates = []
    for r in r1_rows:
        row = dict(r)
        if "prompt" not in row or not row["prompt"]:
            continue
        if "completion" not in row and "response" in row:
            row["completion"] = row["response"]
        all_candidates.append(row)

    for r in r2_rows:
        row = dict(r)
        if "prompt" not in row or not row["prompt"]:
            continue
        if "completion" not in row and "response" in row:
            row["completion"] = row["response"]
        all_candidates.append(row)

    print(f"  Total Candidates Merged:  {len(all_candidates)}")

    texts = [r["prompt"] + " " + r.get("completion", "") for r in all_candidates]
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts)
    sim = cosine_similarity(tfidf, tfidf)

    to_drop = set()
    for i in range(len(all_candidates)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(all_candidates)):
            if j in to_drop:
                continue
            if sim[i, j] >= 0.95:
                # Prefer guardrail rows when deduplicating conflicts
                if all_candidates[j].get("row_type") == "guardrail":
                    to_drop.add(i)
                    break
                else:
                    to_drop.add(j)

    final_rows = [r for idx, r in enumerate(all_candidates) if idx not in to_drop]
    dropped_dupes = len(all_candidates) - len(final_rows)
    print(f"  Semantic Duplicates Removed: {dropped_dupes}")
    print(f"  Final Unique Rows:           {len(final_rows)}")

    row_types = Counter(r.get("row_type") for r in final_rows)
    debug_cnt = row_types.get("debug", 0)
    concept_cnt = row_types.get("concept", 0)
    guardrail_cnt = row_types.get("guardrail", 0)
    grand_total = len(final_rows)

    print("FINAL MERGED DATASET COMPOSITION (final_v3.jsonl):")
    print(f"  Verified Debug Rows:         {debug_cnt} ({debug_cnt/grand_total*100:.1f}%)")
    print(f"  Verified Concept Rows:       {concept_cnt} ({concept_cnt/grand_total*100:.1f}%)")
    print(f"  Verified Guardrail Rows:     {guardrail_cnt} ({guardrail_cnt/grand_total*100:.1f}%)")
    print(f"  GRAND TOTAL TRAINING ROWS:   {grand_total}")
    print(f"  Platform Minimum (>=1,000):  {'PASSED' if grand_total >= 1000 else 'FAILED'}")
    print(f"  Guardrail Integrity (>=50):  {'PASSED' if guardrail_cnt >= 50 else 'FAILED'}")

    out_final = config.DATA_DIR / "final_v3.jsonl"
    with open(out_final, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved final dataset -> {out_final}")

    log_run(
        stage="stage8_merge_adaptive",
        params={"r1_rows": len(r1_rows), "r2_rows": len(r2_rows), "dropped_dupes": dropped_dupes},
        result={"final_total": grand_total, "debug": debug_cnt, "concept": concept_cnt, "guardrail": guardrail_cnt},
        cost=0.0,
    )

    print("\nHARD STOP: Stage 8 complete. Waiting for explicit user approval before Stage 9.")
    return grand_total, debug_cnt, concept_cnt, guardrail_cnt


if __name__ == "__main__":
    run_merge()
