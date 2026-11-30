"""Pre-training internal dedup (cosine >= 0.90) and category distribution check."""

import sys
import json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

def analyze():
    sft_path = config.DATA_DIR / "train_r1_sft_verified.jsonl"
    with open(sft_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    debug_rows = [r for r in rows if r.get("row_type") == "debug"]
    print(f"Total Verified Debug Rows: {len(debug_rows)}")

    new_900_debug = [r for r in debug_rows if r.get("source") == "debug_full_900"]
    print(f"\n1. INTERNAL DEDUP CHECK ON 433 NEW DEBUG ROWS (against each other):")
    print(f"   Candidates: {len(new_900_debug)}")

    texts = [r["prompt"] + " " + r.get("response", r.get("completion", "")) for r in new_900_debug]
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(texts)
    sim = cosine_similarity(tfidf, tfidf)

    internal_dupes = 0
    dupe_pairs = []
    for i in range(len(new_900_debug)):
        for j in range(i + 1, len(new_900_debug)):
            if sim[i, j] >= 0.90:
                internal_dupes += 1
                dupe_pairs.append((i, j, sim[i, j]))

    print(f"   Internal Duplicate Pairs (cosine sim >= 0.90): {internal_dupes}")
    if dupe_pairs:
        print(f"   Example Pair: Row {dupe_pairs[0][0]} vs Row {dupe_pairs[0][1]} (sim: {dupe_pairs[0][2]:.3f})")
    else:
        print("   All 433 rows are diverse and semantically distinct (< 0.90 pairwise similarity)!")

    print(f"\n2. BUG-CATEGORY DISTRIBUTION ACROSS ALL {len(debug_rows)} VERIFIED DEBUG ROWS:")

    target_categories = [
        "off_by_one",
        "recursion_base_case",
        "mutable_default_arg",
        "dict_key_error",
        "index_out_of_range",
        "none_type_error",
        "type_mismatch",
        "variable_scope",
        "string_immutability",
        "shallow_vs_deep_copy",
    ]

    def classify_bug(r):
        cat = r.get("bug_category")
        if cat and cat not in ("focused_900_debug", "focused_pilot_debug"):
            return cat
        text = (r.get("prompt", "") + " " + r.get("response", "")).lower()
        if any(w in text for w in ["off-by-one", "off by one", "range(len", "slice"]):
            return "off_by_one"
        if any(w in text for w in ["recursion", "base case", "maximum recursion", "recursionerror"]):
            return "recursion_base_case"
        if any(w in text for w in ["mutable default", "def append", "lst=[]", "list=[]", "default argument"]):
            return "mutable_default_arg"
        if any(w in text for w in ["keyerror", "dict", "dictionary key", ".get("]):
            return "dict_key_error"
        if any(w in text for w in ["indexerror", "index out of range", "list index"]):
            return "index_out_of_range"
        if any(w in text for w in ["nonetype", "'nonetype' object", "attributeerror: 'none'"]):
            return "none_type_error"
        if any(w in text for w in ["typeerror", "str and int", "type mismatch", "can only concatenate"]):
            return "type_mismatch"
        if any(w in text for w in ["unboundlocalerror", "global", "nonlocal", "scope"]):
            return "variable_scope"
        if any(w in text for w in ["string", "immutable", "item assignment", "str' object does not support"]):
            return "string_immutability"
        if any(w in text for w in ["copy", "shallow", "deepcopy", "nested list"]):
            return "shallow_vs_deep_copy"
        return "algorithmic_logic"

    cats = [classify_bug(r) for r in debug_rows]
    counts = Counter(cats)
    for cat, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"   - {cat:<24}: {cnt:>4} rows ({cnt/len(debug_rows)*100:>5.1f}%)")

if __name__ == "__main__":
    analyze()
