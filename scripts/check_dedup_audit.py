"""Audit semantic deduplication across R1 (1,032), final_v3 (1,074), and the 247 weak-pass rows."""

import sys
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

def check():
    r1 = [json.loads(l) for l in open(config.DATA_DIR / "train_r1_sft_verified.jsonl", encoding="utf-8") if l.strip()]
    v3 = [json.loads(l) for l in open(config.DATA_DIR / "final_v3.jsonl", encoding="utf-8") if l.strip()]
    v4 = [json.loads(l) for l in open(config.DATA_DIR / "final_v4.jsonl", encoding="utf-8") if l.strip()]
    r2_verified = [json.loads(l) for l in open(config.DATA_DIR / "verified_r2.jsonl", encoding="utf-8") if l.strip()]
    t300 = [r for r in v4 if r.get("source") == "targeted_r2_300"]

    print(f"Counts: R1={len(r1)}, V3={len(v3)}, R2_verified={len(r2_verified)}, V4={len(v4)}, T300_in_V4={len(t300)}")

    def txt(r):
        return (r.get("prompt", "") + " " + (r.get("response") or r.get("completion") or "")).strip()

    r1_texts = [txt(r) for r in r1]
    v3_texts = [txt(r) for r in v3]
    r2_texts = [txt(r) for r in r2_verified]
    t300_texts = [txt(r) for r in t300]

    vec = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    all_t = r1_texts + r2_texts + t300_texts
    mat = vec.fit_transform(all_t)
    m_r1 = mat[:len(r1_texts)]
    m_r2 = mat[len(r1_texts):len(r1_texts)+len(r2_texts)]
    m_t300 = mat[len(r1_texts)+len(r2_texts):]

    sim_r2_vs_r1 = cosine_similarity(m_r2, m_r1)
    print(f"R2 (112) vs R1 (1032): >=0.95: {sum(np.max(sim_r2_vs_r1, axis=1) >= 0.95)}, >=0.90: {sum(np.max(sim_r2_vs_r1, axis=1) >= 0.90)}")

    sim_t300_vs_r1 = cosine_similarity(m_t300, m_r1)
    print(f"T300 (247) vs R1 (1032): >=0.95: {sum(np.max(sim_t300_vs_r1, axis=1) >= 0.95)}, >=0.90: {sum(np.max(sim_t300_vs_r1, axis=1) >= 0.90)}")

    sim_t300_internal = cosine_similarity(m_t300, m_t300)
    np.fill_diagonal(sim_t300_internal, 0.0)
    int_90 = sum(np.max(sim_t300_internal, axis=1) >= 0.90)
    int_85 = sum(np.max(sim_t300_internal, axis=1) >= 0.85)
    print(f"T300 (247) internal near-dups (row vs row): >=0.90: {int_90}, >=0.85: {int_85}")

    vec2 = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    m_v3 = vec2.fit_transform(v3_texts)
    sim_v3 = cosine_similarity(m_v3, m_v3)
    np.fill_diagonal(sim_v3, 0.0)
    v3_95 = sum(np.max(sim_v3, axis=1) >= 0.95)
    v3_90 = sum(np.max(sim_v3, axis=1) >= 0.90)
    print(f"V3 (1074) internal pairs >=0.95: {v3_95} rows, >=0.90: {v3_90} rows")

if __name__ == "__main__":
    check()
