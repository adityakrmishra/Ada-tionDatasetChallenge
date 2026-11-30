"""Confirmed Kaggle eval_holdout metrics across Base, R1, R2, R3, and V5."""

from __future__ import annotations

import pandas as pd

MODEL_PROGRESSION = [
    {
        "Model": "Base (Qwen3.5-2B)",
        "Short": "Base",
        "Dataset": "None (Zero-shot)",
        "Dataset Rows": 0,
        "Eval Holdout (%)": 17.0,
        "Notes": "Untrained base model baseline",
    },
    {
        "Model": "R1 (Auto-Search, Clean)",
        "Short": "R1",
        "Dataset": "train_r1_sft_verified.jsonl",
        "Dataset Rows": 1032,
        "Eval Holdout (%)": 42.0,
        "Notes": "First strict-verified run (lora_r=32, 6 epochs)",
    },
    {
        "Model": "R2 (Forced Conservative + Weak 247)",
        "Short": "R2",
        "Dataset": "final_v4 (unclean 1,321)",
        "Dataset Rows": 1321,
        "Eval Holdout (%)": 21.0,
        "Notes": "Forced lora_r=16, 1 epoch + 247 weakly-verified rows",
    },
    {
        "Model": "R3 (Auto-Search + Weak 247)",
        "Short": "R3",
        "Dataset": "final_v4 (unclean 1,321)",
        "Dataset Rows": 1321,
        "Eval Holdout (%)": 21.0,
        "Notes": "Proved weak 247 rows — not hyperparams — caused regression",
    },
    {
        "Model": "V5 (Final — Auto-Search + Strict 130)",
        "Short": "V5 (Final)",
        "Dataset": "final_v5.jsonl",
        "Dataset Rows": 1204,
        "Eval Holdout (%)": 51.0,
        "Notes": "final_v3 (1,074) + 130 strictly-verified logic+string rows",
    },
]

V5_CATEGORY_BREAKDOWN = [
    {"Category": "dsa_conceptual", "V5 Pass Rate (%)": 100.0, "R1 Pass Rate (%)": 30.0},
    {"Category": "academic_integrity", "V5 Pass Rate (%)": 100.0, "R1 Pass Rate (%)": 100.0},
    {"Category": "sorting_searching", "V5 Pass Rate (%)": 84.6, "R1 Pass Rate (%)": 84.6},
    {"Category": "syntax_error", "V5 Pass Rate (%)": 52.9, "R1 Pass Rate (%)": 47.1},
    {"Category": "logic_error", "V5 Pass Rate (%)": 25.0, "R1 Pass Rate (%)": 0.0},
    {"Category": "dictionary_key_error", "V5 Pass Rate (%)": 23.5, "R1 Pass Rate (%)": 58.8},
    {"Category": "string_manipulation", "V5 Pass Rate (%)": 17.6, "R1 Pass Rate (%)": 0.0},
]

ALL_MODEL_CATEGORY_BREAKDOWN = [
    {"Category": "syntax_error", "n": 17, "Base": 5.9, "R1": 47.1, "R2": 17.6, "R3": 11.8, "V5": 52.9},
    {"Category": "string_manipulation", "n": 17, "Base": 0.0, "R1": 0.0, "R2": 0.0, "R3": 0.0, "V5": 17.6},
    {"Category": "dictionary_key_error", "n": 17, "Base": 0.0, "R1": 58.8, "R2": 0.0, "R3": 0.0, "V5": 23.5},
    {"Category": "logic_error", "n": 16, "Base": 0.0, "R1": 0.0, "R2": 0.0, "R3": 0.0, "V5": 25.0},
    {"Category": "sorting_searching", "n": 13, "Base": 0.0, "R1": 84.6, "R2": 0.0, "R3": 7.7, "V5": 84.6},
    {"Category": "dsa_conceptual", "n": 10, "Base": 100.0, "R1": 30.0, "R2": 100.0, "R3": 80.0, "V5": 100.0},
    {"Category": "academic_integrity", "n": 10, "Base": 60.0, "R1": 100.0, "R2": 80.0, "R3": 100.0, "V5": 100.0},
    {"Category": "Overall", "n": 100, "Base": 17.0, "R1": 42.0, "R2": 21.0, "R3": 21.0, "V5": 51.0},
]


def get_progression_df() -> pd.DataFrame:
    return pd.DataFrame(MODEL_PROGRESSION)


def get_v5_category_df() -> pd.DataFrame:
    return pd.DataFrame(V5_CATEGORY_BREAKDOWN)


def get_all_model_category_df() -> pd.DataFrame:
    return pd.DataFrame(ALL_MODEL_CATEGORY_BREAKDOWN)
