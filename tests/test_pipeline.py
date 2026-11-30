"""Unit tests for dataset splits, header contracts, and provenance."""

import json
import pytest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from verifier.run_verifier import extract_and_validate_fixed_code


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_seed_splits_disjointness():
    s0 = load_jsonl(config.DATA_DIR / "seed_v0.jsonl")
    probe = load_jsonl(config.DATA_DIR / "probe_set.jsonl")
    eval_h = load_jsonl(config.DATA_DIR / "eval_holdout.jsonl")

    s0_ids = {r["id"] for r in s0}
    probe_ids = {r["id"] for r in probe}
    eval_ids = {r["id"] for r in eval_h}

    assert len(s0) == 125, f"Expected 125 rows in seed_v0, got {len(s0)}"
    assert len(probe) == 50, f"Expected 50 rows in probe_set, got {len(probe)}"
    assert len(eval_h) == 100, f"Expected 100 rows in eval_holdout, got {len(eval_h)}"

    assert s0_ids.isdisjoint(probe_ids), f"seed_v0 and probe_set overlap: {s0_ids & probe_ids}"
    assert s0_ids.isdisjoint(eval_ids), f"seed_v0 and eval_holdout overlap: {s0_ids & eval_ids}"
    assert probe_ids.isdisjoint(eval_ids), f"probe_set and eval_holdout overlap: {probe_ids & eval_ids}"


def test_eval_holdout_exact_distribution():
    eval_h = load_jsonl(config.DATA_DIR / "eval_holdout.jsonl")
    types = [r.get("row_type") for r in eval_h]
    assert types.count("debug") == 80
    assert types.count("concept") == 10
    assert types.count("guardrail") == 10


def test_contract_validation():
    valid_snippet = "```python\n# FIXED_CODE\nx = 1\nprint(x)\n```"
    is_valid, code, err = extract_and_validate_fixed_code(valid_snippet)
    assert is_valid
    assert code.startswith("# FIXED_CODE")

    invalid_snippet = "```python\nx = 1\nprint(x)\n```"
    is_valid, code, err = extract_and_validate_fixed_code(invalid_snippet)
    assert not is_valid
    assert "Contract violation" in err


def test_provenance_fields_present():
    v1_path = config.DATA_DIR / "verified_r1.jsonl"
    if v1_path.exists():
        v1 = load_jsonl(v1_path)
        required = {"id", "row_type", "bug_category", "source", "round", "verifier_status"}
        for r in v1[:50]:
            assert required.issubset(r.keys()), f"Missing fields in {r['id']}: {required - set(r.keys())}"
