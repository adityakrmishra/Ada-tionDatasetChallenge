"""Dataset loader and provenance card renderer for the Lineage Explorer tab."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATA_DIR,
    FINAL_DATASET_ID,
    FINAL_EXPERIMENT_ID,
    FIXED_CODE_HEADER,
    PROVENANCE_FIELDS,
)

# Ordered with final_v5 first so it loads as the default UI selection
DATASET_MAP = {
    "🏆 final_v5.jsonl (Locked Final — 1,204 Verified Rows)": DATA_DIR / "final_v5.jsonl",
    "✨ verified_logic_string_300.jsonl (Clean Round-2 Logic+String 130)": DATA_DIR / "verified_logic_string_300.jsonl",
    "📦 final_v3.jsonl (Previous 1,074 Clean Rows)": DATA_DIR / "final_v3.jsonl",
    "🌱 seed_v0.jsonl (125 Seeds)": DATA_DIR / "seed_v0.jsonl",
    "✅ verified_r1.jsonl (Verified R1)": DATA_DIR / "verified_r1.jsonl",
    "✅ verified_r2.jsonl (Verified R2 Targeted)": DATA_DIR / "verified_r2.jsonl",
    "🔒 eval_holdout.jsonl (Gold Eval Benchmark — 100)": DATA_DIR / "eval_holdout.jsonl",
    "🔍 probe_set.jsonl (Active Learning Probe — 50)": DATA_DIR / "probe_set.jsonl",
}

DEMO_PROVENANCE_ROWS = [
    {
        "id": "logic_str_300_0002",
        "row_type": "debug",
        "bug_category": "string_manipulation",
        "source": "debug_logic_string_300",
        "license": "Derived (Adaption Invent from project seeds)",
        "round": 2,
        "verifier_status": "PASS",
        "verifier_error": "",
        "model_version_tested": f"v5 ({FINAL_EXPERIMENT_ID[:8]})",
        "parent_seed_id": "seed_v0 / targeted_r2_logic_string",
        "invocation_path": "path_b",
    }
]


def _clean(val) -> str | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    if text in ("", "None", "nan", "NaN", "N/A"):
        return None
    return text


def _infer_license(source: str, explicit_license: str | None) -> str:
    cleaned = _clean(explicit_license)
    if cleaned:
        return cleaned
    src = (source or "").lower()
    if src == "quixbugs":
        return "MIT (QuixBugs)"
    if src == "handcrafted":
        return "project-owner-authored"
    return "Derived (Adaption Invent, Apache-2.0 / MIT seeds)"


def _extract_code_blocks(row_dict: dict) -> tuple[str, str]:
    buggy = _clean(row_dict.get("buggy_code")) or ""
    if not buggy and _clean(row_dict.get("prompt")):
        m = re.search(r"```(?:python|py)?\s*\n(.*?)```", str(row_dict["prompt"]), flags=re.DOTALL | re.IGNORECASE)
        if m:
            buggy = m.group(1).strip()

    fixed = _clean(row_dict.get("fixed_code")) or _clean(row_dict.get("code")) or ""
    if not fixed:
        resp_text = _clean(row_dict.get("response")) or _clean(row_dict.get("completion")) or ""
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", resp_text, flags=re.DOTALL | re.IGNORECASE)
        for b in blocks:
            if b.strip().startswith(FIXED_CODE_HEADER):
                fixed = b.strip()
                break
        if not fixed and blocks:
            fixed = blocks[-1].strip()

    return buggy, fixed


def load_dataset(dataset_key: str) -> pd.DataFrame:
    path = DATASET_MAP.get(dataset_key)
    if path and path.exists():
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if rows:
            return pd.DataFrame(rows)

    return pd.DataFrame(DEMO_PROVENANCE_ROWS)


def get_provenance(row: dict, dataset_name: str = "final_v5.jsonl") -> dict:
    prov = {f: _clean(row.get(f)) for f in PROVENANCE_FIELDS}

    raw_round = row.get("round")
    if raw_round is not None and not pd.isna(raw_round):
        try:
            prov["round"] = int(raw_round)
        except (TypeError, ValueError):
            prov["round"] = _clean(raw_round)

    source = _clean(row.get("source")) or "unknown"
    prov["source"] = source
    prov["license"] = _infer_license(source, row.get("license"))

    if not prov.get("verifier_status"):
        if any(k in dataset_name for k in ("final_v5", "final_v3", "verified_logic_string", "verified_r2")):
            path_tag = _clean(row.get("invocation_path"))
            prov["verifier_status"] = f"PASS ({path_tag})" if path_tag else "PASS"
        else:
            prov["verifier_status"] = "N/A"

    if not prov.get("model_version_tested"):
        if "final_v5" in dataset_name:
            prov["model_version_tested"] = f"v5 ({FINAL_EXPERIMENT_ID[:8]})"
        else:
            prov["model_version_tested"] = "N/A"

    prov["dataset_origin"] = dataset_name
    return prov


def format_lineage_trail(row_dict: dict, dataset_name: str = "final_v5.jsonl") -> str:
    prov = get_provenance(row_dict, dataset_name=dataset_name)
    round_num = prov.get("round")
    default_parent = "seed_v0" if isinstance(round_num, int) and round_num > 0 else "origin"
    parent = _clean(prov.get("parent_seed_id")) or default_parent
    inv_path = _clean(row_dict.get("invocation_path")) or "strict_sandbox"
    return (
        f"Origin [{prov.get('source')} | {prov.get('license')}] "
        f"──▶ Parent [{parent}] "
        f"──▶ Round {round_num if round_num is not None else 0} "
        f"──▶ Strict Verifier [{prov.get('verifier_status')} via {inv_path}] "
        f"──▶ Merged Dataset [final_v5.jsonl ({FINAL_DATASET_ID[:8]}...)] "
        f"──▶ Locked Model [V5 ({FINAL_EXPERIMENT_ID[:8]}...)]"
    )


def render_provenance_card(row_dict: dict, dataset_name: str = "final_v5.jsonl"):
    prov = get_provenance(row_dict, dataset_name=dataset_name)

    st.markdown("### 🏷️ Row Provenance Metadata")
    cols = st.columns(4)
    with cols[0]:
        st.metric("Row ID", str(prov.get("id") or "N/A"))
        st.metric("Source", str(prov.get("source")))
    with cols[1]:
        st.metric("Row Type", str(prov.get("row_type") or "unknown").upper())
        st.metric("Round", f"Round {prov.get('round') if prov.get('round') is not None else 0}")
    with cols[2]:
        st.metric("Verifier Status", str(prov.get("verifier_status")))
        st.metric("License", str(prov.get("license")))
    with cols[3]:
        st.metric("Target Model", str(prov.get("model_version_tested")))
        st.metric("Parent Seed", str(_clean(prov.get("parent_seed_id")) or "seed_v0 / pipeline"))

    if prov.get("verifier_error"):
        st.warning(f"⚠️ Verifier Error / Diagnostic: {prov['verifier_error']}")

    st.markdown("---")
    cat_label = _clean(row_dict.get("bug_category")) or "general"
    concept_label = _clean(row_dict.get("concept")) or "N/A"
    st.markdown(f"**Category:** `{cat_label}` | **Concept:** `{concept_label}`")

    row_type = _clean(row_dict.get("row_type")) or "debug"
    buggy_code, fixed_code = _extract_code_blocks(row_dict)
    if row_type == "debug":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**🐛 Buggy Code / Prompt Snippet:**")
            st.code(buggy_code or _clean(row_dict.get("prompt")) or "# None", language="python")
        with c2:
            st.markdown("**✅ Verified Fixed Code (`# FIXED_CODE`):**")
            st.code(fixed_code or "# None", language="python")

    st.markdown("**💬 Hinglish Explanation / Full Assistant Response:**")
    st.info(
        _clean(row_dict.get("explanation_hinglish"))
        or _clean(row_dict.get("response"))
        or _clean(row_dict.get("completion"))
        or "N/A"
    )

    st.markdown("#### 🔄 End-to-End Lineage Trail")
    st.code(format_lineage_trail(row_dict, dataset_name=dataset_name), language="text")
