"""Streamlit demo app for CodeSaathi V5 comparator, lineage, and benchmarks."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from config import FINAL_DATASET_ID, FINAL_EXPERIMENT_ID
from demo.benchmarks import get_all_model_category_df, get_progression_df, get_v5_category_df
from demo.comparator import (
    SAMPLE_BUGGY_CODE,
    SAMPLE_ERROR,
    SAMPLE_TEST_CASES,
    V5_MODEL_INFO,
    format_hinglish_response,
    get_model_response,
    get_runtime_device_status,
)
from demo.lineage_explorer import (
    DATASET_MAP,
    load_dataset,
    render_provenance_card,
)
from verifier.run_verifier import verify_debug_fix

st.set_page_config(
    page_title="CodeSaathi — Hinglish Code Debugging Assistant (V5)",
    page_icon="🧑‍💻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }
    [data-testid="stMetric"] {
        background: rgba(28, 131, 225, 0.08);
        border-radius: 8px;
        padding: 10px 14px;
    }
    .stCodeBlock { border-radius: 8px; }
    section[data-testid="stSidebar"] .stMarkdown h2 { color: #4FC3F7; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## CodeSaathi 🧑‍💻")
    st.caption("A verified, self-improving data pipeline for Hinglish code-debugging")
    st.markdown("---")
    st.markdown(
        f"""
**Locked Final Model: V5**
- **Experiment ID:** `{FINAL_EXPERIMENT_ID}`
- **Dataset:** `final_v5.jsonl` (`{FINAL_DATASET_ID[:8]}...`, 1,204 rows)
- **Adapter:** `data/models/v5_model_fixed/`
- **Gold Eval Holdout:** **51.0%** *(Base 17% → R1 42% → R2/R3 21% → V5 51%)*
        """
    )
    st.markdown("---")
    st.markdown(
        """
**Core Principles**
- **Execution Oracle:** Strict `stdout == expected_output` across $\\ge 2$ cases.
- **Verification Rigor:** Caught & purged 247 weakly-verified rows (`0/300` strict).
- **Full Provenance:** End-to-end lineage from seeds to `final_v5.jsonl`.
        """
    )

st.title("🧑‍💻 CodeSaathi")
st.markdown("*A Verified, Self-Improving Data Pipeline for Hinglish Code-Debugging — Production Model V5 (`51%` Eval Holdout)*")

tab_compare, tab_lineage, tab_results = st.tabs([
    "🔍 Base vs V5 Comparator",
    "🗺️ Lineage Explorer (final_v5)",
    "📊 Benchmark & Audit Results",
])

with tab_compare:
    st.markdown("### Compare Base Model vs Locked V5 Production Model")
    st.info(
        f"**Wired Trained Model:** `V5` (`{V5_MODEL_INFO['experiment_id']}`) | "
        f"**Adapter Directory:** `{V5_MODEL_INFO['adapter_dir']}` | "
        f"**Eval Holdout:** `51%` vs Base `17%`"
    )

    device_status = get_runtime_device_status()
    if device_status["cuda_available"]:
        live_label = f"🔥 Live Local GPU Inference (Single On-Demand Run — ~1–2 min max on {device_status['device_name']} fp16)"
        preview_label = "⚡ Instant Preview (Pre-computed Sample)"
    else:
        live_label = "🔥 Live Local Inference (Unavailable on Cloud / Slow on CPU)"
        preview_label = "⚡ Instant Preview (Pre-computed Sample — Recommended)"

    inference_mode = st.radio(
        "Execution Mode:",
        [preview_label, live_label],
        index=0,
        horizontal=True,
    )
    use_live = inference_mode.startswith("🔥")

    c1, c2 = st.columns([3, 2])
    with c1:
        buggy_code = st.text_area(
            "🐛 Buggy Python Code",
            value=SAMPLE_BUGGY_CODE.strip(),
            height=200,
            help="Python code containing a bug",
        )
    with c2:
        error_msg = st.text_area(
            "⚠️ Error / Observed Failure",
            value=SAMPLE_ERROR,
            height=110,
            help="Test failure or exception description",
        )
        st.info("Verifier: **Python 3 Isolated Sandbox** (3s timeout, strict `# FIXED_CODE` + $\\ge 2$ cases)")

    debug_clicked = st.button("🚀 Debug It! (Compare Base vs V5)", type="primary", width="stretch")

    if use_live:
        if device_status["cuda_available"]:
            st.warning(
                f"⚡ **Single On-Demand GPU Mode (`{device_status['device_name']}`, `{device_status['vram_mb']} MiB` VRAM):** "
                "Configured for single on-demand generation (`device_map='cuda:0'`, `fp16`, ~12s first load + "
                "**~1–2 minutes worst case per model** — measured `51.73s` Base / `107.02s` V5). Avoid running "
                "sustained multi-prompt loops consecutively on 4 GB WDDM VRAM."
            )
        else:
            st.warning(
                "⚠️ No CUDA GPU or local weights active in this runtime. Use **Instant Preview** for fast comparison "
                "(live model weights & CUDA GPU inference require local RTX 2050 execution)."
            )

    if debug_clicked:
        st.markdown("---")
        models = [
            ("base", "🟡 Base Model (Qwen/Qwen3.5-2B — 17% Holdout)"),
            ("v5", f"🟢 Trained Model: CodeSaathi V5 ({FINAL_EXPERIMENT_ID[:8]} — 51% Holdout)"),
        ]

        cols = st.columns(2)
        for col, (model_id, label) in zip(cols, models):
            with col:
                st.markdown(f"#### {label}")
                try:
                    with st.spinner(
                        f"Running single {model_id.upper()} GPU generation (~1–2 min max)..."
                        if use_live and device_status["cuda_available"]
                        else (f"Running {model_id.upper()} inference..." if use_live else "Loading response...")
                    ):
                        resp = get_model_response(model_id, buggy_code, error_msg, language="python", live=use_live)
                except (ImportError, FileNotFoundError) as exc:
                    st.error(f"Live local weights unavailable here ({exc}). Showing Instant Preview fallback.")
                    resp = get_model_response(model_id, buggy_code, error_msg, language="python", live=False)

                st.markdown(format_hinglish_response(resp))
                st.code(resp["fixed_code"], language="python")

                v_res = verify_debug_fix(
                    buggy_code=buggy_code,
                    proposed_fix=resp["fixed_code"],
                    test_cases=SAMPLE_TEST_CASES,
                    timeout=3,
                )

                if v_res["status"] == "PASS":
                    st.success(f"✅ **VERIFIER: PASS** ({v_res['cases_passed']}/{v_res['total_cases']} test cases passed in {v_res['execution_time_ms']}ms)")
                else:
                    st.error(f"❌ **VERIFIER: FAIL** ({v_res['cases_passed']}/{v_res['total_cases']} passed)")
                    if v_res.get("verifier_error"):
                        st.caption(f"Error: `{v_res['verifier_error']}`")

with tab_lineage:
    st.markdown("### 🗺️ Dataset Lineage & Provenance Explorer")
    st.markdown(
        f"Inspect every dataset artifact ending in **`final_v5.jsonl`** (`{FINAL_DATASET_ID}`, `1,204` strictly-verified rows) "
        f"used to train production model **V5** (`{FINAL_EXPERIMENT_ID}`)."
    )

    selected_dataset = st.selectbox(
        "Select Dataset Artifact:",
        list(DATASET_MAP.keys()),
        index=0,
    )

    df = load_dataset(selected_dataset)
    st.markdown(f"**Total Records:** `{len(df)}`")

    display_cols = [c for c in ["id", "row_type", "bug_category", "source", "round", "invocation_path"] if c in df.columns]
    st.dataframe(df[display_cols], width="stretch", height=220)

    if not df.empty and "id" in df.columns:
        selected_id = st.selectbox("Select a Row ID to inspect full provenance trail:", df["id"].tolist())
        selected_row = df[df["id"] == selected_id].iloc[0].to_dict()
        render_provenance_card(selected_row, dataset_name=selected_dataset)

with tab_results:
    import numpy as np
    import matplotlib.pyplot as plt

    st.markdown("### 📊 Final Evaluation Benchmark (`eval_holdout`, 100 Gold Rows)")

    mcols = st.columns(5)
    mcols[0].metric("Base (Qwen3.5-2B)", "17%")
    mcols[1].metric("R1 (Auto-Search)", "42%", "+25 pts vs Base")
    mcols[2].metric("R2 (Weak Data)", "21%", "-21 pts vs R1")
    mcols[3].metric("R3 (Auto + Weak)", "21%", "-21 pts vs R1")
    mcols[4].metric("V5 (Strict Final)", "51%", "+34 pts vs Base / +9 vs R1")

    st.markdown("---")
    c_left, c_right = st.columns([1.0, 1.45])

    prog_df = get_progression_df()
    all_cat_df = get_all_model_category_df()
    cat_only_df = all_cat_df[all_cat_df["Category"] != "Overall"]

    with c_left:
        st.markdown("#### Model Progression Across Pipeline Rounds")
        fig1, ax1 = plt.subplots(figsize=(5.5, 3.4), dpi=130)
        colors1 = ["#94A3B8", "#3B82F6", "#EF4444", "#F97316", "#10B981"]
        bars1 = ax1.bar(prog_df["Short"], prog_df["Eval Holdout (%)"], color=colors1, width=0.55)
        ax1.set_ylim(0, 62)
        ax1.set_ylabel("Eval Holdout (%)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.set_axisbelow(True)
        for bar, val in zip(bars1, prog_df["Eval Holdout (%)"]):
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        fig1.tight_layout()
        st.pyplot(fig1, width="stretch")
        plt.close(fig1)
        st.dataframe(prog_df[["Model", "Dataset Rows", "Eval Holdout (%)", "Notes"]], width="stretch", hide_index=True)

    with c_right:
        st.markdown("#### All 5 Models by Category (`eval_holdout`, 100 Rows)")
        fig2, ax2 = plt.subplots(figsize=(7.5, 3.6), dpi=130)
        m_keys = ["Base", "R1", "R2", "R3", "V5"]
        m_colors = {"Base": "#94A3B8", "R1": "#3B82F6", "R2": "#EF4444", "R3": "#F97316", "V5": "#10B981"}
        x = np.arange(len(cat_only_df))
        bar_w = 0.155
        offsets = np.linspace(-2 * bar_w, 2 * bar_w, len(m_keys))
        for off, mk in zip(offsets, m_keys):
            ax2.bar(x + off, cat_only_df[mk], width=bar_w, label=mk, color=m_colors[mk])
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"{r['Category']}\n(n={r['n']})" for _, r in cat_only_df.iterrows()], rotation=18, ha="right", fontsize=8)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel("Pass Rate (%)")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.set_axisbelow(True)
        ax2.legend(loc="upper left", ncol=5, fontsize=8)
        fig2.tight_layout()
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)
        st.dataframe(all_cat_df, width="stretch", hide_index=True)

    chart_path = PROJECT_ROOT / "assets" / "codesaathi_benchmark.png"
    if chart_path.exists():
        st.markdown("#### Publication Benchmark Figure")
        st.image(str(chart_path), width="stretch")
