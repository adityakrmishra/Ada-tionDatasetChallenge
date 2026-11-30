"""Generate the two-panel 5-model benchmark PNG chart for README & Demo App."""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.benchmarks import ALL_MODEL_CATEGORY_BREAKDOWN, MODEL_PROGRESSION

MODEL_KEYS = ["Base", "R1", "R2", "R3", "V5"]
MODEL_COLORS = {
    "Base": "#94A3B8",
    "R1": "#3B82F6",
    "R2": "#EF4444",
    "R3": "#F97316",
    "V5": "#10B981",
}


def generate_chart():
    assets_dir = PROJECT_ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = assets_dir / "codesaathi_benchmark.png"

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.5, 6.2), dpi=220, gridspec_kw={"width_ratios": [1.0, 2.05]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    labels_1 = [m["Short"] for m in MODEL_PROGRESSION]
    scores_1 = [m["Eval Holdout (%)"] for m in MODEL_PROGRESSION]
    colors_1 = [MODEL_COLORS[k] for k in MODEL_KEYS]

    bars1 = ax1.bar(labels_1, scores_1, color=colors_1, width=0.58, edgecolor="#1E293B", linewidth=0.8)
    ax1.set_title("Overall eval_holdout (n=100)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
    ax1.set_ylabel("Pass Rate (%)", fontsize=11, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 68)
    ax1.tick_params(axis="x", labelsize=10)
    ax1.tick_params(axis="y", labelsize=10)
    for bar, val in zip(bars1, scores_1):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax1.annotate(
        "Weak 247 rows\ndegraded R2 & R3",
        xy=(2.5, 21),
        xytext=(2.05, 48),
        ha="center",
        fontsize=9,
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5"),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.2),
    )

    cats = [row for row in ALL_MODEL_CATEGORY_BREAKDOWN if row["Category"] != "Overall"]
    x = np.arange(len(cats))
    bar_w = 0.155
    offsets = np.linspace(-2 * bar_w, 2 * bar_w, len(MODEL_KEYS))

    for offset, m_key in zip(offsets, MODEL_KEYS):
        vals = [row[m_key] for row in cats]
        bars = ax2.bar(
            x + offset,
            vals,
            width=bar_w,
            label=m_key if m_key != "V5" else "V5 (Final)",
            color=MODEL_COLORS[m_key],
            edgecolor="#1E293B",
            linewidth=0.5,
        )
        if m_key == "V5":
            for bar, val in zip(bars, vals):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.8,
                    f"{val:.0f}%" if val == 100.0 else f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold",
                    color="#065F46",
                )

    x_labels = [f"{r['Category']}\n(n={r['n']})" for r in cats]
    ax2.set_title("All 5 Models by Category (eval_holdout, n=100)", fontsize=12.5, fontweight="bold", pad=12, color="#0F172A")
    ax2.set_ylabel("Pass Rate (%)", fontsize=11, fontweight="bold", color="#1E293B")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, rotation=16, ha="right", fontsize=9.5)
    ax2.set_ylim(0, 118)
    ax2.tick_params(axis="y", labelsize=10)
    ax2.legend(loc="upper left", ncol=5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.5)

    fig.suptitle(
        "CodeSaathi Benchmark: Verification Rigor Drives Model Quality Across Categories",
        fontsize=14,
        fontweight="bold",
        y=0.98,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved chart -> {out_path}")


if __name__ == "__main__":
    generate_chart()
