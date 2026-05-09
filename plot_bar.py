"""
CWEval Bar Graph Plotter
=========================
Plots a grouped bar chart of func and func-sec scores for all models.
Monochromatic — all bars are shades of one configurable base color.

Usage:
    1. Make sure summary_results.csv exists.
    2. Adjust BASE_COLOR and CATEGORY below if needed.
    3. Run: python plot_bar.py
"""

import csv
import colorsys
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

# Base color for the monochromatic palette (any matplotlib name or hex)
BASE_COLOR = "steelblue"

# Which score category to plot
# Options: "all", "core/c", "core/cpp", "core/go", "core/py", "core/js", "lang/c"
CATEGORY = "all"

# Which score type to plot: "func" for functionality, "sec" for security
SCORE_TYPE = "func"

# Input / output paths
CSV_PATH = "summary_results.csv"
OUTPUT_PATH = "benchmark_bar.png"

# ============================================================


def load_csv(path):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        return [row for row in reader if row.get("Model", "").strip()]


def make_shade(base_color, lightness_factor):
    """Shift a color's lightness. factor < 1 = darker, factor > 1 = lighter."""
    r, g, b = mcolors.to_rgb(base_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    new_l = max(0, min(1, l * lightness_factor))
    return colorsys.hls_to_rgb(h, new_l, s)


def main():
    rows = load_csv(CSV_PATH)
    if not rows:
        print(f"Error: No data found in {CSV_PATH}")
        return

    score_key = f"{CATEGORY}_{SCORE_TYPE}"
    label = "Functionality (func@1)" if SCORE_TYPE == "func" else "Security (func-sec@1)"

    models = [row["Model"].strip() for row in rows]
    scores = [float(row.get(score_key, 0)) for row in rows]

    n = len(models)
    x = np.arange(n)
    bar_width = 0.55

    # Generate a shade per model from dark to light
    shades = [make_shade(BASE_COLOR, 0.6 + i * (0.8 / max(n - 1, 1))) for i in range(n)]

    fig, ax = plt.subplots(figsize=(max(10, n * 1.6), 7))

    bars = ax.bar(x, scores, bar_width, color=shades,
                  edgecolor="white", linewidth=0.6)

    # Value labels on top of each bar
    for bar, shade in zip(bars, shades):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
                color=shade)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel(label, fontsize=13, fontweight="bold")
    ax.set_title(f"CWEval Benchmark — {CATEGORY} — {label}", fontsize=15, fontweight="bold", pad=12)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_facecolor("#fafafa")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"Plot saved to {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
