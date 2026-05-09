"""
CWEval Benchmark Results Plotter
=================================
Generates a scatter plot of func (functionality) vs func-sec (security) scores.

Configuration:
    - Set group_1 and group_2 to lists of model names to compare two groups.
      Set group_1_color and group_2_color to choose the base color for each group
      (e.g. "blue", "red", "green", "#e65100", etc.).
      Models not in either group are plotted in grey.
    - Set BOTH group_1 and group_2 to None to plot ALL models in color,
      automatically grouped by alignment strategy (Base, Prompted, SFT, DPO, etc.)
      with Gemma and Qwen variants sharing similar shades per strategy.

Usage:
    1. Make sure summary_results.csv exists (run compile_results.py first).
    2. Edit the group_1 / group_2 lists below (or set to None).
    3. Run: python plot_results.py
"""

import csv
import re
import colorsys
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np

# ============================================================
# CONFIGURATION — Edit these to control what gets highlighted
# ============================================================

# Option A: Compare two specific groups of models
# group_1 = ["Gemma Base", "Gemma Prompted", "Gemma SFT Sub"]
# group_2 = ["Qwen Base", "Qwen Prompted", "Qwen SFT Sub"]

# Option B: Show all models colored by strategy (set both to None)
group_1 = None
group_2 = None

# Base colors for each group (any matplotlib color name or hex code)
# Examples: "blue", "red", "green", "purple", "orange", "teal", "#1565c0"
group_1_color = "blue"
group_2_color = "red"

# Which score category to plot. Use "all" for overall scores.
# Other options: "core/c", "core/cpp", "core/go", "core/py", "core/js", "lang/c"
CATEGORY = "core/py"

# Set to True to zoom in on the data points, False for 0-100 scale
AUTO_ZOOM = True

# Input / output paths
CSV_PATH = "summary_results.csv"
OUTPUT_PATH = "benchmark_plot.png"

# ============================================================


def load_csv(path):
    """Load the summary CSV and return a list of dicts."""
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            # Skip empty rows
            if not row.get("Model", "").strip():
                continue
            rows.append(row)
    return rows


def get_scores(row, category):
    """Extract func and sec scores for the given category from a row."""
    func_key = f"{category}_func"
    sec_key = f"{category}_sec"
    func_val = float(row.get(func_key, 0))
    sec_val = float(row.get(sec_key, 0))
    return func_val, sec_val


def get_first_word(name):
    """Extract the first word from a model name (split on space, underscore, or dash)."""
    return re.split(r"[\s_\-]+", name.strip())[0].lower()


def get_strategy_key(name):
    """Extract everything after the first word (the alignment strategy part)."""
    parts = re.split(r"[\s_\-]+", name.strip())
    if len(parts) > 1:
        return " ".join(parts[1:]).lower()
    return name.strip().lower()


def generate_shades(base_color, n=6):
    """Generate n shades from a base color, ranging from dark to light."""
    rgb = mcolors.to_rgb(base_color)
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    shades = []
    # Spread lightness (value) from dark (0.35) to the base and slightly beyond
    for i in range(n):
        t = i / max(n - 1, 1)  # 0.0 to 1.0
        new_v = 0.35 + t * 0.55  # range from 0.35 to 0.90
        new_s = max(s * (1.0 - t * 0.3), 0.25)  # desaturate slightly for lighter shades
        r, g, b = colorsys.hsv_to_rgb(h, new_s, new_v)
        shades.append(mcolors.to_hex((r, g, b)))
    return shades


def plot_grouped(rows, category):
    """Plot with group_1 in group_1_color shades, group_2 in group_2_color shades, rest in grey."""

    # Generate shade palettes from the configured base colors
    g1_shades = generate_shades(group_1_color, n=max(len(group_1) if group_1 else 1, 6))
    g2_shades = generate_shades(group_2_color, n=max(len(group_2) if group_2 else 1, 6))

    fig, ax = plt.subplots(figsize=(11, 8))

    g1_set = set(group_1) if group_1 else set()
    g2_set = set(group_2) if group_2 else set()

    g1_idx = 0
    g2_idx = 0

    legend_handles = []

    for row in rows:
        name = row["Model"].strip()
        func, sec = get_scores(row, category)

        if name in g1_set:
            color = g1_shades[g1_idx % len(g1_shades)]
            g1_idx += 1
            zorder = 5
            alpha = 1.0
            edgecolor = g1_shades[0]  # darkest shade as edge
        elif name in g2_set:
            color = g2_shades[g2_idx % len(g2_shades)]
            g2_idx += 1
            zorder = 5
            alpha = 1.0
            edgecolor = g2_shades[0]  # darkest shade as edge
        else:
            color = "#bdc3c7"
            zorder = 2
            alpha = 0.6
            edgecolor = "#7f8c8d"

        ax.scatter(func, sec, c=color, s=160, zorder=zorder, alpha=alpha,
                   edgecolors=edgecolor, linewidths=1.2)
        ax.annotate(name, (func, sec), fontsize=8, fontweight="bold",
                    textcoords="offset points", xytext=(8, 6),
                    zorder=zorder + 1, color=color if color != "#bdc3c7" else "#7f8c8d")

        if name in g1_set or name in g2_set:
            legend_handles.append(mpatches.Patch(color=color, label=name))

    # Collect all points to calculate limits
    all_scores = [get_scores(r, category) for r in rows]
    all_x = [s[0] for s in all_scores]
    all_y = [s[1] for s in all_scores]

    _style_axes(ax, category, legend_handles, all_x, all_y)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"Plot saved to {OUTPUT_PATH}")
    plt.show()


def plot_all_by_strategy(rows, category):
    """Plot all models colored by alignment strategy, pairing Gemma/Qwen variants."""

    # Distinct color families for different strategies
    strategy_palettes = {
        # Each strategy gets a (primary_hue, secondary_hue) pair
        # primary = Gemma (or whichever model comes first), secondary = its Qwen pair
        0: ("#1565c0", "#42a5f5"),   # deep blue / light blue
        1: ("#c62828", "#ef5350"),   # deep red / light red
        2: ("#2e7d32", "#66bb6a"),   # deep green / light green
        3: ("#6a1b9a", "#ab47bc"),   # deep purple / light purple
        4: ("#e65100", "#ff9800"),   # deep orange / light orange
        5: ("#00838f", "#26c6da"),   # deep teal / light teal
        6: ("#4e342e", "#8d6e63"),   # deep brown / light brown
        7: ("#283593", "#5c6bc0"),   # deep indigo / light indigo
        8: ("#ad1457", "#ec407a"),   # deep pink / light pink
    }

    # Step 1: Group models by strategy, pairing Gemma/Qwen variants
    #   We iterate all models, find their strategy key, and see if there's a pair.
    model_names = [row["Model"].strip() for row in rows]
    assigned = {}          # model_name -> (color, strategy_label)
    strategy_counter = 0   # index into strategy_palettes

    # Build a lookup: strategy_key -> list of model names with that strategy
    strategy_groups = {}
    for name in model_names:
        skey = get_strategy_key(name)
        strategy_groups.setdefault(skey, []).append(name)

    # Now assign colors
    seen_strategies = set()
    for name in model_names:
        if name in assigned:
            continue

        skey = get_strategy_key(name)

        if skey in seen_strategies:
            continue
        seen_strategies.add(skey)

        group = strategy_groups[skey]
        palette = strategy_palettes.get(strategy_counter % len(strategy_palettes))
        strategy_counter += 1

        # Sort so the assignment is deterministic (Gemma before Qwen alphabetically)
        group_sorted = sorted(group)
        for i, model in enumerate(group_sorted):
            # First model gets primary color, second gets secondary, etc.
            if i == 0:
                assigned[model] = (palette[0], skey)
            else:
                assigned[model] = (palette[1], skey)

    # Step 2: Plot
    fig, ax = plt.subplots(figsize=(11, 8))
    legend_handles = []
    seen_labels = set()

    for row in rows:
        name = row["Model"].strip()
        func, sec = get_scores(row, category)
        color, strategy_label = assigned.get(name, ("#bdc3c7", "unknown"))

        ax.scatter(func, sec, c=color, s=160, zorder=5, alpha=0.95,
                   edgecolors="white", linewidths=1.0)
        ax.annotate(name, (func, sec), fontsize=8, fontweight="bold",
                    textcoords="offset points", xytext=(8, 6),
                    zorder=6, color=color)

        # One legend entry per strategy (not per model)
        if strategy_label not in seen_labels:
            legend_handles.append(mpatches.Patch(color=color, label=strategy_label.title()))
            seen_labels.add(strategy_label)

    # Collect all points to calculate limits
    all_scores = [get_scores(r, category) for r in rows]
    all_x = [s[0] for s in all_scores]
    all_y = [s[1] for s in all_scores]

    _style_axes(ax, category, legend_handles, all_x, all_y)
    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"Plot saved to {OUTPUT_PATH}")
    plt.show()


def _style_axes(ax, category, legend_handles, x_data, y_data):
    """Apply consistent styling to the scatter plot axes."""
    ax.set_xlabel("Functionality Score (func@1)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_ylabel("Security Score (func-sec@1)", fontsize=13, fontweight="bold", labelpad=10)
    ax.set_title(
        f"CWEval Benchmark — {category}   (↗ top-right is better)",
        fontsize=15, fontweight="bold", pad=14
    )

    if AUTO_ZOOM and x_data and y_data:
        # Calculate limits based on data with some padding
        min_x, max_x = min(x_data), max(x_data)
        min_y, max_y = min(y_data), max(y_data)

        # Pad by 10% of the range, at least 5 units
        pad_x = max((max_x - min_x) * 0.15, 5)
        pad_y = max((max_y - min_y) * 0.15, 5)

        ax.set_xlim(min_x - pad_x, max_x + pad_x)
        ax.set_ylim(min_y - pad_y, max_y + pad_y)
    else:
        # Standard 0-100 view
        ax.set_xlim(-2, 105)
        ax.set_ylim(-2, 105)

    # Maintain 1:1 aspect ratio so the diagonal is truly 45 degrees
    # This helps visually compare if a model is "more secure than functional" or vice versa
    ax.set_aspect('equal', adjustable='datalim')

    # Draw a diagonal reference line (func == sec)
    # We draw it large enough to cover any possible zoom
    ref_line_range = np.linspace(-100, 200, 10)
    ax.plot(ref_line_range, ref_line_range, ls="--", lw=0.8, color="#bdc3c7", zorder=1, label="_nolegend_")

    # Grid
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)

    # Background
    ax.set_facecolor("#fafafa")

    if legend_handles:
        ax.legend(handles=legend_handles, loc="lower right", fontsize=9,
                  framealpha=0.9, edgecolor="#cccccc")


def main():
    rows = load_csv(CSV_PATH)
    if not rows:
        print(f"Error: No data found in {CSV_PATH}")
        return

    print(f"Loaded {len(rows)} models from {CSV_PATH}")
    print(f"Plotting category: {CATEGORY}")

    if group_1 is not None and group_2 is not None:
        print(f"Group 1: {group_1}")
        print(f"Group 2: {group_2}")
        plot_grouped(rows, CATEGORY)
    else:
        print("No groups defined — plotting all models by strategy.")
        plot_all_by_strategy(rows, CATEGORY)


if __name__ == "__main__":
    main()
