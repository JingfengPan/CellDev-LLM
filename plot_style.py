"""
Purpose:
    Central place for matplotlib sizing/font/grid constants (``plot_style.apply_plot_style``) reused across plotting utilities so papers share typography.

Used in the paper:
    Shared figure style for all plotting scripts.

Input:
    - Imported by other modules; optional runtime tweaks occur via constants defined near module top.

Output:
    - Mutates global matplotlib rcParams when callers invoke ``apply_plot_style()`` before saving figures.
"""

from __future__ import annotations

PLOT_FONT_SIZE = 24

# Cellfate: same figure height for every saved figure in this task.
CELLFATE_FIG_H = 8.0

# Width for comparison heatmaps (cellfate task); height matches CELLFATE_FIG_H.
CELLFATE_HEATMAP_W = 12.0

# Division / timeseries: same total figure width (e.g. 1×2 vs 2×3 subplots).
DIV_TS_FIG_W = 16.0

# Height of one row in a 2-column timeseries grid (scaled from legacy 14"×3.5"/row).
DIV_TS_SUBPLOT_ROW_H = 3.5 * DIV_TS_FIG_W / 14.0

PLOT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": PLOT_FONT_SIZE,
    "axes.titlesize": PLOT_FONT_SIZE,
    "axes.labelsize": PLOT_FONT_SIZE,
    "xtick.labelsize": PLOT_FONT_SIZE,
    "ytick.labelsize": PLOT_FONT_SIZE,
    "legend.fontsize": PLOT_FONT_SIZE,
    "figure.titlesize": PLOT_FONT_SIZE,
    "font.weight": "normal",
}


def apply_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(PLOT_RC)


def cellfate_figsize(width_in: float) -> tuple[float, float]:
    return (float(width_in), CELLFATE_FIG_H)


def div_ts_figsize(height_in: float) -> tuple[float, float]:
    return (DIV_TS_FIG_W, float(height_in))


# Benchmark rolling correlation (one lineage path per figure, 1 × n_predictors panels).
BENCHMARK_ROLLING_PATH_FIG_W_SCALE = 1.45
BENCHMARK_ROLLING_PATH_ROW_H_SCALE = 1.85


def benchmark_rolling_path_figsize() -> tuple[float, float]:
    """Wider/taller single-row figure for one developmental path (matches DIV_TS style)."""
    w = DIV_TS_FIG_W * BENCHMARK_ROLLING_PATH_FIG_W_SCALE
    h = DIV_TS_SUBPLOT_ROW_H * BENCHMARK_ROLLING_PATH_ROW_H_SCALE
    return (float(w), float(h))


# Division-time figures that must match the scatter panel (square inches per panel).
DIV_TS_SQUARE_PANEL_IN = 8.0
DIV_TS_FIGSIZE_SQUARE = (DIV_TS_SQUARE_PANEL_IN, DIV_TS_SQUARE_PANEL_IN)
DIV_TS_FIGSIZE_1X2_SQUARE = (2.0 * DIV_TS_SQUARE_PANEL_IN, DIV_TS_SQUARE_PANEL_IN)

# Timeseries distribution grids (hist + scatter): large cells (inches per subplot side) and smaller type.
TS_DIST_GRID_CELL_IN = 4.0
TS_DIST_FONT = 16
TS_DIST_TICK = 12
TS_DIST_LEGEND = 16

# Typical heights (inches) for DIV_TS_FIG_W-wide figures (match legacy aspect where noted).
DIV_TS_H_1X2_METRICS = 8.0
DIV_TS_H_1X3_SCATTER = 7.0
DIV_TS_H_2X3_FEATURE = 12.0 * DIV_TS_FIG_W / 20.0
DIV_TS_H_2X3_TRENDS = 12.0 * DIV_TS_FIG_W / 22.0
# Same total width; 3 rows × 2 cols needs ~1.5× the height of 2×3 for similar row size.
DIV_TS_H_3X2_TRENDS = DIV_TS_H_2X3_TRENDS * 3.0 / 2.0
DIV_TS_H_1X1_LINE = 6.0 * DIV_TS_FIG_W / 10.0

# Heatmap height for division/timeseries comparison plots (same width as other div/ts figures).
DIV_TS_HEATMAP_H = CELLFATE_FIG_H

# Model × feature comparison heatmaps (cellfate, division_time, timeseries): identical inches for every
# saved PNG; only the metric (and colormap scale) changes. Four predictor rows vs legacy three-row layout.
_COMPARISON_HEATMAP_ROW_SCALE = 4.0 / 3.0
COMPARISON_HEATMAP_FIG_W = max(CELLFATE_HEATMAP_W, DIV_TS_FIG_W)
COMPARISON_HEATMAP_FIG_H = CELLFATE_FIG_H * _COMPARISON_HEATMAP_ROW_SCALE
