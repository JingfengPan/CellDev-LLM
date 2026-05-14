"""
Purpose:
    Turn rolling benchmark JSON outputs into side-by-side tables comparing peak correlations vs curated reference lineage profiles.

Input:
    - CLI ``--results-json`` default ``benchmark_experiments/timeseries_benchmark/timeseries_rolling_corr_seed42.json``;
      predictor key ``--predictor`` default ``embedding_mlp``.

Output:
    - PNG table figure ``timeseries_paper_comparison_table_seed42.png`` default path beside benchmark JSON (two stacked tables).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt

from plot_style import apply_plot_style

apply_plot_style()
FONT_SIZE = 18
VALUE_DECIMALS = 5

Row = Tuple[str, Optional[float], Optional[float], Optional[float], str]

# Approximate visual readings from the split paper figures. These are peak correlations,
# estimated from the centerline of each curve, not the top edge of the stroke.
PAPER_PEAK_R: Dict[str, float] = {
    "P0": 1.000,
    "AB": 0.981,
    "ABp": 0.981,
    "ABpl": 1.000,
    "ABplp": 0.943,
    "ABplpa": 0.983,
    "ABplpaa": 0.979,
    "ABplpaaa": 0.979,
    "ABplpaaaa": 0.974,
    "ABplpaaaap": 0.985,
    "ABplpaaaapa": 1.000,
    "P1": 1.000,
    "P2": 0.992,
    "P3": 0.983,
    "D": 0.992,
    "Da": 0.989,
    "Dap": 0.991,
    "Dapp": 0.989,
    "Dappp": 0.991,
    "Dapppa": 1.000,
}

PATH1: Tuple[str, ...] = (
    "P0",
    "AB",
    "ABp",
    "ABpl",
    "ABplp",
    "ABplpa",
    "ABplpaa",
    "ABplpaaa",
    "ABplpaaaa",
    "ABplpaaaap",
    "ABplpaaaapa",
)
PATH2: Tuple[str, ...] = (
    "P0",
    "P1",
    "P2",
    "P3",
    "D",
    "Da",
    "Dap",
    "Dapp",
    "Dappp",
    "Dapppa",
)


def _peak_finite(values: List[float], times: List[int]) -> Tuple[Optional[float], str]:
    finite: List[Tuple[int, float]] = []
    for t, v in zip(times, values):
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            finite.append((int(t), float(v)))
    if not finite:
        return None, "N/A"
    peak_time, peak_r = max(finite, key=lambda x: x[1])
    return peak_r, str(peak_time)


def load_path_rows(results_json: str, predictor: str, lineage: Tuple[str, ...]) -> List[Row]:
    with open(results_json, "r", encoding="utf-8") as f:
        results = json.load(f)

    cells = results.get("cells", {})
    rows: List[Row] = []
    for cell in lineage:
        paper_peak = PAPER_PEAK_R.get(cell)
        our_peak: Optional[float] = None
        peak_time = "N/A"

        blob = cells.get(cell)
        if isinstance(blob, dict) and "error" not in blob:
            pred = blob.get(predictor, {})
            if isinstance(pred, dict):
                our_peak, peak_time = _peak_finite(
                    pred.get("correlation", []),
                    pred.get("time", []),
                )

        # Omit cells where either side is unavailable, instead of showing N/A rows.
        if paper_peak is None or our_peak is None:
            continue
        rows.append((cell, paper_peak, our_peak, our_peak - paper_peak, peak_time))
    return rows


def _fmt(value: Optional[float]) -> str:
    return f"{value:.{VALUE_DECIMALS}f}" if value is not None else "N/A"


def _draw_table(ax: plt.Axes, title: str, rows: List[Row]) -> None:
    ax.axis("off")
    ax.set_title(title, pad=4)

    col_labels = [
        "Cell",
        "Paper peak r",
        "Our peak r",
        "Difference",
        "Peak time",
    ]
    cell_text = [
        [cell, _fmt(paper), _fmt(ours), _fmt(delta), peak_time]
        for cell, paper, ours, delta, peak_time in rows
    ]

    col_widths = [0.28, 0.20, 0.20, 0.18, 0.18]
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colColours=["#f0f0f0"] * len(col_labels),
        colWidths=col_widths,
        bbox=[0.02, 0.02, 0.96, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FONT_SIZE)

    for j in range(len(col_labels)):
        table[(0, j)].set_text_props(weight="bold")

    for i, (_, _, _, delta, _) in enumerate(rows, start=1):
        if delta > 0.0:
            table[(i, 2)].set_text_props(color="red")
            table[(i, 3)].set_text_props(color="red")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot paper-vs-timeseries benchmark peak-correlation table."
    )
    parser.add_argument(
        "--results-json",
        type=str,
        default=os.path.join(
            "benchmark_experiments",
            "timeseries_benchmark",
            "timeseries_rolling_corr_seed42.json",
        ),
        help="Timeseries benchmark JSON.",
    )
    parser.add_argument(
        "--predictor",
        type=str,
        default="embedding_mlp",
        help="Predictor key to compare (default: embedding_mlp).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            "benchmark_experiments",
            "timeseries_benchmark",
            "timeseries_paper_comparison_table_seed42.png",
        ),
        help="Output PNG path.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.results_json):
        raise SystemExit(f"Results JSON not found: {args.results_json}")

    path1_rows = load_path_rows(args.results_json, args.predictor, PATH1)
    path2_rows = load_path_rows(args.results_json, args.predictor, PATH2)

    fig, axes = plt.subplots(2, 1, figsize=(15, 8.6))
    _draw_table(axes[0], "P0 -> ABplpaaaapa (path 1)", path1_rows)
    _draw_table(axes[1], "P0 -> Dapppa (path 2)", path2_rows)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.96, bottom=0.04, hspace=0.18)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")
    plt.close()


if __name__ == "__main__":
    main()
