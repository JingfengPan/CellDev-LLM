#!/usr/bin/env python3
"""
Purpose:
    Plot timeseries Test MAE bars from ``timeseries_feature_ablation/summary.json`` contrasted with embedding baseline MAE parsed from ``comparison_summary.txt``.

Used in the paper:
    Fig. 5b.

Input:
    - CLI ``--ablation_dir``, ``--baseline_dir``, ``--output_dir``.

Output:
    - ``timeseries_feature_ablation_mlp_small.png`` written inside ``--output_dir`` default ``plots/timeseries_feature_ablation``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import DIV_TS_FIGSIZE_SQUARE, PLOT_FONT_SIZE, apply_plot_style

apply_plot_style()

PLOT_COMBINATIONS = [
    ("gene", ["genes"]),
    ("size + gene", ["volume_surface_genes"]),
    ("age + size + gene", ["age_volume_surface_genes"]),
]
FULL_FEATURE_KEY = "age_volume_surface_genes"



def load_ablation_results(ablation_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load ablation summary.json aggregated means (same schema as division_time script)."""
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    summary_file = os.path.join(ablation_dir, "summary.json")
    if not os.path.exists(summary_file):
        print(f"Error: summary.json not found at {summary_file}")
        return results

    try:
        with open(summary_file, "r") as f:
            summary_data = json.load(f)
        results_dict = summary_data.get("results", {})
        for dataset_name, dataset_results in results_dict.items():
            aggregated = dataset_results.get("aggregated_metrics", {})
            linear_metrics: Dict[str, float] = {}
            mlp_metrics: Dict[str, float] = {}
            for metric in ["test_mse", "test_rmse", "test_mae", "test_pearson_r", "test_spearman_rho"]:
                linear_val = aggregated.get("linear", {}).get(metric, {}).get("mean", 0)
                mlp_val = aggregated.get("mlp_small", {}).get(metric, {}).get("mean", 0)
                linear_metrics[metric] = float(linear_val)
                mlp_metrics[metric] = float(mlp_val)
            results[dataset_name] = {"linear": linear_metrics, "mlp_small": mlp_metrics}
    except Exception as e:
        print(f"Error: Failed to load summary.json: {e}")
        raise

    return results


def resolve_dataset_key(results: Dict[str, Dict], aliases: List[str]) -> Optional[str]:
    for name in aliases:
        if name in results:
            return name
    return None


def _parse_pm_float(s: str) -> float:
    s = s.strip().split("±")[0].strip()
    return float(s)


def load_baseline_timeseries_mlp_from_comparison_summary(baseline_dir: str) -> Optional[Dict[str, float]]:
    """Mean Test-MAE (and Test-RMSE) across t+1..t+5 for mlp_small under TIMESERIES_ALLGENES / MEAN pooling."""
    path = os.path.join(baseline_dir, "comparison_summary.txt")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    m = re.search(
        r"TASK:\s*TIMESERIES_ALLGENES\s*\n=+\s*\n(.*?)(?=\n={5,}\nTASK:|\Z)",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if not m:
        print("Warning: TIMESERIES_ALLGENES block not found in comparison_summary.txt")
        return None
    block = m.group(1)
    m2 = re.search(r"###\s*Pooling:\s*MEAN\s*###.*?\n-{10,}\n", block, re.DOTALL)
    if not m2:
        print("Warning: Pooling MEAN table not found for TIMESERIES_ALLGENES")
        return None
    start = m2.end()
    rest = block[start:]
    rest = rest.split("Per-Feature Errors")[0]

    test_rmse_vals: List[float] = []
    test_mae_vals: List[float] = []
    in_mlp = False

    for line in rest.splitlines():
        raw = line.rstrip()
        if not raw.strip() or raw.strip().startswith("Model"):
            continue
        parts = [p.strip() for p in raw.split("|") if p.strip()]
        if not parts:
            continue
        if parts[0] == "linear":
            in_mlp = False
            continue
        if parts[0] == "mlp_small":
            in_mlp = True
            if len(parts) >= 6 and parts[1].startswith("t+"):
                test_rmse_vals.append(_parse_pm_float(parts[3]))
                test_mae_vals.append(_parse_pm_float(parts[5]))
            continue
        if in_mlp and parts[0].startswith("t+") and len(parts) >= 5:
            test_rmse_vals.append(_parse_pm_float(parts[2]))
            test_mae_vals.append(_parse_pm_float(parts[4]))

    if not test_rmse_vals:
        print("Warning: No mlp_small timepoint rows parsed for TIMESERIES_ALLGENES")
        return None

    return {
        "test_rmse": float(np.mean(test_rmse_vals)),
        "test_mae": float(np.mean(test_mae_vals)),
    }


def plot_timeseries_feature_ablation_metrics(
    ablation_results: Dict[str, Dict[str, Dict[str, float]]],
    baseline_mlp: Optional[Dict[str, float]],
    predictor_type: str,
    output_path: str,
) -> None:
    """Single panel: Test MAE."""
    baseline = baseline_mlp or {}

    dataset_names: List[str] = []
    test_mae_vals: List[float] = []

    for label, aliases in PLOT_COMBINATIONS:
        key = resolve_dataset_key(ablation_results, aliases)
        if key is None:
            continue
        metrics = ablation_results[key].get(predictor_type, {})
        dataset_names.append(label)
        test_mae_vals.append(metrics.get("test_mae", 0.0))

    # Fallback only: older ablation runs without the full-feature bundle use the baseline value
    # (different split and heads, so not directly comparable).
    if FULL_FEATURE_KEY not in ablation_results and baseline:
        print("Warning: ablation summary has no age_volume_surface_genes; using baseline for the full-feature bar")
        dataset_names.append("age + size + gene")
        test_mae_vals.append(baseline.get("test_mae", 0.0))

    if len(dataset_names) == 0:
        print(f"Warning: No metrics found for {predictor_type}")
        return

    fig, ax = plt.subplots(figsize=DIV_TS_FIGSIZE_SQUARE)
    x_pos = np.arange(len(dataset_names))
    width = 0.6

    def _ylim(vals: List[float], pad: float = 0.12) -> Tuple[float, float]:
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 1e-9)
        return float(lo - pad * span), float(hi + pad * span)

    bars = ax.bar(
        x_pos,
        test_mae_vals,
        width,
        alpha=0.75,
        color="steelblue",
        edgecolor="black",
        linewidth=1.1,
    )
    ax.set_ylabel("Mean absolute error")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names, rotation=25, ha="right")
    y0, y1 = _ylim(test_mae_vals)
    ax.set_ylim([y0, y1])
    ax.grid(True, alpha=0.3, axis="y")
    ax.plot(x_pos, test_mae_vals, color="midnightblue", marker="o", linewidth=2.0, markersize=7)
    for bar, val in zip(bars, test_mae_vals):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=PLOT_FONT_SIZE,
        )

    ax.set_box_aspect(1)

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to {output_path}")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot timeseries feature ablation (Test MAE)")
    parser.add_argument(
        "--ablation_dir",
        type=str,
        default="timeseries_feature_ablation",
        help="Directory with summary.json (default: timeseries_feature_ablation)",
    )
    parser.add_argument(
        "--baseline_dir",
        type=str,
        default="baseline_results",
        help="Directory with comparison_summary.txt (default: baseline_results)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots/timeseries_feature_ablation",
        help="Where to save PNG (default: plots/timeseries_feature_ablation)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading ablation results...")
    ablation_results = load_ablation_results(args.ablation_dir)
    print(f"  Datasets: {sorted(ablation_results.keys())}")

    print("Loading baseline TIMESERIES_ALLGENES mlp_small (MEAN pooling) from comparison_summary.txt...")
    baseline_mlp = load_baseline_timeseries_mlp_from_comparison_summary(args.baseline_dir)
    if baseline_mlp:
        print(f"  Baseline mean Test-MAE: {baseline_mlp['test_mae']:.4f}")
    else:
        print("  Warning: baseline not parsed; plot will omit third bar if no baseline.")

    out = os.path.join(args.output_dir, "timeseries_feature_ablation_mlp_small.png")
    plot_timeseries_feature_ablation_metrics(ablation_results, baseline_mlp, "mlp_small", out)

    print("Done.")


if __name__ == "__main__":
    main()
