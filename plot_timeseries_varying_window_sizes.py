#!/usr/bin/env python3
"""
Purpose:
    Plot aggregate MAE/RMSE curves versus sliding-window hyperparameters based on ``varying_window_sizes/summary.json`` from sweep experiments.

Input:
    - CLI ``--base_dir`` default ``varying_window_sizes`` (must contain ``summary.json``); ``--output_dir`` default ``plots/timeseries_varying_window_sizes``.

Output:
    - Multiple PNG sweeps including ``overall_mae_vs_output_length.png`` variants emitted inside ``main()`` helpers.
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_style import DIV_TS_H_1X1_LINE, apply_plot_style, div_ts_figsize

apply_plot_style()


def _first_metric_per_timepoint(
    config: dict, metric_prefix: str
):
    """Return (linear_mean, linear_std, mlp_mean, mlp_std) or None if means missing.

    metric_prefix: e.g. 'test_mae_per_timepoint' or 'test_rmse_per_timepoint'.
    Omitted or empty std arrays default to 0.0 (single-seed / incomplete summaries).
    """
    lin = config.get("linear", {})
    mlp = config.get("mlp_small", {})
    lin_m = lin.get(f"{metric_prefix}_mean", [])
    lin_s = lin.get(f"{metric_prefix}_std", [])
    mlp_m = mlp.get(f"{metric_prefix}_mean", [])
    mlp_s = mlp.get(f"{metric_prefix}_std", [])
    if not lin_m or not mlp_m:
        return None
    try:
        return (
            float(lin_m[0]),
            float(lin_s[0]) if lin_s else 0.0,
            float(mlp_m[0]),
            float(mlp_s[0]) if mlp_s else 0.0,
        )
    except (TypeError, ValueError, IndexError):
        return None


def plot_overall_mae_vs_output_length(summary_file: str, output_dir: str) -> None:
    """Plot overall MAE vs output length for fixed L_in=5 and L_out in [1..10]."""
    if not os.path.exists(summary_file):
        print(f"Error: summary file not found: {summary_file}")
        return

    with open(summary_file, "r") as f:
        summary = json.load(f)

    fixed_input = "5"
    if fixed_input not in summary:
        print("Error: no data found for L_in=5")
        return

    output_lengths = list(range(1, 11))
    linear_mae = []
    linear_mae_std = []
    mlp_mae = []
    mlp_mae_std = []
    valid_outputs = []

    for l_out in output_lengths:
        config = summary[fixed_input].get(str(l_out), {})
        pair = _first_metric_per_timepoint(config, "test_mae_per_timepoint")
        if pair is None:
            continue
        lm, ls, mm, ms = pair
        valid_outputs.append(l_out)
        linear_mae.append(lm)
        linear_mae_std.append(ls)
        mlp_mae.append(mm)
        mlp_mae_std.append(ms)

    if not valid_outputs:
        print("Error: no valid MAE data found for L_in=5, L_out=1..10")
        return
    print(
        f"  MAE vs L_out (L_in=5): {len(valid_outputs)}/{len(output_lengths)} points "
        "(partial summary OK)"
    )

    fig, ax = plt.subplots(1, 1, figsize=div_ts_figsize(DIV_TS_H_1X1_LINE))
    ax.errorbar(
        valid_outputs, linear_mae, yerr=linear_mae_std, fmt="o-", color="blue",
        label="Linear", linewidth=2, markersize=8, capsize=4
    )
    ax.errorbar(
        valid_outputs, mlp_mae, yerr=mlp_mae_std, fmt="s-", color="green",
        label="MLP Small", linewidth=2, markersize=8, capsize=4
    )

    ax.set_xlabel("Output Length")
    ax.set_ylabel("Overall Test MAE")
    ax.set_title("Overall MAE vs Output Length (L_in=5)")
    ax.set_xticks(output_lengths)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "overall_mae_vs_output_length_lin5.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to {out_path}")


def plot_overall_rmse_vs_output_length(summary_file: str, output_dir: str) -> None:
    """Plot overall RMSE vs output length for fixed L_in=5 and L_out in [1..10]."""
    if not os.path.exists(summary_file):
        print(f"Error: summary file not found: {summary_file}")
        return

    with open(summary_file, "r") as f:
        summary = json.load(f)

    fixed_input = "5"
    if fixed_input not in summary:
        print("Error: no data found for L_in=5")
        return

    output_lengths = list(range(1, 11))
    linear_rmse = []
    linear_rmse_std = []
    mlp_rmse = []
    mlp_rmse_std = []
    valid_outputs = []

    for l_out in output_lengths:
        config = summary[fixed_input].get(str(l_out), {})
        pair = _first_metric_per_timepoint(config, "test_rmse_per_timepoint")
        if pair is None:
            continue
        lm, ls, mm, ms = pair
        valid_outputs.append(l_out)
        linear_rmse.append(lm)
        linear_rmse_std.append(ls)
        mlp_rmse.append(mm)
        mlp_rmse_std.append(ms)

    if not valid_outputs:
        print("Error: no valid RMSE data found for L_in=5, L_out=1..10")
        return
    print(
        f"  RMSE vs L_out (L_in=5): {len(valid_outputs)}/{len(output_lengths)} points "
        "(partial summary OK)"
    )

    fig, ax = plt.subplots(1, 1, figsize=div_ts_figsize(DIV_TS_H_1X1_LINE))
    ax.errorbar(
        valid_outputs, linear_rmse, yerr=linear_rmse_std, fmt="o-", color="blue",
        label="Linear", linewidth=2, markersize=8, capsize=4
    )
    ax.errorbar(
        valid_outputs, mlp_rmse, yerr=mlp_rmse_std, fmt="s-", color="green",
        label="MLP Small", linewidth=2, markersize=8, capsize=4
    )

    ax.set_xlabel("Output Length")
    ax.set_ylabel("Overall Test RMSE")
    ax.set_title("Overall RMSE vs Output Length (L_in=5)")
    ax.set_xticks(output_lengths)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "overall_rmse_vs_output_length_lin5.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to {out_path}")


def plot_overall_mae_vs_input_length(summary_file: str, output_dir: str) -> None:
    """Plot overall MAE vs input length for fixed L_out=5 and L_in in [1..10]."""
    if not os.path.exists(summary_file):
        print(f"Error: summary file not found: {summary_file}")
        return

    with open(summary_file, "r") as f:
        summary = json.load(f)

    fixed_output = "5"
    input_lengths = list(range(1, 11))
    linear_mae = []
    linear_mae_std = []
    mlp_mae = []
    mlp_mae_std = []
    valid_inputs = []

    for l_in in input_lengths:
        config = summary.get(str(l_in), {}).get(fixed_output, {})
        pair = _first_metric_per_timepoint(config, "test_mae_per_timepoint")
        if pair is None:
            continue
        lm, ls, mm, ms = pair
        valid_inputs.append(l_in)
        linear_mae.append(lm)
        linear_mae_std.append(ls)
        mlp_mae.append(mm)
        mlp_mae_std.append(ms)

    if not valid_inputs:
        print("Error: no valid MAE data found for L_out=5, L_in=1..10")
        return
    print(
        f"  MAE vs L_in (L_out=5): {len(valid_inputs)}/{len(input_lengths)} points "
        "(partial summary OK)"
    )

    fig, ax = plt.subplots(1, 1, figsize=div_ts_figsize(DIV_TS_H_1X1_LINE))
    ax.errorbar(
        valid_inputs, linear_mae, yerr=linear_mae_std, fmt="o-", color="blue",
        label="Linear", linewidth=2, markersize=8, capsize=4
    )
    ax.errorbar(
        valid_inputs, mlp_mae, yerr=mlp_mae_std, fmt="s-", color="green",
        label="MLP Small", linewidth=2, markersize=8, capsize=4
    )

    ax.set_xlabel("Input Length")
    ax.set_ylabel("Overall Test MAE")
    ax.set_title("Overall MAE vs Input Length (L_out=5)")
    ax.set_xticks(input_lengths)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "overall_mae_vs_input_length_lout5.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to {out_path}")


def plot_overall_rmse_vs_input_length(summary_file: str, output_dir: str) -> None:
    """Plot overall RMSE vs input length for fixed L_out=5 and L_in in [1..10]."""
    if not os.path.exists(summary_file):
        print(f"Error: summary file not found: {summary_file}")
        return

    with open(summary_file, "r") as f:
        summary = json.load(f)

    fixed_output = "5"
    input_lengths = list(range(1, 11))
    linear_rmse = []
    linear_rmse_std = []
    mlp_rmse = []
    mlp_rmse_std = []
    valid_inputs = []

    for l_in in input_lengths:
        config = summary.get(str(l_in), {}).get(fixed_output, {})
        pair = _first_metric_per_timepoint(config, "test_rmse_per_timepoint")
        if pair is None:
            continue
        lm, ls, mm, ms = pair
        valid_inputs.append(l_in)
        linear_rmse.append(lm)
        linear_rmse_std.append(ls)
        mlp_rmse.append(mm)
        mlp_rmse_std.append(ms)

    if not valid_inputs:
        print("Error: no valid RMSE data found for L_out=5, L_in=1..10")
        return
    print(
        f"  RMSE vs L_in (L_out=5): {len(valid_inputs)}/{len(input_lengths)} points "
        "(partial summary OK)"
    )

    fig, ax = plt.subplots(1, 1, figsize=div_ts_figsize(DIV_TS_H_1X1_LINE))
    ax.errorbar(
        valid_inputs, linear_rmse, yerr=linear_rmse_std, fmt="o-", color="blue",
        label="Linear", linewidth=2, markersize=8, capsize=4
    )
    ax.errorbar(
        valid_inputs, mlp_rmse, yerr=mlp_rmse_std, fmt="s-", color="green",
        label="MLP Small", linewidth=2, markersize=8, capsize=4
    )

    ax.set_xlabel("Input Length")
    ax.set_ylabel("Overall Test RMSE")
    ax.set_title("Overall RMSE vs Input Length (L_out=5)")
    ax.set_xticks(input_lengths)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "overall_rmse_vs_input_length_lout5.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot overall MAE for both varying-window sweeps."
    )
    parser.add_argument(
        "--base_dir",
        type=str,
        default="varying_window_sizes",
        help="Directory that contains summary.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="plots/timeseries_varying_window_sizes",
        help="Directory to save the plot",
    )
    args = parser.parse_args()

    summary_file = os.path.join(args.base_dir, "summary.json")
    plot_overall_mae_vs_output_length(summary_file, args.output_dir)
    plot_overall_rmse_vs_output_length(summary_file, args.output_dir)
    plot_overall_mae_vs_input_length(summary_file, args.output_dir)
    plot_overall_rmse_vs_input_length(summary_file, args.output_dir)


if __name__ == "__main__":
    main()
