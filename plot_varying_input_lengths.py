#!/usr/bin/env python3
"""
Purpose:
    Summarize accuracy vs input-length sweeps stored by ``test_cellfate_division_varying_input.py`` style summaries with baseline overlays.

Used in the paper:
    Fig. 3g (cell fate) and Fig. 4e (cell division).

Input:
    - CLI ``--summary_file`` default ``varying_input_lengths/summary.json``; ``--output_dir`` default ``plots/varying_input_lengths``.

Output:
    - Combined PNG plots saved inside ``output_dir`` for cellfate and division metrics depending on summary schema detection.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse

from plot_style import (
    PLOT_FONT_SIZE,
    DIV_TS_H_1X1_LINE,
    apply_plot_style,
    cellfate_figsize,
    div_ts_figsize,
)

apply_plot_style()


def load_varying_input_summary(summary_file: str) -> tuple:
    """Load full summary dict and return (results, tasks_to_plot).

    tasks_to_plot comes from summary['tasks'] when present; otherwise every
    task key under results (works for incomplete runs).
    """
    if not os.path.exists(summary_file):
        print(f"Warning: Summary file not found: {summary_file}")
        return {}, []

    try:
        with open(summary_file, "r") as f:
            summary_data = json.load(f)
    except Exception as e:
        print(f"Error loading summary file {summary_file}: {e}")
        return {}, []

    results = summary_data.get("results", {}) or {}
    declared = summary_data.get("tasks")
    if declared:
        tasks = [t for t in declared if t in results]
    else:
        tasks = list(results.keys())
    return results, tasks


def plot_combined_accuracy(
    results: dict,
    task: str,
    output_path: str
):
    """Plot MLP-small test metric vs input length.
    
    Args:
        results: Results dictionary from load_varying_input_results
        task: 'cellfate' or 'division_time'
        output_path: Path to save the plot
    """
    if task not in results:
        print(f"Warning: Task '{task}' not found in results")
        return
    
    task_results = results[task]
    
    # division_time uses MAE; cellfate uses accuracy
    use_mae = (task == 'division_time')
    
    # Collect data for both models
    input_lengths = []
    linear_train = []
    linear_train_std = []
    linear_test = []
    linear_test_std = []
    mlp_train = []
    mlp_train_std = []
    mlp_test = []
    mlp_test_std = []
    mlp_test_auroc = []
    mlp_test_auroc_std = []
    
    # Sort input lengths numerically
    sorted_input_lengths = sorted([int(k) for k in task_results.keys() if task_results[k] is not None])
    
    for input_length in sorted_input_lengths:
        input_length_str = str(input_length)
        if input_length_str not in task_results:
            continue
        
        model_results = task_results[input_length_str]
        if model_results is None:
            continue
        
        linear_results = model_results.get('linear', {})
        mlp_results = model_results.get('mlp_small', {})
        
        if not linear_results and not mlp_results:
            continue
        
        input_lengths.append(input_length)
        
        # Linear
        if use_mae:
            linear_train.append(linear_results.get('train_mae_mean', 0) if linear_results else 0)
            linear_train_std.append(linear_results.get('train_mae_std', 0) if linear_results else 0)
            linear_test.append(linear_results.get('test_mae_mean', 0) if linear_results else 0)
            linear_test_std.append(linear_results.get('test_mae_std', 0) if linear_results else 0)
        else:
            linear_train.append(linear_results.get('train_accuracy_mean', 0) if linear_results else 0)
            linear_train_std.append(linear_results.get('train_accuracy_std', 0) if linear_results else 0)
            linear_test.append(linear_results.get('test_accuracy_mean', 0) if linear_results else 0)
            linear_test_std.append(linear_results.get('test_accuracy_std', 0) if linear_results else 0)
        
        # MLP
        if use_mae:
            mlp_train.append(mlp_results.get('train_mae_mean', 0) if mlp_results else 0)
            mlp_train_std.append(mlp_results.get('train_mae_std', 0) if mlp_results else 0)
            mlp_test.append(mlp_results.get('test_mae_mean', 0) if mlp_results else 0)
            mlp_test_std.append(mlp_results.get('test_mae_std', 0) if mlp_results else 0)
            mlp_test_auroc.append(float('nan'))
            mlp_test_auroc_std.append(0.0)
        else:
            mlp_train.append(mlp_results.get('train_accuracy_mean', 0) if mlp_results else 0)
            mlp_train_std.append(mlp_results.get('train_accuracy_std', 0) if mlp_results else 0)
            mlp_test.append(mlp_results.get('test_accuracy_mean', 0) if mlp_results else 0)
            mlp_test_std.append(mlp_results.get('test_accuracy_std', 0) if mlp_results else 0)
            mlp_test_auroc.append(
                float(mlp_results.get('test_auroc_weighted_mean', float('nan')))
                if mlp_results and mlp_results.get('test_auroc_weighted_mean') is not None
                else float('nan')
            )
            au_std = mlp_results.get('test_auroc_weighted_std') if mlp_results else None
            mlp_test_auroc_std.append(float(au_std) if au_std is not None else 0.0)
    
    if len(input_lengths) == 0:
        print(f"Warning: No data found for {task}")
        return
    
    # Determine metric name and y-axis limits
    if use_mae:
        all_values = mlp_test
        if all_values:
            y_max = max(all_values) * 1.1
            y_min = max(0, min(all_values) * 0.9)

    else:
        acc_vals = [v for v in mlp_test if v > 0]
        auroc_vals = [v for v in mlp_test_auroc if np.isfinite(v)]
        combined = acc_vals + auroc_vals
        if combined:
            pad = max(
                (max(mlp_test_std) if mlp_test_std else 0.0),
                (max(mlp_test_auroc_std) if mlp_test_auroc_std else 0.0),
            )
            pad = max(pad * 2, 0.10)
            y_min = max(0.0, min(combined) - pad)
            y_max = min(1.0, max(combined) + pad)
        else:
            y_min, y_max = 0.0, 1.0

    # Create single-axis plot (MLP test only)
    if task == 'cellfate':
        fig, ax = plt.subplots(figsize=cellfate_figsize(12))
    else:
        fig, ax = plt.subplots(figsize=div_ts_figsize(DIV_TS_H_1X1_LINE))
    if any(mlp_test):
        ax.plot(input_lengths, mlp_test, 's-', color='green', linewidth=2, markersize=8, label='Accuracy')
        ax.fill_between(
            input_lengths,
            [m - s for m, s in zip(mlp_test, mlp_test_std)],
            [m + s for m, s in zip(mlp_test, mlp_test_std)],
            alpha=0.2,
            color='green'
        )

        # Add value labels for test points
        for x, y in zip(input_lengths, mlp_test):
            ax.annotate(
                f'{y:.3f}',
                (x, y),
                textcoords="offset points",
                xytext=(0, 8),
                ha='center',
                fontsize=18,
                color='green'
            )

    if task == 'cellfate' and any(np.isfinite(v) for v in mlp_test_auroc):
        ax.plot(
            input_lengths,
            mlp_test_auroc,
            'o-',
            color='darkorange',
            linewidth=2,
            markersize=8,
            label='AUROC',
        )
        ax.fill_between(
            input_lengths,
            [m - s if np.isfinite(m) else np.nan for m, s in zip(mlp_test_auroc, mlp_test_auroc_std)],
            [m + s if np.isfinite(m) else np.nan for m, s in zip(mlp_test_auroc, mlp_test_auroc_std)],
            alpha=0.2,
            color='darkorange',
        )
        for x, y in zip(input_lengths, mlp_test_auroc):
            if not np.isfinite(y):
                continue
            ax.annotate(
                f'{y:.3f}',
                (x, y),
                textcoords="offset points",
                xytext=(0, 10),
                ha='center',
                va='bottom',
                fontsize=18,
                color='darkorange',
            )

    ax.set_xlabel('Input time point number')
    ax.set_ylabel('Prediction score' if task == 'cellfate' else 'Mean absolute error')
    ax.set_xticks(input_lengths)
    ax.set_xticklabels([str(v) for v in input_lengths])
    ax.grid(True, alpha=0.3)
    ax.set_ylim([y_min, y_max])
    if task == 'cellfate' and any(mlp_test):
        ax.legend(loc='upper left', fontsize=18)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot accuracy across different input lengths')
    parser.add_argument('--summary_file', type=str, default='varying_input_lengths/summary.json',
                       help='Path to summary.json file')
    parser.add_argument('--output_dir', type=str, default='plots/varying_input_lengths',
                       help='Directory to save plots')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading results from {args.summary_file}...")
    results, tasks = load_varying_input_summary(args.summary_file)

    if not results:
        print("Error: No results found")
        return

    print(f"Found results for tasks: {list(results.keys())}")
    if not tasks:
        tasks = list(results.keys())
    print(f"Plotting: {tasks} (partial summaries omit missing tasks)")

    print("\nGenerating plots...")

    for task in tasks:
        if task not in results:
            print(f"  Skipping {task}: not present in summary results")
            continue
        metric_name = "MAE" if task == "division_time" else "accuracy"
        print(f"  Plotting combined {metric_name} for {task}...")
        output_name = f"{task}_prediction_score_vs_input_length.png" if task == "cellfate" else f"{task}_mae_vs_input_length.png"
        plot_combined_accuracy(
            results,
            task,
            os.path.join(args.output_dir, output_name),
        )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
