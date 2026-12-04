#!/usr/bin/env python3
"""
Purpose:
    Plot cell-fate accuracy vs gene-count sweep metrics recorded by ``test_cellfate_varying_genes.py``, overlaying embedding baseline stats.

Used in the paper:
    Fig. 3f.

Input:
    - CLI ``--summary_file`` default ``varying_genes/summary.json``; ``--baseline_dir`` default ``baseline_results`` for comparison summaries.

Output:
    - ``cellfate_prediction_score_vs_genes.png`` saved under ``--output_dir`` default ``plots/cellfate_varying_genes``.
"""

import os
import json
import re
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from sklearn.metrics import accuracy_score

from plot_style import apply_plot_style, cellfate_figsize

apply_plot_style()
POINT_VALUE_FONT_SIZE = 18


def _load_accuracy_from_predictions(pred_file: str) -> float:
    """Load accuracy from a prediction JSON file."""
    if not os.path.exists(pred_file):
        return None
    try:
        with open(pred_file, 'r') as f:
            data = json.load(f)
        predictions = data.get('predictions', [])
        if not predictions:
            return None
        gold_labels = [p['gold_output'] for p in predictions]
        pred_labels = [p['pred_output'] for p in predictions]
        return float(accuracy_score(gold_labels, pred_labels))
    except Exception as e:
        print(f"Warning: Error loading {pred_file}: {e}")
        return None


def load_baseline_from_predictions(baseline_dir: str, task: str,
                                   seeds: list = [42, 43, 44, 45, 46]) -> dict:
    """Recalculate baseline accuracies from prediction files.
    
    Args:
        baseline_dir: Directory containing baseline results
        task: 'cellfate' or 'cellfate_allgenes'
        seeds: List of seeds to average over
    
    Returns:
        Dictionary with {linear: {train_accuracy, test_accuracy}, mlp_small: {...}}
    """
    results = {}
    task_dir = os.path.join(baseline_dir, task)
    if not os.path.exists(task_dir):
        return results
    
    for predictor_type in ['linear', 'mlp_small']:
        train_accs = []
        test_accs = []
        for seed in seeds:
            train_file = os.path.join(task_dir, f"{predictor_type}_{task}_seed{seed}_train.json")
            test_file = os.path.join(task_dir, f"{predictor_type}_{task}_seed{seed}_test.json")
            
            train_acc = _load_accuracy_from_predictions(train_file)
            test_acc = _load_accuracy_from_predictions(test_file)
            
            if train_acc is not None:
                train_accs.append(train_acc)
            if test_acc is not None:
                test_accs.append(test_acc)
        
        if train_accs or test_accs:
            results[predictor_type] = {
                'train_accuracy': float(np.mean(train_accs)) if train_accs else 0.0,
                'test_accuracy': float(np.mean(test_accs)) if test_accs else 0.0,
                'train_accuracy_std': float(np.std(train_accs)) if train_accs else 0.0,
                'test_accuracy_std': float(np.std(test_accs)) if test_accs else 0.0,
            }
    
    return results


def load_baseline_from_comparison_summary(baseline_dir: str) -> dict:
    """Load CELLFATE_ALLGENES weighted MLP test accuracy/std from comparison_summary.txt."""
    summary_path = os.path.join(baseline_dir, 'comparison_summary.txt')
    if not os.path.exists(summary_path):
        return {}

    def _parse_percent_pm(value: str):
        m = re.match(r'\s*([\d.]+)\s*±\s*([\d.]+)\s*%\s*$', value)
        if not m:
            return (0.0, 0.0)
        return (float(m.group(1)) / 100.0, float(m.group(2)) / 100.0)

    try:
        with open(summary_path, 'r') as f:
            text = f.read()
    except Exception as e:
        print(f"Warning: Error loading {summary_path}: {e}")
        return {}

    task_match = re.search(
        r'TASK:\s*CELLFATE_ALLGENES\s*\n=+\s*\n(.*?)(?:\n=+\s*\nTASK:|\Z)',
        text,
        flags=re.DOTALL
    )
    if not task_match:
        return {}
    task_block = task_match.group(1)

    weighted_match = re.search(r'Weighted-Averaged Metrics.*?(?:\n\n|\Z)', task_block, flags=re.DOTALL)
    if not weighted_match:
        return {}
    weighted_block = weighted_match.group(0)

    for line in weighted_block.splitlines():
        if not line.strip().lower().startswith('mlp_small'):
            continue
        parts = [p.strip() for p in line.split('|')]
        if len(parts) < 3:
            continue
        test_acc, test_std = _parse_percent_pm(parts[2])
        test_auroc, test_auroc_std = (0.0, 0.0)
        if len(parts) > 6:
            test_auroc, test_auroc_std = _parse_percent_pm(parts[6])
        if test_acc > 0:
            return {
                'mlp_small': {
                    'test_accuracy': test_acc,
                    'test_accuracy_std': test_std,
                    'test_auroc_weighted': test_auroc,
                    'test_auroc_weighted_std': test_auroc_std,
                }
            }

    return {}


def load_cellfate_results(summary_file: str) -> dict:
    """Load cellfate results from summary.json file.
    
    Args:
        summary_file: Path to summary.json file (e.g., varying_genes/summary.json)
    
    Returns:
        Dictionary mapping num_genes -> {linear: {train_acc, test_acc}, mlp_small: {...}}
    """
    if not os.path.exists(summary_file):
        print(f"Warning: Summary file not found: {summary_file}")
        return {}
    
    try:
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
    except Exception as e:
        print(f"Error loading summary file {summary_file}: {e}")
        return {}
    
    results = {}
    
    for num_genes_str, model_results in summary_data.items():
        try:
            num_genes = int(num_genes_str)
        except ValueError:
            continue
        
        # Convert summary format to plotting format
        mlp = model_results.get('mlp_small', {}) or {}
        results[num_genes] = {
            'linear': {
                'train_accuracy': model_results.get('linear', {}).get('train_accuracy_mean', 0),
                'test_accuracy': model_results.get('linear', {}).get('test_accuracy_mean', 0),
                'train_accuracy_std': model_results.get('linear', {}).get('train_accuracy_std', 0),
                'test_accuracy_std': model_results.get('linear', {}).get('test_accuracy_std', 0),
            },
            'mlp_small': {
                'train_accuracy': mlp.get('train_accuracy_mean', 0),
                'test_accuracy': mlp.get('test_accuracy_mean', 0),
                'train_accuracy_std': mlp.get('train_accuracy_std', 0),
                'test_accuracy_std': mlp.get('test_accuracy_std', 0),
                'test_auroc_weighted_mean': mlp.get('test_auroc_weighted_mean'),
                'test_auroc_weighted_std': mlp.get('test_auroc_weighted_std'),
            }
        }
    
    return results


def _mlp_auroc_from_sampling_results(varying_genes_dir: str, num_genes: int) -> tuple:
    """Mean/std of mlp_small test_auroc_weighted across sampling_* result JSONs."""
    pattern = os.path.join(varying_genes_dir, f'genes_{num_genes}', 'sampling_*', 'results', 'results_seed*.json')
    paths = sorted(glob.glob(pattern))
    vals = []
    for p in paths:
        try:
            with open(p, 'r') as f:
                d = json.load(f)
            v = (d.get('results') or {}).get('mlp_small', {}).get('test_auroc_weighted')
            if v is not None:
                vals.append(float(v))
        except Exception:
            continue
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def plot_cellfate_accuracy(results: dict, 
                          baseline_cellfate_allgenes: dict = None,
                          output_path: str = "cellfate_accuracy_vs_genes.png",
                          summary_file: str = "varying_genes/summary.json"):
    """Plot MLP test accuracy and weighted AUROC vs number of genes.
    
    Args:
        results: Results from summary.json mapping num_genes -> {linear: {...}, mlp_small: {...}}
        baseline_cellfate_allgenes: Baseline cellfate_allgenes results (recomputed from predictions)
        output_path: Path to save the plot
        summary_file: Path to summary.json (parent dir used to find per-sampling AUROC JSONs if needed)
    """
    # Get all num_genes values
    num_genes_list = sorted(results.keys())
    
    if len(num_genes_list) == 0:
        print("Warning: No results found to plot")
        return
    
    # Extract MLP test-only data
    mlp_test = [results.get(ng, {}).get('mlp_small', {}).get('test_accuracy', 0) for ng in num_genes_list]
    mlp_test_std = [results.get(ng, {}).get('mlp_small', {}).get('test_accuracy_std', 0) for ng in num_genes_list]
    varying_dir = os.path.dirname(os.path.abspath(summary_file))
    mlp_auroc = []
    mlp_auroc_std = []
    for ng in num_genes_list:
        m = results.get(ng, {}).get('mlp_small', {})
        am = m.get('test_auroc_weighted_mean')
        ast = m.get('test_auroc_weighted_std')
        if am is not None:
            mlp_auroc.append(float(am))
            mlp_auroc_std.append(float(ast) if ast is not None else 0.0)
        else:
            amean, astd = _mlp_auroc_from_sampling_results(varying_dir, ng)
            mlp_auroc.append(float(amean) if amean is not None else float('nan'))
            mlp_auroc_std.append(float(astd) if astd is not None else 0.0)

    # Append all-genes baseline as the final data point (x=412) instead of a horizontal line.
    if baseline_cellfate_allgenes and 'mlp_small' in baseline_cellfate_allgenes:
        baseline_acc = baseline_cellfate_allgenes['mlp_small'].get('test_accuracy', 0)
        baseline_std = baseline_cellfate_allgenes['mlp_small'].get('test_accuracy_std', 0)
        baseline_au = baseline_cellfate_allgenes['mlp_small'].get('test_auroc_weighted', 0)
        baseline_au_std = baseline_cellfate_allgenes['mlp_small'].get('test_auroc_weighted_std', 0)
        if baseline_acc > 0 and 412 not in num_genes_list:
            num_genes_list.append(412)
            mlp_test.append(baseline_acc)
            mlp_test_std.append(baseline_std)
            mlp_auroc.append(float(baseline_au) if baseline_au else float('nan'))
            mlp_auroc_std.append(float(baseline_au_std) if baseline_au_std else 0.0)

    # Keep all arrays aligned and ordered by gene count.
    sorted_points = sorted(
        zip(num_genes_list, mlp_test, mlp_test_std, mlp_auroc, mlp_auroc_std),
        key=lambda x: x[0],
    )
    num_genes_list = [p[0] for p in sorted_points]
    mlp_test = [p[1] for p in sorted_points]
    mlp_test_std = [p[2] for p in sorted_points]
    mlp_auroc = [p[3] for p in sorted_points]
    mlp_auroc_std = [p[4] for p in sorted_points]
    
    # Create single-axis figure (MLP test only) with equal x spacing.
    x_pos = np.arange(len(num_genes_list))
    fig, ax = plt.subplots(figsize=cellfate_figsize(12))
    ax.plot(x_pos, mlp_test, 's-', color='blue', linewidth=2, markersize=8, label='Accuracy')
    ax.fill_between(x_pos,
                    [m - s for m, s in zip(mlp_test, mlp_test_std)],
                    [m + s for m, s in zip(mlp_test, mlp_test_std)],
                    alpha=0.2, color='blue')
    if any(np.isfinite(v) for v in mlp_auroc):
        ax.plot(x_pos, mlp_auroc, 'o-', color='darkorange', linewidth=2, markersize=8, label='AUROC')
        ax.fill_between(
            x_pos,
            [m - s if np.isfinite(m) else np.nan for m, s in zip(mlp_auroc, mlp_auroc_std)],
            [m + s if np.isfinite(m) else np.nan for m, s in zip(mlp_auroc, mlp_auroc_std)],
            alpha=0.2,
            color='darkorange',
        )
    
    ax.set_xlabel('Number of genes')
    ax.set_ylabel('Prediction score')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(ng) for ng in num_genes_list])
    ax.grid(True, alpha=0.3)
    finite_y = [v for v in mlp_test + [x for x in mlp_auroc if np.isfinite(x)] if v > 0]
    if finite_y:
        lo = min(finite_y)
        hi = max(finite_y)
        pad = max((hi - lo) * 0.20, 0.1)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    
    # Add value labels above each point.
    def add_point_labels(ax, x_vals, y_vals, color, base_offset, label_prefix):
        for x, y in zip(x_vals, y_vals):
            if y <= 0 or not np.isfinite(y):
                continue
            ax.annotate(f"{label_prefix}{y:.3f}", (x, y),
                        textcoords="offset points", xytext=(0, base_offset),
                        ha='center', va='bottom', fontsize=POINT_VALUE_FONT_SIZE, color=color,
                        clip_on=False)
    
    add_point_labels(ax, x_pos, mlp_test, 'blue', 16, '')
    add_point_labels(ax, x_pos, mlp_auroc, 'darkorange', 10, '')
    ax.legend(loc='upper left', fontsize=POINT_VALUE_FONT_SIZE)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Plot cellfate accuracy vs number of genes')
    parser.add_argument('--summary_file', type=str, default='varying_genes/summary.json',
                       help='Path to summary.json file')
    parser.add_argument('--baseline_dir', type=str, default='baseline_results',
                       help='Directory containing baseline results')
    parser.add_argument('--output_dir', type=str, default='plots/cellfate_varying_genes',
                       help='Directory to save plots')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'cellfate_prediction_score_vs_genes.png')
    
    print(f"Loading results from {args.summary_file}...")
    results = load_cellfate_results(args.summary_file)
    print(f"  Found results for {len(results)} gene counts: {sorted(results.keys())}")
    
    if len(results) == 0:
        print("Error: No results found. Check that summary_file is correct.")
        return
    
    print("\nLoading baseline from comparison_summary.txt...")
    baseline_cellfate_allgenes = load_baseline_from_comparison_summary(args.baseline_dir)
    if not baseline_cellfate_allgenes:
        print("  Warning: fallback to recalculating from prediction files")
        baseline_cellfate_allgenes = load_baseline_from_predictions(args.baseline_dir, 'cellfate_allgenes')
    
    if baseline_cellfate_allgenes:
        print(f"  Cellfate AllGenes:")
        if 'mlp_small' in baseline_cellfate_allgenes:
            print(
                "    MLP Small test="
                f"{baseline_cellfate_allgenes['mlp_small'].get('test_accuracy', 0):.4f}"
                f"±{baseline_cellfate_allgenes['mlp_small'].get('test_accuracy_std', 0):.4f}"
            )
    
    print("\nPlotting...")
    plot_cellfate_accuracy(
        results,
        baseline_cellfate_allgenes,
        output_path,
        summary_file=args.summary_file,
    )
    print("Done!")


if __name__ == "__main__":
    main()

