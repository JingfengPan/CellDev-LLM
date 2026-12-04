#!/usr/bin/env python3
"""
Purpose:
    Compare division-time MAE/Pearson metrics across gene/size feature bundles using averaged JSON summaries plus baseline embeddings results.

Used in the paper:
    Fig. 4c (``division_time_feature_ablation_mlp_small.png``) and Fig. 4d
    (``feature_vs_division_prediction_scatter.png``). ``predicted_vs_ground_truth_mlp_small.png`` is a diagnostic only.

Input:
    - CLI ``--ablation_dir``, ``--baseline_dir``, repeated ``--seeds``, plotting ``--output_dir``, scatter ``--correlation_seed``.

Output:
    - Multiple PNG diagnostics saved beneath ``plots/division_time_feature_ablation`` default folder (filenames emitted inside ``main()``).
"""

import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from typing import Dict, Optional, List
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import re

from plot_style import (
    PLOT_FONT_SIZE,
    DIV_TS_FIGSIZE_1X2_SQUARE,
    DIV_TS_H_1X3_SCATTER,
    DIV_TS_H_2X3_FEATURE,
    apply_plot_style,
    div_ts_figsize,
)

apply_plot_style()

# Slightly smaller than body text so legends stay compact on dense scatter grids.
LEGEND_FONT_SIZE_SMALL = 16

PLOT_COMBINATIONS = [
    ("gene", ["genes"]),
    ("size + gene", ["volume_surface_genes"]),
    ("age + size + gene", ["age_volume_surface_genes"]),
]
FULL_FEATURE_KEY = "age_volume_surface_genes"



def get_division_time_baseline_task_dir(baseline_dir: str) -> Optional[str]:
    """Return existing baseline task directory for division time."""
    candidates = [
        os.path.join(baseline_dir, "division_time_allgenes"),
        os.path.join(baseline_dir, "division_time"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    return None


def find_baseline_prediction_file(task_dir: str, predictor_type: str, seed: int, split: str) -> Optional[str]:
    """Find baseline prediction file with task-specific name infix.

    Prefers the exact name written by ``baseline_embeddings.py`` (``{predictor}_{task}_seed{seed}_{split}.json``);
    otherwise falls back to a glob and warns when it is ambiguous.
    """
    task = os.path.basename(os.path.normpath(task_dir))
    exact = os.path.join(task_dir, f"{predictor_type}_{task}_seed{seed}_{split}.json")
    if os.path.isfile(exact):
        return exact
    pattern = os.path.join(task_dir, f"{predictor_type}_*seed{seed}_{split}.json")
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        print(f"Warning: {len(matches)} files match {pattern}; using {os.path.basename(matches[0])}")
    return matches[0]


def load_baseline_division_time_results(baseline_dir: str, predictor_type: str, seeds: list = [42, 43, 44, 45, 46]) -> Optional[Dict]:
    """Load baseline division_time test metrics from baseline_results directory, averaged across seeds.
    
    Args:
        baseline_dir: Directory containing baseline results
        predictor_type: 'linear' or 'mlp_small'
        seeds: List of random seeds to average over
    
    Returns:
        Dictionary with averaged metrics (test_mse, test_rmse, test_mae, test_pearson_r, test_spearman_rho)
        or None if not found
    """
    task_dir = get_division_time_baseline_task_dir(baseline_dir)
    if task_dir is None:
        return None
    metrics = {
        'test_mse': [],
        'test_rmse': [],
        'test_mae': [],
        'test_pearson_r': [],
        'test_spearman_rho': []
    }
    
    for seed in seeds:
        pred_file = find_baseline_prediction_file(task_dir, predictor_type, seed, "test")
        
        if pred_file is None or not os.path.exists(pred_file):
            continue
        
        try:
            with open(pred_file, 'r') as f:
                data = json.load(f)
            
            predictions = data.get('predictions', [])
            if not predictions:
                continue
            
            gold_values = np.array([float(p['gold_output']) for p in predictions])
            pred_values = np.array([float(p['pred_output']) for p in predictions])
            
            # Filter out invalid predictions (negative values)
            valid_mask = (pred_values >= 0) & (gold_values >= 0)
            gold_values = gold_values[valid_mask]
            pred_values = pred_values[valid_mask]
            
            if len(gold_values) == 0:
                continue
            
            # Compute metrics 
            mse = mean_squared_error(gold_values, pred_values)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(gold_values, pred_values)
            pearson_r, _ = pearsonr(gold_values, pred_values)
            spearman_rho, _ = spearmanr(gold_values, pred_values)
            
            metrics['test_mse'].append(mse)
            metrics['test_rmse'].append(rmse)
            metrics['test_mae'].append(mae)
            metrics['test_pearson_r'].append(pearson_r)
            metrics['test_spearman_rho'].append(spearman_rho)
        except Exception as e:
            print(f"Warning: Error loading {pred_file}: {e}")
            continue
    
    if not any(metrics.values()):
        return None
    
    # Return averaged metrics
    return {
        'test_mse': float(np.mean(metrics['test_mse'])),
        'test_rmse': float(np.mean(metrics['test_rmse'])),
        'test_mae': float(np.mean(metrics['test_mae'])),
        'test_pearson_r': float(np.mean(metrics['test_pearson_r'])),
        'test_spearman_rho': float(np.mean(metrics['test_spearman_rho'])),
        'test_mse_std': float(np.std(metrics['test_mse'])),
        'test_rmse_std': float(np.std(metrics['test_rmse'])),
        'test_mae_std': float(np.std(metrics['test_mae'])),
        'test_pearson_r_std': float(np.std(metrics['test_pearson_r'])),
        'test_spearman_rho_std': float(np.std(metrics['test_spearman_rho']))
    }


def load_baseline_predictions(baseline_dir: str, predictor_type: str, seed: int = 42) -> Dict[str, np.ndarray]:
    """Load baseline predictions/ground truth for a single seed."""
    task_dir = get_division_time_baseline_task_dir(baseline_dir)
    if task_dir is None:
        return {}
    pred_file = find_baseline_prediction_file(task_dir, predictor_type, seed, "test")
    if pred_file is None or not os.path.exists(pred_file):
        return {}
    
    try:
        with open(pred_file, 'r') as f:
            data = json.load(f)
        
        predictions = data.get('predictions', [])
        if not predictions:
            return {}
        
        pred_values = []
        gold_values = []
        
        for p in predictions:
            pred_val = float(p.get('pred_output', 0))
            gold_val = float(p.get('gold_output', 0))
            
            if pred_val >= 0 and gold_val >= 0:
                pred_values.append(pred_val)
                gold_values.append(gold_val)
        
        if len(pred_values) == 0:
            return {}
        
        return {
            'predictions': np.array(pred_values),
            'ground_truth': np.array(gold_values)
        }
    except Exception as e:
        print(f"Warning: Error loading baseline predictions from {pred_file}: {e}")
        return {}


def load_baseline_predictions_multi_seed(
    baseline_dir: str,
    predictor_type: str,
    seeds: List[int]
) -> Dict[str, np.ndarray]:
    """Load baseline predictions and concatenate across seeds.

    This keeps plot annotations (MAE/r) on the same seed scope as the
    aggregated summary metrics shown in comparison tables.
    """
    all_preds = []
    all_truth = []
    for seed in seeds:
        data = load_baseline_predictions(baseline_dir, predictor_type, seed=seed)
        if not data:
            continue
        all_preds.append(data['predictions'])
        all_truth.append(data['ground_truth'])

    if not all_preds:
        return {}

    return {
        'predictions': np.concatenate(all_preds),
        'ground_truth': np.concatenate(all_truth),
    }


def load_baseline_features_and_division_times(baseline_dir: str, predictor_type: str, seed: int = 42) -> Dict[str, np.ndarray]:
    """Load baseline features and ground truth division times for scatterplot.
    
    Args:
        baseline_dir: Directory containing baseline results
        predictor_type: 'linear' or 'mlp_small'
        seed: Random seed to use
    
    Returns:
        Dictionary with 'volume', 'surface_area', 'age', 'division_time' arrays
    """
    task_dir = get_division_time_baseline_task_dir(baseline_dir)
    if task_dir is None:
        return {}
    pred_file = find_baseline_prediction_file(task_dir, predictor_type, seed, "test")
    if pred_file is None or not os.path.exists(pred_file):
        return {}
    
    try:
        with open(pred_file, 'r') as f:
            data = json.load(f)
        
        predictions = data.get('predictions', [])
        if not predictions:
            return {}
        
        volume_values = []
        surface_area_values = []
        age_values = []
        division_times = []
        pred_values = []
        
        for p in predictions:
            input_text = p.get('input', '')
            gold_val = float(p.get('gold_output', 0))
            pred_val = float(p.get('pred_output', 0))
            
            if gold_val < 0 or pred_val < 0:
                continue
            
            # Extract features from last timepoint
            blocks = [b.strip() for b in re.split(r'\|', input_text) if 'Time_' in b]
            if not blocks:
                continue
            
            last_block = blocks[-1]
            
            # Parse volume, surface_area, age
            vol_match = re.search(r'volume=([\d.]+)', last_block)
            sa_match = re.search(r'surface_area=([\d.]+)', last_block)
            age_match = re.search(r'age=([\d.]+)', last_block)
            
            if vol_match and sa_match and age_match:
                volume_values.append(float(vol_match.group(1)))
                surface_area_values.append(float(sa_match.group(1)))
                age_values.append(float(age_match.group(1)))
                division_times.append(gold_val)
                pred_values.append(pred_val)
        
        if len(volume_values) == 0:
            return {}
        
        return {
            'volume': np.array(volume_values),
            'surface_area': np.array(surface_area_values),
            'age': np.array(age_values),
            'division_time': np.array(division_times),
            'prediction': np.array(pred_values),
        }
    except Exception as e:
        print(f"Warning: Error loading features from {pred_file}: {e}")
        return {}


def load_ablation_results(ablation_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Load all ablation results from summary.json, using aggregated means across seeds.
    
    Args:
        ablation_dir: Directory containing ablation results
    
    Returns:
        Dictionary mapping dataset_name -> {linear: {metrics}, mlp_small: {metrics}}
        where metrics include test_mse, test_rmse, test_mae, test_pearson_r, test_spearman_rho
    """
    results = {}
    
    # Load from summary.json
    summary_file = os.path.join(ablation_dir, "summary.json")
    if not os.path.exists(summary_file):
        print(f"Error: summary.json not found at {summary_file}")
        return results
    
    try:
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
        
        results_dict = summary_data.get('results', {})
        
        for dataset_name, dataset_results in results_dict.items():
            aggregated = dataset_results.get('aggregated_metrics', {})
            
            linear_metrics = {}
            mlp_metrics = {}
            
            for metric in ['test_mse', 'test_rmse', 'test_mae', 'test_pearson_r', 'test_spearman_rho']:
                linear_val = aggregated.get('linear', {}).get(metric, {}).get('mean', 0)
                mlp_val = aggregated.get('mlp_small', {}).get(metric, {}).get('mean', 0)
                linear_metrics[metric] = linear_val
                mlp_metrics[metric] = mlp_val
            
            results[dataset_name] = {
                'linear': linear_metrics,
                'mlp_small': mlp_metrics
            }
    except Exception as e:
        print(f"Error: Failed to load summary.json: {e}")
        import traceback
        traceback.print_exc()
    
    return results


def resolve_dataset_key(results: Dict[str, Dict], aliases: List[str]) -> Optional[str]:
    """Return first existing dataset key from aliases."""
    for name in aliases:
        if name in results:
            return name
    return None


def load_ablation_correlations(ablation_dir: str, dataset_name: str, predictor_type: str) -> Dict[str, float]:
    """Load feature correlations from ablation results.
    
    Args:
        ablation_dir: Directory containing ablation results
        dataset_name: Name of ablation dataset
        predictor_type: 'linear' or 'mlp_small'
    
    Returns:
        Dictionary mapping feature_name -> correlation (mean across seeds)
    """
    summary_file = os.path.join(ablation_dir, "summary.json")
    if not os.path.exists(summary_file):
        return {}
    
    try:
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
        
        results_dict = summary_data.get('results', {})
        if dataset_name not in results_dict:
            return {}
        
        aggregated_correlations = results_dict[dataset_name].get('aggregated_correlations', {})
        if predictor_type not in aggregated_correlations:
            return {}
        
        features_vs_pred = aggregated_correlations[predictor_type].get('features_vs_predictions', {})
        
        # Extract mean correlations
        correlations = {}
        for feat_name, feat_data in features_vs_pred.items():
            correlations[feat_name] = feat_data.get('correlation', {}).get('mean', 0)
        
        return correlations
    except Exception as e:
        print(f"Warning: Error loading correlations for {dataset_name}, {predictor_type}: {e}")
        return {}


def plot_performance_metrics(
    ablation_results: Dict[str, Dict[str, Dict[str, float]]],
    baseline_linear: Dict[str, float],
    baseline_mlp: Dict[str, float],
    predictor_type: str,
    output_path: str
):
    """Plot performance metrics comparison.
    
    Args:
        ablation_results: Dictionary mapping dataset_name -> {linear/mlp_small: {metrics}}
        baseline_linear: Baseline metrics for linear
        baseline_mlp: Baseline metrics for mlp_small
        predictor_type: 'linear' or 'mlp_small'
        output_path: Path to save the plot
    """
    baseline = baseline_linear if predictor_type == 'linear' else baseline_mlp

    # Collect metrics for requested 3 columns
    dataset_names = []
    test_mae_vals = []
    test_pearson_vals = []

    for label, aliases in PLOT_COMBINATIONS:
        key = resolve_dataset_key(ablation_results, aliases)
        if key is None:
            continue
        metrics = ablation_results[key].get(predictor_type, {})
        dataset_names.append(label)
        test_mae_vals.append(metrics.get('test_mae', 0))
        test_pearson_vals.append(metrics.get('test_pearson_r', 0))

    # Fallback only: older ablation runs without the full-feature bundle use the baseline value
    # (different split and heads, so not directly comparable).
    if FULL_FEATURE_KEY not in ablation_results and baseline:
        print("Warning: ablation summary has no age_volume_surface_genes; using baseline for the full-feature bar")
        dataset_names.append("age + size + gene")
        test_mae_vals.append(baseline.get('test_mae', 0))
        test_pearson_vals.append(baseline.get('test_pearson_r', 0))

    if len(dataset_names) == 0:
        print(f"Warning: No metrics found for {predictor_type}")
        return

    # Two square panels (same inch size as division hist/scatter in evaluate_embeddings)
    fig, axes = plt.subplots(1, 2, figsize=DIV_TS_FIGSIZE_1X2_SQUARE)
    x_pos = np.arange(len(dataset_names))
    width = 0.6

    # Plot 1: MAE
    ax = axes[0]
    bars = ax.bar(x_pos, test_mae_vals, width, alpha=0.75, color='steelblue', edgecolor='black', linewidth=1.1)
    ax.set_ylabel('Mean absolute error')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names, rotation=25, ha='right')
    ax.set_ylim([min(5.0, min(test_mae_vals) * 0.95), max(7.2, max(test_mae_vals) * 1.03)])
    ax.grid(True, alpha=0.3, axis='y')
    ax.plot(x_pos, test_mae_vals, color='midnightblue', marker='o', linewidth=2.0, markersize=7)
    for bar, val in zip(bars, test_mae_vals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.2f}', ha='center', va='bottom', fontsize=PLOT_FONT_SIZE)

    # Plot 2: Pearson r
    ax = axes[1]
    bars = ax.bar(x_pos, test_pearson_vals, width, alpha=0.75, color='seagreen', edgecolor='black', linewidth=1.1)
    ax.set_ylabel('Mean correlation coefficient')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names, rotation=25, ha='right')
    ax.set_ylim([min(0.7, min(test_pearson_vals) - 0.02), max(0.85, max(test_pearson_vals) + 0.01)])
    ax.grid(True, alpha=0.3, axis='y')
    ax.plot(x_pos, test_pearson_vals, color='darkgreen', marker='o', linewidth=2.0, markersize=7)
    for bar, val in zip(bars, test_pearson_vals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.3f}', ha='center', va='bottom', fontsize=PLOT_FONT_SIZE)

    for ax in axes:
        ax.set_box_aspect(1)

    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {output_path}")
    plt.close()


def plot_predicted_vs_ground_truth_comparison(
    baseline_data: Dict[str, np.ndarray],
    ablation_data: Dict[str, Dict[str, np.ndarray]],
    predictor_type: str,
    output_path: str
):
    """Plot predicted vs ground truth comparison for baseline and ablation datasets.
    
    Args:
        baseline_data: Dictionary with 'predictions' and 'ground_truth' arrays for baseline
        ablation_data: Dictionary mapping dataset_name -> {'predictions': array, 'ground_truth': array}
        predictor_type: 'linear' or 'mlp_small'
        output_path: Path to save the plot
    """
    if not baseline_data and not ablation_data:
        print(f"Warning: No data available for predicted vs ground truth plot")
        return

    plot_entries = [
        ("gene", "gene", ablation_data.get("genes") or ablation_data.get("no_volume_surface_age")),
        ("gene + size", "size + gene", ablation_data.get("volume_surface_genes") or ablation_data.get("no_age")),
        ("gene + size + age", "age + size + gene", ablation_data.get(FULL_FEATURE_KEY) or baseline_data),
    ]

    valid_entries = [
        entry for entry in plot_entries
        if entry[2] and 'predictions' in entry[2] and 'ground_truth' in entry[2]
    ]
    if not valid_entries:
        print(f"Warning: No valid prediction entries for {predictor_type}")
        return

    fig, axes = plt.subplots(1, len(valid_entries), figsize=div_ts_figsize(DIV_TS_H_1X3_SCATTER))
    if len(valid_entries) == 1:
        axes = [axes]

    for ax, (_, subplot_xlabel, data) in zip(axes, valid_entries):
        pred = data['predictions']
        truth = data['ground_truth']
        ax.scatter(truth, pred, alpha=0.5, s=20, edgecolors='black', linewidths=0.3)
        min_val = min(truth.min(), pred.min())
        max_val = max(truth.max(), pred.max())
        value_range = max(max_val - min_val, 1e-6)
        pad = 0.05 * value_range
        low = min_val - pad
        high = max_val + pad
        ax.plot([low, high], [low, high], 'r--', linewidth=2)
        if len(pred) > 1 and len(truth) > 1:
            try:
                gof_r2 = r2_score(truth, pred)
                ax.text(
                    0.05, 0.95, f'Goodness of fit (R²) = {gof_r2:.3f}',
                    transform=ax.transAxes, fontsize=16, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                )
            except Exception:
                pass
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect('equal', adjustable='box')
        tick_vals = [0, 25, 50, 75, 100]
        ax.set_xticks(tick_vals)
        ax.set_yticks(tick_vals)
        ax.set_xticklabels([str(v) for v in tick_vals])
        ax.set_yticklabels([str(v) for v in tick_vals])
        ax.grid(True, alpha=0.3)
        ax.text(
            0.5, -0.15, subplot_xlabel, transform=ax.transAxes,
            ha='center', fontsize=PLOT_FONT_SIZE, clip_on=False,
        )

    # Taller subplot row (smaller top/bottom margins) + wspace; shared labels sit tighter below panels
    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.01, top=0.98, wspace=0.20)
    # Left y-label: vertically centered on the row; horizontally centered in the left margin [0, x0)
    _pos = [ax.get_position() for ax in axes]
    _y_c = (min(p.y0 for p in _pos) + max(p.y1 for p in _pos)) / 2.0
    _x0_axes = min(p.x0 for p in _pos)
    _x_label = max(_x0_axes * 0.48, 0.035)
    fig.text(
        _x_label,
        _y_c,
        "Time to cell division\n(predicted)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=PLOT_FONT_SIZE,
    )
    # Shared x-axis title: y in figure coords — higher y pulls it closer to the panels (less blank gap)
    fig.supxlabel(
        'Time to cell division\n(ground truth)',
        fontsize=PLOT_FONT_SIZE
    )
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved predicted vs ground truth plot to {output_path}")
    plt.close()


def plot_feature_vs_division_and_prediction_scatter(
    baseline_data_division: Dict[str, np.ndarray],
    baseline_data_prediction: Dict[str, np.ndarray],
    output_path: str
):
    """Plot a combined 2x3 grid:
    row 1 = ground-truth time to cell division, row 2 = predicted time to cell division.
    """
    if not baseline_data_division or 'division_time' not in baseline_data_division:
        print("Warning: No baseline division-time data available for combined scatterplot")
        return
    if not baseline_data_prediction or 'prediction' not in baseline_data_prediction:
        print("Warning: No baseline prediction data available for combined scatterplot")
        return

    feature_names = ['age', 'volume', 'surface_area']
    feature_labels = ['Age', 'Volume', 'Surface area']

    fig, axes = plt.subplots(2, 3, figsize=div_ts_figsize(DIV_TS_H_2X3_FEATURE))

    for col_idx, (feat_name, feat_label) in enumerate(zip(feature_names, feature_labels)):
        feat_vals_real = baseline_data_division.get(feat_name, np.array([]))
        y_real = baseline_data_division.get('division_time', np.array([]))
        feat_vals_pred = baseline_data_prediction.get(feat_name, np.array([]))
        y_pred = baseline_data_prediction.get('prediction', np.array([]))

        row_data = [
            (axes[0, col_idx], feat_vals_real, y_real),
            (axes[1, col_idx], feat_vals_pred, y_pred),
        ]

        for ax, feat_values, target_values in row_data:
            if len(feat_values) == 0 or len(feat_values) != len(target_values):
                ax.grid(True, alpha=0.3)
                continue

            ax.scatter(feat_values, target_values, alpha=0.5, s=20, edgecolors='black', linewidths=0.3)

            if len(feat_values) > 1 and len(target_values) > 1:
                try:
                    corr, p_value = pearsonr(feat_values, target_values)
                    if not np.isnan(corr):
                        z = np.polyfit(feat_values, target_values, 1)
                        p = np.poly1d(z)
                        x_line = np.linspace(feat_values.min(), feat_values.max(), 100)
                        a, b = z[0], z[1]
                        sign = "+" if b >= 0 else "-"
                        # Italicize only variables via mathtext; keep numbers/operators upright.
                        fit_label = rf'$y$={a:.3f}$x${sign}{abs(b):.3f}'
                        ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label=fit_label)
                        ax.legend(
                            loc='upper right',
                            prop={'size': LEGEND_FONT_SIZE_SMALL},
                        )
                        ax.text(
                            # Window-level p-values are omitted: overlapping windows of one cell are not independent.
                            0.97, 0.83, f'$r$ = {corr:.3f}',
                            transform=ax.transAxes, fontsize=16, ha='right', va='top',
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
                        )
                except Exception:
                    pass

            ax.set_ylim(bottom=0)
            ax.grid(True, alpha=0.3)

        axes[1, col_idx].set_xlabel(feat_label)

    fig.subplots_adjust(left=0.13, right=0.995, bottom=0.10, top=0.95, wspace=0.15, hspace=0.15)
    # Row labels: vertically centered on each row; x in the left margin (clear of y-axis ticks)
    def _row_vertical_center(row: int) -> float:
        ps = [axes[row, j].get_position() for j in range(axes.shape[1])]
        return (min(p.y0 for p in ps) + max(p.y1 for p in ps)) / 2.0

    _x0_axes = min(axes[r, c].get_position().x0 for r in range(2) for c in range(3))
    _x_label = max(_x0_axes * 0.48, 0.035)
    fig.text(
        _x_label,
        _row_vertical_center(0),
        "Time to cell division\n(ground truth)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=PLOT_FONT_SIZE,
    )
    fig.text(
        _x_label,
        _row_vertical_center(1),
        "Time to cell division\n(predicted)",
        rotation=90,
        va="center",
        ha="center",
        fontsize=PLOT_FONT_SIZE,
    )
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved combined scatterplot to {output_path}")
    plt.close()


def load_ablation_predictions(ablation_dir: str, dataset_name: str, predictor_type: str, seed: int = 42) -> Dict[str, np.ndarray]:
    """Load ablation predictions and ground truth for a single seed."""
    results_dir = os.path.join(ablation_dir, dataset_name, "results")
    predictions_file = os.path.join(results_dir, f"predictions_seed{seed}.json")
    
    if not os.path.exists(predictions_file):
        return {}
    
    try:
        with open(predictions_file, 'r') as f:
            pred_data = json.load(f)
        
        # Map predictor_type to the key used in predictions file
        prediction_key_map = {
            'linear': 'linear',
            'mlp_small': 'mlp'
        }
        prediction_key = prediction_key_map.get(predictor_type, predictor_type)
        
        test_outputs = np.array(pred_data.get('test_outputs', []))
        test_predictions = np.array(pred_data.get(f'test_predictions_{prediction_key}', []))
        
        # Filter out invalid values
        valid_mask = (test_outputs >= 0) & (test_predictions >= 0)
        test_outputs = test_outputs[valid_mask]
        test_predictions = test_predictions[valid_mask]
        
        if len(test_outputs) == 0:
            return {}
        
        return {
            'predictions': test_predictions,
            'ground_truth': test_outputs
        }
    except Exception as e:
        print(f"Warning: Error loading predictions from {predictions_file}: {e}")
        return {}


def load_ablation_predictions_multi_seed(
    ablation_dir: str,
    dataset_name: str,
    predictor_type: str,
    seeds: List[int]
) -> Dict[str, np.ndarray]:
    """Load ablation predictions and concatenate across seeds."""
    all_preds = []
    all_truth = []
    for seed in seeds:
        data = load_ablation_predictions(ablation_dir, dataset_name, predictor_type, seed=seed)
        if not data:
            continue
        all_preds.append(data['predictions'])
        all_truth.append(data['ground_truth'])

    if not all_preds:
        return {}

    return {
        'predictions': np.concatenate(all_preds),
        'ground_truth': np.concatenate(all_truth),
    }


def main():
    parser = argparse.ArgumentParser(description='Plot division_time feature ablation results')
    parser.add_argument('--ablation_dir', type=str, default='division_time_feature_ablation',
                       help='Directory containing ablation results (default: division_time_feature_ablation)')
    parser.add_argument('--baseline_dir', type=str, default='baseline_results',
                       help='Directory containing baseline results (default: baseline_results)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44, 45, 46],
                       help='Random seeds to average over (default: 42 43 44 45 46)')
    parser.add_argument('--output_dir', type=str, default='plots/division_time_feature_ablation',
                       help='Directory to save plots (default: plots/division_time_feature_ablation)')
    parser.add_argument('--correlation_seed', type=int, default=42,
                       help='Seed to use for scatter/prediction plots (default: 42)')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading ablation results (averaged across seeds)...")
    ablation_results = load_ablation_results(args.ablation_dir)
    print(f"  Found {len(ablation_results)} ablation datasets: {sorted(ablation_results.keys())}")
    
    print(f"\nLoading baseline results (averaged across seeds {args.seeds})...")
    baseline_mlp = load_baseline_division_time_results(args.baseline_dir, 'mlp_small', args.seeds)
    
    if baseline_mlp is None:
        print("Warning: Could not load baseline results for division_time (mlp_small)")
        baseline_mlp = {}
    
    if baseline_mlp:
        print(f"  Baseline mlp_small - MAE: {baseline_mlp.get('test_mae', 0):.2f}, "
              f"Pearson r: {baseline_mlp.get('test_pearson_r', 0):.3f}")
    
    print("\nGenerating performance plots...")

    # Plot performance metrics for mlp_small only
    plot_performance_metrics(
        ablation_results,
        {},
        baseline_mlp,
        'mlp_small',
        os.path.join(args.output_dir, 'division_time_feature_ablation_mlp_small.png')
    )
    
    print("\nGenerating combined feature-value scatterplot grid...")

    baseline_data_linear = load_baseline_features_and_division_times(args.baseline_dir, 'linear', args.correlation_seed)
    baseline_data_mlp = load_baseline_features_and_division_times(args.baseline_dir, 'mlp_small', args.correlation_seed)
    if baseline_data_linear and baseline_data_mlp:
        plot_feature_vs_division_and_prediction_scatter(
            baseline_data_linear,
            baseline_data_mlp,
            os.path.join(args.output_dir, 'feature_vs_division_prediction_scatter.png')
        )
    else:
        print("  Warning: Could not load baseline data for combined scatterplot")
    
    print("\nGenerating predicted vs ground truth comparison plots...")
    
    # Load baseline predictions (mlp_small only), aggregated across seeds to match summary metrics
    baseline_pred_mlp = load_baseline_predictions_multi_seed(args.baseline_dir, 'mlp_small', args.seeds)
    
    # Load ablation predictions for requested combinations only (mlp_small)
    ablation_data = {}
    for _, aliases in PLOT_COMBINATIONS:
        pred_data = {}
        chosen_key = None
        for dataset_name in aliases:
            pred_data = load_ablation_predictions_multi_seed(args.ablation_dir, dataset_name, 'mlp_small', args.seeds)
            if pred_data:
                chosen_key = dataset_name
                break
        if pred_data and chosen_key:
            ablation_data[chosen_key] = pred_data
    
    if baseline_pred_mlp or ablation_data:
        plot_predicted_vs_ground_truth_comparison(
            baseline_pred_mlp,
            ablation_data,
            'mlp_small',
            os.path.join(args.output_dir, 'predicted_vs_ground_truth_mlp_small.png')
        )
    
    print("\nAblation Metrics Summary (Ground Truth vs Predicted):")
    print("="*80)
    
    # Display ablation metrics for each dataset and predictor type
    for display_name, aliases in PLOT_COMBINATIONS:
        dataset_name = resolve_dataset_key(ablation_results, aliases)
        if dataset_name is None:
            continue
        
        print(f"\n{display_name} ({dataset_name}):")
        metrics = ablation_results[dataset_name].get('mlp_small', {})
        if metrics:
            print("  MLP_SMALL:")
            print(f"    Test MAE: {metrics.get('test_mae', 0):.4f}")
            print(f"    Test Pearson r: {metrics.get('test_pearson_r', 0):.4f}")
            
            # Also compute from individual predictions if available
            pred_data = load_ablation_predictions_multi_seed(args.ablation_dir, dataset_name, 'mlp_small', args.seeds)
            if pred_data:
                pred_mae = mean_absolute_error(pred_data['ground_truth'], pred_data['predictions'])
                pred_corr, _ = pearsonr(pred_data['ground_truth'], pred_data['predictions'])
                print(f"    (Computed from predictions: MAE={pred_mae:.4f}, r={pred_corr:.4f})")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
