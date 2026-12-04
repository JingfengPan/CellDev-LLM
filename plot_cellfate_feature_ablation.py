#!/usr/bin/env python3
"""
Purpose:
    Plot bar charts contrasting ``cellfate_feature_ablation`` sweep metrics against full-feature embedding baselines parsed from ``comparison_summary.txt``.

Used in the paper:
    Fig. 3e.

Input:
    - CLI ``--ablation_dir`` default ``cellfate_feature_ablation``; ``--baseline_dir`` default ``baseline_results``;
      optional ``--output_path`` override.

Output:
    - Single PNG at ``--output_path`` if set; otherwise ``plots/cellfate_feature_ablation/feature_ablation_with_baseline.png``.
"""

import os
import json
import re
import argparse
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_style import apply_plot_style, cellfate_figsize

apply_plot_style()


BASELINE_TASK_TO_LABEL = {
    'CELLFATE_ALLGENES': 'age + size + gene',
    'CELLFATE_IMAGE_ALLGENES_RAWMEMB': 'age + size + gene\n+ raw image',
    'CELLFATE_IMAGE_ALLGENES_SEGMENTATION': 'age + size + gene\n+ segmented image'
}


def _parse_pct_std(s: str) -> Tuple[float, float]:
    """Parse percentage with ± standard deviation."""
    s = s.strip()
    if not s or s.endswith('N/A'):
        return (0.0, 0.0)
    match = re.match(r'([\d.]+)\s*±\s*([\d.]+)\s*%', s)
    if match:
        return (float(match.group(1)) / 100.0, float(match.group(2)) / 100.0)
    match = re.match(r'([\d.]+)\s*%', s)
    if match:
        return (float(match.group(1)) / 100.0, 0.0)
    return (0.0, 0.0)


def parse_baseline_comparison_summary(baseline_dir: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Parse baseline summary for cellfate/image baselines (weighted test accuracy + test AUROC)."""
    path = os.path.join(baseline_dir, 'comparison_summary.txt')
    out = {}
    if not os.path.isfile(path):
        return out

    with open(path, 'r') as f:
        text = f.read()

    # Split on ``\\nTASK: `` only. Some blocks (e.g. CELLFATE_IMAGE_ALLGENES_RAWMEMB) follow a
    # blank line after phase text without an extra ``====`` line, so ``\\n====\\nTASK:`` misses them.
    parts = re.split(r'\nTASK:\s+', text)
    for section in parts:
        if not section.strip():
            continue
        lines = section.split('\n')
        task_name = lines[0].strip().upper()
        if task_name not in BASELINE_TASK_TO_LABEL:
            continue

        label = BASELINE_TASK_TO_LABEL[task_name]
        linear_acc, linear_std = 0.0, 0.0
        linear_auroc, linear_auroc_std = 0.0, 0.0
        mlp_acc, mlp_std = 0.0, 0.0
        mlp_auroc, mlp_auroc_std = 0.0, 0.0
        in_weighted = False

        for line in lines[1:]:
            if 'Weighted-Averaged' in line:
                in_weighted = True
                continue
            if in_weighted and '|' in line:
                parts_row = [p.strip() for p in line.split('|')]
                if len(parts_row) >= 3:
                    model = parts_row[0].strip().lower()
                    mean_pct, std_pct = _parse_pct_std(parts_row[2])
                    mean_au, std_au = (
                        _parse_pct_std(parts_row[6]) if len(parts_row) >= 7 else (0.0, 0.0)
                    )
                    if model == 'linear':
                        linear_acc, linear_std = mean_pct, std_pct
                        linear_auroc, linear_auroc_std = mean_au, std_au
                    elif model == 'mlp_small':
                        mlp_acc, mlp_std = mean_pct, std_pct
                        mlp_auroc, mlp_auroc_std = mean_au, std_au
            if in_weighted and line.strip() and not line.strip().startswith('linear') and not line.strip().startswith('mlp') and 'Model' not in line and not re.match(r'^[\s\-]+$', line.strip()):
                in_weighted = False

        if linear_acc > 0 or mlp_acc > 0:
            out[label] = {
                'linear': {
                    'test_accuracy': linear_acc,
                    'test_accuracy_std': linear_std,
                    'test_auroc_weighted': linear_auroc,
                    'test_auroc_weighted_std': linear_auroc_std,
                },
                'mlp_small': {
                    'test_accuracy': mlp_acc,
                    'test_accuracy_std': mlp_std,
                    'test_auroc_weighted': mlp_auroc,
                    'test_auroc_weighted_std': mlp_auroc_std,
                },
            }
    return out


def load_ablation_results(summary_file: str) -> Dict[str, Dict]:
    """Load ablation `results` map from summary file."""
    if not os.path.isfile(summary_file):
        return {}
    with open(summary_file, 'r') as f:
        summary_data = json.load(f)
    return summary_data.get('results', {})


def _mlp_test_accuracy_auroc(agg: Dict) -> Tuple[float, float, float, float]:
    """From ablation ``aggregated`` block: MLP test accuracy and weighted test AUROC (mean ± std)."""
    mlp = agg.get('mlp_small', {})
    acc = mlp.get('test_accuracy') or {}
    auc = mlp.get('test_auroc_weighted') or {}
    return (
        float(acc.get('mean', 0.0)),
        float(acc.get('std', 0.0)),
        float(auc.get('mean', 0.0)) if isinstance(auc, dict) else 0.0,
        float(auc.get('std', 0.0)) if isinstance(auc, dict) else 0.0,
    )


def plot_feature_ablation_with_baseline(
    ablation_results: Dict[str, Dict],
    baseline_image_results: Dict[str, Dict[str, Dict[str, float]]],
    output_path: str,
    ablation_order: Optional[List[str]] = None,
) -> None:
    """Plot grouped MLP bars: test accuracy (left) and weighted test AUROC (right)."""
    if ablation_order is None:
        ablation_order = ['genes', 'volume_surface_genes']
    baseline_order = list(BASELINE_TASK_TO_LABEL.values())
    ablation_label_map = {
        'genes': 'gene',
        'volume_surface_genes': 'size + gene',
    }

    # (x_label, mlp_acc_mean, mlp_acc_std, mlp_auroc_mean, mlp_auroc_std)
    rows: List[Tuple[str, float, float, float, float]] = []
    for name in ablation_order:
        data = ablation_results.get(name)
        if not data or 'aggregated' not in data:
            continue
        am, ast, um, ust = _mlp_test_accuracy_auroc(data['aggregated'])
        rows.append((ablation_label_map.get(name, name), am, ast, um, ust))

    for label in baseline_order:
        if label not in baseline_image_results:
            continue
        d = baseline_image_results[label].get('mlp_small', {})
        rows.append((
            label,
            float(d.get('test_accuracy', 0.0)),
            float(d.get('test_accuracy_std', 0.0)),
            float(d.get('test_auroc_weighted', 0.0)),
            float(d.get('test_auroc_weighted_std', 0.0)),
        ))

    if not rows:
        print("Warning: No data to plot.")
        return

    x_labels = [str(r[0]).replace('_', '+') for r in rows]
    mlp_means = np.array([r[1] for r in rows])
    mlp_stds = np.array([r[2] for r in rows])
    auroc_means = np.array([r[3] for r in rows])
    auroc_stds = np.array([r[4] for r in rows])

    x = np.arange(len(x_labels))
    width = 0.36
    offset = width / 2

    fig, ax = plt.subplots(figsize=cellfate_figsize(12))
    bars_acc = ax.bar(
        x - offset,
        mlp_means,
        width,
        yerr=mlp_stds,
        color='lightskyblue',
        capsize=3,
        label='Accuracy',
    )
    bars_auc = ax.bar(
        x + offset,
        auroc_means,
        width,
        yerr=auroc_stds,
        color='lightcoral',
        capsize=3,
        label='AUROC',
    )
    bar_value_fs = 18
    ax.bar_label(bars_acc, labels=[f'{v:.3f}' for v in mlp_means], padding=2, fontsize=bar_value_fs)
    ax.bar_label(bars_auc, labels=[f'{v:.3f}' for v in auroc_means], padding=2, fontsize=bar_value_fs)

    ymax = float(np.nanmax(np.r_[mlp_means + mlp_stds, auroc_means + auroc_stds, 0.8]))
    ymin = float(np.nanmin(np.r_[mlp_means - mlp_stds, auroc_means - auroc_stds, 0.55]))
    ax.set_ylim(max(0.0, ymin - 0.03), min(1.02, ymax + 0.04))

    ax.set_ylabel('Prediction score')
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=30, ha='right')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Plot cellfate feature ablation results')
    parser.add_argument('--ablation_dir', type=str, default='cellfate_feature_ablation',
                        help='Directory containing ablation results (summary.json)')
    parser.add_argument('--baseline_dir', type=str, default='baseline_results',
                        help='Directory containing baseline comparison_summary.txt')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Output PNG path (default: plots/cellfate_feature_ablation/feature_ablation_with_baseline.png)')
    args = parser.parse_args()

    summary_file = os.path.join(args.ablation_dir, 'summary.json')
    output_path = args.output_path or os.path.join(
        'plots', 'cellfate_feature_ablation', 'feature_ablation_with_baseline.png'
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    ablation_results = load_ablation_results(summary_file)
    if not ablation_results:
        print(f"Warning: no ablation results found at {summary_file}")
        return

    baseline_image_results = parse_baseline_comparison_summary(args.baseline_dir)
    plot_feature_ablation_with_baseline(ablation_results, baseline_image_results, output_path)


if __name__ == "__main__":
    main()
