#!/usr/bin/env python3
"""
Purpose:
    Post-process folders produced by embedding runs (typically ``baseline_results``): locate saved test/train JSON
    predictions per task folder, compute classification/regression metrics, optionally rebuild comparison tables,
    and render matplotlib diagnostics (confusions, distributions, timeseries panels, etc.).

Used in the paper:
    Aggregates the embedding results (mean +/- s.d. over seeds 42-46) into ``comparison_summary.txt`` (Fig. 2b and
    metrics quoted in the text, including macro scores and the stage-wise fate accuracy of Supplementary Table 2), and
    draws the predicted vs ground-truth class counts (Fig. 3c), the division-time histogram and scatter (Fig. 4b,
    ``distribution_{hist,scatter}_mlp_small_mean.png``) and the time-series scatter grid (Fig. 5c).

Input:
    - CLI: ``--results_dir`` (zero or more roots; default ``baseline_results``); ``--task`` optional multi-select from
      ``CLI_TASK_CHOICES`` (supports ``*_image_allgenes`` aliases); ``--replot_only`` to refresh plots without rewriting summaries.

Output:
    - Updated ``comparison_summary.txt`` and companion plots/images under each ``results_dir`` (exact filenames depend on task branch).
"""

import os
import json
import numpy as np

def italic_gene_label(gene) -> str:
    """'Gene dpy-30' with the gene name in italics and a real hyphen (no math-mode minus)."""
    parts = [p.replace("_", r"\_") for p in str(gene).split("-")]
    return "Gene " + "-".join(rf"$\it{{{p}}}$" for p in parts if p != "")

from typing import Dict, List, Any, Tuple, Optional
import argparse
import re
from collections import defaultdict
from sklearn.metrics import f1_score, mean_squared_error, mean_absolute_error, roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_style import (
    DIV_TS_FIGSIZE_SQUARE,
    TS_DIST_FONT,
    TS_DIST_GRID_CELL_IN,
    TS_DIST_LEGEND,
    TS_DIST_TICK,
    apply_plot_style,
    cellfate_figsize,
)

apply_plot_style()

try:
    from baseline_embeddings import (
        load_data_for_task,
        get_gene_order_from_outputs,
    )
except Exception:
    # Fallbacks keep evaluator usable even if baseline_embeddings import fails
    # in mismatched environments (e.g., scipy/sklearn ABI/version issues).
    def load_data_for_task(task: str, seed: int = 42, base_dir: str = "data/datasets"):
        train_file = os.path.join(base_dir, "train", f"{task}_train_seed{seed}.jsonl")
        test_file = os.path.join(base_dir, "test", f"{task}_test_seed{seed}.jsonl")
        if not os.path.exists(train_file) or not os.path.exists(test_file):
            raise FileNotFoundError(f"Missing dataset files for task={task}, seed={seed} under {base_dir}")
        with open(train_file, "r") as f:
            train_data = [json.loads(line) for line in f if line.strip()]
        with open(test_file, "r") as f:
            test_data = [json.loads(line) for line in f if line.strip()]
        return train_data, test_data

    def get_gene_order_from_outputs(outputs: List[str]) -> List[str]:
        genes = set()
        for output_text in outputs or []:
            for gene_name, _ in re.findall(r"gene_([\w.-]+)=([\d.]+)", output_text or ""):
                genes.add(gene_name)
        return sorted(genes)

# Data task names (for loading datasets): baseline uses *_allgenes and *_image_allgenes.
# Number of train/test seeds each reported value should average (seeds 42-46).
EXPECTED_N_SEEDS = 5

DATA_TASK_CELLFATE_IMAGE = 'cellfate_image_allgenes'
DATA_TASK_DIVISION_TIME_IMAGE = 'division_time_image_allgenes'
DATA_TASK_TIMESERIES_IMAGE = 'timeseries_image_allgenes'

# Task folder names (output dirs and embedding file prefixes). Image tasks include image type suffix.
CELLFATE_IMAGE_TASK_FOLDERS = [
    'cellfate_image_allgenes_rawmemb', 'cellfate_image_allgenes_segmentation',
    'cellfate_image_allgenes_rawmemb_labeled', 'cellfate_image_allgenes_segmentation_labeled',
    'cellfate_image_allgenes_rawmemb_balanced', 'cellfate_image_allgenes_segmentation_balanced',
    'cellfate_image_allgenes_rawmemb_labeled_balanced', 'cellfate_image_allgenes_segmentation_labeled_balanced',
]
DIVISION_TIME_IMAGE_TASK_FOLDERS = [
    'division_time_image_allgenes_rawmemb', 'division_time_image_allgenes_segmentation',
    'division_time_image_allgenes_rawmemb_labeled', 'division_time_image_allgenes_segmentation_labeled',
]
TIMESERIES_IMAGE_TASK_FOLDERS = [
    'timeseries_image_allgenes_rawmemb', 'timeseries_image_allgenes_segmentation',
    'timeseries_image_allgenes_rawmemb_labeled', 'timeseries_image_allgenes_segmentation_labeled',
]
# Flat lists for backward compatibility where code expects "all image task folders"
CELLFATE_IMAGE_TASKS = CELLFATE_IMAGE_TASK_FOLDERS
DIVISION_TIME_IMAGE_TASKS = DIVISION_TIME_IMAGE_TASK_FOLDERS
TIMESERIES_IMAGE_TASKS = TIMESERIES_IMAGE_TASK_FOLDERS
NO_EMBEDDINGS_TASKS = [
    'cellfate_allgenes_no_embeddings',
    'division_time_allgenes_no_embeddings',
    'timeseries_allgenes_no_embeddings',
]
TASK_ALIASES = {
    # Image task groups
    'cellfate_image_allgenes': CELLFATE_IMAGE_TASK_FOLDERS,
    'division_time_image_allgenes': DIVISION_TIME_IMAGE_TASK_FOLDERS,
    'timeseries_image_allgenes': TIMESERIES_IMAGE_TASK_FOLDERS,
}
CLI_TASK_CHOICES = (
    ['timeseries_allgenes', 'cellfate_allgenes', 'division_time_allgenes']
    + NO_EMBEDDINGS_TASKS
    + CELLFATE_IMAGE_TASKS + DIVISION_TIME_IMAGE_TASKS + TIMESERIES_IMAGE_TASKS
    + list(TASK_ALIASES.keys())
)

# Default data task for deriving gene list when task-specific context is missing
_DEFAULT_GENE_DATA_TASK = 'cellfate_allgenes'
_genes_cache: Dict[str, List[str]] = {}
CELLFATE_MARKER_GENES = ['ceh-13', 'ast-1', 'elt-18', 'hnd-1', 'end-1', 'cnd-1', 'pha-4', 'nhr-25', 'hlh-1', 'elt-2']


def data_task_for_task_folder(task_folder: str) -> str:
    """Return the data task name used by load_data_for_task for a given task folder."""
    if task_folder in CELLFATE_IMAGE_TASK_FOLDERS or task_folder in CELLFATE_IMAGE_TASKS:
        return DATA_TASK_CELLFATE_IMAGE
    if task_folder in DIVISION_TIME_IMAGE_TASK_FOLDERS or task_folder in DIVISION_TIME_IMAGE_TASKS:
        return DATA_TASK_DIVISION_TIME_IMAGE
    if task_folder in TIMESERIES_IMAGE_TASK_FOLDERS or task_folder in TIMESERIES_IMAGE_TASKS:
        return DATA_TASK_TIMESERIES_IMAGE
    if 'cellfate_image_allgenes' in task_folder:
        return DATA_TASK_CELLFATE_IMAGE
    if 'division_time_image_allgenes' in task_folder:
        return DATA_TASK_DIVISION_TIME_IMAGE
    if 'timeseries_image_allgenes' in task_folder:
        return DATA_TASK_TIMESERIES_IMAGE
    return task_folder


def get_genes_for_task(data_task: str, seed: int = 42) -> List[str]:
    """Get sorted gene list from dataset outputs."""
    if data_task not in _genes_cache:
        try:
            train_data, test_data = load_data_for_task(data_task, seed=seed)
            outputs = [item.get('output', '') for item in (train_data or []) + (test_data or [])]
            _genes_cache[data_task] = get_gene_order_from_outputs(outputs) if outputs else []
        except Exception:
            _genes_cache[data_task] = []
    return _genes_cache[data_task]


def parse_timeseries_output_to_dict(output_text: str) -> Dict[str, float]:
    """Parse a single timeseries timepoint into a dictionary.
    
    Returns dict with keys: 'volume', 'surface_area', 'age', 'gene_X', etc.
    """
    state = {}
    vol = re.search(r'volume=([\d.]+)', output_text)
    if vol:
        state['volume'] = float(vol.group(1))
    sa = re.search(r'surface_area=([\d.]+)', output_text)
    if sa:
        state['surface_area'] = float(sa.group(1))
    age = re.search(r'age=([\d.]+)', output_text)
    if age:
        state['age'] = float(age.group(1))
    # Allow dots in gene names (e.g., eef-1a.1), matching baseline_embeddings patterns
    for gene_name, gene_value in re.findall(r'gene_([\w.-]+)=([\d.]+)', output_text):
        state[f'gene_{gene_name}'] = float(gene_value)
    return state


def _select_best_genes_by_prediction_goodness_of_fit(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    genes_ts_dist: List[str],
    candidate_genes: List[str],
    num_select: int,
    num_timepoints: int,
    vec_dim: int,
) -> List[str]:
    """Select genes with best prediction alignment by goodness-of-fit (R^2, higher is better)."""
    if test_y.ndim != 2 or test_pred.ndim != 2:
        return []

    selected = []
    for gene in candidate_genes:
        if gene not in genes_ts_dist:
            continue
        feature_idx = 3 + genes_ts_dist.index(gene)
        r2_scores = []
        for tp_idx in range(num_timepoints):
            start_idx = tp_idx * vec_dim + feature_idx
            if start_idx >= test_y.shape[1] or start_idx >= test_pred.shape[1]:
                continue
            y_vals = test_y[:, start_idx]
            pred_vals = test_pred[:, start_idx]
            valid_mask = ~(np.isnan(y_vals) | np.isnan(pred_vals))
            if np.any(valid_mask):
                y_valid = y_vals[valid_mask]
                pred_valid = pred_vals[valid_mask]
                # For near-constant targets, R^2 is unstable/undefined; skip that timepoint.
                if len(y_valid) < 2 or np.var(y_valid) < 1e-12:
                    continue
                sse = float(np.sum((y_valid - pred_valid) ** 2))
                sst = float(np.sum((y_valid - np.mean(y_valid)) ** 2))
                if sst > 0:
                    r2_scores.append(1.0 - sse / sst)
        if r2_scores:
            selected.append((gene, float(np.mean(r2_scores))))
    selected.sort(key=lambda x: x[1], reverse=True)  # Higher R^2 means better fit.
    return [gene for gene, _ in selected[:num_select]]


def _is_timeseries_task(task: Any) -> bool:
    """Return True for all timeseries variants (including image/no-embedding variants)."""
    return isinstance(task, str) and task.startswith('timeseries')


def expand_task_aliases(selected_tasks: Optional[List[str]]) -> Optional[List[str]]:
    """Expand CLI task aliases into concrete task-folder names."""
    if not selected_tasks:
        return selected_tasks
    expanded: List[str] = []
    seen = set()
    for task in selected_tasks:
        targets = TASK_ALIASES.get(task, [task])
        for target in targets:
            if target not in seen:
                expanded.append(target)
                seen.add(target)
    return expanded


def extract_input_features_from_last_timepoint(input_text: str, genes: List[str] = None) -> np.ndarray:
    """Extract features from the last timepoint (t) in input text.
    
    Used for all tasks (cellfate_allgenes, division_time_allgenes, timeseries_allgenes) to ensure
    consistent timepoint usage across distribution plots.
    
    Returns a feature vector: [volume, surface_area, age, gene_1, ..., gene_N]
    (matches dataset format where input includes age). If genes is None, uses get_genes_for_task(_DEFAULT_GENE_DATA_TASK).
    """
    if genes is None:
        genes = get_genes_for_task(_DEFAULT_GENE_DATA_TASK)
    blocks = [b.strip() for b in re.split(r'\|', input_text) if 'Time_' in b]
    if not blocks:
        vec_dim = 3 + len(genes)
        return np.zeros(vec_dim)
    
    last_block = blocks[-1]
    state = parse_timeseries_output_to_dict(last_block)
    features = [
        float(state.get('volume', 0.0)),
        float(state.get('surface_area', 0.0)),
        float(state.get('age', 0.0))
    ]
    for gene in genes:
        features.append(float(state.get(f'gene_{gene}', 0.0)))
    return np.array(features)


def extract_input_features_allgenes_from_last_timepoint(input_text: str) -> Dict[str, float]:
    """Extract all features (including all genes) from the last timepoint (t) in input text.
    
    Used for cellfate_allgenes task to ensure consistent timepoint usage (last timepoint from input).
    Returns a dictionary with volume, surface_area, and all gene_* keys that are present.
    """
    blocks = [b.strip() for b in re.split(r'\|', input_text) if 'Time_' in b]
    if not blocks:
        return {'volume': 0.0, 'surface_area': 0.0}
    last_block = blocks[-1]
    return parse_timeseries_output_to_dict(last_block)


def _extract_last_time_from_input(input_text: str) -> int:
    """Extract the last time point number from input text like 'Time_122: ... | Time_123: ...'"""
    time_matches = re.findall(r"Time_(\d+):", input_text)
    if time_matches:
        return int(time_matches[-1])
    return 0


def compute_cellfate_phase_accuracy(pred_data: Dict[str, Any], task: str, seed: int = 42) -> Dict[str, Any]:
    """Compute cellfate accuracy for each third of the time range (phase 1, 2, 3) using only test set."""
    data_task = DATA_TASK_CELLFATE_IMAGE if task in CELLFATE_IMAGE_TASKS else task
    try:
        train_data, test_data = load_data_for_task(data_task, seed=seed)
    except Exception:
        return {
            "phase1": 0.0, "phase2": 0.0, "phase3": 0.0,
            "phase1_examples": 0, "phase2_examples": 0, "phase3_examples": 0
        }
    
    # Get predictions and targets - only use test set
    test_pred_strings = pred_data.get('test_pred_strings', [])
    test_outputs = pred_data.get('test_outputs', [])
    
    if len(test_data) == 0:
        return {
            "phase1": 0.0, "phase2": 0.0, "phase3": 0.0,
            "phase1_examples": 0, "phase2_examples": 0, "phase3_examples": 0
        }
    
    # Extract time values from test examples only
    times = [_extract_last_time_from_input(item.get('input', '')) for item in test_data]
    
    # Find min and max time
    min_time = min(times)
    max_time = max(times)
    time_range = max_time - min_time
    
    if time_range == 0:
        # All examples at same time, treat as single phase
        acc = sum(1 for pred, gold in zip(test_pred_strings, test_outputs) if pred == gold) / len(test_outputs) if len(test_outputs) > 0 else 0.0
        return {
            "phase1": acc, "phase2": acc, "phase3": acc,
            "phase1_examples": len(test_data), "phase2_examples": 0, "phase3_examples": 0
        }
    
    # Define time boundaries for 3 phases
    phase1_end = min_time + time_range / 3
    phase2_end = min_time + 2 * time_range / 3
    
    # Group examples by time phase
    phase_preds = {"phase1": [], "phase2": [], "phase3": []}
    phase_outputs = {"phase1": [], "phase2": [], "phase3": []}
    
    for i, t in enumerate(times):
        if t <= phase1_end:
            phase_preds["phase1"].append(test_pred_strings[i])
            phase_outputs["phase1"].append(test_outputs[i])
        elif t <= phase2_end:
            phase_preds["phase2"].append(test_pred_strings[i])
            phase_outputs["phase2"].append(test_outputs[i])
        else:
            phase_preds["phase3"].append(test_pred_strings[i])
            phase_outputs["phase3"].append(test_outputs[i])
    
    # Compute accuracy for each phase
    phase_accuracies = {}
    for phase_name in ["phase1", "phase2", "phase3"]:
        if len(phase_preds[phase_name]) > 0:
            phase_acc = sum(1 for pred, gold in zip(phase_preds[phase_name], phase_outputs[phase_name]) if pred == gold) / len(phase_outputs[phase_name])
            phase_accuracies[phase_name] = float(phase_acc)
        else:
            phase_accuracies[phase_name] = 0.0
        phase_accuracies[f"{phase_name}_examples"] = len(phase_preds[phase_name])
    
    return phase_accuracies


def multiclass_ovr_auroc_per_class(
    y_indices: np.ndarray, proba: np.ndarray, num_classes: int
) -> List[Optional[float]]:
    """One-vs-rest AUROC per class (binary ROC on each probability column).

    sklearn 0.23 rejects ``roc_auc_score(..., average=None, multi_class='ovr')``; this matches
    the usual OVR per-class AUCs and matches newer sklearn's ``average=None`` output.
    """
    y_indices = np.asarray(y_indices)
    proba = np.asarray(proba)
    out: List[Optional[float]] = []
    for k in range(num_classes):
        y_bin = (y_indices == k).astype(int)
        pos = int(y_bin.sum())
        neg = int(len(y_bin) - pos)
        if pos == 0 or neg == 0:
            out.append(None)
        else:
            out.append(float(roc_auc_score(y_bin, proba[:, k])))
    return out


def compute_classification_metrics(pred_data: Dict[str, Any], task: str = None, seed: int = 42) -> Dict[str, Any]:
    """Compute classification metrics: accuracy, F1, AUROC (both macro and per-class) for train and test.
    
    Args:
        pred_data: Prediction data dictionary containing train and test predictions and targets
        task: Task name (for phase accuracy computation)
        seed: Seed for loading data (for phase accuracy computation)
    
    Returns:
        Dictionary with computed metrics for both train and test
    """
    # Get train data
    train_pred_indices = np.array(pred_data.get('train_pred_indices', []))
    train_y_indices = np.array(pred_data.get('train_y_indices', []))
    train_outputs = pred_data.get('train_outputs', [])
    train_pred_strings = pred_data.get('train_pred_strings', [])
    train_proba = pred_data.get('train_proba')
    
    # Get test data
    test_pred_indices = np.array(pred_data['test_pred_indices'])
    test_y_indices = np.array(pred_data['test_y_indices'])
    test_outputs = pred_data['test_outputs']
    test_pred_strings = pred_data['test_pred_strings']
    test_proba = pred_data.get('test_proba')
    
    num_classes = len(pred_data.get('classes', []))
    classes = pred_data.get('classes', [])
    
    def compute_metrics_for_set(pred_indices, y_indices, pred_strings, outputs, proba, set_name):
        """Helper function to compute metrics for a dataset (train or test)."""
        if len(pred_indices) == 0:
            return None
        
        # Accuracy by string comparison
        acc = sum(1 for pred, gold in zip(pred_strings, outputs) if pred == gold) / len(outputs) if len(outputs) > 0 else 0.0
        
        # Per-class accuracy and sample counts
        acc_per_class = []
        class_sample_counts = []
        for i in range(num_classes):
            class_mask = y_indices == i
            class_count = np.sum(class_mask)
            class_sample_counts.append(int(class_count))
            if class_count > 0:
                class_correct = np.sum((pred_indices == y_indices) & class_mask)
                class_acc = class_correct / class_count
                acc_per_class.append(class_acc)
            else:
                acc_per_class.append(None)
        
        # Macro-averaged accuracy (average of per-class accuracies, equal weight per class)
        acc_macro = None
        valid_class_accs = [acc for acc in acc_per_class if acc is not None]
        if len(valid_class_accs) > 0:
            acc_macro = float(np.mean(valid_class_accs))
        
        # F1 score
        f1_macro = f1_score(y_indices, pred_indices, average='macro', labels=list(range(num_classes)), zero_division=0)
        f1_weighted = f1_score(y_indices, pred_indices, average='weighted', labels=list(range(num_classes)), zero_division=0)
        f1_per_class = f1_score(y_indices, pred_indices, average=None, labels=list(range(num_classes)), zero_division=0)
        
        # AUROC
        auroc_macro = None
        auroc_weighted = None
        auroc_per_class = None
        if proba is not None:
            proba = np.array(proba)
            try:
                n_classes_in_proba = proba.shape[1] if proba.ndim > 1 else 1
                if n_classes_in_proba == num_classes:
                    if num_classes > 2:
                        auroc_macro = roc_auc_score(y_indices, proba, average='macro', multi_class='ovr', labels=list(range(num_classes)))
                        auroc_weighted = roc_auc_score(y_indices, proba, average='weighted', multi_class='ovr', labels=list(range(num_classes)))
                        auroc_per_class = multiclass_ovr_auroc_per_class(y_indices, proba, num_classes)
                    else:
                        auroc_macro = roc_auc_score(y_indices, proba[:, 1])
                        auroc_weighted = auroc_macro
                        auroc_per_class = np.array([None, auroc_macro])
            except Exception as e:
                print(f"  Warning: Could not compute AUROC for {set_name}: {e}")
        
        # Build per-class metrics
        per_class = {}
        for i, class_name in enumerate(classes):
            per_class[class_name] = {
                'sample_count': class_sample_counts[i],
                'accuracy': float(acc_per_class[i]) if acc_per_class[i] is not None else None,
                'f1': float(f1_per_class[i]) if f1_per_class is not None and i < len(f1_per_class) else None,
                'auroc': float(auroc_per_class[i]) if auroc_per_class is not None and i < len(auroc_per_class) and auroc_per_class[i] is not None else None,
            }
        
        return {
            'accuracy': float(acc),
            'accuracy_macro': acc_macro,  # Macro-averaged accuracy (equal weight per class)
            'f1_macro': float(f1_macro),
            'f1_weighted': float(f1_weighted),
            'auroc_macro': float(auroc_macro) if auroc_macro is not None else None,
            'auroc_weighted': float(auroc_weighted) if auroc_weighted is not None else None,
            'per_class_metrics': per_class,
        }
    
    # Compute metrics for train and test
    train_metrics = compute_metrics_for_set(train_pred_indices, train_y_indices, train_pred_strings, train_outputs, train_proba, 'train')
    test_metrics = compute_metrics_for_set(test_pred_indices, test_y_indices, test_pred_strings, test_outputs, test_proba, 'test')
    
    # Compute phase accuracy if task is cellfate or cellfate_allgenes (including balanced and image variants)
    phase_accuracy = None
    if task is None:
        task = pred_data.get('task')
    if task in ['cellfate_allgenes', 'cellfate_allgenes_balanced'] + CELLFATE_IMAGE_TASKS:
        try:
            if seed is None:
                seed = pred_data.get('seed', 42)
            phase_accuracy = compute_cellfate_phase_accuracy(pred_data, task, seed=seed)
        except Exception as e:
            print(f"  Warning: Could not compute phase accuracy: {e}")
    
    # Build return dictionary
    result = {}
    if train_metrics:
        result.update({
            "train_accuracy": train_metrics['accuracy'],
            "train_accuracy_macro": train_metrics['accuracy_macro'],  # Macro-averaged accuracy
            "train_f1_macro": train_metrics['f1_macro'],
            "train_f1_weighted": train_metrics['f1_weighted'],
            "train_auroc_macro": train_metrics['auroc_macro'],
            "train_auroc_weighted": train_metrics['auroc_weighted'],
            "train_per_class_metrics": train_metrics['per_class_metrics'],
        })
    
    if test_metrics:
        result.update({
            "test_accuracy": test_metrics['accuracy'],
            "test_accuracy_macro": test_metrics['accuracy_macro'],  # Macro-averaged accuracy
            "test_f1_macro": test_metrics['f1_macro'],
            "test_f1_weighted": test_metrics['f1_weighted'],
            "test_auroc_macro": test_metrics['auroc_macro'],
            "test_auroc_weighted": test_metrics['auroc_weighted'],
            "per_class_metrics": test_metrics['per_class_metrics'],  # Keep old key for backward compatibility
        })
    
    if phase_accuracy:
        result["phase_accuracy"] = phase_accuracy
    
    return result


def _subplots_axes_2d(axes, nrows: int, ncols: int) -> np.ndarray:
    """Normalize ``plt.subplots`` axes to shape (nrows, ncols)."""
    if nrows == 1 and ncols == 1:
        return np.array([[axes]])
    arr = np.asarray(axes, dtype=object)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 1:
        if nrows == 1:
            return arr.reshape(1, ncols)
        if ncols == 1:
            return arr.reshape(nrows, 1)
    return arr.reshape(nrows, ncols)


def plot_prediction_distributions(pred_data: Dict[str, Any], task: str, task_dir: str,
                                  predictor_type: str, pooling: str, test_only: bool = True):
    """Plot distributions of true vs predicted values (test only by default).

    Division-time and timeseries regression tasks write two PNGs each:
    ``distribution_hist_{predictor}_{pooling}.png`` and
    ``distribution_scatter_{predictor}_{pooling}.png``.

    Args:
        pred_data: Prediction data dictionary
        task: Task name
        task_dir: Directory to save plots
        predictor_type: Type of predictor (linear, mlp_small, xgboost, ...)
        pooling: Pooling strategy (mean, max, last)
        test_only: If True, only plot test set (default True).
    """
    print(f"\nGenerating distribution plot for {task} ({predictor_type}, {pooling})...")
    task_type = pred_data.get('task_type')

    if task_type == 'classification':
        test_y_indices = np.array(pred_data.get('test_y_indices', []))
        test_pred_indices = np.array(pred_data.get('test_pred_indices', []))
        classes = pred_data.get('classes', [])

        if len(test_y_indices) == 0:
            print("  Warning: No test data for distribution plot")
            return

        def count_classes(indices, num_classes):
            counts = np.zeros(num_classes)
            for idx in indices:
                if 0 <= idx < num_classes:
                    counts[idx] += 1
            return counts

        test_y_counts = count_classes(test_y_indices, len(classes))
        test_pred_counts = count_classes(test_pred_indices, len(classes))

        fig, ax = plt.subplots(1, 1, figsize=cellfate_figsize(10))
        x_pos = np.arange(len(classes))
        width = 0.35
        ax.bar(x_pos - width/2, test_pred_counts, width, label='Prediction', alpha=0.7)
        ax.bar(x_pos + width/2, test_y_counts, width, label='Ground truth', alpha=0.7)
        ax.set_xlabel('Cell fate')
        ax.set_ylabel('Window count')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(classes, rotation=45, ha='right')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = os.path.join(task_dir, f"distribution_{predictor_type}_{pooling}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved distribution plot to {save_path}")
        plt.close()
        
    elif task_type == 'regression':
        test_y = np.array(pred_data.get('test_y', []))
        test_pred = np.array(pred_data.get('test_pred', []))
        if len(test_y) == 0:
            print("  Warning: No test data for distribution plot")
            return

        if task == 'division_time_allgenes' or task in DIVISION_TIME_IMAGE_TASKS or 'division_time' in task:
            # Division time (or image variant): test set only — histogram and scatter saved separately
            all_values = np.concatenate([test_y, test_pred])
            all_values = all_values[~np.isnan(all_values)]
            if len(all_values) > 0:
                bins = np.linspace(np.min(all_values), np.max(all_values), 30)
                value_min = np.min(all_values)
                value_max = np.max(all_values)
            else:
                bins = 30
                value_min = 0
                value_max = 1

            fig, ax = plt.subplots(1, 1, figsize=DIV_TS_FIGSIZE_SQUARE)
            ax.hist(test_pred, bins=bins, alpha=0.6, label='Prediction', density=True, color='orange')
            ax.hist(test_y, bins=bins, alpha=0.6, label='Ground truth', density=True, color='blue')
            ax.set_xlabel('Time to cell division')
            ax.set_ylabel('Probability density')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_box_aspect(1)
            plt.tight_layout()
            hist_path = os.path.join(task_dir, f"distribution_hist_{predictor_type}_{pooling}.png")
            plt.savefig(hist_path, dpi=300, bbox_inches='tight')
            print(f"  Saved distribution (histogram) plot to {hist_path}")
            plt.close()

            fig, ax = plt.subplots(1, 1, figsize=DIV_TS_FIGSIZE_SQUARE)
            ax.scatter(test_y, test_pred, alpha=0.5, s=10)
            ax.plot([value_min, value_max], [value_min, value_max], 'r--', lw=2)
            ax.set_xlabel('Time to cell division\n(ground truth)')
            ax.set_ylabel('Time to cell division\n(predicted)')
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal', adjustable='box')
            ax.set_box_aspect(1)
            plt.tight_layout()
            scatter_path = os.path.join(task_dir, f"distribution_scatter_{predictor_type}_{pooling}.png")
            plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
            print(f"  Saved distribution (scatter) plot to {scatter_path}")
            plt.close()
            return

        if task == 'timeseries_allgenes' or 'timeseries' in task:
            genes_ts_dist = get_genes_for_task('timeseries_allgenes')
            vec_dim = 3 + len(genes_ts_dist)
            target_num_timepoints = 5

            def extract_feature_from_timepoint(data, feature_idx, timepoint_idx):
                if data.ndim == 1:
                    return data
                extracted = []
                for sample in data:
                    start_idx = timepoint_idx * vec_dim + feature_idx
                    if len(sample) > start_idx:
                        extracted.append(sample[start_idx])
                    else:
                        extracted.append(0.0)
                return np.array(extracted)

            feature_names = ['Volume', 'Surface area', 'Age'] + genes_ts_dist
            volume_idx, surface_area_idx, age_idx = 0, 1, 2
            available_timepoints = target_num_timepoints
            if test_y.ndim == 2:
                available_timepoints = min(available_timepoints, test_y.shape[1] // vec_dim)
            if test_pred.ndim == 2:
                available_timepoints = min(available_timepoints, test_pred.shape[1] // vec_dim)

            best_group2 = _select_best_genes_by_prediction_goodness_of_fit(
                test_y=test_y,
                test_pred=test_pred,
                genes_ts_dist=genes_ts_dist,
                candidate_genes=CELLFATE_MARKER_GENES,
                num_select=2,
                num_timepoints=available_timepoints,
                vec_dim=vec_dim,
            )
            best_all_genes = _select_best_genes_by_prediction_goodness_of_fit(
                test_y=test_y,
                test_pred=test_pred,
                genes_ts_dist=genes_ts_dist,
                candidate_genes=genes_ts_dist,
                num_select=2,
                num_timepoints=available_timepoints,
                vec_dim=vec_dim,
            )

            selected_features = [(volume_idx, 'Volume'), (surface_area_idx, 'Surface area'), (age_idx, 'Age')]
            selected_gene_names = []
            for gene_name in best_all_genes + best_group2:
                if gene_name not in selected_gene_names:
                    selected_gene_names.append(gene_name)
            for gene_name in selected_gene_names:
                if gene_name in genes_ts_dist:
                    gene_idx = 3 + genes_ts_dist.index(gene_name)
                    selected_features.append((gene_idx, italic_gene_label(gene_name)))

            num_features = len(selected_features)
            num_timepoints = available_timepoints
            # Test only: one row per timepoint; histogram grid and scatter grid saved separately
            ncols = num_features
            nrows = num_timepoints
            # Large square cells (inches) so each subplot is readable when saved at 300 dpi
            fig_w = ncols * TS_DIST_GRID_CELL_IN
            fig_h = nrows * TS_DIST_GRID_CELL_IN

            # Identical subplot geometry for hist + scatter PNGs so columns line up when stacked.
            _TS_DIST_SUBPLOT_ADJUST = dict(
                left=0.09,
                right=0.995,
                bottom=0.12,
                top=0.93,
                wspace=0.28,
                hspace=0.30,
            )

            def _finalize_ts_distribution_figure(fig) -> None:
                fig.subplots_adjust(**_TS_DIST_SUBPLOT_ADJUST)

            fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
            axes = _subplots_axes_2d(axes, nrows, ncols)
            def _tight_axis_limits(vals: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0, pad_frac: float = 0.04):
                """Robust [lo, hi] from percentiles so outliers do not blank the plot."""
                v = vals[np.isfinite(vals)]
                if v.size == 0:
                    return 0.0, 1.0
                lo, hi = float(np.percentile(v, lo_pct)), float(np.percentile(v, hi_pct))
                if hi <= lo:
                    lo, hi = float(np.min(v)), float(np.max(v))
                if hi <= lo:
                    lo, hi = lo - 0.5, hi + 0.5
                span = max(hi - lo, 1e-12)
                pad = span * pad_frac
                return lo - pad, hi + pad

            for tp_idx in range(num_timepoints):
                tp_label = f"t+{tp_idx+1}"
                for col_idx, (feature_idx, feature_name) in enumerate(selected_features):
                    test_y_feat = extract_feature_from_timepoint(test_y, feature_idx, tp_idx)
                    test_pred_feat = extract_feature_from_timepoint(test_pred, feature_idx, tp_idx)
                    y_f = test_y_feat[np.isfinite(test_y_feat)]
                    p_f = test_pred_feat[np.isfinite(test_pred_feat)]
                    combined = np.concatenate([y_f, p_f]) if (y_f.size + p_f.size) > 0 else np.array([])
                    hist_ax = axes[tp_idx, col_idx]
                    _show_legend = tp_idx == 0 and col_idx == 0
                    if combined.size > 0:
                        x_lo, x_hi = _tight_axis_limits(combined, 1.0, 99.0, 0.04)
                        bins = np.linspace(x_lo, x_hi, 31)
                        dens_y, _ = np.histogram(y_f, bins=bins, density=True)
                        dens_p, _ = np.histogram(p_f, bins=bins, density=True)
                        y_top = float(np.max(np.concatenate([dens_y, dens_p])) * 1.12)
                        y_top = max(y_top, 1e-12)
                        if _show_legend:
                            hist_ax.hist(p_f, bins=bins, alpha=0.6, label=f'{tp_label} prediction', density=True, color='orange')
                            hist_ax.hist(y_f, bins=bins, alpha=0.6, label='Ground truth', density=True, color='blue')
                        else:
                            hist_ax.hist(p_f, bins=bins, alpha=0.6, density=True, color='orange')
                            hist_ax.hist(y_f, bins=bins, alpha=0.6, density=True, color='blue')
                        hist_ax.set_xlim(x_lo, x_hi)
                        hist_ax.set_ylim(0.0, y_top)
                    if tp_idx == 0:
                        hist_ax.set_title(f'{feature_name}', fontsize=TS_DIST_FONT)
                    if tp_idx == num_timepoints - 1:
                        hist_ax.set_xlabel(f'{feature_name} value', fontsize=TS_DIST_FONT)
                    else:
                        hist_ax.set_xlabel('')
                    if col_idx == 0:
                        hist_ax.set_ylabel(f'${tp_label}$ density', fontsize=TS_DIST_FONT)
                    else:
                        hist_ax.set_ylabel('')
                    if _show_legend:
                        hist_ax.legend(fontsize=TS_DIST_LEGEND, loc='upper right')
                    hist_ax.tick_params(axis='both', labelsize=TS_DIST_TICK)
                    hist_ax.grid(True, alpha=0.3)
                    hist_ax.set_box_aspect(1)
            _finalize_ts_distribution_figure(fig)
            hist_path = os.path.join(task_dir, f"distribution_hist_{predictor_type}_{pooling}.png")
            plt.savefig(hist_path, dpi=300)
            print(f"  Saved distribution (histogram) plot to {hist_path}")
            plt.close()

            fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
            axes = _subplots_axes_2d(axes, nrows, ncols)
            for tp_idx in range(num_timepoints):
                for col_idx, (feature_idx, feature_name) in enumerate(selected_features):
                    test_y_feat = extract_feature_from_timepoint(test_y, feature_idx, tp_idx)
                    test_pred_feat = extract_feature_from_timepoint(test_pred, feature_idx, tp_idx)
                    all_vals = np.concatenate([test_y_feat, test_pred_feat])
                    all_vals = all_vals[~np.isnan(all_vals)]
                    if len(all_vals) > 0:
                        val_min, val_max = np.min(all_vals), np.max(all_vals)
                    else:
                        val_min, val_max = 0, 1
                    scatter_ax = axes[tp_idx, col_idx]
                    scatter_ax.scatter(test_y_feat, test_pred_feat, alpha=0.5, s=28, edgecolors='none')
                    scatter_ax.plot([val_min, val_max], [val_min, val_max], 'r--', lw=2)
                    if tp_idx == 0:
                        scatter_ax.set_title(f'{feature_name}', fontsize=TS_DIST_FONT)
                    if tp_idx == num_timepoints - 1:
                        scatter_ax.set_xlabel('Ground truth', fontsize=TS_DIST_FONT)
                    else:
                        scatter_ax.set_xlabel('')
                    if col_idx == 0:
                        scatter_ax.set_ylabel(f'${tp_label}$\nPrediction', fontsize=TS_DIST_FONT)
                    else:
                        scatter_ax.set_ylabel('')
                    scatter_ax.tick_params(axis='both', labelsize=TS_DIST_TICK)
                    scatter_ax.grid(True, alpha=0.3)
                    scatter_ax.set_box_aspect(1)
            _finalize_ts_distribution_figure(fig)
            scatter_path = os.path.join(task_dir, f"distribution_scatter_{predictor_type}_{pooling}.png")
            plt.savefig(scatter_path, dpi=300)
            print(f"  Saved distribution (scatter) plot to {scatter_path}")
            plt.close()



def compute_regression_metrics(pred_data: Dict[str, Any], task: str) -> Dict[str, Any]:
    """Compute regression metrics: MSE, RMSE, MAE, accuracy, and SD for train and test.
    
    Args:
        pred_data: Prediction data dictionary containing train and test predictions and targets
        task: Task name ('timeseries_allgenes' or 'division_time_allgenes')
    
    Returns:
        Dictionary with computed metrics for both train and test
    """
    # Get test data
    if 'test_pred' not in pred_data or 'test_y' not in pred_data:
        raise ValueError("Missing test_pred or test_y in prediction data")
    
    test_pred = np.array(pred_data['test_pred'])
    test_y = np.array(pred_data['test_y'])
    
    if len(test_pred) == 0:
        raise ValueError("No valid test predictions found")
    
    # Get train data (if available)
    train_pred = None
    train_y = None
    if 'train_pred' in pred_data and 'train_y' in pred_data:
        train_pred = np.array(pred_data['train_pred'])
        train_y = np.array(pred_data['train_y'])
    
    # Get SDs if already computed
    train_y_std = pred_data.get('train_y_std')
    test_y_std = pred_data.get('test_y_std')
    
    # Compute SDs if not provided
    if train_y_std is None and train_y is not None:
        if train_y.ndim == 1:
            train_y_std = float(np.std(train_y))
        else:
            train_y_std = float(np.mean(np.std(train_y, axis=0)))
    
    if test_y_std is None:
        if test_y.ndim == 1:
            test_y_std = float(np.std(test_y))
        else:
            test_y_std = float(np.mean(np.std(test_y, axis=0)))
    
    def compute_metrics_for_set(pred, y, set_name):
        """Helper function to compute metrics for a dataset."""
        if pred is None or y is None or len(pred) == 0:
            return None
        
        accuracy = None
        if pred.ndim == 2:
            # Multi-output (timeseries)
            if _is_timeseries_task(task):
                # Compute per-timepoint metrics instead of averaged
                vec_dim = 3 + len(get_genes_for_task('timeseries_allgenes'))
                num_timepoints = pred.shape[1] // vec_dim
                
                # Reshape to (n_samples, n_timepoints, vec_dim)
                pred_reshaped = pred.reshape(len(pred), num_timepoints, vec_dim)
                y_reshaped = y.reshape(len(y), num_timepoints, vec_dim)
                
                # Compute MSE, RMSE, MAE per timepoint
                mse_per_tp = []
                rmse_per_tp = []
                mae_per_tp = []
                for t in range(num_timepoints):
                    mse_t = mean_squared_error(y_reshaped[:, t, :], pred_reshaped[:, t, :])
                    mae_t = mean_absolute_error(y_reshaped[:, t, :], pred_reshaped[:, t, :])
                    mse_per_tp.append(float(mse_t))
                    rmse_per_tp.append(float(np.sqrt(mse_t)))
                    mae_per_tp.append(float(mae_t))
                
                return {
                    'mse_per_timepoint': mse_per_tp,
                    'rmse_per_timepoint': rmse_per_tp,
                    'mae_per_timepoint': mae_per_tp,
                    'mse': None,  # Deprecated - use per_timepoint instead
                    'mae': None,  # Deprecated - use per_timepoint instead
                    'rmse': None,  # Deprecated - use per_timepoint instead
                    'accuracy': accuracy,
                }
            else:
                # Other multi-output tasks (use averaged metrics)
                mse = mean_squared_error(y, pred, multioutput='uniform_average')
                mae = mean_absolute_error(y, pred, multioutput='uniform_average')
                return {
                    'mse': float(mse),
                    'mae': float(mae),
                    'rmse': float(np.sqrt(mse)),
                    'accuracy': accuracy,
                }
        else:
            # Single output (division_time)
            mse = mean_squared_error(y, pred)
            mae = mean_absolute_error(y, pred)
            if task == 'division_time_allgenes':
                accuracy = float(np.mean(pred == y))
            
            return {
                'mse': float(mse),
                'mae': float(mae),
                'rmse': float(np.sqrt(mse)),
                'accuracy': accuracy,
            }
    
    # Compute metrics for train and test
    train_metrics = compute_metrics_for_set(train_pred, train_y, 'train')
    test_metrics = compute_metrics_for_set(test_pred, test_y, 'test')
    
    # Build result dictionary
    result = {}
    if train_metrics:
        if _is_timeseries_task(task):
            # Per-timepoint metrics
            result.update({
                "train_mse_per_timepoint": train_metrics.get('mse_per_timepoint', []),
                "train_rmse_per_timepoint": train_metrics.get('rmse_per_timepoint', []),
                "train_mae_per_timepoint": train_metrics.get('mae_per_timepoint', []),
            })
        else:
            # Averaged metrics for other tasks
            result.update({
                "train_mse": train_metrics.get('mse'),
                "train_mae": train_metrics.get('mae'),
                "train_rmse": train_metrics.get('rmse'),
            })
        if (task == 'division_time_allgenes' or task in DIVISION_TIME_IMAGE_TASKS) and train_metrics.get('accuracy') is not None:
            result["train_accuracy"] = train_metrics['accuracy']
    
    if test_metrics:
        if _is_timeseries_task(task):
            # Per-timepoint metrics
            result.update({
                "test_mse_per_timepoint": test_metrics.get('mse_per_timepoint', []),
                "test_rmse_per_timepoint": test_metrics.get('rmse_per_timepoint', []),
                "test_mae_per_timepoint": test_metrics.get('mae_per_timepoint', []),
            })
        else:
            # Averaged metrics for other tasks
            result.update({
                "test_mse": test_metrics.get('mse'),
                "test_mae": test_metrics.get('mae'),
                "test_rmse": test_metrics.get('rmse'),
            })
        if (task == 'division_time_allgenes' or task in DIVISION_TIME_IMAGE_TASKS) and test_metrics.get('accuracy') is not None:
            result["test_accuracy"] = test_metrics['accuracy']
    
    # Add SD columns
    if train_y_std is not None:
        result["train_y_std"] = train_y_std
    if test_y_std is not None:
        result["test_y_std"] = test_y_std
    
    return result


def load_predictions_from_task_folders(results_dir: str = "baseline_results") -> Dict[str, Any]:
    """Load all prediction files from task_name folders and compute metrics.
    Aggregates results across multiple seeds (runs) by computing mean ± std.
    
    Returns:
        Dictionary with aggregated metrics (mean ± std across runs), organized like the old all_results format
    """
    all_results = {}
    
    # Scan all subdirs that contain prediction JSON files
    if not os.path.exists(results_dir) or not os.path.isdir(results_dir):
        return all_results
    for task_folder in sorted(os.listdir(results_dir)):
        task_dir = os.path.join(results_dir, task_folder)
        if not os.path.isdir(task_dir):
            continue
        
        # Group files by configuration (without seed suffix)
        # Format: {predictor_type}_{task}_seed{seed}_{split}.json
        config_groups = {}  # key: (task, predictor_type, pooling), value: list of (seed, train_file, test_file)
        
        for filename in sorted(os.listdir(task_dir)):
            if not filename.endswith('.json'):
                continue
            
            # Determine split first
            if filename.endswith('_train.json'):
                split = 'train'
            elif filename.endswith('_test.json'):
                split = 'test'
            else:
                continue
            
            # Parse filename: {predictor_type}_{task}_seed{seed}.json
            # e.g., linear_timeseries_seed42_test.json or linear_cellfate_allgenes_seed42_test.json
            filepath = os.path.join(task_dir, filename)
            
            # Load file first to get metadata (more reliable than parsing filename)
            try:
                with open(filepath, 'r') as f:
                    file_data = json.load(f)
                task = file_data.get('task')
                predictor_type = file_data.get('predictor_type')
                pooling = file_data.get('pooling', 'mean')
                cache_key = file_data.get('cache_key', task)
                
                # Try to get seed from file, otherwise parse from filename
                seed = file_data.get('seed')
                if seed is None:
                    # Parse seed from filename: {predictor_type}_{cache_key}_seed{seed}_{split}.json
                    seed_match = re.search(r'_seed(\d+)_', filename)
                    if seed_match:
                        seed = int(seed_match.group(1))
                    else:
                        seed = 42  # Default to 42 for legacy files
            except Exception as e:
                print(f"  Warning: Could not load {filename}: {e}")
                continue
            
            if not task or not predictor_type:
                continue
            
            config_key = (task, predictor_type, pooling, cache_key)
            if config_key not in config_groups:
                config_groups[config_key] = {}
            
            if seed not in config_groups[config_key]:
                config_groups[config_key][seed] = {}
            
            config_groups[config_key][seed][split] = filepath
        
        # Process each configuration group (aggregate across seeds)
        if len(config_groups) == 0:
            continue
            
        for (task, predictor_type, pooling, cache_key), seed_files in config_groups.items():
            # Collect metrics from all seeds
            all_seed_metrics = []
            
            for seed, files in sorted(seed_files.items()):
                if 'test' not in files:
                    continue
                
                # Load test file
                try:
                    with open(files['test'], 'r') as f:
                        test_data = json.load(f)
                except json.JSONDecodeError as e:
                    print(f"  Warning: Invalid JSON in test file (skipping seed {seed}): {files['test']}")
                    print(f"    Error: {e}")
                    continue
                
                # Load train file if available
                train_data = None
                if 'train' in files:
                    try:
                        with open(files['train'], 'r') as f:
                            train_data = json.load(f)
                    except json.JSONDecodeError as e:
                        print(f"  Warning: Invalid JSON in train file (using test only for seed {seed}): {files['train']}")
                        print(f"    Error: {e}")
                        train_data = None
                
                # Merge train and test data
                merged_data = test_data.copy()
                task_type = merged_data.get('task_type')
                
                if not task_type:
                    continue
                
                # Merge train data if available
                if train_data:
                    if task_type == 'classification':
                        merged_data['train_pred_indices'] = train_data.get('train_pred_indices', [])
                        merged_data['train_pred_strings'] = train_data.get('train_pred_strings', [])
                        merged_data['train_y_indices'] = train_data.get('train_y_indices', [])
                        merged_data['train_outputs'] = train_data.get('train_outputs', [])
                        merged_data['train_proba'] = train_data.get('train_proba')
                        if 'classes' not in merged_data:
                            merged_data['classes'] = train_data.get('classes', [])
                    elif task_type == 'regression':
                        merged_data['train_pred'] = train_data.get('train_pred', [])
                        merged_data['train_y'] = train_data.get('train_y', [])
                        merged_data['train_y_std'] = train_data.get('train_y_std')
                        merged_data['train_y_std_per_feature'] = train_data.get('train_y_std_per_feature')
                        if 'test_y_std_per_feature' not in merged_data:
                            merged_data['test_y_std_per_feature'] = test_data.get('test_y_std_per_feature')
                
                # Compute metrics for this seed
                try:
                    if task_type == 'classification':
                        metrics = compute_classification_metrics(merged_data, task=task, seed=seed)
                        metrics['classes'] = merged_data.get('classes', [])
                        metrics['num_classes'] = len(metrics['classes'])
                        metrics['task_type'] = task_type  # Add task_type to metrics
                    elif task_type == 'regression':
                        metrics = compute_regression_metrics(merged_data, task)
                        metrics['task_type'] = task_type  # Add task_type to metrics
                        if 'individual_errors' in test_data:
                            metrics['individual_errors'] = test_data['individual_errors']
                        if 'train_y_std_per_feature' in merged_data and 'test_y_std_per_feature' in merged_data:
                            metrics['train_y_std_per_feature'] = merged_data['train_y_std_per_feature']
                            metrics['test_y_std_per_feature'] = merged_data['test_y_std_per_feature']
                    
                    metrics['seed'] = seed
                    all_seed_metrics.append(metrics)
                except Exception as e:
                    print(f"  Warning: Could not compute metrics for {task}/{predictor_type} seed {seed}: {e}")
                    continue

            # Aggregate metrics across seeds (mean ± std)
            if len(all_seed_metrics) == 0:
                continue
            # Reported values are meant to average 5 seeds; make any shortfall impossible to miss.
            seeds_used = [m['seed'] for m in all_seed_metrics]
            if len(seeds_used) < EXPECTED_N_SEEDS:
                print(f"  WARNING: {task}/{predictor_type} ({pooling}) averages only {len(seeds_used)} seed(s) "
                      f"{seeds_used} (expected {EXPECTED_N_SEEDS}); check for missing or failed seeds.")
            
            # Get task_type from first seed's metrics
            task_type = all_seed_metrics[0].get('task_type') if all_seed_metrics else None
            if not task_type:
                continue
            
            # Aggregate classification metrics
            if task_type == 'classification':
                aggregated = {
                    "task": task,
                    "cache_key": cache_key,
                    "pooling": pooling,
                    "task_type": task_type,
                    "predictor_type": predictor_type,
                    "num_classes": all_seed_metrics[0].get('num_classes', 0),
                    "classes": all_seed_metrics[0].get('classes', []),
                }
                
                # Aggregate numeric metrics
                metric_keys = ['train_accuracy', 'test_accuracy', 'train_accuracy_macro', 'test_accuracy_macro',
                            'train_f1_macro', 'test_f1_macro', 'train_f1_weighted', 'test_f1_weighted', 
                            'train_auroc_macro', 'test_auroc_macro', 'train_auroc_weighted', 'test_auroc_weighted']
                for key in metric_keys:
                    values = [m.get(key) for m in all_seed_metrics if m.get(key) is not None]
                    if values:
                        aggregated[key] = float(np.mean(values))
                        aggregated[f'{key}_std'] = float(np.std(values))
                    
                # Aggregate per-class metrics across seeds
                if 'per_class_metrics' in all_seed_metrics[0]:
                    # Get all class names (should be consistent across seeds)
                    all_classes = set()
                    for seed_metrics in all_seed_metrics:
                        if 'per_class_metrics' in seed_metrics:
                            all_classes.update(seed_metrics['per_class_metrics'].keys())
                    
                    aggregated_per_class = {}
                    aggregated_train_per_class = {}
                    
                    for class_name in sorted(all_classes):
                        # Aggregate per-class accuracy and F1 across seeds
                        class_accs = []
                        class_f1s = []
                        class_aurocs = []
                        train_class_accs = []
                        train_class_f1s = []
                        train_class_aurocs = []
                        test_sample_count = None
                        train_sample_count = None
                        
                        for seed_metrics in all_seed_metrics:
                            if 'per_class_metrics' in seed_metrics and class_name in seed_metrics['per_class_metrics']:
                                class_metrics = seed_metrics['per_class_metrics'][class_name]
                                if class_metrics.get('accuracy') is not None:
                                    class_accs.append(class_metrics['accuracy'])
                                if class_metrics.get('f1') is not None:
                                    class_f1s.append(class_metrics['f1'])
                                if class_metrics.get('auroc') is not None:
                                    class_aurocs.append(class_metrics['auroc'])
                                if test_sample_count is None:
                                    test_sample_count = class_metrics.get('sample_count', 0)
                            
                            if 'train_per_class_metrics' in seed_metrics and class_name in seed_metrics['train_per_class_metrics']:
                                train_class_metrics = seed_metrics['train_per_class_metrics'][class_name]
                                if train_class_metrics.get('accuracy') is not None:
                                    train_class_accs.append(train_class_metrics['accuracy'])
                                if train_class_metrics.get('f1') is not None:
                                    train_class_f1s.append(train_class_metrics['f1'])
                                if train_class_metrics.get('auroc') is not None:
                                    train_class_aurocs.append(train_class_metrics['auroc'])
                                if train_sample_count is None:
                                    train_sample_count = train_class_metrics.get('sample_count', 0)
                        
                        aggregated_per_class[class_name] = {
                            'sample_count': test_sample_count or 0,
                            'accuracy': float(np.mean(class_accs)) if class_accs else None,
                            'f1': float(np.mean(class_f1s)) if class_f1s else None,
                            'auroc': float(np.mean(class_aurocs)) if class_aurocs else None,
                        }
                        
                        if train_class_accs or train_class_f1s or train_class_aurocs:
                            aggregated_train_per_class[class_name] = {
                                'sample_count': train_sample_count or 0,
                                'accuracy': float(np.mean(train_class_accs)) if train_class_accs else None,
                                'f1': float(np.mean(train_class_f1s)) if train_class_f1s else None,
                                'auroc': float(np.mean(train_class_aurocs)) if train_class_aurocs else None,
                            }
                    
                    aggregated['per_class_metrics'] = aggregated_per_class
                    if aggregated_train_per_class:
                        aggregated['train_per_class_metrics'] = aggregated_train_per_class
                
                # Aggregate phase accuracy (use first seed's phase accuracy since it's data-dependent)
                if 'phase_accuracy' in all_seed_metrics[0]:
                    aggregated['phase_accuracy'] = all_seed_metrics[0]['phase_accuracy']
                
            # Aggregate regression metrics
            elif task_type == 'regression':
                aggregated = {
                    "task": task,
                    "cache_key": cache_key,
                    "pooling": pooling,
                    "task_type": task_type,
                    "predictor_type": predictor_type,
                }
                
                # Handle per-timepoint metrics for timeseries variants
                if _is_timeseries_task(task):
                    # Aggregate per-timepoint metrics
                    per_tp_keys = ['train_mse_per_timepoint', 'test_mse_per_timepoint',
                                 'train_rmse_per_timepoint', 'test_rmse_per_timepoint',
                                 'train_mae_per_timepoint', 'test_mae_per_timepoint']
                    
                    for key in per_tp_keys:
                        # Get all per-timepoint arrays from all seeds
                        all_arrays = [m.get(key) for m in all_seed_metrics if m.get(key) is not None]
                        if all_arrays:
                            # Ensure all arrays have same length
                            n_timepoints = len(all_arrays[0])
                            if all(len(arr) == n_timepoints for arr in all_arrays):
                                # Aggregate per timepoint: mean and std across seeds
                                mean_per_tp = [float(np.mean([arr[t] for arr in all_arrays])) for t in range(n_timepoints)]
                                std_per_tp = [float(np.std([arr[t] for arr in all_arrays])) for t in range(n_timepoints)]
                                aggregated[key] = mean_per_tp
                                aggregated[f'{key}_std'] = std_per_tp
                    
                    # Also aggregate standard metrics (for backward compatibility, but won't be shown)
                    metric_keys = ['train_y_std', 'test_y_std']
                    for key in metric_keys:
                        values = [m.get(key) for m in all_seed_metrics if m.get(key) is not None]
                        if values:
                            aggregated[key] = float(np.mean(values))
                else:
                    # Aggregate numeric metrics for other regression tasks
                    metric_keys = ['train_mse', 'test_mse', 'train_rmse', 'test_rmse',
                                'train_mae', 'test_mae', 'train_accuracy', 'test_accuracy',
                                'train_y_std', 'test_y_std']
                    for key in metric_keys:
                        values = [m.get(key) for m in all_seed_metrics if m.get(key) is not None]
                        if values:
                            aggregated[key] = float(np.mean(values))
                            aggregated[f'{key}_std'] = float(np.std(values))
                
                # Keep per-feature SDs and individual errors from first seed (they're data-dependent, not model-dependent)
                if 'train_y_std_per_feature' in all_seed_metrics[0]:
                    aggregated['train_y_std_per_feature'] = all_seed_metrics[0]['train_y_std_per_feature']
                if 'test_y_std_per_feature' in all_seed_metrics[0]:
                    aggregated['test_y_std_per_feature'] = all_seed_metrics[0]['test_y_std_per_feature']
                if 'individual_errors' in all_seed_metrics[0]:
                    # Aggregate individual errors across seeds
                    all_errors = {}
                    for seed_metrics in all_seed_metrics:
                        if 'individual_errors' in seed_metrics:
                            for feat_name, feat_errors in seed_metrics['individual_errors'].items():
                                if feat_name not in all_errors:
                                    all_errors[feat_name] = {'train': [], 'test': []}
                                if 'train' in feat_errors:
                                    all_errors[feat_name]['train'].extend(feat_errors['train'])
                                if 'test' in feat_errors:
                                    all_errors[feat_name]['test'].extend(feat_errors['test'])
                    
                    # Compute mean errors
                    aggregated_errors = {}
                    for feat_name, errors in all_errors.items():
                        aggregated_errors[feat_name] = {}
                        if errors['train']:
                            train_rmse = np.sqrt(np.mean(np.array(errors['train'])**2))
                            train_mae = np.mean(np.array(errors['train']))
                            aggregated_errors[feat_name]['train'] = {'rmse': float(train_rmse), 'mae': float(train_mae)}
                        if errors['test']:
                            test_rmse = np.sqrt(np.mean(np.array(errors['test'])**2))
                            test_mae = np.mean(np.array(errors['test']))
                            aggregated_errors[feat_name]['test'] = {'rmse': float(test_rmse), 'mae': float(test_mae)}
                    aggregated['individual_errors'] = aggregated_errors
            
            if task == 'cellfate_allgenes' and not (cache_key or '').endswith('_no_embeddings'):
                result_key = f'{pooling}_{task}_all_{predictor_type}'
            else:
                result_key = f'{pooling}_{cache_key}_{predictor_type}'
            
            aggregated['n_runs'] = len(all_seed_metrics)
            all_results[result_key] = aggregated
        
    return all_results


def _build_task_data(all_results: Dict[str, Any]) -> Dict[str, Any]:
    """Build nested task data used by summary generation."""
    task_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for _, result in all_results.items():
        # Use fields from the aggregated result (from prediction JSON: task, cache_key, pooling, predictor_type)
        task_type = result.get('task_type', '')
        predictor_type = result.get('predictor_type', '')
        pooling = result.get('pooling', 'mean')
        if pooling not in ('mean', 'max', 'last'):
            pooling = 'mean'

        cache_key = result.get('cache_key', '')
        if cache_key.endswith('_no_embeddings'):
            task = cache_key
        else:
            task = result.get('task')
        
        # Store metrics (including std values) - keep values as 0-1, multiply by 100 only when formatting
        if task_type == 'classification':
            task_data[task][pooling][predictor_type] = {
                'task_type': 'classification',
                'train_accuracy': result.get('train_accuracy', 0) if result.get('train_accuracy') is not None else None,
                'train_accuracy_std': result.get('train_accuracy_std', 0) if result.get('train_accuracy_std') is not None else None,
                'train_accuracy_macro': result.get('train_accuracy_macro', None),  # Macro-averaged accuracy
                'train_accuracy_macro_std': result.get('train_accuracy_macro_std', None),
                'train_f1_macro': result.get('train_f1_macro', 0) if result.get('train_f1_macro') is not None else None,
                'train_f1_macro_std': result.get('train_f1_macro_std', 0) if result.get('train_f1_macro_std') is not None else None,
                'train_f1_weighted': result.get('train_f1_weighted', 0) if result.get('train_f1_weighted') is not None else None,
                'train_f1_weighted_std': result.get('train_f1_weighted_std', 0) if result.get('train_f1_weighted_std') is not None else None,
                'train_auroc_macro': result.get('train_auroc_macro', None),
                'train_auroc_macro_std': result.get('train_auroc_macro_std', None),
                'train_auroc_weighted': result.get('train_auroc_weighted', None),
                'train_auroc_weighted_std': result.get('train_auroc_weighted_std', None),
                'train_per_class_metrics': result.get('train_per_class_metrics', {}),
                'test_accuracy': result.get('test_accuracy', 0),
                'test_accuracy_std': result.get('test_accuracy_std', 0) if result.get('test_accuracy_std') is not None else None,
                'test_accuracy_macro': result.get('test_accuracy_macro', None),  # Macro-averaged accuracy
                'test_accuracy_macro_std': result.get('test_accuracy_macro_std', None),
                'test_f1_macro': result.get('test_f1_macro', 0),
                'test_f1_macro_std': result.get('test_f1_macro_std', 0) if result.get('test_f1_macro_std') is not None else None,
                'test_f1_weighted': result.get('test_f1_weighted', 0),
                'test_f1_weighted_std': result.get('test_f1_weighted_std', 0) if result.get('test_f1_weighted_std') is not None else None,
                'test_auroc_macro': result.get('test_auroc_macro', None),
                'test_auroc_macro_std': result.get('test_auroc_macro_std', None),
                'test_auroc_weighted': result.get('test_auroc_weighted', None),
                'test_auroc_weighted_std': result.get('test_auroc_weighted_std', None),
                'per_class_metrics': result.get('per_class_metrics', {}),
                'phase_accuracy': result.get('phase_accuracy', {}),
            }
        elif task_type == 'regression':
            test_mse = result.get('test_mse', 0)
            train_mse = result.get('train_mse', 0)
            # Across seeds: prefer mean(RMSE) and std(RMSE) from aggregation (matches timeseries);
            # fall back to sqrt(mean MSE) if RMSE not present (legacy).
            _tr = result.get('train_rmse')
            _tsr = result.get('test_rmse')
            train_rmse_scalar = float(_tr) if _tr is not None else (
                float(np.sqrt(train_mse)) if train_mse is not None and train_mse >= 0 else 0.0
            )
            test_rmse_scalar = float(_tsr) if _tsr is not None else (
                float(np.sqrt(test_mse)) if test_mse is not None and test_mse >= 0 else 0.0
            )
            task_data[task][pooling][predictor_type] = {
                'task_type': 'regression',
                'train_mse': train_mse,
                'train_mse_std': result.get('train_mse_std', 0) if result.get('train_mse_std') is not None else None,
                'train_rmse': train_rmse_scalar,
                'train_rmse_std': result.get('train_rmse_std', 0) if result.get('train_rmse_std') is not None else None,
                'train_mae': result.get('train_mae', 0),
                'train_mae_std': result.get('train_mae_std', 0) if result.get('train_mae_std') is not None else None,
                'train_accuracy': result.get('train_accuracy'),
                'train_accuracy_std': result.get('train_accuracy_std'),
                'train_y_std': result.get('train_y_std'),
                'test_mse': test_mse,
                'test_mse_std': result.get('test_mse_std', 0) if result.get('test_mse_std') is not None else None,
                'test_rmse': test_rmse_scalar,
                'test_rmse_std': result.get('test_rmse_std', 0) if result.get('test_rmse_std') is not None else None,
                'test_mae': result.get('test_mae', 0),
                'test_mae_std': result.get('test_mae_std', 0) if result.get('test_mae_std') is not None else None,
                'test_accuracy': result.get('test_accuracy'),
                'test_accuracy_std': result.get('test_accuracy_std'),
                'test_y_std': result.get('test_y_std'),
                'train_y_std_per_feature': result.get('train_y_std_per_feature'),  # For timeseries per-feature SDs
                'test_y_std_per_feature': result.get('test_y_std_per_feature'),  # For timeseries per-feature SDs
                'individual_errors': result.get('individual_errors'),  # For timeseries feature-wise errors
                # Per-timepoint metrics for timeseries variants
                'train_mse_per_timepoint': result.get('train_mse_per_timepoint'),
                'train_mse_per_timepoint_std': result.get('train_mse_per_timepoint_std'),
                'train_rmse_per_timepoint': result.get('train_rmse_per_timepoint'),
                'train_rmse_per_timepoint_std': result.get('train_rmse_per_timepoint_std'),
                'train_mae_per_timepoint': result.get('train_mae_per_timepoint'),
                'train_mae_per_timepoint_std': result.get('train_mae_per_timepoint_std'),
                'test_mse_per_timepoint': result.get('test_mse_per_timepoint'),
                'test_mse_per_timepoint_std': result.get('test_mse_per_timepoint_std'),
                'test_rmse_per_timepoint': result.get('test_rmse_per_timepoint'),
                'test_rmse_per_timepoint_std': result.get('test_rmse_per_timepoint_std'),
                'test_mae_per_timepoint': result.get('test_mae_per_timepoint'),
                'test_mae_per_timepoint_std': result.get('test_mae_per_timepoint_std'),
            }
    return task_data


def _build_summary_lines_from_task_data(task_data: Dict[str, Any], task_filter: Optional[List[str]] = None) -> List[str]:
    """Build summary text lines. Optionally restrict to specific task names."""
    selected_task_names = None
    if task_filter:
        selected_task_names = {t.lower() for t in task_filter}

    # Build summary text
    lines = []
    lines.append("="*80)
    lines.append("EMBEDDINGS SUMMARY")
    lines.append("="*80)
    lines.append("")

    # Process each task in order: cellfate (all), division_time (all), timeseries (all).
    cellfate_tasks = sorted([t for t in task_data.keys() if t.startswith('cellfate')])
    division_tasks = sorted([t for t in task_data.keys() if t.startswith('division_time')])
    timeseries_tasks = sorted([t for t in task_data.keys() if t.startswith('timeseries')])
    tasks_to_output = cellfate_tasks + division_tasks + timeseries_tasks
    if selected_task_names is not None:
        tasks_to_output = [t for t in tasks_to_output if t.lower() in selected_task_names]
    for task_name in tasks_to_output:
        if task_name not in task_data:
            continue
        
        lines.append(f"\n{'='*80}")
        lines.append(f"TASK: {task_name.upper()}")
        lines.append(f"{'='*80}")
        
        task_results = task_data[task_name]
        
        for pooling in sorted(task_results.keys()):
            lines.append(f"\n### Pooling: {pooling.upper()} ###")
            pooling_results = task_results[pooling]
            
            if task_name.startswith('cellfate'):
                # Macro-averaged metrics (classification: cellfate and cellfate_image variants) (Accuracy, F1, AUROC combined)
                lines.append(f"\n{'Macro-Averaged Metrics (Equal Weight per Class):'}")
                header_macro = f"{'Model':<12} | {'Train-Acc':<12} | {'Test-Acc':<12} | {'Train-F1':<12} | {'Test-F1':<12} | {'Train-AUROC':<14} | {'Test-AUROC':<14}"
                lines.append(header_macro)
                lines.append("-" * len(header_macro))
                for model_key, metrics in sorted(pooling_results.items()):
                    if metrics.get('task_type') != 'classification':
                        continue
                    train_acc_macro = metrics.get('train_accuracy_macro')
                    train_acc_macro_std = metrics.get('train_accuracy_macro_std')
                    test_acc_macro = metrics.get('test_accuracy_macro')
                    test_acc_macro_std = metrics.get('test_accuracy_macro_std')
                    train_f1 = metrics.get('train_f1_macro', 0) if metrics.get('train_f1_macro') is not None else 0
                    train_f1_std = metrics.get('train_f1_macro_std', 0) if metrics.get('train_f1_macro_std') is not None else 0
                    test_f1 = metrics.get('test_f1_macro', 0)
                    test_f1_std = metrics.get('test_f1_macro_std', 0) if metrics.get('test_f1_macro_std') is not None else 0
                    train_auroc = metrics.get('train_auroc_macro')
                    train_auroc_std = metrics.get('train_auroc_macro_std')
                    test_auroc = metrics.get('test_auroc_macro')
                    test_auroc_std = metrics.get('test_auroc_macro_std')
                    
                    train_acc_macro_str = f"{train_acc_macro*100:>5.2f}±{train_acc_macro_std*100:>4.2f}%" if train_acc_macro is not None and train_acc_macro_std is not None and train_acc_macro_std > 0 else (f"{train_acc_macro*100:>7.2f}%" if train_acc_macro is not None else "N/A".rjust(12))
                    test_acc_macro_str = f"{test_acc_macro*100:>5.2f}±{test_acc_macro_std*100:>4.2f}%" if test_acc_macro is not None and test_acc_macro_std is not None and test_acc_macro_std > 0 else (f"{test_acc_macro*100:>7.2f}%" if test_acc_macro is not None else "N/A".rjust(12))
                    train_f1_str = f"{train_f1*100:>5.2f}±{train_f1_std*100:>4.2f}%" if train_f1_std > 0 else f"{train_f1*100:>7.2f}%"
                    test_f1_str = f"{test_f1*100:>5.2f}±{test_f1_std*100:>4.2f}%" if test_f1_std > 0 else f"{test_f1*100:>7.2f}%"
                    train_auroc_str = f"{train_auroc*100:>5.2f}±{train_auroc_std*100:>4.2f}%" if train_auroc is not None and train_auroc_std is not None and train_auroc_std > 0 and not np.isnan(train_auroc) else (f"{train_auroc*100:>9.2f}%" if train_auroc is not None and not np.isnan(train_auroc) else "N/A".rjust(14))
                    test_auroc_str = f"{test_auroc*100:>5.2f}±{test_auroc_std*100:>4.2f}%" if test_auroc is not None and test_auroc_std is not None and test_auroc_std > 0 and not np.isnan(test_auroc) else (f"{test_auroc*100:>9.2f}%" if test_auroc is not None and not np.isnan(test_auroc) else "N/A".rjust(14))
                    lines.append(f"{model_key:<12} | {train_acc_macro_str:<12} | {test_acc_macro_str:<12} | {train_f1_str:<12} | {test_f1_str:<12} | {train_auroc_str:<14} | {test_auroc_str:<14}")
                
                # Weighted-averaged metrics (Accuracy, F1, AUROC combined)
                lines.append(f"\n{'Weighted-Averaged Metrics (Weighted by Sample Count):'}")
                header_weighted = f"{'Model':<12} | {'Train-Acc':<12} | {'Test-Acc':<12} | {'Train-F1':<12} | {'Test-F1':<12} | {'Train-AUROC':<14} | {'Test-AUROC':<14}"
                lines.append(header_weighted)
                lines.append("-" * len(header_weighted))
                for model_key, metrics in sorted(pooling_results.items()):
                    if metrics.get('task_type') != 'classification':
                        continue
                    train_acc = metrics.get('train_accuracy', 0) if metrics.get('train_accuracy') is not None else 0
                    train_acc_std = metrics.get('train_accuracy_std', 0) if metrics.get('train_accuracy_std') is not None else 0
                    test_acc = metrics.get('test_accuracy', 0)
                    test_acc_std = metrics.get('test_accuracy_std', 0) if metrics.get('test_accuracy_std') is not None else 0
                    train_f1_w = metrics.get('train_f1_weighted', 0) if metrics.get('train_f1_weighted') is not None else 0
                    train_f1_w_std = metrics.get('train_f1_weighted_std', 0) if metrics.get('train_f1_weighted_std') is not None else 0
                    test_f1_w = metrics.get('test_f1_weighted', 0)
                    test_f1_w_std = metrics.get('test_f1_weighted_std', 0) if metrics.get('test_f1_weighted_std') is not None else 0
                    train_auroc_w = metrics.get('train_auroc_weighted')
                    train_auroc_w_std = metrics.get('train_auroc_weighted_std')
                    test_auroc_w = metrics.get('test_auroc_weighted')
                    test_auroc_w_std = metrics.get('test_auroc_weighted_std')
                    
                    train_acc_str = f"{train_acc*100:>5.2f}±{train_acc_std*100:>4.2f}%" if train_acc_std > 0 else f"{train_acc*100:>7.2f}%"
                    test_acc_str = f"{test_acc*100:>5.2f}±{test_acc_std*100:>4.2f}%" if test_acc_std > 0 else f"{test_acc*100:>7.2f}%"
                    train_f1_w_str = f"{train_f1_w*100:>5.2f}±{train_f1_w_std*100:>4.2f}%" if train_f1_w_std > 0 else f"{train_f1_w*100:>7.2f}%"
                    test_f1_w_str = f"{test_f1_w*100:>5.2f}±{test_f1_w_std*100:>4.2f}%" if test_f1_w_std > 0 else f"{test_f1_w*100:>7.2f}%"
                    train_auroc_w_str = f"{train_auroc_w*100:>5.2f}±{train_auroc_w_std*100:>4.2f}%" if train_auroc_w is not None and train_auroc_w_std is not None and train_auroc_w_std > 0 and not np.isnan(train_auroc_w) else (f"{train_auroc_w*100:>9.2f}%" if train_auroc_w is not None and not np.isnan(train_auroc_w) else "N/A".rjust(14))
                    test_auroc_w_str = f"{test_auroc_w*100:>5.2f}±{test_auroc_w_std*100:>4.2f}%" if test_auroc_w is not None and test_auroc_w_std is not None and test_auroc_w_std > 0 and not np.isnan(test_auroc_w) else (f"{test_auroc_w*100:>9.2f}%" if test_auroc_w is not None and not np.isnan(test_auroc_w) else "N/A".rjust(14))
                    lines.append(f"{model_key:<12} | {train_acc_str:<12} | {test_acc_str:<12} | {train_f1_w_str:<12} | {test_f1_w_str:<12} | {train_auroc_w_str:<14} | {test_auroc_w_str:<14}")
                
                # Per-class metrics table
                lines.append(f"\n{'Per-Class Metrics:'}")
                for model_key, metrics in sorted(pooling_results.items()):
                    if metrics.get('task_type') != 'classification':
                        continue
                    per_class = metrics.get('per_class_metrics', {})
                    train_per_class = metrics.get('train_per_class_metrics', {})
                    if per_class:
                        lines.append(f"\n  {model_key}:")
                        per_class_header = (
                            f"  {'Class':<12} | {'Train-N':<9} | {'Test-N':<8} | {'Train-Acc':<11} | {'Test-Acc':<10} | "
                            f"{'Train-F1':<10} | {'Test-F1':<9} | {'Train-AUROC':<11} | {'Test-AUROC':<10}"
                        )
                        lines.append(per_class_header)
                        lines.append("  " + "-" * (len(per_class_header) - 2))
                        for class_name, class_metrics in per_class.items():
                            train_class_metrics = train_per_class.get(class_name, {})
                            train_sample_count = train_class_metrics.get('sample_count', 0)
                            test_sample_count = class_metrics.get('sample_count', 0)
                            train_acc = train_class_metrics.get('accuracy')
                            test_acc = class_metrics.get('accuracy')
                            train_f1 = train_class_metrics.get('f1')
                            test_f1 = class_metrics.get('f1')
                            train_auroc = train_class_metrics.get('auroc')
                            test_auroc = class_metrics.get('auroc')
                            train_acc_str = f"{train_acc*100:>8.2f}%" if train_acc is not None else "N/A".rjust(11)
                            test_acc_str = f"{test_acc*100:>7.2f}%" if test_acc is not None else "N/A".rjust(10)
                            train_f1_str = f"{train_f1*100:>7.2f}%" if train_f1 is not None else "N/A".rjust(10)
                            test_f1_str = f"{test_f1*100:>6.2f}%" if test_f1 is not None else "N/A".rjust(9)
                            train_auroc_ok = train_auroc is not None and not (isinstance(train_auroc, float) and np.isnan(train_auroc))
                            test_auroc_ok = test_auroc is not None and not (isinstance(test_auroc, float) and np.isnan(test_auroc))
                            train_auroc_str = f"{train_auroc*100:>8.2f}%" if train_auroc_ok else "N/A".rjust(11)
                            test_auroc_str = f"{test_auroc*100:>7.2f}%" if test_auroc_ok else "N/A".rjust(10)
                            lines.append(
                                f"  {class_name:<12} | {train_sample_count:>9} | {test_sample_count:>8} | {train_acc_str} | {test_acc_str} | "
                                f"{train_f1_str} | {test_f1_str} | {train_auroc_str} | {test_auroc_str}"
                            )
                
                # Phase accuracy
                for model_key, metrics in sorted(pooling_results.items()):
                    if metrics.get('task_type') != 'classification':
                        continue
                    phase_acc = metrics.get('phase_accuracy', {})
                    if phase_acc:
                        lines.append(f"\n  {model_key} - Phase Accuracy (by time stage):")
                        lines.append(f"    Phase 1 (Early): {phase_acc.get('phase1', 0.0)*100:.2f}% ({phase_acc.get('phase1_examples', 0)} examples)")
                        lines.append(f"    Phase 2 (Middle): {phase_acc.get('phase2', 0.0)*100:.2f}% ({phase_acc.get('phase2_examples', 0)} examples)")
                        lines.append(f"    Phase 3 (Late): {phase_acc.get('phase3', 0.0)*100:.2f}% ({phase_acc.get('phase3_examples', 0)} examples)")

            elif task_name.startswith('timeseries'):
                # Timeseries (and image variants): Per-timepoint RMSE, MAE, SD
                for model_key, metrics in sorted(pooling_results.items()):
                    lines.append("")
                    
                    # Get per-timepoint metrics
                    train_rmse_per_tp = metrics.get('train_rmse_per_timepoint', [])
                    train_rmse_per_tp_std = metrics.get('train_rmse_per_timepoint_std', [])
                    test_rmse_per_tp = metrics.get('test_rmse_per_timepoint', [])
                    test_rmse_per_tp_std = metrics.get('test_rmse_per_timepoint_std', [])
                    train_mae_per_tp = metrics.get('train_mae_per_timepoint', [])
                    train_mae_per_tp_std = metrics.get('train_mae_per_timepoint_std', [])
                    test_mae_per_tp = metrics.get('test_mae_per_timepoint', [])
                    test_mae_per_tp_std = metrics.get('test_mae_per_timepoint_std', [])
                    
                    if train_rmse_per_tp and test_rmse_per_tp:
                        n_timepoints = len(train_rmse_per_tp)
                        
                        # Per-timepoint header
                        header = f"{'Model':<12} | {'Timepoint':<12} | {'Train-RMSE':<12} | {'Test-RMSE':<12} | {'Train-MAE':<12} | {'Test-MAE':<12}"
                        lines.append(header)
                        lines.append("-" * len(header))
                        
                        # Show metrics for each timepoint
                        for t in range(n_timepoints):
                            tp_label = f"t+{t+1}"
                            train_rmse_val = train_rmse_per_tp[t]
                            train_rmse_std_val = train_rmse_per_tp_std[t] if t < len(train_rmse_per_tp_std) else 0.0
                            test_rmse_val = test_rmse_per_tp[t]
                            test_rmse_std_val = test_rmse_per_tp_std[t] if t < len(test_rmse_per_tp_std) else 0.0
                            train_mae_val = train_mae_per_tp[t]
                            train_mae_std_val = train_mae_per_tp_std[t] if t < len(train_mae_per_tp_std) else 0.0
                            test_mae_val = test_mae_per_tp[t]
                            test_mae_std_val = test_mae_per_tp_std[t] if t < len(test_mae_per_tp_std) else 0.0
                            
                            train_rmse_str = f"{train_rmse_val:>5.4f}±{train_rmse_std_val:>4.4f}" if train_rmse_std_val > 0 else f"{train_rmse_val:>8.4f}"
                            test_rmse_str = f"{test_rmse_val:>5.4f}±{test_rmse_std_val:>4.4f}" if test_rmse_std_val > 0 else f"{test_rmse_val:>8.4f}"
                            train_mae_str = f"{train_mae_val:>5.4f}±{train_mae_std_val:>4.4f}" if train_mae_std_val > 0 else f"{train_mae_val:>8.4f}"
                            test_mae_str = f"{test_mae_val:>5.4f}±{test_mae_std_val:>4.4f}" if test_mae_std_val > 0 else f"{test_mae_val:>8.4f}"
                            
                            model_label = model_key if t == 0 else ""
                            lines.append(f"{model_label:<12} | {tp_label:<12} | {train_rmse_str:<12} | {test_rmse_str:<12} | {train_mae_str:<12} | {test_mae_str:<12}")
                    else:
                        # Fallback if per-timepoint metrics not available
                        lines.append(f"{model_key:<12} | Per-timepoint metrics not available")
                
                # Feature-wise errors for timeseries (show for all variants)
                lines.append(f"\n{'Per-Feature Errors (RMSE/MAE) and SDs:'}")
                has_any_errors = False
                for model_key, metrics in sorted(pooling_results.items()):
                    individual_errors = metrics.get('individual_errors')
                    train_std_per_feat = metrics.get('train_y_std_per_feature', {})
                    test_std_per_feat = metrics.get('test_y_std_per_feature', {})
                    if individual_errors:
                        has_any_errors = True
                        lines.append(f"\n  {model_key}:")
                        feat_header = f"  {'Feature':<18} | {'Train-SD':<11} | {'Test-SD':<10} | {'Train-RMSE':<12} | {'Test-RMSE':<11} | {'Train-MAE':<12} | {'Test-MAE':<11}"
                        lines.append(feat_header)
                        lines.append("  " + "-" * (len(feat_header) - 2))
                        for feature_name in sorted(individual_errors.keys()):
                            feat_errors = individual_errors[feature_name]
                            
                            # Handle aggregated format: {'train': {'rmse': ..., 'mae': ...}, 'test': {'rmse': ..., 'mae': ...}}
                            train_rmse = feat_errors.get('train', {}).get('rmse', 0.0) if isinstance(feat_errors.get('train'), dict) else 0.0
                            train_mae = feat_errors.get('train', {}).get('mae', 0.0) if isinstance(feat_errors.get('train'), dict) else 0.0
                            test_rmse = feat_errors.get('test', {}).get('rmse', 0.0) if isinstance(feat_errors.get('test'), dict) else 0.0
                            test_mae = feat_errors.get('test', {}).get('mae', 0.0) if isinstance(feat_errors.get('test'), dict) else 0.0
                            
                            # Get per-feature SD (handle 'gene_' prefix)
                            std_key = feature_name.replace('gene_', '') if feature_name.startswith('gene_') else feature_name
                            train_sd = train_std_per_feat.get(std_key, None)
                            test_sd = test_std_per_feat.get(std_key, None)
                            train_sd_str = f"{train_sd:>8.4f}" if train_sd is not None else "N/A".rjust(11)
                            test_sd_str = f"{test_sd:>7.4f}" if test_sd is not None else "N/A".rjust(10)
                            
                            lines.append(f"  {feature_name:<18} | {train_sd_str} | {test_sd_str} | {train_rmse:>10.4f} | {test_rmse:>9.4f} | {train_mae:>10.4f} | {test_mae:>9.4f}")
                
                if not has_any_errors:
                    lines.append("  (Per-feature errors not available - computed from embedding pipeline when individual_errors are saved; run full timeseries_allgenes embedding baseline to populate)")
            
            elif task_name.startswith('division_time'):
                # Division time (and image variants): RMSE, MAE, SD
                header = f"{'Model':<12} | {'Train-RMSE':<12} | {'Test-RMSE':<12} | {'Train-MAE':<12} | {'Test-MAE':<12} | {'SD(Train)':<18} | {'SD(Test)':<17}"
                lines.append("")
                lines.append(header)
                lines.append("-" * len(header))
                for model_key, metrics in sorted(pooling_results.items()):
                    train_mse = metrics.get('train_mse', 0)
                    train_mse_std = metrics.get('train_mse_std', 0) if metrics.get('train_mse_std') is not None else 0
                    test_mse = metrics.get('test_mse', 0)
                    test_mse_std = metrics.get('test_mse_std', 0) if metrics.get('test_mse_std') is not None else 0
                    train_mae = metrics.get('train_mae', 0)
                    train_mae_std = metrics.get('train_mae_std', 0) if metrics.get('train_mae_std') is not None else 0
                    test_mae = metrics.get('test_mae', 0)
                    test_mae_std = metrics.get('test_mae_std', 0) if metrics.get('test_mae_std') is not None else 0
                    train_y_std = metrics.get('train_y_std')
                    test_y_std = metrics.get('test_y_std')
                    
                    # Mean ± std of per-seed RMSE (same convention as timeseries per-timepoint table).
                    train_rmse = metrics.get('train_rmse')
                    if train_rmse is None:
                        train_rmse = np.sqrt(train_mse) if train_mse >= 0 else 0.0
                    test_rmse = metrics.get('test_rmse')
                    if test_rmse is None:
                        test_rmse = np.sqrt(test_mse) if test_mse >= 0 else 0.0
                    train_rmse_std = metrics.get('train_rmse_std')
                    if train_rmse_std is None:
                        train_rmse_std = (
                            (train_mse_std / (2 * train_rmse)) if train_rmse > 0 and train_mse_std > 0 else 0.0
                        )
                    test_rmse_std = metrics.get('test_rmse_std')
                    if test_rmse_std is None:
                        test_rmse_std = (
                            (test_mse_std / (2 * test_rmse)) if test_rmse > 0 and test_mse_std > 0 else 0.0
                        )
                    
                    train_rmse_str = f"{train_rmse:>5.4f}±{train_rmse_std:>4.4f}" if train_rmse_std > 0 else f"{train_rmse:>8.4f}"
                    test_rmse_str = f"{test_rmse:>5.4f}±{test_rmse_std:>4.4f}" if test_rmse_std > 0 else f"{test_rmse:>8.4f}"
                    train_mae_str = f"{train_mae:>5.4f}±{train_mae_std:>4.4f}" if train_mae_std > 0 else f"{train_mae:>8.4f}"
                    test_mae_str = f"{test_mae:>5.4f}±{test_mae_std:>4.4f}" if test_mae_std > 0 else f"{test_mae:>8.4f}"
                    
                    # Division time: single SD (format to match header width)
                    train_std_str = f"{train_y_std:>9.4f}" if train_y_std is not None else "N/A".rjust(18)
                    test_std_str = f"{test_y_std:>9.4f}" if test_y_std is not None else "N/A".rjust(17)
                    
                    lines.append(f"{model_key:<12} | {train_rmse_str:<12} | {test_rmse_str:<12} | {train_mae_str:<12} | {test_mae_str:<12} | {train_std_str:<18} | {test_std_str:<17}")
    return lines


def _extract_task_blocks(summary_lines: List[str]) -> Tuple[List[str], List[Tuple[str, List[str]]]]:
    """Split summary lines into header and ordered per-task blocks."""
    task_entries = []
    task_line_indices = []
    for i, line in enumerate(summary_lines):
        if line.startswith("TASK: "):
            task_line_indices.append(i)

    if not task_line_indices:
        return summary_lines, task_entries

    # Block starts at separator line before TASK line when available.
    block_starts = []
    for idx in task_line_indices:
        start = idx - 1 if idx > 0 and set(summary_lines[idx - 1]) == {'='} else idx
        block_starts.append(start)

    header_lines = summary_lines[:block_starts[0]]
    for block_idx, task_idx in enumerate(task_line_indices):
        task_name = summary_lines[task_idx].replace("TASK: ", "").strip().lower()
        start = block_starts[block_idx]
        end = block_starts[block_idx + 1] if block_idx + 1 < len(block_starts) else len(summary_lines)
        task_entries.append((task_name, summary_lines[start:end]))

    return header_lines, task_entries


_SUMMARY_PREDICTOR_ORDER = ("linear", "mlp_small", "xgboost")
_MODEL_PIPE_ROW_RE = re.compile(r"^([a-zA-Z0-9_]+)\s+\|")


def _split_pooling_sections(block_lines: List[str]) -> List[Tuple[str, List[str]]]:
    """Split a TASK block into preamble + ### Pooling: ... ### sections."""
    out: List[Tuple[str, List[str]]] = []
    i = 0
    preamble: List[str] = []
    while i < len(block_lines):
        if block_lines[i].startswith("### Pooling:"):
            break
        preamble.append(block_lines[i])
        i += 1
    if preamble:
        out.append(("__preamble__", preamble))
    while i < len(block_lines):
        if not block_lines[i].startswith("### Pooling:"):
            i += 1
            continue
        m = re.match(r"^### Pooling:\s*(\S+)\s*###\s*$", block_lines[i])
        name = m.group(1).lower() if m else "pool"
        start = i
        i += 1
        while i < len(block_lines) and not block_lines[i].startswith("### Pooling:"):
            i += 1
        out.append((name, block_lines[start:i]))
    return out


def _parse_macro_weighted_rows(lines: List[str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Extract model -> line for Macro- and Weighted-averaged tables in a pooling section."""

    def one_table(anchor: str) -> Dict[str, str]:
        rows: Dict[str, str] = {}
        try:
            i = next(j for j, ln in enumerate(lines) if anchor in ln)
        except StopIteration:
            return rows
        j = i + 1
        while j < len(lines) and "Model" not in lines[j]:
            j += 1
        if j >= len(lines):
            return rows
        j += 1
        while j < len(lines) and lines[j].strip().startswith("-"):
            j += 1
        while j < len(lines) and lines[j].strip():
            m = _MODEL_PIPE_ROW_RE.match(lines[j])
            if m and m.group(1) in _SUMMARY_PREDICTOR_ORDER:
                rows[m.group(1)] = lines[j]
            j += 1
        return rows

    macro = one_table("Macro-Averaged Metrics")
    weighted = one_table("Weighted-Averaged Metrics")
    return macro, weighted


def _parse_embedding_per_class_blocks(lines: List[str]) -> Dict[str, List[str]]:
    blocks: Dict[str, List[str]] = {}
    try:
        pc = next(j for j, ln in enumerate(lines) if ln.strip() == "Per-Class Metrics:")
    except StopIteration:
        return blocks
    i = pc + 1
    while i < len(lines):
        m = re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", lines[i])
        if not m:
            i += 1
            continue
        model = m.group(1)
        block = [lines[i]]
        i += 1
        while i < len(lines):
            if re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", lines[i]):
                break
            block.append(lines[i])
            i += 1
        blocks[model] = block
    return blocks


def _merge_cellfate_like_pool_body(old_body: List[str], new_body: List[str]) -> List[str]:
    macro_o, w_o = _parse_macro_weighted_rows(old_body)
    macro_n, w_n = _parse_macro_weighted_rows(new_body)
    macro = {**macro_o, **macro_n}
    weighted = {**w_o, **w_n}
    pc_o = _parse_embedding_per_class_blocks(old_body)
    pc_n = _parse_embedding_per_class_blocks(new_body)
    per_class = {**pc_o, **pc_n}

    out: List[str] = []
    i = 0
    while i < len(new_body) and "Macro-Averaged Metrics" not in new_body[i]:
        out.append(new_body[i])
        i += 1
    if i < len(new_body) and "Macro-Averaged Metrics" in new_body[i]:
        out.append(new_body[i])
        i += 1
        while i < len(new_body) and "Model" not in new_body[i]:
            out.append(new_body[i])
            i += 1
        if i < len(new_body):
            out.append(new_body[i])
            i += 1
        if i < len(new_body):
            out.append(new_body[i])
            i += 1
        for p in _SUMMARY_PREDICTOR_ORDER:
            if p in macro:
                out.append(macro[p])
        while i < len(new_body) and new_body[i].strip() and _MODEL_PIPE_ROW_RE.match(new_body[i]):
            i += 1
    while i < len(new_body) and new_body[i].strip() == "":
        out.append(new_body[i])
        i += 1
    if i < len(new_body) and "Weighted-Averaged Metrics" in new_body[i]:
        out.append(new_body[i])
        i += 1
        while i < len(new_body) and "Model" not in new_body[i]:
            out.append(new_body[i])
            i += 1
        if i < len(new_body):
            out.append(new_body[i])
            i += 1
        if i < len(new_body):
            out.append(new_body[i])
            i += 1
        for p in _SUMMARY_PREDICTOR_ORDER:
            if p in weighted:
                out.append(weighted[p])
        while i < len(new_body) and new_body[i].strip() and _MODEL_PIPE_ROW_RE.match(new_body[i]):
            i += 1
    while i < len(new_body) and new_body[i].strip() == "":
        out.append(new_body[i])
        i += 1
    if i < len(new_body) and new_body[i].strip() == "Per-Class Metrics:":
        out.append(new_body[i])
        i += 1
        for p in _SUMMARY_PREDICTOR_ORDER:
            if p in per_class:
                out.extend(per_class[p])
        while i < len(new_body):
            if re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", new_body[i]):
                i += 1
                while i < len(new_body) and not re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", new_body[i]):
                    i += 1
                continue
            break
    out.extend(new_body[i:])
    return out


def _parse_division_table_rows(lines: List[str]) -> Dict[str, str]:
    rows: Dict[str, str] = {}
    for i, ln in enumerate(lines):
        if "Train-RMSE" in ln and "SD(Train)" in ln:
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith("-"):
                j += 1
            while j < len(lines) and lines[j].strip():
                m = _MODEL_PIPE_ROW_RE.match(lines[j])
                if m and m.group(1) in _SUMMARY_PREDICTOR_ORDER:
                    rows[m.group(1)] = lines[j]
                j += 1
            return rows
    return rows


def _merge_division_pool_body(old_body: List[str], new_body: List[str]) -> List[str]:
    r_o = _parse_division_table_rows(old_body)
    r_n = _parse_division_table_rows(new_body)
    merged = {**r_o, **r_n}
    out: List[str] = []
    i = 0
    while i < len(new_body) and "Train-RMSE" not in new_body[i]:
        out.append(new_body[i])
        i += 1
    if i >= len(new_body):
        return list(new_body)
    out.append(new_body[i])
    i += 1
    if i < len(new_body):
        out.append(new_body[i])
        i += 1
    for p in _SUMMARY_PREDICTOR_ORDER:
        if p in merged:
            out.append(merged[p])
    while i < len(new_body) and new_body[i].strip() and _MODEL_PIPE_ROW_RE.match(new_body[i]):
        i += 1
    out.extend(new_body[i:])
    return out


def _extract_lines_before_per_feature(lines: List[str]) -> Tuple[List[str], List[str]]:
    try:
        ip = next(i for i, ln in enumerate(lines) if "Per-Feature Errors" in ln)
        return lines[:ip], lines[ip:]
    except StopIteration:
        return lines, []


def _parse_ts_timepoint_chunks(pre_lines: List[str]) -> Dict[str, List[str]]:
    chunks: Dict[str, List[str]] = {}
    for i, ln in enumerate(pre_lines):
        m = re.match(r"^(linear|mlp_small|xgboost)\s+\|\s*t\+", ln)
        if not m:
            continue
        model = m.group(1)
        start = i
        while start > 0 and pre_lines[start - 1].strip() != "":
            start -= 1
        if start > 0 and pre_lines[start - 1].strip() == "":
            start -= 1
        j = i + 1
        while j < len(pre_lines):
            if re.match(r"^(linear|mlp_small|xgboost)\s+\|\s*t\+", pre_lines[j]):
                break
            j += 1
        chunks[model] = pre_lines[start:j]
    return chunks


def _parse_ts_per_feature_blocks(lines: List[str]) -> Dict[str, List[str]]:
    blocks: Dict[str, List[str]] = {}
    try:
        i = next(j for j, ln in enumerate(lines) if "Per-Feature Errors" in ln)
    except StopIteration:
        return blocks
    i += 1
    while i < len(lines):
        raw = lines[i].lstrip("\n")
        m = re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", raw)
        if not m:
            i += 1
            continue
        model = m.group(1)
        block = [lines[i]]
        i += 1
        while i < len(lines):
            raw_n = lines[i].lstrip("\n")
            if re.match(r"^\s+(linear|mlp_small|xgboost):\s*$", raw_n):
                break
            block.append(lines[i])
            i += 1
        blocks[model] = block
    return blocks


def _rebuild_ts_pre_pf(merged_chunks: Dict[str, List[str]]) -> List[str]:
    out: List[str] = []
    first = True
    for m in _SUMMARY_PREDICTOR_ORDER:
        blk = merged_chunks.get(m)
        if not blk:
            continue
        if not first and (not out or out[-1].strip() != ""):
            out.append("")
        out.extend(blk)
        first = False
    return out


def _merge_timeseries_pool_body(old_body: List[str], new_body: List[str]) -> List[str]:
    pre_old, rest_old = _extract_lines_before_per_feature(old_body)
    pre_new, rest_new = _extract_lines_before_per_feature(new_body)
    ch = {**_parse_ts_timepoint_chunks(pre_old), **_parse_ts_timepoint_chunks(pre_new)}
    merged_pre = _rebuild_ts_pre_pf(ch)
    pf_m = {**_parse_ts_per_feature_blocks(old_body), **_parse_ts_per_feature_blocks(new_body)}
    if rest_new:
        ip = next(i for i, ln in enumerate(rest_new) if "Per-Feature Errors" in ln)
        rest = list(rest_new[: ip + 1])
        for m in _SUMMARY_PREDICTOR_ORDER:
            if m in pf_m:
                rest.extend(pf_m[m])
        return merged_pre + rest
    if rest_old:
        ip = next(i for i, ln in enumerate(rest_old) if "Per-Feature Errors" in ln)
        rest = list(rest_old[: ip + 1])
        for m in _SUMMARY_PREDICTOR_ORDER:
            if m in pf_m:
                rest.extend(pf_m[m])
        return merged_pre + rest
    return merged_pre


def _merge_pooling_section_block(old_body: List[str], new_body: List[str]) -> List[str]:
    if not new_body:
        return list(old_body)
    joined = "\n".join(new_body)
    if "Macro-Averaged Metrics" in joined:
        return _merge_cellfate_like_pool_body(old_body, new_body)
    if "SD(Train)" in joined:
        return _merge_division_pool_body(old_body, new_body)
    if "Timepoint" in joined or "Per-Feature Errors" in joined or "t+1" in joined:
        return _merge_timeseries_pool_body(old_body, new_body)
    return list(new_body)


def _merge_embedding_task_block(old_lines: List[str], new_lines: List[str]) -> List[str]:
    """Merge predictor rows in one TASK block; new metrics override old for the same model name."""
    if not old_lines:
        return list(new_lines)
    if not new_lines:
        return list(old_lines)
    old_secs = _split_pooling_sections(old_lines)
    new_secs = _split_pooling_sections(new_lines)
    old_pool_map = {k: v for k, v in old_secs if k != "__preamble__"}
    new_pool_names = {k for k, _ in new_secs if k != "__preamble__"}
    out: List[str] = []
    for name, body in new_secs:
        if name == "__preamble__":
            out.extend(body)
            continue
        old_b = old_pool_map.get(name, [])
        out.extend(_merge_pooling_section_block(old_b, body))
    for name, body in old_secs:
        if name != "__preamble__" and name not in new_pool_names:
            out.extend(body)
    return out


def save_summary_results(all_results: Dict[str, Any], save_dir: str = "baseline_results", train_dir: str = "train",
                         update_tasks: Optional[List[str]] = None):
    """Generate summary text. If update_tasks is set, only update those task sections in-place.

    When comparison_summary.txt already exists, predictor rows (linear / mlp_small / xgboost) are merged:
    newly generated sections overwrite only models present in the new run; others are preserved.
    """

    os.makedirs(save_dir, exist_ok=True)
    task_data = _build_task_data(all_results)
    full_lines = _build_summary_lines_from_task_data(task_data)

    # Save to file
    summary_path = os.path.join(save_dir, "comparison_summary.txt")
    if not update_tasks:
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                existing_lines = f.read().splitlines()
            existing_header, existing_blocks = _extract_task_blocks(existing_lines)
            _, new_blocks = _extract_task_blocks(full_lines)
            new_map = {t: b for t, b in new_blocks}
            existing_names = [t for t, _ in existing_blocks]
            merged_body: List[str] = []
            for t, old_b in existing_blocks:
                if t in new_map:
                    merged_body.extend(_merge_embedding_task_block(old_b, new_map[t]))
                else:
                    merged_body.extend(old_b)
            for t, nb in new_blocks:
                if t not in existing_names:
                    merged_body.extend(nb)
            final_lines = list(existing_header) + merged_body
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("\n".join(final_lines))
            print(f"Saved comprehensive summary (merged with existing): {summary_path}")
        else:
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write("\n".join(full_lines))
            print(f"Saved comprehensive summary: {summary_path}")
        return

    # Partial update mode: replace only selected task sections, keep other blocks unchanged.
    selected_lines = _build_summary_lines_from_task_data(task_data, task_filter=update_tasks)
    _, selected_blocks = _extract_task_blocks(selected_lines)
    selected_block_map = {task_name: block for task_name, block in selected_blocks}

    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            existing_lines = f.read().splitlines()
        existing_header, existing_blocks = _extract_task_blocks(existing_lines)
    else:
        existing_header = full_lines[:6] if len(full_lines) >= 6 else full_lines
        existing_blocks = []

    updated_lines = list(existing_header)
    seen = set()
    for task_name, block in existing_blocks:
        if task_name in selected_block_map:
            # Replace selected task blocks entirely to prevent stale/duplicate sections.
            updated_lines.extend(selected_block_map[task_name])
            seen.add(task_name)
        else:
            updated_lines.extend(block)

    # Append newly selected tasks not present in the existing file.
    for task_name, block in selected_blocks:
        if task_name not in seen and all(task_name != old_name for old_name, _ in existing_blocks):
            updated_lines.extend(block)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(updated_lines))

    print(f"Updated summary sections for tasks {update_tasks}: {summary_path}")


def detect_available_tasks(results_dir: str) -> List[str]:
    """Detect available tasks from the results directory structure (any subdir with .json files)."""
    available_tasks = []
    if not os.path.exists(results_dir) or not os.path.isdir(results_dir):
        return available_tasks
    for name in sorted(os.listdir(results_dir)):
        task_dir = os.path.join(results_dir, name)
        if os.path.isdir(task_dir):
            json_files = [f for f in os.listdir(task_dir) if f.endswith('.json')]
            if json_files:
                available_tasks.append(name)
    return available_tasks


def _load_json_if_valid(path: str) -> Optional[Dict[str, Any]]:
    """Load JSON file and return None when invalid/unreadable."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _choose_valid_json(candidates: List[str], prefer_seed42: bool = True) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """Pick first valid JSON, optionally preferring seed42. Returns (path, data, error_msg)."""
    if not candidates:
        return None, None, "No candidates provided"
    ordered = sorted(candidates)
    if prefer_seed42:
        seed42 = [fp for fp in ordered if '_seed42_' in os.path.basename(fp)]
        ordered = seed42 + [fp for fp in ordered if fp not in seed42]
    first_err = None
    for fp in ordered:
        data = _load_json_if_valid(fp)
        if data is not None:
            return fp, data, None
        if first_err is None:
            first_err = f"Invalid JSON: {fp}"
    return None, None, first_err or "No valid JSON file found"


def evaluate_embeddings_results(results_dir: str = "baseline_results", 
                                selected_tasks: List[str] = None,
                                replot_only: bool = False):
    """Generate distribution plots, compute metrics, and save summary from saved results."""
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS AND COMPUTING METRICS")
    print("="*80)

    # Always detect tasks available for plotting/summary
    summary_tasks = detect_available_tasks(results_dir)
    if not summary_tasks:
        print(f"Warning: No task folders found in {results_dir}")
        return
    
    # Auto-detect tasks for plotting if not provided
    if selected_tasks is None:
        plot_tasks = summary_tasks
    else:
        plot_tasks = selected_tasks

    print(f"Detected tasks (summary): {summary_tasks}")
    print(f"Selected tasks (plots): {plot_tasks}")
    
    # Generate distribution plots
    print("\n" + "="*80)
    print("GENERATING DISTRIBUTION PLOTS")
    print("="*80)
    # Use detected or requested plot_tasks; iterate over them
    for task_folder in (plot_tasks if plot_tasks else []):
        task_dir = os.path.join(results_dir, task_folder)
        if not os.path.exists(task_dir):
            continue
        
        # Group files by configuration (without seed suffix)
        # For distribution plots, we'll use the first seed's results (or aggregate if needed)
        file_groups = {}
        for filename in os.listdir(task_dir):
            if not filename.endswith('.json'):
                continue
            
            # Determine split
            if filename.endswith('_train.json'):
                split = 'train'
                base_name = filename.replace('_train.json', '')
            elif filename.endswith('_test.json'):
                split = 'test'
                base_name = filename.replace('_test.json', '')
            else:
                continue
            
            # Remove seed suffix to group by configuration
            # Format: {predictor_type}_{task}_seed{seed} -> {predictor_type}_{task}
            if '_seed' in base_name:
                base_name = base_name.split('_seed')[0]
            
            if base_name not in file_groups:
                file_groups[base_name] = {}
            
            # For distribution plots, use the first seed found (or could aggregate)
            # Store as list to handle multiple seeds
            if split not in file_groups[base_name]:
                file_groups[base_name][split] = []
            
            filepath = os.path.join(task_dir, filename)
            file_groups[base_name][split].append(filepath)
        
        # Process each file group
        for base_name, files in file_groups.items():
            # Must have test file at minimum
            if 'test' not in files or len(files['test']) == 0:
                continue
            
            test_file, test_data, test_err = _choose_valid_json(files['test'], prefer_seed42=True)
            if test_data is None:
                print(f"  Warning: Could not load any valid test JSON for {task_folder}/{base_name}: {test_err}")
                continue
            
            # Load train file if available
            train_data = None
            train_file = None
            if 'train' in files and len(files['train']) > 0:
                train_file, train_data, train_err = _choose_valid_json(files['train'], prefer_seed42=True)
                if train_data is None:
                    print(f"  Warning: No valid train JSON for {task_folder}/{base_name}; using test only ({train_err})")
            
            # Merge train and test data for plotting
            merged_data = test_data.copy()  # Start with test data
            
            # Extract metadata
            task = merged_data.get('task')
            pooling = merged_data.get('pooling', 'mean')
            predictor_type = merged_data.get('predictor_type')
            task_type = merged_data.get('task_type')
            
            if not task or not predictor_type:
                continue
            
            # Merge train data if available
            if train_data:
                if task_type == 'classification':
                    merged_data['train_pred_indices'] = train_data.get('train_pred_indices', [])
                    merged_data['train_y_indices'] = train_data.get('train_y_indices', [])
                    merged_data['classes'] = merged_data.get('classes', train_data.get('classes', []))
                elif task_type == 'regression':
                    merged_data['train_pred'] = train_data.get('train_pred', [])
                    merged_data['train_y'] = train_data.get('train_y', [])
            
            # Generate distribution plots for supported baseline predictors.
            if predictor_type in ('mlp_small', 'linear', 'xgboost'):
                # Use task_folder so no-embeddings plots are not mislabeled as cellfate_allgenes.
                plot_prediction_distributions(merged_data, task_folder, task_dir, predictor_type, pooling)

    if replot_only:
        print("\n" + "="*60)
        print("Replot-only mode: skipping summary generation.")
        print("="*60)
        return

    # Load predictions and generate summary
    all_results = load_predictions_from_task_folders(results_dir)
    if not all_results:
        print(f"Warning: No prediction files found in task folders under {results_dir}")
        return

    print("\n" + "="*60)
    print("Generating summary...")
    print("="*60)
    save_summary_results(
        all_results,
        save_dir=results_dir,
        train_dir="train",
        update_tasks=selected_tasks if selected_tasks else None
    )


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations and summaries from saved results')
    parser.add_argument('--results_dir', type=str, nargs='*', default=None,
                       help='Optional results dirs. If omitted, uses baseline_results')
    parser.add_argument('--task', type=str, nargs='*',
                       choices=CLI_TASK_CHOICES,
                       default=None,
                       help='Task(s) to evaluate. Supports multiple values and image aliases '
                            '(cellfate_image_allgenes, division_time_image_allgenes, timeseries_image_allgenes). '
                            'If not specified, all available tasks will be auto-detected.')
    parser.add_argument('--replot_only', action='store_true',
                       help='Regenerate distribution plots only; skip summary update.')
    args = parser.parse_args()
    
    # Convert task argument to list or None for auto-detection
    # nargs='*' returns empty list [] when no arguments provided, which we convert to None
    selected_tasks = expand_task_aliases(args.task if args.task else None)
    
    if args.results_dir:
        results_dirs = args.results_dir
    else:
        results_dirs = ["baseline_results"]
    
    for results_dir in results_dirs:
        evaluate_embeddings_results(
            results_dir=results_dir,
            selected_tasks=selected_tasks,
            replot_only=args.replot_only
        )


if __name__ == "__main__":
    main()
