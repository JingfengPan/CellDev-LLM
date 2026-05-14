#!/usr/bin/env python3
"""
Purpose:
    Evaluate instruction-tuned Gemma checkpoints produced by ``train_gemma_model.py`` on held-out JSONL splits for
    ``timeseries``, ``cellfate``, or ``division_time``: generate greedy/sampled completions and compute task metrics.

Input:
    - CLI: ``--task`` required; ``--gpu`` (CUDA selector before torch import); ``--seed_start`` / ``--n_seeds`` for sequential splits;
      optional ``--plot_timeseries_distribution`` for LoRA/timeseries diagnostic plots.
    - Data paths resolved inside ``evaluate()`` via ``train_gemma_model`` conventions (per-task instruct datasets).

Output:
    - Printed aggregates and saved prediction/metrics artifacts under task-specific ``gemma3_4b`` experiment folders as implemented in ``evaluate``.
"""

import os
import sys

# Set CUDA_VISIBLE_DEVICES before importing torch
def _set_cuda_visible_devices_from_argv() -> str:
    gpu_selector = "0"
    for i, arg in enumerate(sys.argv):
        if arg == '--gpu' and i + 1 < len(sys.argv):
            gpu_selector = str(sys.argv[i + 1]).strip()
            break
        if arg.startswith('--gpu='):
            gpu_selector = str(arg.split('=', 1)[1]).strip()
            break
    gpu_selector = gpu_selector or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_selector
    print(f"Using GPU selector '{gpu_selector}' for evaluation (CUDA_VISIBLE_DEVICES={gpu_selector})")

_set_cuda_visible_devices_from_argv()

import argparse
import json
import re
import warnings
warnings.filterwarnings('ignore')

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
from peft import PeftModel
from train_gemma_model import GemmaModel, parse_division_time_int
from cellfate_labels import CELLFATE_LABELS, parse_cellfate_label

TIMESERIES_GENE_GROUP_1 = ['lin-12', 'glp-1', 'apx-1', 'lag-2', 'mom-5', 'mig-1', 'cfz-2', 'mom-2', 'cwn-2']
TIMESERIES_GENE_GROUP_2 = ['ceh-13', 'ast-1', 'elt-18', 'hnd-1', 'end-1', 'cnd-1', 'pha-4', 'nhr-25', 'hlh-1', 'elt-2']


def _infer_timeseries_feature_names(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> List[str]:
    """Infer timeseries feature names from data (supports all genes)."""
    features = set()
    pattern = re.compile(r"([A-Za-z0-9_.-]+)\s*=\s*[-+]?\d*\.?\d+")
    valid_gene_pattern = re.compile(r"gene_[A-Za-z0-9_.-]+$")
    base = {"age", "volume", "surface_area"}

    # Use gold outputs as canonical schema; predictions can contain malformed tokens.
    for item in generation_pairs:
        for m in pattern.findall(str(item.get("output", ""))):
            if m in base or valid_gene_pattern.fullmatch(m):
                features.add(m)

    base_ordered = ["age", "volume", "surface_area"]
    gene_feats = sorted([f for f in features if f.startswith("gene_")])
    ordered = [b for b in base_ordered if b in features] + gene_feats
    return ordered


def _clean_division_time_pred(text: str) -> str:
    """Canonical division-time string in [1,100] or empty if unparseable."""
    v = parse_division_time_int(text)
    return str(v) if v is not None else ""


def _extract_last_time_from_input(input_text: str) -> int:
    """Extract the last time point number from input text like 'Time_122: ... | Time_123: ...'"""
    time_matches = re.findall(r"Time_(\d+):", input_text)
    if time_matches:
        return int(time_matches[-1])
    return 0


def _compute_cellfate_accuracy(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> float:
    fate_correct = 0
    n = 0
    for i, item in enumerate(generation_pairs):
        gold_raw = str(item.get("output", ""))
        pred_raw = str(preds[i])
        gold = parse_cellfate_label(gold_raw)
        pred = parse_cellfate_label(pred_raw)
        if gold is None:
            continue
        n += 1
        if pred == gold:
            fate_correct += 1
    return fate_correct / n if n > 0 else 0.0


def _compute_cellfate_phase_accuracy(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """Compute cellfate accuracy for each third of the time range (phase 1, 2, 3)."""
    n = len(generation_pairs)
    if n == 0:
        return {
            "phase1": 0.0, "phase2": 0.0, "phase3": 0.0,
            "phase1_examples": 0, "phase2_examples": 0, "phase3_examples": 0
        }
    
    # Extract time values from all examples
    times = [_extract_last_time_from_input(item.get("input", "")) for item in generation_pairs]
    
    # Find min and max time
    min_time = min(times)
    max_time = max(times)
    time_range = max_time - min_time
    
    if time_range == 0:
        # All examples at same time, treat as single phase
        acc = _compute_cellfate_accuracy(generation_pairs, preds)
        return {
            "phase1": acc, "phase2": acc, "phase3": acc,
            "phase1_examples": n, "phase2_examples": 0, "phase3_examples": 0
        }
    
    # Define time boundaries for 3 phases
    phase1_end = min_time + time_range / 3
    phase2_end = min_time + 2 * time_range / 3
    
    # Group examples by time phase
    phase_data = {"phase1": [], "phase2": [], "phase3": []}
    phase_preds_data = {"phase1": [], "phase2": [], "phase3": []}
    phase_cells = {"phase1": set(), "phase2": set(), "phase3": set()}
    
    for i, t in enumerate(times):
        cell_name = generation_pairs[i].get("cell", "")
        if t <= phase1_end:
            phase_data["phase1"].append(generation_pairs[i])
            phase_preds_data["phase1"].append(preds[i])
            phase_cells["phase1"].add(cell_name)
        elif t <= phase2_end:
            phase_data["phase2"].append(generation_pairs[i])
            phase_preds_data["phase2"].append(preds[i])
            phase_cells["phase2"].add(cell_name)
        else:
            phase_data["phase3"].append(generation_pairs[i])
            phase_preds_data["phase3"].append(preds[i])
            phase_cells["phase3"].add(cell_name)
    
    # Compute accuracy for each phase
    phase_accuracies = {}
    for phase_name in ["phase1", "phase2", "phase3"]:
        if len(phase_data[phase_name]) > 0:
            phase_accuracies[phase_name] = _compute_cellfate_accuracy(
                phase_data[phase_name], phase_preds_data[phase_name]
            )
        else:
            phase_accuracies[phase_name] = 0.0
        phase_accuracies[f"{phase_name}_examples"] = len(phase_data[phase_name])
    
    return phase_accuracies


def _parse_timeseries_output_to_dict(output_text: str) -> Dict[str, Any]:
    """Parse one timeseries timepoint block into a dict (age as int, like generate_dataset)."""
    state: Dict[str, Any] = {}
    pattern = re.compile(r"([A-Za-z0-9_.-]+)\s*=\s*([-+]?\d*\.?\d+)")
    for name, val in pattern.findall(str(output_text)):
        try:
            if name == "age":
                state[name] = int(round(float(val)))
            else:
                state[name] = float(val)
        except Exception:
            continue
    return state


def _extract_timepoint_states(text: str) -> List[Dict[str, float]]:
    """Extract ordered timepoint states from 'Time_x: ... | Time_y: ...' text."""
    blocks = [b.strip() for b in re.split(r'\|', str(text)) if 'Time_' in b]
    if not blocks:
        blocks = [str(text)]
    states = [_parse_timeseries_output_to_dict(block) for block in blocks]
    return states


def _vectorize_timeseries_states(
    states: List[Dict[str, float]], genes: List[str], target_num_timepoints: int = 5
) -> np.ndarray:
    """Vectorize timepoint states to [t1 features, t2 features, ...]."""
    vec_dim = 3 + len(genes)
    out = np.zeros(target_num_timepoints * vec_dim, dtype=float)
    for tp_idx in range(min(target_num_timepoints, len(states))):
        state = states[tp_idx]
        base = tp_idx * vec_dim
        out[base + 0] = float(state.get('volume', 0.0))
        out[base + 1] = float(state.get('surface_area', 0.0))
        out[base + 2] = float(state.get('age', 0.0))
        for gi, gene in enumerate(genes):
            out[base + 3 + gi] = float(state.get(f'gene_{gene}', state.get(gene, 0.0)))
    return out


def _select_best_genes_by_prediction_goodness_of_fit(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    genes_ts_dist: List[str],
    candidate_genes: List[str],
    num_select: int,
    num_timepoints: int,
    vec_dim: int,
) -> List[str]:
    """Select genes with best prediction alignment by mean R^2 (higher is better)."""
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
                if len(y_valid) < 2 or np.var(y_valid) < 1e-12:
                    continue
                sse = float(np.sum((y_valid - pred_valid) ** 2))
                sst = float(np.sum((y_valid - np.mean(y_valid)) ** 2))
                if sst > 0:
                    r2_scores.append(1.0 - sse / sst)
        if r2_scores:
            selected.append((gene, float(np.mean(r2_scores))))
    selected.sort(key=lambda x: x[1], reverse=True)
    return [gene for gene, _ in selected[:num_select]]


def _plot_timeseries_distribution_lora(
    task: str,
    run_dir: str,
    predictor_type: str,
    pooling: str,
    generation_pairs: List[Dict[str, Any]],
    preds: List[str],
) -> None:
    """Generate timeseries distribution/scatter plots for LoRA predictions."""
    if not generation_pairs or not preds:
        return

    inferred_feats = _infer_timeseries_feature_names(generation_pairs, preds)
    genes_ts_dist = [f.replace("gene_", "") for f in inferred_feats if f.startswith("gene_")]
    if not genes_ts_dist:
        return

    target_num_timepoints = 5
    test_y = np.array(
        [
            _vectorize_timeseries_states(
                _extract_timepoint_states(item.get("output", "")),
                genes_ts_dist,
                target_num_timepoints=target_num_timepoints,
            )
            for item in generation_pairs
        ],
        dtype=float,
    )
    test_pred = np.array(
        [
            _vectorize_timeseries_states(
                _extract_timepoint_states(pred),
                genes_ts_dist,
                target_num_timepoints=target_num_timepoints,
            )
            for pred in preds
        ],
        dtype=float,
    )

    vec_dim = 3 + len(genes_ts_dist)
    available_timepoints = target_num_timepoints
    if test_y.ndim == 2:
        available_timepoints = min(available_timepoints, test_y.shape[1] // vec_dim)
    if test_pred.ndim == 2:
        available_timepoints = min(available_timepoints, test_pred.shape[1] // vec_dim)
    if available_timepoints <= 0:
        return

    def extract_feature_from_timepoint(data: np.ndarray, feature_idx: int, timepoint_idx: int) -> np.ndarray:
        extracted = []
        for sample in data:
            start_idx = timepoint_idx * vec_dim + feature_idx
            extracted.append(sample[start_idx] if len(sample) > start_idx else 0.0)
        return np.array(extracted)

    feature_names = ['volume', 'surface area', 'age'] + genes_ts_dist
    volume_idx, surface_area_idx, age_idx = 0, 1, 2
    best_group1 = _select_best_genes_by_prediction_goodness_of_fit(
        test_y=test_y,
        test_pred=test_pred,
        genes_ts_dist=genes_ts_dist,
        candidate_genes=TIMESERIES_GENE_GROUP_1,
        num_select=2,
        num_timepoints=available_timepoints,
        vec_dim=vec_dim,
    )
    best_group2 = _select_best_genes_by_prediction_goodness_of_fit(
        test_y=test_y,
        test_pred=test_pred,
        genes_ts_dist=genes_ts_dist,
        candidate_genes=TIMESERIES_GENE_GROUP_2,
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

    selected_features = [(volume_idx, 'volume'), (surface_area_idx, 'surface area'), (age_idx, 'age')]
    selected_gene_names: List[str] = []
    for gene_name in best_all_genes + best_group1 + best_group2:
        if gene_name not in selected_gene_names:
            selected_gene_names.append(gene_name)
    for gene_name in selected_gene_names:
        if gene_name in genes_ts_dist:
            gene_idx = 3 + genes_ts_dist.index(gene_name)
            selected_features.append((gene_idx, feature_names[gene_idx]))

    num_features = len(selected_features)
    num_timepoints = available_timepoints
    fig, axes = plt.subplots(num_timepoints, num_features * 2, figsize=(6 * num_features * 2, 6 * num_timepoints))
    if num_timepoints == 1:
        axes = np.expand_dims(axes, axis=0)
    if isinstance(axes, np.ndarray) and axes.ndim == 1:
        axes = axes.reshape(num_timepoints, -1)

    for tp_idx in range(num_timepoints):
        tp_label = f"t+{tp_idx+1}"
        for col_idx, (feature_idx, feature_name) in enumerate(selected_features):
            test_y_feat = extract_feature_from_timepoint(test_y, feature_idx, tp_idx)
            test_pred_feat = extract_feature_from_timepoint(test_pred, feature_idx, tp_idx)
            all_vals = np.concatenate([test_y_feat, test_pred_feat])
            all_vals = all_vals[~np.isnan(all_vals)]
            if len(all_vals) > 0:
                bins = np.linspace(np.min(all_vals), np.max(all_vals), 30)
                val_min, val_max = np.min(all_vals), np.max(all_vals)
            else:
                bins, val_min, val_max = 30, 0, 1

            hist_ax = axes[tp_idx, col_idx * 2]
            hist_ax.hist(test_pred_feat, bins=bins, alpha=0.6, label='Prediction', density=True, color='orange')
            hist_ax.hist(test_y_feat, bins=bins, alpha=0.6, label='Reality', density=True, color='blue')
            if tp_idx == 0:
                hist_ax.set_title(f'{feature_name} distribution', fontsize=20)
            if tp_idx == num_timepoints - 1:
                hist_ax.set_xlabel(f'{feature_name} value', fontsize=18)
            if col_idx == 0:
                hist_ax.set_ylabel(f'{tp_label} density', fontsize=18)
            hist_ax.legend(fontsize=18)
            hist_ax.grid(True, alpha=0.3)

            scatter_ax = axes[tp_idx, col_idx * 2 + 1]
            scatter_ax.scatter(test_y_feat, test_pred_feat, alpha=0.5, s=10)
            scatter_ax.plot([val_min, val_max], [val_min, val_max], 'r--', lw=2)
            if tp_idx == 0:
                scatter_ax.set_title(f'{feature_name}', fontsize=20)
            if tp_idx == num_timepoints - 1:
                scatter_ax.set_xlabel('Reality', fontsize=18)
            if col_idx == 0:
                scatter_ax.set_ylabel('Prediction', fontsize=18)
            scatter_ax.grid(True, alpha=0.3)
            scatter_ax.set_aspect('equal', adjustable='box')

    plt.tight_layout()
    save_path = os.path.join(run_dir, f"distribution_{predictor_type}_{pooling}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved timeseries distribution plot to {save_path}")
    plt.close()


def extract_feature_values(text: str) -> Dict[str, Any]:
    """Parse all feature=value pairs from a timeseries text block (age as int, matching generate_dataset)."""
    features: Dict[str, Any] = {}
    pattern = re.compile(r"([A-Za-z0-9_.-]+)\s*=\s*([-+]?\d*\.?\d+)")
    for name, value in pattern.findall(str(text)):
        try:
            if name == "age":
                features[name] = int(round(float(value)))
            else:
                features[name] = float(value)
        except Exception:
            features[name] = None
    return features


def compute_feature_rmse(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, float]:
    feature_names = [f for f in _infer_timeseries_feature_names(generation_pairs, preds) if f != "age"]
    sum_sq_error = {k: 0.0 for k in feature_names}
    count = {k: 0 for k in feature_names}
    for i, item in enumerate(generation_pairs):
        gold_features = extract_feature_values(item.get("output", ""))
        pred_features = extract_feature_values(preds[i])
        for feat in feature_names:
            gv, pv = gold_features.get(feat), pred_features.get(feat)
            if gv is not None and pv is not None:
                sum_sq_error[feat] += (pv - gv) ** 2
                count[feat] += 1
    return {feat: (sum_sq_error[feat] / count[feat]) ** 0.5 if count[feat] > 0 else None for feat in sum_sq_error.keys()}


def compute_timeseries_rmse_mae_sd(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """Compute overall RMSE, MAE, and SD for timeseries."""
    feature_names = [f for f in _infer_timeseries_feature_names(generation_pairs, preds) if f != "age"]
    all_errors_sq = []
    all_errors_abs = []
    all_gold_values = []
    
    for i, item in enumerate(generation_pairs):
        gold_features = extract_feature_values(item.get("output", ""))
        pred_features = extract_feature_values(preds[i])
        for feat in feature_names:
            gv, pv = gold_features.get(feat), pred_features.get(feat)
            if gv is not None and pv is not None:
                all_errors_sq.append((pv - gv) ** 2)
                all_errors_abs.append(abs(pv - gv))
                all_gold_values.append(gv)
    
    if len(all_errors_sq) == 0:
        return {"rmse": 0.0, "mae": 0.0, "sd": 0.0}
    
    mse = float(np.mean(all_errors_sq))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(all_errors_abs))
    sd = float(np.std(all_gold_values)) if len(all_gold_values) > 0 else 0.0
    
    return {"rmse": rmse, "mae": mae, "sd": sd}


def compute_timeseries_per_feature_errors(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Dict[str, float]]:
    """Compute per-feature RMSE and MAE for timeseries."""
    feature_names = [f for f in _infer_timeseries_feature_names(generation_pairs, preds) if f != "age"]
    errors = {feat: {"rmse": 0.0, "mae": 0.0} for feat in feature_names}
    
    for feat in feature_names:
        errors_sq = []
        errors_abs = []
        for i, item in enumerate(generation_pairs):
            gold_features = extract_feature_values(item.get("output", ""))
            pred_features = extract_feature_values(preds[i])
            gv, pv = gold_features.get(feat), pred_features.get(feat)
            if gv is not None and pv is not None:
                errors_sq.append((pv - gv) ** 2)
                errors_abs.append(abs(pv - gv))
        
        if len(errors_sq) > 0:
            errors[feat]["rmse"] = float(np.sqrt(np.mean(errors_sq)))
            errors[feat]["mae"] = float(np.mean(errors_abs))
    
    return errors


def compute_timeseries_feature_correlations(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """Compute feature correlations for timeseries predictions."""
    try:
        from scipy.stats import pearsonr
    except ImportError:
        return {}
    
    feature_names = [f for f in _infer_timeseries_feature_names(generation_pairs, preds) if f != "age"]
    correlations = {"train": {"pred": {}, "target": {}}}
    
    # Extract input features from last timepoint
    input_features = []
    for item in generation_pairs:
        input_text = item.get("input", "")
        blocks = [b.strip() for b in re.split(r'\|', input_text) if 'Time_' in b]
        if blocks:
            state = extract_feature_values(blocks[-1])
            input_features.append([(state.get(f) if state.get(f) is not None else 0.0) for f in feature_names])
        else:
            input_features.append([0.0] * len(feature_names))
    
    input_features = np.array(input_features, dtype=float)
    
    # Extract output features from predictions and gold
    pred_features = []
    gold_features = []
    for i, item in enumerate(generation_pairs):
        pred_state = extract_feature_values(preds[i])
        gold_state = extract_feature_values(item.get("output", ""))
        pred_features.append([(pred_state.get(f) if pred_state.get(f) is not None else 0.0) for f in feature_names])
        gold_features.append([(gold_state.get(f) if gold_state.get(f) is not None else 0.0) for f in feature_names])
    
    pred_features = np.array(pred_features, dtype=float)
    gold_features = np.array(gold_features, dtype=float)
    
    # Compute correlations
    for i, feat_name in enumerate(feature_names):
        input_vals = input_features[:, i]
        pred_vals = pred_features[:, i]
        gold_vals = gold_features[:, i]
        
        # Correlation between input and predictions
        mask = ~(np.isnan(input_vals) | np.isnan(pred_vals) | np.isinf(input_vals) | np.isinf(pred_vals))
        if np.sum(mask) > 1:
            corr, _ = pearsonr(input_vals[mask], pred_vals[mask])
            if not np.isnan(corr):
                correlations["train"]["pred"][feat_name] = float(corr)
        
        # Correlation between input and targets
        mask = ~(np.isnan(input_vals) | np.isnan(gold_vals) | np.isinf(input_vals) | np.isinf(gold_vals))
        if np.sum(mask) > 1:
            corr, _ = pearsonr(input_vals[mask], gold_vals[mask])
            if not np.isnan(corr):
                correlations["train"]["target"][feat_name] = float(corr)
    
    return correlations


def compute_division_time_rmse_mae_sd(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """RMSE / MAE / SD on rows with parseable gold and pred; invalid_pred_rate among gold-parseable rows."""
    errors_sq: List[float] = []
    errors_abs: List[float] = []
    gold_values: List[int] = []
    gold_parseable = 0
    invalid_pred = 0

    for i, item in enumerate(generation_pairs):
        gold_div = parse_division_time_int(str(item.get("output", "")))
        pred_div = parse_division_time_int(str(preds[i]))
        if gold_div is None:
            continue
        gold_parseable += 1
        if pred_div is None:
            invalid_pred += 1
            continue
        errors_sq.append(float((pred_div - gold_div) ** 2))
        errors_abs.append(float(abs(pred_div - gold_div)))
        gold_values.append(gold_div)

    invalid_pred_rate = float(invalid_pred / gold_parseable) if gold_parseable else 0.0

    if len(errors_sq) == 0:
        return {"rmse": 0.0, "mae": 0.0, "sd": 0.0, "invalid_pred_rate": invalid_pred_rate}

    mse = float(np.mean(errors_sq))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(errors_abs))
    sd = float(np.std(gold_values)) if len(gold_values) > 0 else 0.0

    return {"rmse": rmse, "mae": mae, "sd": sd, "invalid_pred_rate": invalid_pred_rate}


def compute_cellfate_classification_metrics(generation_pairs: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    """Cellfate: accuracy, macro F1, weighted F1, per-class stats; unparseable pred → wrong + invalid_pred_rate."""
    labels = list(CELLFATE_LABELS)
    num_classes = len(labels)
    y_true: List[int] = []
    y_pred: List[int] = []

    for i, item in enumerate(generation_pairs):
        gold_raw = str(item.get("output", ""))
        pred_raw = str(preds[i])
        gold = parse_cellfate_label(gold_raw)
        pred = parse_cellfate_label(pred_raw)
        if gold is None:
            continue
        gold_idx = labels.index(gold)
        y_true.append(gold_idx)
        y_pred.append(labels.index(pred) if pred is not None else -1)

    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "accuracy_macro": 0.0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "invalid_pred_rate": 0.0,
            "per_class_metrics": {},
        }

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    invalid_pred_rate = float(np.mean(y_pred_arr < 0))
    accuracy = float(np.mean(y_true_arr == y_pred_arr))

    acc_per_class: List[Optional[float]] = []
    class_counts: List[int] = []
    for ci in range(num_classes):
        class_mask = y_true_arr == ci
        class_count = int(np.sum(class_mask))
        class_counts.append(class_count)
        if class_count > 0:
            class_correct = np.sum((y_true_arr == y_pred_arr) & class_mask)
            acc_per_class.append(float(class_correct / class_count))
        else:
            acc_per_class.append(None)

    valid_accs = [a for a in acc_per_class if a is not None]
    accuracy_macro = float(np.mean(valid_accs)) if valid_accs else 0.0

    label_ids = list(range(num_classes))
    f1_macro = float(
        f1_score(y_true_arr, y_pred_arr, average="macro", labels=label_ids, zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true_arr, y_pred_arr, average="weighted", labels=label_ids, zero_division=0)
    )
    f1_per_class = f1_score(
        y_true_arr, y_pred_arr, average=None, labels=label_ids, zero_division=0
    )

    per_class_metrics: Dict[str, Any] = {}
    for i, label in enumerate(labels):
        per_class_metrics[label] = {
            "sample_count": class_counts[i],
            "accuracy": acc_per_class[i],
            "f1": float(f1_per_class[i]) if i < len(f1_per_class) else None,
        }

    return {
        "accuracy": accuracy,
        "accuracy_macro": accuracy_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "invalid_pred_rate": invalid_pred_rate,
        "per_class_metrics": per_class_metrics,
    }


def compute_cellfate_auc(model: GemmaModel, generation_pairs: List[Dict[str, Any]], max_prompt_tokens: int = 2048) -> Tuple[float, float]:
    """Compute AUROC for cellfate. Uses max_prompt_tokens to avoid OOM on long sequences."""
    labels = list(CELLFATE_LABELS)
    present_label_lowers = set()
    for item in generation_pairs:
        g = parse_cellfate_label(str(item.get("output", "")))
        if g is not None:
            present_label_lowers.add(g.lower())
    present_labels = [lab for lab in labels if lab.lower() in present_label_lowers]
    if not present_labels:
        return None, None
    label_to_index_lower = {lab.lower(): i for i, lab in enumerate(present_labels)}
    y_true_idx = []
    y_prob_rows = []
    with torch.no_grad():
        for idx, item in enumerate(generation_pairs):
            if idx > 0 and idx % 1000 == 0:
                torch.cuda.empty_cache()
            gold = parse_cellfate_label(str(item.get("output", "")))
            if gold is None:
                continue
            gold_norm = gold.lower()
            prompt = item["input"]
            prompt_enc = model.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
            )
            prompt_ids = prompt_enc["input_ids"][0].tolist()
            prompt_len = len(prompt_ids)
            label_ids_list = []
            for lab in present_labels:
                ids = model.tokenizer(lab, add_special_tokens=False)["input_ids"]
                if not isinstance(ids, list):
                    ids = list(ids)
                label_ids_list.append(ids)
            pad_id = model.tokenizer.pad_token_id if model.tokenizer.pad_token_id is not None else model.tokenizer.eos_token_id
            seqs = [prompt_ids + ids for ids in label_ids_list]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                l = len(s)
                input_ids[i, :l] = torch.tensor(s, dtype=torch.long)
                attn_mask[i, :l] = 1
            input_ids = input_ids.to(model.device)
            attn_mask = attn_mask.to(model.device)
            outputs = model.model(input_ids=input_ids, attention_mask=attn_mask)
            logprobs = torch.log_softmax(outputs.logits, dim=-1)
            avg_logprobs = []
            for i, ids in enumerate(label_ids_list):
                if len(ids) == 0:
                    avg_logprobs.append(float("-inf"))
                    continue
                token_logprob_sum = 0.0
                for j, token_id in enumerate(ids):
                    pos = prompt_len - 1 + j
                    token_logprob_sum += float(logprobs[i, pos, token_id].item())
                avg_logprobs.append(token_logprob_sum / len(ids))
            scores = torch.tensor(avg_logprobs)
            probs = torch.softmax(scores, dim=0).tolist()
            # Skip examples with labels not in present set after cleaning
            if gold_norm not in label_to_index_lower:
                continue
            y_true_idx.append(label_to_index_lower[gold_norm])
            y_prob_rows.append([float(p) for p in probs])
    try:
        return (
            float(roc_auc_score(y_true_idx, y_prob_rows, multi_class="ovr", average="macro")),
            float(roc_auc_score(y_true_idx, y_prob_rows, multi_class="ovr", average="weighted")),
        )
    except Exception:
        return None, None


def save_cellfate_confusion_matrix(generation_pairs: List[Dict[str, Any]], preds: List[str], split: str, task: str = "cellfate") -> None:
    labels_all = list(CELLFATE_LABELS) + ["INVALID"]
    y_true: List[str] = []
    y_pred: List[str] = []
    for i, item in enumerate(generation_pairs):
        gold = parse_cellfate_label(str(item.get("output", "")))
        pred_label = parse_cellfate_label(str(preds[i]))
        if gold is None:
            continue
        y_true.append(gold)
        y_pred.append(pred_label if pred_label is not None else "INVALID")

    cm = confusion_matrix(y_true, y_pred, labels=labels_all)
    os.makedirs("plots/gemma_model", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=range(len(labels_all)),
           yticks=range(len(labels_all)),
           xticklabels=labels_all, yticklabels=labels_all,
           ylabel='True label', xlabel='Predicted label',
           title=f'Cellfate Confusion Matrix - {split}')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out_path = f"plots/gemma_model/{task}_confusion_matrix_{split}.png"
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def load_recommended_max_length(task: str, seed: int) -> int:
    path = f"train/{task}/seed{seed}/training_summary.json"
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        token_stats = data.get("token_statistics", {})
        return int(token_stats.get("recommended_max_length"))
    except Exception:
        return None


def plot_training_curves(task: str, seed: int) -> None:
    """Plot training/eval loss curves using epochs in train/{task}/seed{seed}/training_summary.json."""
    summary_path = f"train/{task}/seed{seed}/training_summary.json"
    if not os.path.exists(summary_path):
        return
    try:
        with open(summary_path, 'r') as f:
            data = json.load(f)
    except Exception:
        return
    epochs_data = data.get("epochs", [])
    if len(epochs_data) <= 1:
        return
    train_losses = [e.get('train_loss') for e in epochs_data if e.get('train_loss') is not None]
    eval_losses = [e.get('test_loss') for e in epochs_data if e.get('test_loss') is not None]
    if len(train_losses) <= 1 or len(eval_losses) <= 1:
        return
    os.makedirs("plots/gemma_model", exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))
    plt.figure(figsize=(12, 8))
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=8)
    plt.plot(epochs, eval_losses, 'r-s', label='Test Loss', linewidth=2, markersize=8)
    plt.xlabel('Number of Epochs', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.title(f'Training vs Test Loss - {task} Task', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xticks(epochs)
    plt.tight_layout()
    plot_filename = f"plots/gemma_model/{task}_training_curves_seed{seed}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()


def _mean_numeric(values: List[Any]) -> Any:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return None
    return float(np.mean(nums))


def _aggregate_mean_dict(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not dicts:
        return {}

    all_keys = set()
    for d in dicts:
        all_keys.update(d.keys())

    out: Dict[str, Any] = {}
    for key in sorted(all_keys):
        vals = [d[key] for d in dicts if key in d]
        if not vals:
            continue

        if all(isinstance(v, dict) for v in vals):
            out[key] = _aggregate_mean_dict(vals)  # recurse nested metrics
            continue

        mean_val = _mean_numeric(vals)
        if mean_val is not None:
            out[key] = mean_val
        else:
            # Keep first available non-numeric value (e.g., labels/config fields).
            out[key] = vals[0]

    return out


def _build_all_seeds_metrics(
    task: str, seeds: List[int], per_seed_split_metrics: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """Build test_metrics in all_seeds format: task, seeds, per_seed_test_metrics, aggregate_test_metrics."""
    per_seed = {f"seed{s}": per_seed_split_metrics[str(s)] for s in seeds if str(s) in per_seed_split_metrics}
    metric_dicts = list(per_seed.values())
    if not metric_dicts:
        return {"task": task, "seeds": seeds, "per_seed_test_metrics": {}, "aggregate_test_metrics": {}}

    # Find scalar keys (values are numeric across all dicts)
    scalar_keys = []
    for key in set().union(*(d.keys() for d in metric_dicts)):
        vals = [d.get(key) for d in metric_dicts if key in d]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            scalar_keys.append(key)

    aggregate = {}
    for key in sorted(scalar_keys):
        vals = [d[key] for d in metric_dicts]
        aggregate[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)) if len(vals) > 1 else 0.0,
            "min": float(min(vals)),
            "max": float(max(vals)),
        }

    return {
        "task": task,
        "seeds": seeds,
        "per_seed_test_metrics": per_seed,
        "aggregate_test_metrics": aggregate,
    }


def _select_adapter_dir(adapter_base_dir: str) -> str:
    # Check if final best model exists at root (from load_best_model_at_end)
    if os.path.exists(os.path.join(adapter_base_dir, "adapter_config.json")):
        print(f"Using final best model: {adapter_base_dir}")
        return adapter_base_dir

    # Fall back to latest checkpoint (training still ongoing or interrupted)
    checkpoints = [d for d in os.listdir(adapter_base_dir) if d.startswith('checkpoint-')]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint directories found in {adapter_base_dir}")

    checkpoints.sort(key=lambda x: int(x.split('-')[1]))
    latest_checkpoint = checkpoints[-1]
    adapter_dir = os.path.join(adapter_base_dir, latest_checkpoint)
    print(f"Using latest checkpoint: {adapter_dir}")
    return adapter_dir


def _evaluate_single_seed(task: str, seed: int, plot_timeseries_distribution: bool = False) -> Dict[str, Any]:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(_script_dir, "gemma3_4b")
    run_dir = f"train/{task}/seed{seed}"
    adapter_base_dir = f"{run_dir}/model"
    if not os.path.exists(adapter_base_dir):
        raise FileNotFoundError(f"Missing model directory for seed {seed}: {adapter_base_dir}")

    adapter_dir = _select_adapter_dir(adapter_base_dir)
    model = GemmaModel(model_path=model_path, task=task, adapter_path=adapter_dir, seed=seed)

    # Ensure we're evaluating the trained (LoRA) model, not the base
    if not isinstance(model.model, PeftModel):
        raise RuntimeError("Loaded base model without LoRA adapter. Expected a trained adapter at " + adapter_dir)
    print(f"Evaluating with trained adapter: {adapter_dir}")

    max_length = load_recommended_max_length(task, seed)
    print(f"Evaluation using max_length={max_length}")

    results: Dict[str, Any] = {}
    
    # Load training summary to get best epoch
    summary_path = f"{run_dir}/training_summary.json"
    best_epoch = 1  # default to epoch 1
    if os.path.exists(summary_path):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            # Get best epoch based on test loss (lower is better)
            epochs_data = summary.get("epochs", [])
            test_losses = [e.get('test_loss') for e in epochs_data if e.get('test_loss') is not None]
            if test_losses:
                best_epoch = test_losses.index(min(test_losses)) + 1
        except Exception:
            pass
    
    print(f"Using predictions from epoch {best_epoch}")
    
    for split in ["test"]:  # Evaluate test split only
        print(f"\n=== Evaluating on {split} split ===")
        
        # Load saved predictions from training
        pred_file = f"{run_dir}/test_predictions.json"
        if not os.path.exists(pred_file):
            legacy_candidates = [
                f"{run_dir}/{split}_predictions_best.json",
                f"{run_dir}/{split}_prediction.json",
            ]
            for legacy_path in legacy_candidates:
                if os.path.exists(legacy_path):
                    pred_file = legacy_path
                    print(f"Using legacy predictions file: {pred_file}")
                    break
            else:
                print(f"ERROR: Predictions file not found: {pred_file}")
                print("Please run training first to generate predictions.")
                continue
        
        with open(pred_file, 'r') as f:
            saved_predictions = json.load(f)
        
        print(f"Loaded {len(saved_predictions)} predictions from {pred_file}")
        
        # Load original dataset to get cell names (try per-seed first, then fallback)
        dataset_file = f"data/datasets/{split}/{task}_allgenes_{split}_seed{seed}.jsonl"
        if not os.path.exists(dataset_file):
            dataset_file = f"data/datasets/{split}/{task}_allgenes_{split}.jsonl"
        cell_names = []
        if os.path.exists(dataset_file):
            with open(dataset_file, 'r') as f:
                for line in f:
                    data = json.loads(line.strip())
                    cell_names.append(data.get("cell", ""))
            print(f"Loaded {len(cell_names)} cell names from {dataset_file}")
            
            # Check if counts match
            if len(cell_names) != len(saved_predictions):
                print(f"WARNING: Number of cell names ({len(cell_names)}) doesn't match predictions ({len(saved_predictions)})")
        else:
            print(f"WARNING: Original dataset file not found: {dataset_file}")
            cell_names = [""] * len(saved_predictions)
        
        # Extract pairs and preds from saved predictions, including cell names
        pairs = [{"input": p["input"], "output": p["gold_output"], "cell": cell_names[i] if i < len(cell_names) else ""} for i, p in enumerate(saved_predictions)]
        preds = [p["pred_output"] for p in saved_predictions]

        if task == "cellfate":
            print(f"Computing {task} classification metrics...")
            classification_metrics = compute_cellfate_classification_metrics(pairs, preds)
            phase_acc = _compute_cellfate_phase_accuracy(pairs, preds)
            print(f"Cellfate accuracy: {classification_metrics['accuracy']:.4f}")
            print(f"Cellfate accuracy macro: {classification_metrics['accuracy_macro']:.4f}")
            print(f"F1 macro: {classification_metrics['f1_macro']:.4f}")
            print(f"F1 weighted: {classification_metrics['f1_weighted']:.4f}")
            print(f"Invalid pred rate: {classification_metrics['invalid_pred_rate']:.4f}")
            print(f"Phase accuracies: {phase_acc}")
            
            if split == "test":
                print("Saving confusion matrix (test only)...")
                save_cellfate_confusion_matrix(pairs, preds, split, task)
            
            print("Computing AUROC scores...")
            try:
                auroc_macro, auroc_weighted = compute_cellfate_auc(model, pairs, max_prompt_tokens=2048)
                print(f"AUROC macro: {auroc_macro}, AUROC weighted: {auroc_weighted}")
            except torch.cuda.OutOfMemoryError as e:
                print(f"WARNING: AUROC computation OOM, skipping. {e}")
                auroc_macro, auroc_weighted = None, None
            res = {
                "accuracy": classification_metrics['accuracy'],
                "accuracy_macro": classification_metrics['accuracy_macro'],
                "f1_macro": classification_metrics['f1_macro'],
                "f1_weighted": classification_metrics['f1_weighted'],
                "invalid_pred_rate": classification_metrics['invalid_pred_rate'],
                "phase_accuracy": phase_acc,
                "auroc_macro": auroc_macro,
                "auroc_weighted": auroc_weighted,
                "per_class_metrics": classification_metrics['per_class_metrics'],
            }
        elif task == "division_time":
            print("Computing division time metrics...")
            print("Computing division time RMSE, MAE, SD...")
            div_metrics = compute_division_time_rmse_mae_sd(pairs, preds)
            print(f"Division time RMSE: {div_metrics['rmse']:.4f}")
            print(f"Division time MAE: {div_metrics['mae']:.4f}")
            print(f"Division time SD: {div_metrics['sd']:.4f}")
            print(f"Invalid pred rate: {div_metrics['invalid_pred_rate']:.4f}")

            res = {
                "rmse": div_metrics['rmse'],
                "mae": div_metrics['mae'],
                "sd": div_metrics['sd'],
                "invalid_pred_rate": div_metrics['invalid_pred_rate'],
            }
        else:
            print("Computing timeseries metrics...")
            print("Computing overall RMSE, MAE, SD...")
            timeseries_metrics = compute_timeseries_rmse_mae_sd(pairs, preds)
            print(f"Timeseries RMSE: {timeseries_metrics['rmse']:.4f}")
            print(f"Timeseries MAE: {timeseries_metrics['mae']:.4f}")
            print(f"Timeseries SD: {timeseries_metrics['sd']:.4f}")
            
            print("Computing per-feature errors...")
            per_feature_errors = compute_timeseries_per_feature_errors(pairs, preds)
            print(f"Per-feature errors computed for {len(per_feature_errors)} features.")
            
            res = {
                "rmse": timeseries_metrics['rmse'],
                "mae": timeseries_metrics['mae'],
                "sd": timeseries_metrics['sd'],
                "per_feature_errors": per_feature_errors
            }
            if split == "test" and plot_timeseries_distribution:
                try:
                    _plot_timeseries_distribution_lora(
                        task=task,
                        run_dir=run_dir,
                        predictor_type="lora",
                        pooling="mean",
                        generation_pairs=pairs,
                        preds=preds,
                    )
                except Exception as e:
                    print(f"WARNING: Failed to plot timeseries distribution for seed {seed}: {e}")

        results[split] = res

    plot_training_curves(task, seed)

    return results


def evaluate(task: str, seeds: List[int], plot_timeseries_distribution: bool = False) -> Dict[str, Any]:
    if not seeds:
        raise ValueError("No seeds provided for evaluation.")

    print(f"Evaluating task '{task}' across seeds: {seeds}")
    per_seed_results: Dict[str, Dict[str, Any]] = {}
    evaluated_seeds: List[int] = []
    skipped_seeds: List[int] = []

    for seed in seeds:
        print(f"\n{'=' * 80}")
        print(f"Running evaluation for seed {seed}")
        print(f"{'=' * 80}")
        try:
            per_seed_results[str(seed)] = _evaluate_single_seed(
                task=task,
                seed=seed,
                plot_timeseries_distribution=plot_timeseries_distribution,
            )
            evaluated_seeds.append(seed)
        except FileNotFoundError as e:
            print(f"WARNING: Skipping seed {seed}: {e}")
            skipped_seeds.append(seed)
            continue

    if not per_seed_results:
        raise RuntimeError(
            f"No evaluable seeds found for task '{task}'. "
            f"Checked seeds: {seeds}"
        )

    if skipped_seeds:
        print(f"\nSkipped seeds (not ready yet): {skipped_seeds}")
    print(f"Evaluated seeds: {evaluated_seeds}")

    split_names = sorted({split for seed_res in per_seed_results.values() for split in seed_res.keys()})
    mean_results: Dict[str, Any] = {}
    os.makedirs(f"train/{task}", exist_ok=True)

    for split in split_names:
        per_seed_split_metrics = {
            str(seed): per_seed_results[str(seed)][split]
            for seed in evaluated_seeds
            if str(seed) in per_seed_results and split in per_seed_results[str(seed)]
        }
        if not per_seed_split_metrics:
            continue
        all_seeds_metrics = _build_all_seeds_metrics(task, evaluated_seeds, per_seed_split_metrics)
        mean_results[split] = all_seeds_metrics

        out_path = f"train/{task}/{split}_metrics.json"
        with open(out_path, 'w') as f:
            json.dump(all_seeds_metrics, f, indent=2)
        print(f"Saved {split} metrics (all seeds) to {out_path}")

    return mean_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Gemma model on splits')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--task', type=str, choices=['timeseries', 'cellfate', 'division_time'], required=True)
    parser.add_argument('--seed_start', type=int, default=42, help='Starting seed for evaluation (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5, help='Number of sequential seeds to aggregate (default: 5)')
    parser.add_argument(
        '--plot_timeseries_distribution',
        action='store_true',
        help='For timeseries task, save LoRA distribution/scatter plot per seed.',
    )
    args = parser.parse_args()
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    
    # Run evaluation
    evaluate(
        task=args.task,
        seeds=seeds,
        plot_timeseries_distribution=args.plot_timeseries_distribution,
    )


