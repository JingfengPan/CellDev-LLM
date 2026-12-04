#!/usr/bin/env python3
"""
Purpose:
    Train classical ML heads directly on engineered gene/size tensors without Gemma embeddings for ``cellfate_allgenes``, ``division_time_allgenes``, and ``timeseries_allgenes``.

Used in the paper:
    Conventional baselines with age + size + gene inputs (rows "Machine learning" in Fig. 2b, "Conventional" in
    Supplementary Table 2, and the ridge-regression time-series comparison). Run with the defaults
    (``--features age_size_gene``, ``--predictors linear mlp_small``, no ``--time_index``).

Input:
    - CLI ``--datasets_path`` (default ``data/datasets``), ``--output_dir`` (default ``baseline_results``),
      ``--task`` multi-select or ``all``, ``--seed_start`` / ``--n_seeds``, ``--timeseries_model`` ``single`` | ``separate``,
      ``--predictors`` sklearn choices, ``--features`` ``age_size_gene`` | ``size_gene`` | ``gene`` (input features), ``--time_index``,
      ``--save_predictions`` ``all`` | ``test`` | ``none``, maintenance flag ``--regenerate_timeseries_no_embeddings_summary``.

Output:
    - Prediction JSON + ``comparison_summary.txt`` fragments under ``output_dir`` mirroring embedding pipeline naming for downstream harmonization.

Notes:
    - Runs on CPU without torch or transformers (only numpy + scikit-learn are required).
    - ``load_data_for_task`` / ``parse_timeseries_output`` are inlined from ``baseline_embeddings.py`` so it no longer has to be importable.
    - cellfate / division_time features concatenate every input time point, i.e. the same 5-time-point window
      that Gemma sees.
"""

import os
import sys
import json
import re
import argparse
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    f1_score, mean_squared_error, mean_absolute_error, roc_auc_score
)

try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore[reportMissingImports]
    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGBOOST = False
try:
    import torch
except Exception:
    torch = None

# Relative to the working directory (repo root), like the other scripts.
DEFAULT_DATASETS_PATH = os.path.join("data", "datasets")
DEFAULT_OUTPUT_DIR = "baseline_results"


def load_data_for_task(task: str, seed: int = 42, base_dir: str = None) -> Tuple[List[Dict], List[Dict]]:
    """Load ``{base_dir}/train/{task}_train_seed{seed}.jsonl`` and the matching test file.

    Inlined from ``baseline_embeddings.py`` (identical logic, explicit UTF-8 encoding).
    """
    if base_dir is None:
        base_dir = DEFAULT_DATASETS_PATH
    train_path = os.path.join(base_dir, "train", f"{task}_train_seed{seed}.jsonl")
    test_path = os.path.join(base_dir, "test", f"{task}_test_seed{seed}.jsonl")

    train_data = []
    test_data = []

    with open(train_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                train_data.append(json.loads(line))

    with open(test_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                test_data.append(json.loads(line))

    return train_data, test_data


def parse_timeseries_output(output_text: str, genes: List[str]) -> np.ndarray:
    """Parse all timepoint blocks of a timeseries output into one concatenated vector.

    Inlined from ``baseline_embeddings.py``. Per-timepoint order: [volume, surface_area, age, gene_*...].
    """
    blocks = [b.strip() for b in re.split(r'\|', output_text) if 'Time_' in b]
    vec_dim = 3 + len(genes)
    all_vecs: List[np.ndarray] = []

    for block in blocks:
        state = {}
        age = re.search(r'age=([\d.]+)', block)
        if age:
            state['age'] = float(int(round(float(age.group(1)))))
        vol = re.search(r'volume=([\d.]+)', block)
        if vol:
            state['volume'] = float(vol.group(1))
        sa = re.search(r'surface_area=([\d.]+)', block)
        if sa:
            state['surface_area'] = float(sa.group(1))
        for gene_name, gene_value in re.findall(r'gene_([\w.-]+)=([\d.]+)', block):
            state[f'gene_{gene_name}'] = float(gene_value)
        vec: List[float] = [
            float(state.get('volume', 0.0)),
            float(state.get('surface_area', 0.0)),
            float(state.get('age', 0.0)),
        ]
        for g in genes:
            vec.append(float(state.get(f'gene_{g}', 0.0)))
        all_vecs.append(np.array(vec, dtype=float))

    if not all_vecs:
        return np.zeros((vec_dim,), dtype=float)

    return np.concatenate(all_vecs, axis=0)


DEFAULT_TIMESERIES_OUTPUT_LENGTH = 5
# Per-time-point non-gene features kept for each --features option (genes are always included).
FEATURE_SET_PREFIX = {
    "age_size_gene": ['volume', 'surface_area', 'age'],
    "size_gene": ['volume', 'surface_area'],
    "gene": [],
}
MODEL_ORDER = ['linear', 'mlp_small', 'xgboost']
# XGBoost + sklearn: keep 1 job so MultiOutputRegressor does not spawn one Loky process per
# output (hundreds for timeseries). Also avoids many concurrent GPU contexts / OOM.
XGB_N_JOBS = 1
_XGB_DEVICE_MODE_CACHE = None


def _apply_xgb_device_params(kwargs: Dict[str, Any], mode: str) -> Dict[str, Any]:
    out = dict(kwargs)
    if mode == "cuda":
        out.update({"tree_method": "hist", "device": "cuda"})
    elif mode == "gpu_hist":
        out.update({"tree_method": "gpu_hist"})
    else:
        out.update({"tree_method": "hist", "device": "cpu"})
    return out


def _get_xgb_device_mode() -> str:
    """Pick a working XGBoost device mode once (cuda/gpu_hist/cpu)."""
    global _XGB_DEVICE_MODE_CACHE
    if _XGB_DEVICE_MODE_CACHE is not None:
        return _XGB_DEVICE_MODE_CACHE

    prefer_gpu = bool(torch is not None and torch.cuda.is_available())
    candidates = ["cuda", "gpu_hist", "cpu"] if prefer_gpu else ["cpu"]

    X_probe = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y_probe = np.array([0.0, 1.0, 1.5, 2.0], dtype=np.float32)
    base_probe = {
        "n_estimators": 1,
        "max_depth": 2,
        "learning_rate": 0.3,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 1,
    }
    for mode in candidates:
        try:
            probe = XGBRegressor(**_apply_xgb_device_params(base_probe, mode))
            probe.fit(X_probe, y_probe)
            _XGB_DEVICE_MODE_CACHE = mode
            print(f"Using XGBoost device mode: {mode}")
            return mode
        except Exception:
            continue

    _XGB_DEVICE_MODE_CACHE = "cpu"
    print("Using XGBoost device mode: cpu")
    return _XGB_DEVICE_MODE_CACHE


def _compute_classification_metrics(pred_data: Dict[str, Any], task: str = None, seed: int = 42, load_data_fn=None) -> Dict[str, Any]:
    """Compute classification metrics (embedded to avoid evaluate_embeddings_results umap dependency)."""
    train_pred_indices = np.array(pred_data.get('train_pred_indices', []))
    train_y_indices = np.array(pred_data.get('train_y_indices', []))
    train_outputs = pred_data.get('train_outputs', [])
    train_pred_strings = pred_data.get('train_pred_strings', [])
    train_proba = pred_data.get('train_proba')
    test_pred_indices = np.array(pred_data['test_pred_indices'])
    test_y_indices = np.array(pred_data['test_y_indices'])
    test_outputs = pred_data['test_outputs']
    test_pred_strings = pred_data['test_pred_strings']
    test_proba = pred_data.get('test_proba')
    num_classes = len(pred_data.get('classes', []))
    classes = pred_data.get('classes', [])

    def _metrics_for_set(pred_idx, y_idx, pred_str, outputs, proba):
        if len(pred_idx) == 0:
            return None
        acc = sum(1 for p, g in zip(pred_str, outputs) if p == g) / len(outputs) if outputs else 0.0
        acc_per_class, class_counts = [], []
        for i in range(num_classes):
            mask = y_idx == i
            cnt = int(np.sum(mask))
            class_counts.append(cnt)
            acc_per_class.append(float(np.sum((pred_idx == y_idx) & mask) / cnt) if cnt > 0 else None)
        acc_macro = float(np.mean([a for a in acc_per_class if a is not None])) if any(a is not None for a in acc_per_class) else None
        f1_macro = f1_score(y_idx, pred_idx, average='macro', labels=list(range(num_classes)), zero_division=0)
        f1_weighted = f1_score(y_idx, pred_idx, average='weighted', labels=list(range(num_classes)), zero_division=0)
        f1_per_class = f1_score(y_idx, pred_idx, average=None, labels=list(range(num_classes)), zero_division=0)
        auroc_macro = auroc_weighted = auroc_per_class = None
        if proba is not None:
            proba = np.array(proba)
            try:
                if proba.shape[1] == num_classes:
                    if num_classes > 2:
                        auroc_macro = roc_auc_score(y_idx, proba, average='macro', multi_class='ovr', labels=list(range(num_classes)))
                        auroc_weighted = roc_auc_score(y_idx, proba, average='weighted', multi_class='ovr', labels=list(range(num_classes)))
                        auroc_per_class = roc_auc_score(y_idx, proba, average=None, multi_class='ovr', labels=list(range(num_classes)))
                    else:
                        auroc_macro = roc_auc_score(y_idx, proba[:, 1])
                        auroc_weighted = auroc_macro
                        auroc_per_class = np.array([None, auroc_macro])
            except Exception:
                pass
        per_class = {}
        for i, cn in enumerate(classes):
            auroc_val = None
            if auroc_per_class is not None and i < len(auroc_per_class):
                v = auroc_per_class[i]
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    auroc_val = float(v)
            per_class[cn] = {'sample_count': class_counts[i], 'accuracy': acc_per_class[i], 'f1': float(f1_per_class[i]) if f1_per_class is not None and i < len(f1_per_class) else None, 'auroc': auroc_val}
        return {'accuracy': float(acc), 'accuracy_macro': acc_macro, 'f1_macro': float(f1_macro), 'f1_weighted': float(f1_weighted), 'auroc_macro': auroc_macro, 'auroc_weighted': auroc_weighted, 'per_class_metrics': per_class}

    train_m = _metrics_for_set(train_pred_indices, train_y_indices, train_pred_strings, train_outputs, train_proba)
    test_m = _metrics_for_set(test_pred_indices, test_y_indices, test_pred_strings, test_outputs, test_proba)

    phase_acc = None
    if load_data_fn and str(task).startswith("cellfate"):
        try:
            _, test_data = load_data_fn(task, seed=seed)
            if test_data and pred_data.get('test_pred_strings') and pred_data.get('test_outputs'):
                times = [int(re.findall(r"Time_(\d+):", item.get('input', ''))[-1]) if re.findall(r"Time_(\d+):", item.get('input', '')) else 0 for item in test_data]
                mn, mx = min(times), max(times)
                rng = mx - mn
                if rng == 0:
                    phase_acc = {'phase1': sum(1 for p, g in zip(pred_data['test_pred_strings'], pred_data['test_outputs']) if p == g) / len(pred_data['test_outputs']) if pred_data['test_outputs'] else 0, 'phase2': 0, 'phase3': 0, 'phase1_examples': len(test_data), 'phase2_examples': 0, 'phase3_examples': 0}
                else:
                    p1e, p2e = mn + rng/3, mn + 2*rng/3
                    ph = {'phase1': [], 'phase2': [], 'phase3': []}
                    for i, t in enumerate(times):
                        k = 'phase1' if t <= p1e else 'phase2' if t <= p2e else 'phase3'
                        ph[k].append((pred_data['test_pred_strings'][i], pred_data['test_outputs'][i]))
                    phase_acc = {}
                    for pn in ['phase1', 'phase2', 'phase3']:
                        lst = ph[pn]
                        phase_acc[pn] = sum(1 for pred, gold in lst if pred == gold) / len(lst) if lst else 0.0
                        phase_acc[f'{pn}_examples'] = len(lst)
        except Exception:
            phase_acc = {}

    r = {}
    if train_m:
        r.update({'train_accuracy': train_m['accuracy'], 'train_accuracy_macro': train_m['accuracy_macro'], 'train_f1_macro': train_m['f1_macro'], 'train_f1_weighted': train_m['f1_weighted'], 'train_auroc_macro': train_m['auroc_macro'], 'train_auroc_weighted': train_m['auroc_weighted'], 'train_per_class_metrics': train_m['per_class_metrics']})
    if test_m:
        r.update({'test_accuracy': test_m['accuracy'], 'test_accuracy_macro': test_m['accuracy_macro'], 'test_f1_macro': test_m['f1_macro'], 'test_f1_weighted': test_m['f1_weighted'], 'test_auroc_macro': test_m['auroc_macro'], 'test_auroc_weighted': test_m['auroc_weighted'], 'per_class_metrics': test_m['per_class_metrics']})
    if phase_acc:
        r['phase_accuracy'] = phase_acc
    return r


def extract_genes_from_input(input_text: str) -> List[str]:
    """Extract all gene names from input text (gene_X=value pattern). Returns sorted unique list."""
    genes = set()
    for block in input_text.split('|'):
        # Match full gene names, including dots and hyphens (e.g., eef-1a.1)
        for match in re.finditer(r'gene_([\w.-]+)=', block):
            genes.add(match.group(1))
    return sorted(list(genes))


def extract_features_from_input(
    input_text: str,
    gene_order: List[str],
    feature_set: str = "age_size_gene",
    include_time: bool = False,
) -> np.ndarray:
    """
    Extract feature vector from input text.
    
    Args:
        input_text: "Time_X: volume=..., surface_area=..., age=..., gene_g1=... | Time_Y: ..."
        gene_order: Ordered list of gene names for consistent feature ordering
        feature_set: "age_size_gene" (all), "size_gene" (drop age) or "gene" (drop age, volume, surface area)
        include_time: prepend the absolute ``Time_t`` index of each time point (default False)
    
    Returns:
        Feature array: [vol, sa, age, g1, g2, ...] per timepoint (minus dropped features), concatenated over all
        timepoints; with ``include_time`` the absolute ``Time_t`` index is prepended to each timepoint.
    """
    blocks = [b.strip() for b in re.split(r'\|', input_text) if 'Time_' in b]
    if not blocks:
        vec_dim = int(include_time) + len(FEATURE_SET_PREFIX[feature_set]) + len(gene_order)
        return np.zeros(vec_dim)

    def parse_block(block: str) -> np.ndarray:
        state = {}
        t = re.search(r'Time_(\d+)', block)
        time_index = float(t.group(1)) if t else 0.0
        vol = re.search(r'volume=([\d.]+)', block)
        state['volume'] = float(vol.group(1)) if vol else 0.0
        sa = re.search(r'surface_area=([\d.]+)', block)
        state['surface_area'] = float(sa.group(1)) if sa else 0.0
        age = re.search(r'age=([\d.]+)', block)
        if age:
            state["age"] = float(int(round(float(age.group(1)))))
        else:
            state["age"] = 0.0
        # Allow dots in gene names to keep alignment with dataset/embedding pipelines
        for gene_name, gene_value in re.findall(r'gene_([\w.-]+)=([\d.]+)', block):
            state[f'gene_{gene_name}'] = float(gene_value)
        vec = ([time_index] if include_time else []) + [state.get(k, 0.0) for k in FEATURE_SET_PREFIX[feature_set]]
        for g in gene_order:
            vec.append(state.get(f'gene_{g}', 0.0))
        return np.array(vec)

    return np.concatenate([parse_block(b) for b in blocks])


def get_gene_order_from_data(train_data: List[Dict], test_data: List[Dict]) -> List[str]:
    """Collect all unique genes from train and test data, return sorted order."""
    all_genes = set()
    for data in (train_data, test_data):
        for item in data:
            inp = item.get('input', '')
            all_genes.update(extract_genes_from_input(inp))
    return sorted(list(all_genes))


def _should_save_split(save_predictions: str, split: str) -> bool:
    """``all`` saves train+test prediction JSONs, ``test`` only test (train JSONs can be several GB), ``none`` neither."""
    return save_predictions == "all" or (save_predictions == "test" and split == "test")


def _resolve_predictor_types(predictors: List[str]) -> List[str]:
    """Validate predictor list from --predictors."""
    if 'xgboost' in predictors and not HAS_XGBOOST:
        raise ImportError("xgboost is not installed. Install with: pip install xgboost")
    return list(predictors)


def run_cellfate_no_embeddings(
    datasets_path: str,
    output_dir: str,
    seeds: List[int],
    predictor_types: List[str],
    task: str = "cellfate_allgenes",
    output_task_subdir: Optional[str] = None,
    save_predictions: str = "test",
    feature_set: str = "age_size_gene",
    include_time: bool = False,
) -> Dict[str, Any]:
    """Run cellfate baseline with raw features (all genes), no embeddings.

    ``task`` names jsonl files under datasets_path/train|test, e.g. cellfate_allgenes_train_seed42.jsonl.
    Features concatenate every input time point (same window as Gemma).
    """
    def _load_data(load_task, seed=42):
        return load_data_for_task(load_task, seed=seed, base_dir=datasets_path)

    all_seed_results = {pt: [] for pt in predictor_types}

    for seed in seeds:
        try:
            train_data, test_data = load_data_for_task(task, seed=seed, base_dir=datasets_path)
        except FileNotFoundError:
            print(f"  Dataset not found for {task} seed {seed} under {datasets_path}")
            continue

        gene_order = get_gene_order_from_data(train_data, test_data)
        print(f"  Seed {seed}: {len(gene_order)} genes, {len(train_data)} train, {len(test_data)} test")

        train_inputs = [item['input'] for item in train_data]
        test_inputs = [item['input'] for item in test_data]
        train_outputs = [item['output'] for item in train_data]
        test_outputs = [item['output'] for item in test_data]

        train_X = np.vstack([extract_features_from_input(inp, gene_order, feature_set, include_time) for inp in train_inputs])
        test_X = np.vstack([extract_features_from_input(inp, gene_order, feature_set, include_time) for inp in test_inputs])
        print(f"  Feature matrix: train {train_X.shape}, test {test_X.shape}")

        unique_labels = sorted(list(set(train_outputs + test_outputs)))
        label_to_idx = {l: i for i, l in enumerate(unique_labels)}
        train_y = np.array([label_to_idx[l] for l in train_outputs])
        test_y = np.array([label_to_idx[l] for l in test_outputs])

        scaler = StandardScaler()
        train_X_scaled = scaler.fit_transform(train_X)
        test_X_scaled = scaler.transform(test_X)

        for predictor_type in predictor_types:
            if predictor_type == 'linear':
                model = LogisticRegression(max_iter=1000, random_state=seed)
            elif predictor_type == 'mlp_small':
                model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
            else:
                n_classes = len(unique_labels)
                xgb_cls_kwargs = {
                    "n_estimators": 300,
                    "max_depth": 6,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": seed,
                    "n_jobs": XGB_N_JOBS,
                    "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
                }
                if n_classes > 2:
                    xgb_cls_kwargs.update({"objective": "multi:softprob", "num_class": n_classes})
                else:
                    xgb_cls_kwargs.update({"objective": "binary:logistic"})
                xgb_mode = _get_xgb_device_mode()
                model = XGBClassifier(**_apply_xgb_device_params(xgb_cls_kwargs, xgb_mode))

            model.fit(train_X_scaled, train_y)
            train_pred = model.predict(train_X_scaled)
            test_pred = model.predict(test_X_scaled)
            train_pred_str = [unique_labels[p] for p in train_pred]
            test_pred_str = [unique_labels[p] for p in test_pred]

            train_proba = model.predict_proba(train_X_scaled) if hasattr(model, 'predict_proba') else None
            test_proba = model.predict_proba(test_X_scaled) if hasattr(model, 'predict_proba') else None

            # Build prediction records for saving
            train_pred_records = [
                {'input': inp, 'gold_output': gold, 'pred_output': pred}
                for inp, gold, pred in zip(train_inputs, train_outputs, train_pred_str)
            ]
            test_pred_records = [
                {'input': inp, 'gold_output': gold, 'pred_output': pred}
                for inp, gold, pred in zip(test_inputs, test_outputs, test_pred_str)
            ]

            cache_key = f"{task}_no_embeddings"
            out_dir_name = output_task_subdir if output_task_subdir is not None else cache_key
            task_dir = os.path.join(output_dir, out_dir_name)
            os.makedirs(task_dir, exist_ok=True)

            for split, records, outputs, pred_str, pred_idx, proba in [
                ('train', train_pred_records, train_outputs, train_pred_str, train_pred, train_proba),
                ('test', test_pred_records, test_outputs, test_pred_str, test_pred, test_proba),
            ]:
                if not _should_save_split(save_predictions, split):
                    continue
                out_data = {
                    'task': task,
                    'task_type': 'classification',
                    'predictor_type': predictor_type,
                    'cache_key': cache_key,
                    'split': split,
                    'seed': seed,
                    'baseline_type': 'no_embeddings',
                    'predictions': records,
                    'num_classes': len(unique_labels),
                    'classes': unique_labels,
                    f'{split}_pred_strings': pred_str,
                    f'{split}_pred_indices': pred_idx.tolist(),
                    f'{split}_y_indices': [label_to_idx[o] for o in outputs],
                    f'{split}_outputs': outputs,
                }
                if proba is not None:
                    out_data[f'{split}_proba'] = proba.tolist()
                path = os.path.join(task_dir, f"{predictor_type}_{cache_key}_seed{seed}_{split}.json")
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(out_data, f, indent=2)

            # Compute metrics
            pred_data = {
                'train_pred_indices': train_pred, 'train_pred_strings': train_pred_str,
                'train_y_indices': [label_to_idx[o] for o in train_outputs], 'train_outputs': train_outputs,
                'train_proba': train_proba,
                'test_pred_indices': test_pred, 'test_pred_strings': test_pred_str,
                'test_y_indices': [label_to_idx[o] for o in test_outputs], 'test_outputs': test_outputs,
                'test_proba': test_proba,
                'classes': unique_labels, 'task': task,
            }
            metrics = _compute_classification_metrics(pred_data, task=task, seed=seed, load_data_fn=_load_data)
            metrics['predictor_type'] = predictor_type
            all_seed_results[predictor_type].append(metrics)

    return all_seed_results


def run_division_time_no_embeddings(
    datasets_path: str,
    output_dir: str,
    seeds: List[int],
    predictor_types: List[str],
    task: str = "division_time_allgenes",
    output_task_subdir: Optional[str] = None,
    save_predictions: str = "test",
    feature_set: str = "age_size_gene",
    include_time: bool = False,
) -> Dict[str, Any]:
    """Run division_time baseline with raw features (all genes), no embeddings.

    ``task`` selects jsonl prefixes under datasets_path, e.g. division_time_allgenes_train_seed42.jsonl.
    Features concatenate every input time point (same window as Gemma).
    """
    all_seed_results = {pt: [] for pt in predictor_types}

    for seed in seeds:
        try:
            train_data, test_data = load_data_for_task(task, seed=seed, base_dir=datasets_path)
        except FileNotFoundError:
            print(f"  Dataset not found for {task} seed {seed} under {datasets_path}")
            continue

        gene_order = get_gene_order_from_data(train_data, test_data)
        print(f"  Seed {seed}: {len(gene_order)} genes, {len(train_data)} train, {len(test_data)} test")

        train_X = np.vstack([extract_features_from_input(item['input'], gene_order, feature_set, include_time) for item in train_data])
        test_X = np.vstack([extract_features_from_input(item['input'], gene_order, feature_set, include_time) for item in test_data])
        print(f"  Feature matrix: train {train_X.shape}, test {test_X.shape}")
        train_y = np.array([float(item['output']) for item in train_data])
        test_y = np.array([float(item['output']) for item in test_data])

        valid_train = train_y >= 0
        valid_test = test_y >= 0
        train_X, train_y = train_X[valid_train], train_y[valid_train]
        test_X, test_y = test_X[valid_test], test_y[valid_test]

        scaler = StandardScaler()
        train_X_scaled = scaler.fit_transform(train_X)
        test_X_scaled = scaler.transform(test_X)

        for predictor_type in predictor_types:
            if predictor_type == 'linear':
                model = Ridge(alpha=1.0, random_state=seed)
            elif predictor_type == 'mlp_small':
                model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
            else:
                model = XGBRegressor(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=seed,
                    n_jobs=XGB_N_JOBS,
                    objective='reg:squarederror',
                    **_apply_xgb_device_params({}, _get_xgb_device_mode()),
                )

            # Match baseline_embeddings (use_target_scaling=True): fit on standardized targets, then invert.
            y_scaler = StandardScaler()
            model.fit(train_X_scaled, y_scaler.fit_transform(train_y.reshape(-1, 1)).ravel())
            train_pred = y_scaler.inverse_transform(model.predict(train_X_scaled).reshape(-1, 1)).ravel()
            test_pred = y_scaler.inverse_transform(model.predict(test_X_scaled).reshape(-1, 1)).ravel()

            # Match baseline_embeddings: nonnegative integer, clip to [0, 100]
            train_pred = np.clip(np.round(np.maximum(train_pred, 0.0)), 0.0, 100.0)
            test_pred = np.clip(np.round(np.maximum(test_pred, 0.0)), 0.0, 100.0)

            train_inputs = [item['input'] for item in train_data if float(item['output']) >= 0]
            test_inputs = [item['input'] for item in test_data if float(item['output']) >= 0]

            train_records = [{'input': inp, 'gold_output': str(g), 'pred_output': str(p)}
                            for inp, g, p in zip(train_inputs, train_y, train_pred)]
            test_records = [{'input': inp, 'gold_output': str(g), 'pred_output': str(p)}
                           for inp, g, p in zip(test_inputs, test_y, test_pred)]

            cache_key = f"{task}_no_embeddings"
            out_dir_name = output_task_subdir if output_task_subdir is not None else cache_key
            task_dir = os.path.join(output_dir, out_dir_name)
            os.makedirs(task_dir, exist_ok=True)

            for split, records, y, pred in [
                ('train', train_records, train_y, train_pred),
                ('test', test_records, test_y, test_pred),
            ]:
                if not _should_save_split(save_predictions, split):
                    continue
                out_data = {
                    'task': task,
                    'task_type': 'regression',
                    'predictor_type': predictor_type,
                    'cache_key': cache_key,
                    'split': split,
                    'seed': seed,
                    'baseline_type': 'no_embeddings',
                    'predictions': records,
                    f'{split}_pred': pred.tolist(),
                    f'{split}_y': y.tolist(),
                }
                path = os.path.join(task_dir, f"{predictor_type}_{cache_key}_seed{seed}_{split}.json")
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(out_data, f, indent=2)

            train_mse = float(mean_squared_error(train_y, train_pred))
            test_mse = float(mean_squared_error(test_y, test_pred))
            all_seed_results[predictor_type].append({
                'predictor_type': predictor_type,
                'train_mse': train_mse, 'test_mse': test_mse,
                'train_rmse': np.sqrt(train_mse), 'test_rmse': np.sqrt(test_mse),
                'train_mae': float(mean_absolute_error(train_y, train_pred)),
                'test_mae': float(mean_absolute_error(test_y, test_pred)),
            })

    return all_seed_results


def _per_timepoint_rmse_mae(
    y: np.ndarray, pred: np.ndarray, vec_dim: int
) -> Tuple[List[float], List[float]]:
    """Per-output-timepoint RMSE and MAE (uniform over features within each timepoint).

    Matches ``evaluate_embeddings_results.compute_regression_metrics`` for timeseries.
    """
    n_tp = y.shape[1] // vec_dim
    yr = y.reshape(len(y), n_tp, vec_dim)
    pr = pred.reshape(len(pred), n_tp, vec_dim)
    rmse_tp: List[float] = []
    mae_tp: List[float] = []
    for t in range(n_tp):
        mse_t = mean_squared_error(yr[:, t, :], pr[:, t, :])
        rmse_tp.append(float(np.sqrt(mse_t)))
        mae_tp.append(float(mean_absolute_error(yr[:, t, :], pr[:, t, :])))
    return rmse_tp, mae_tp


def _bundle_timeseries_no_embeddings_metrics(
    train_y: np.ndarray,
    train_pred: np.ndarray,
    test_y: np.ndarray,
    test_pred: np.ndarray,
    gene_order: List[str],
    vec_dim: int,
    predictor_type: str,
) -> Dict[str, Any]:
    """Aggregate metrics for one (predictor, seed) timeseries no-embeddings run."""
    train_mse = float(mean_squared_error(train_y, train_pred))
    test_mse = float(mean_squared_error(test_y, test_pred))
    train_rmse_tp, train_mae_tp = _per_timepoint_rmse_mae(train_y, train_pred, vec_dim)
    test_rmse_tp, test_mae_tp = _per_timepoint_rmse_mae(test_y, test_pred, vec_dim)

    train_y_std_per_feature: Dict[str, float] = {}
    test_y_std_per_feature: Dict[str, float] = {}
    individual_errors: Dict[str, Any] = {}
    num_timepoints = train_y.shape[1] // vec_dim
    for feat_idx, feat_name in enumerate(['volume', 'surface_area', 'age'] + [f'gene_{g}' for g in gene_order]):
        std_key = feat_name.replace('gene_', '') if feat_name.startswith('gene_') else feat_name
        train_vals: List[float] = []
        test_vals: List[float] = []
        train_errs: List[float] = []
        test_errs: List[float] = []
        for s in range(len(train_y)):
            for t in range(num_timepoints):
                idx = t * vec_dim + feat_idx
                if idx < train_y.shape[1]:
                    g, p = train_y[s, idx], train_pred[s, idx]
                    train_vals.append(float(g))
                    e = abs(g - p)
                    if not (np.isnan(e) or np.isinf(e)):
                        train_errs.append(float(e))
        for s in range(len(test_y)):
            for t in range(num_timepoints):
                idx = t * vec_dim + feat_idx
                if idx < test_y.shape[1]:
                    g, p = test_y[s, idx], test_pred[s, idx]
                    test_vals.append(float(g))
                    e = abs(g - p)
                    if not (np.isnan(e) or np.isinf(e)):
                        test_errs.append(float(e))
        train_vals_clean = [x for x in train_vals if not (np.isnan(x) or np.isinf(x))]
        test_vals_clean = [x for x in test_vals if not (np.isnan(x) or np.isinf(x))]
        train_y_std_per_feature[std_key] = float(np.std(train_vals_clean)) if train_vals_clean else 0.0
        test_y_std_per_feature[std_key] = float(np.std(test_vals_clean)) if test_vals_clean else 0.0
        train_rmse = float(np.sqrt(np.mean(np.array(train_errs) ** 2))) if train_errs else 0.0
        train_mae = float(np.mean(train_errs)) if train_errs else 0.0
        test_rmse = float(np.sqrt(np.mean(np.array(test_errs) ** 2))) if test_errs else 0.0
        test_mae = float(np.mean(test_errs)) if test_errs else 0.0
        individual_errors[feat_name] = {
            'train': {'rmse': train_rmse, 'mae': train_mae},
            'test': {'rmse': test_rmse, 'mae': test_mae},
        }

    return {
        'predictor_type': predictor_type,
        'train_mse': train_mse, 'test_mse': test_mse,
        'train_rmse': np.sqrt(train_mse), 'test_rmse': np.sqrt(test_mse),
        'train_mae': float(mean_absolute_error(train_y, train_pred)),
        'test_mae': float(mean_absolute_error(test_y, test_pred)),
        'train_rmse_per_timepoint': train_rmse_tp,
        'test_rmse_per_timepoint': test_rmse_tp,
        'train_mae_per_timepoint': train_mae_tp,
        'test_mae_per_timepoint': test_mae_tp,
        'individual_errors': individual_errors,
        'train_y_std_per_feature': train_y_std_per_feature,
        'test_y_std_per_feature': test_y_std_per_feature,
    }


def regenerate_timeseries_no_embeddings_summary_from_disk(
    output_dir: str,
    output_task_subdir: str = "timeseries_allgenes_no_embeddings",
) -> None:
    """Recompute ``comparison_summary.txt`` for timeseries no-embeddings from saved prediction JSONs."""
    cache_key = "timeseries_allgenes_no_embeddings"
    task_dir = os.path.join(output_dir, output_task_subdir)
    if not os.path.isdir(task_dir):
        print(f"  regenerate: missing {task_dir}")
        return
    seeds: set = set()
    predictors_found: set = set()
    for fn in os.listdir(task_dir):
        m = re.match(
            rf"^(linear|mlp_small|xgboost)_{re.escape(cache_key)}_seed(\d+)_test\.json$",
            fn,
        )
        if m:
            predictors_found.add(m.group(1))
            seeds.add(int(m.group(2)))
    if not seeds:
        print(f"  regenerate: no matching prediction files in {task_dir}")
        return
    results: Dict[str, List[Dict[str, Any]]] = {p: [] for p in MODEL_ORDER}

    def _load_one_seed_bundle(predictor: str, seed: int) -> Optional[Dict[str, Any]]:
        test_path = os.path.join(task_dir, f"{predictor}_{cache_key}_seed{seed}_test.json")
        train_path = os.path.join(task_dir, f"{predictor}_{cache_key}_seed{seed}_train.json")
        if not (os.path.isfile(test_path) and os.path.isfile(train_path)):
            return None
        try:
            with open(test_path, "r", encoding="utf-8") as f:
                td = json.load(f)
            with open(train_path, "r", encoding="utf-8") as f:
                trd = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
        test_y = np.asarray(td["test_y"], dtype=np.float64)
        test_pred = np.asarray(td["test_pred"], dtype=np.float64)
        train_y = np.asarray(trd["train_y"], dtype=np.float64)
        train_pred = np.asarray(trd["train_pred"], dtype=np.float64)
        preds = td.get("predictions") or []
        gold0 = preds[0].get("gold_output", "") if preds else ""
        gene_order = sorted(set(re.findall(r"gene_([\w.-]+)=", gold0)))
        vec_dim = 3 + len(gene_order)
        if train_y.ndim != 2 or test_y.ndim != 2:
            print(f"  regenerate: skip seed {seed} {predictor}: y not 2D")
            return None
        if train_y.shape[1] != test_y.shape[1] or train_y.shape[1] % vec_dim != 0:
            print(
                f"  regenerate: skip seed {seed} {predictor}: ncol={train_y.shape[1]} vec_dim={vec_dim}"
            )
            return None
        return _bundle_timeseries_no_embeddings_metrics(
            train_y, train_pred, test_y, test_pred, gene_order, vec_dim, predictor
        )

    seeds_sorted = sorted(seeds)
    max_workers = max(1, min(2, len(seeds_sorted)))
    for p in MODEL_ORDER:
        if p not in predictors_found:
            continue
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_load_one_seed_bundle, p, sd) for sd in seeds_sorted]
            for fut in as_completed(futs):
                b = fut.result()
                if b is not None:
                    results[p].append(b)
    if not any(results.values()):
        print("  regenerate: no metrics bundles produced")
        return
    build_and_save_summary(
        "timeseries_allgenes",
        "TIMESERIES ALL GENES",
        results,
        output_dir,
        task_type="regression",
        output_task_subdir=output_task_subdir,
    )
    print(f"  regenerate: wrote summary under {os.path.join(output_dir, output_task_subdir)}")


def run_timeseries_no_embeddings(
    datasets_path: str,
    output_dir: str,
    seeds: List[int],
    predictor_types: List[str],
    timeseries_model: str = "single",
    task: str = "timeseries_allgenes",
    output_task_subdir: Optional[str] = None,
    save_predictions: str = "test",
    feature_set: str = "age_size_gene",
    include_time: bool = False,
) -> Dict[str, Any]:
    """Run timeseries baseline with raw features (all genes), no embeddings.
    timeseries_model: "single" = one multi-output model (fast), "separate" = one model per (feature, timepoint) pair.

    ``task`` selects jsonl prefixes under datasets_path, e.g. timeseries_genes_train_seed42.jsonl.
    """
    all_seed_results = {pt: [] for pt in predictor_types}

    for seed in seeds:
        try:
            train_data, test_data = load_data_for_task(task, seed=seed, base_dir=datasets_path)
        except FileNotFoundError:
            print(f"  Dataset not found for {task} seed {seed} under {datasets_path}")
            continue

        gene_order = get_gene_order_from_data(train_data, test_data)
        vec_dim = 3 + len(gene_order)
        print(f"  Seed {seed}: {len(gene_order)} genes, vec_dim={vec_dim}, {len(train_data)} train, {len(test_data)} test")

        train_X = np.vstack([extract_features_from_input(item['input'], gene_order, feature_set, include_time) for item in train_data])
        test_X = np.vstack([extract_features_from_input(item['input'], gene_order, feature_set, include_time) for item in test_data])
        train_y = np.vstack([parse_timeseries_output(item['output'], genes=gene_order) for item in train_data])
        test_y = np.vstack([parse_timeseries_output(item['output'], genes=gene_order) for item in test_data])

        n_timepoints = train_y.shape[1] // vec_dim
        if n_timepoints != DEFAULT_TIMESERIES_OUTPUT_LENGTH:
            print(
                f"  Warning: detected {n_timepoints} output timepoints for timeseries, "
                f"expected {DEFAULT_TIMESERIES_OUTPUT_LENGTH}. "
                "Regenerate datasets with generate_dataset.py --output_length 5 if needed."
            )
        n_models = n_timepoints * vec_dim
        if timeseries_model == "single":
            print(f"  Training 1 multi-output model for {n_models} outputs ({n_timepoints} timepoints x {vec_dim} features)")
        else:
            print(f"  Training {n_models} independent models ({n_timepoints} timepoints x {vec_dim} features)")

        scaler = StandardScaler()
        train_X_scaled = scaler.fit_transform(train_X)
        test_X_scaled = scaler.transform(test_X)

        for predictor_type in predictor_types:
            if timeseries_model == "single":
                y_scaler = StandardScaler()
                train_y_scaled = y_scaler.fit_transform(train_y)
                test_y_scaled = y_scaler.transform(test_y)
                if predictor_type == 'linear':
                    model = Ridge(alpha=1.0, random_state=seed)
                elif predictor_type == 'mlp_small':
                    model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
                else:
                    model = MultiOutputRegressor(
                        XGBRegressor(
                            n_estimators=200,
                            max_depth=6,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            random_state=seed,
                            n_jobs=XGB_N_JOBS,
                            objective='reg:squarederror',
                            **_apply_xgb_device_params({}, _get_xgb_device_mode()),
                        ),
                        n_jobs=1,
                    )
                model.fit(train_X_scaled, train_y_scaled)
                train_pred = y_scaler.inverse_transform(model.predict(train_X_scaled))
                test_pred = y_scaler.inverse_transform(model.predict(test_X_scaled))
            else:
                all_train_preds = {}  # (t, feat_idx) -> (n_samples,)
                all_test_preds = {}

                for t in range(n_timepoints):
                    for feat_idx in range(vec_dim):
                        start_idx = t * vec_dim + feat_idx
                        train_y_single = train_y[:, start_idx]
                        test_y_single = test_y[:, start_idx]

                        if predictor_type == 'linear':
                            model = Ridge(alpha=1.0, random_state=seed)
                        elif predictor_type == 'mlp_small':
                            model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
                        else:
                            model = XGBRegressor(
                                n_estimators=200,
                                max_depth=6,
                                learning_rate=0.05,
                                subsample=0.8,
                                colsample_bytree=0.8,
                                random_state=seed,
                                n_jobs=XGB_N_JOBS,
                                objective='reg:squarederror',
                                **_apply_xgb_device_params({}, _get_xgb_device_mode()),
                            )

                        model.fit(train_X_scaled, train_y_single)
                        all_train_preds[(t, feat_idx)] = model.predict(train_X_scaled)
                        all_test_preds[(t, feat_idx)] = model.predict(test_X_scaled)

                # Combine predictions into full vector format
                def combine_predictions(all_preds):
                    n_samples = len(next(iter(all_preds.values())))
                    combined = []
                    for i in range(n_samples):
                        sample = []
                        for t in range(n_timepoints):
                            for feat_idx in range(vec_dim):
                                sample.append(all_preds[(t, feat_idx)][i])
                        combined.append(sample)
                    return np.array(combined)

                train_pred = combine_predictions(all_train_preds)
                test_pred = combine_predictions(all_test_preds)

            # Apply constraints: volume/surface_area >= 10, age/genes >= 0
            for i in range(len(train_pred)):
                for t in range(n_timepoints):
                    start = t * vec_dim
                    train_pred[i, start] = max(train_pred[i, start], 10.0)
                    train_pred[i, start + 1] = max(train_pred[i, start + 1], 10.0)
                    train_pred[i, start + 2] = float(
                        max(int(round(train_pred[i, start + 2])), 0)
                    )
                    train_pred[i, start + 3:start + vec_dim] = np.maximum(train_pred[i, start + 3:start + vec_dim], 0)
            for i in range(len(test_pred)):
                for t in range(n_timepoints):
                    start = t * vec_dim
                    test_pred[i, start] = max(test_pred[i, start], 10.0)
                    test_pred[i, start + 1] = max(test_pred[i, start + 1], 10.0)
                    test_pred[i, start + 2] = float(
                        max(int(round(test_pred[i, start + 2])), 0)
                    )
                    test_pred[i, start + 3:start + vec_dim] = np.maximum(test_pred[i, start + 3:start + vec_dim], 0)

            train_inputs = [item['input'] for item in train_data]
            test_inputs = [item['input'] for item in test_data]
            train_outputs = [item['output'] for item in train_data]
            test_outputs = [item['output'] for item in test_data]

            def vec_to_output_str(vec: np.ndarray, last_time: int) -> str:
                n_tp = len(vec) // vec_dim
                parts = []
                for i in range(n_tp):
                    start = i * vec_dim
                    end = (i + 1) * vec_dim
                    if end > len(vec):
                        break
                    v = vec[start:end]
                    t = last_time + i + 1
                    vol = v[0] if not (np.isnan(v[0]) or np.isinf(v[0])) else 0.0
                    sa = v[1] if not (np.isnan(v[1]) or np.isinf(v[1])) else 0.0
                    age_val = (
                        int(round(v[2]))
                        if not (np.isnan(v[2]) or np.isinf(v[2]))
                        else 0
                    )
                    ps = [f"volume={vol:.4f}", f"surface_area={sa:.4f}", f"age={age_val}"]
                    for j, g in enumerate(gene_order):
                        if 3 + j < len(v):
                            gv = v[3 + j]
                            if gv != 0 and not (np.isnan(gv) or np.isinf(gv)):
                                ps.append(f"gene_{g}={gv:.4f}")
                    parts.append(f"Time_{t}: " + ", ".join(ps))
                return " | ".join(parts)

            # Text predictions are only needed for saved JSONs; building them for every training row is slow and
            # memory-hungry, so skip splits that will not be written.
            train_pred_str = []
            if _should_save_split(save_predictions, 'train'):
                for i, inp in enumerate(train_inputs):
                    t_matches = re.findall(r'Time_(\d+)', inp)
                    last_t = int(t_matches[-1]) if t_matches else 0
                    train_pred_str.append(vec_to_output_str(train_pred[i], last_t))
            test_pred_str = []
            if _should_save_split(save_predictions, 'test'):
                for i, inp in enumerate(test_inputs):
                    t_matches = re.findall(r'Time_(\d+)', inp)
                    last_t = int(t_matches[-1]) if t_matches else 0
                    test_pred_str.append(vec_to_output_str(test_pred[i], last_t))

            train_records = [{'input': inp, 'gold_output': g, 'pred_output': p}
                            for inp, g, p in zip(train_inputs, train_outputs, train_pred_str)]
            test_records = [{'input': inp, 'gold_output': g, 'pred_output': p}
                           for inp, g, p in zip(test_inputs, test_outputs, test_pred_str)]

            cache_key = f"{task}_no_embeddings"
            out_dir_name = output_task_subdir if output_task_subdir is not None else cache_key
            task_dir = os.path.join(output_dir, out_dir_name)
            os.makedirs(task_dir, exist_ok=True)

            for split, records, y, pred, pred_str in [
                ('train', train_records, train_y, train_pred, train_pred_str),
                ('test', test_records, test_y, test_pred, test_pred_str),
            ]:
                if not _should_save_split(save_predictions, split):
                    continue
                out_data = {
                    'task': task,
                    'task_type': 'regression',
                    'predictor_type': predictor_type,
                    'cache_key': cache_key,
                    'split': split,
                    'seed': seed,
                    'baseline_type': 'no_embeddings',
                    'predictions': records,
                    f'{split}_pred': pred.tolist(),
                    f'{split}_y': y.tolist(),
                }
                path = os.path.join(task_dir, f"{predictor_type}_{cache_key}_seed{seed}_{split}.json")
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(out_data, f, indent=2)

            all_seed_results[predictor_type].append(
                _bundle_timeseries_no_embeddings_metrics(
                    train_y, train_pred, test_y, test_pred, gene_order, vec_dim, predictor_type
                )
            )

    return all_seed_results


_MODEL_ROW_RE = re.compile(r"^([a-zA-Z0-9_]+)\s+\|")


def _parse_no_embeddings_summary_file(
    path: str, task_type: str, task_name: str
) -> Optional[Dict[str, Any]]:
    """Parse an existing no-embeddings comparison_summary.txt for merge (predictor rows / blocks)."""
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    # Short files are valid (e.g. division_time with only linear + mlp rows is ~7 lines).
    if len(lines) < 3:
        return None
    head_blob = "\n".join(lines[: min(5, len(lines))]).upper()
    if "NO EMBEDDINGS" not in head_blob:
        return None

    def parse_metric_table(start_substr: str) -> Dict[str, str]:
        rows: Dict[str, str] = {}
        try:
            i = next(j for j, ln in enumerate(lines) if start_substr in ln)
        except StopIteration:
            return rows
        i += 2  # skip "Model | ..." header and dash line
        if i < len(lines) and set(lines[i].strip()) == {"-"}:
            i += 1
        while i < len(lines) and lines[i].strip():
            m = _MODEL_ROW_RE.match(lines[i])
            if m and m.group(1) in MODEL_ORDER:
                rows[m.group(1)] = lines[i]
            i += 1
        return rows

    out: Dict[str, Any] = {
        "macro": {},
        "weighted": {},
        "per_class": {},
        "regression": {},
        "per_feature": {},
    }

    if task_type == "classification":
        out["macro"] = parse_metric_table("Macro-Averaged Metrics")
        out["weighted"] = parse_metric_table("Weighted-Averaged Metrics")
        try:
            pc = next(j for j, ln in enumerate(lines) if ln.strip() == "Per-Class Metrics:")
        except StopIteration:
            pc = -1
        if pc >= 0:
            i = pc + 1
            while i < len(lines):
                ln = lines[i].lstrip("\n\r\t ")
                m = re.match(r"^\s*(linear|mlp_small|xgboost):\s*$", ln)
                if not m:
                    i += 1
                    continue
                model = m.group(1)
                block: List[str] = [lines[i]]
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    if re.match(r"^\s*(linear|mlp_small|xgboost):\s*$", nxt.lstrip("\n\r\t ")):
                        break
                    block.append(nxt)
                    i += 1
                out["per_class"][model] = block
    else:
        # Regression header line contains Train-RMSE (distinct from classification tables).
        try:
            ri = next(j for j, ln in enumerate(lines) if "Train-RMSE" in ln and "Test-RMSE" in ln and "Model" in ln)
        except StopIteration:
            ri = -1
        if ri >= 0:
            rows: Dict[str, str] = {}
            i = ri + 1
            while i < len(lines) and set(lines[i].strip()) == {"-"}:
                i += 1
            while i < len(lines) and lines[i].strip():
                if "Per-Feature Errors" in lines[i]:
                    break
                m = _MODEL_ROW_RE.match(lines[i])
                if m and m.group(1) in MODEL_ORDER:
                    rows[m.group(1)] = lines[i]
                i += 1
            out["regression"] = rows
        if str(task_name).startswith("timeseries"):
            try:
                pf = next(j for j, ln in enumerate(lines) if "Per-Feature Errors" in ln)
            except StopIteration:
                pf = -1
            if pf >= 0:
                i = pf + 1
                while i < len(lines):
                    ln = lines[i]
                    raw = ln.lstrip("\n\r\t ")
                    m = re.match(r"^(linear|mlp_small|xgboost):\s*$", raw)
                    if not m:
                        i += 1
                        continue
                    model = m.group(1)
                    block = [lines[i]]
                    i += 1
                    while i < len(lines):
                        nxt = lines[i]
                        raw_n = nxt.lstrip("\n\r\t ")
                        if re.match(r"^(linear|mlp_small|xgboost):\s*$", raw_n):
                            break
                        block.append(nxt)
                        i += 1
                    out["per_feature"][model] = block
    return out


def build_and_save_summary(
    task_name: str,
    task_display: str,
    results: Dict[str, List[Dict]],
    output_dir: str,
    task_type: str = 'classification',
    output_task_subdir: Optional[str] = None,
) -> None:
    """Build comparison_summary.txt in the format of cellfate_no_embeddings.

    Merges with an existing comparison_summary.txt so predictors from a previous
    run (e.g. linear, mlp_small) are kept when this run only updates one predictor
    (e.g. xgboost). New results override the same predictor name.
    """
    task_folder = output_task_subdir if output_task_subdir is not None else f"{task_name}_no_embeddings"
    save_dir = os.path.join(output_dir, task_folder)
    os.makedirs(save_dir, exist_ok=True)
    summary_path = os.path.join(save_dir, "comparison_summary.txt")
    prev = _parse_no_embeddings_summary_file(summary_path, task_type, task_name)

    lines = []
    lines.append("=" * 80)
    lines.append(f"{task_display.upper()} NO EMBEDDINGS BASELINE SUMMARY")
    lines.append("=" * 80)
    lines.append("")

    def fmt_pct(v, s):
        if v is None:
            return "N/A"
        if s and s > 0:
            return f"{v*100:.2f}±{s*100:.2f}%"
        return f"{v*100:.2f}%"

    new_macro: Dict[str, str] = {}
    new_weighted: Dict[str, str] = {}
    new_per_class: Dict[str, List[str]] = {}
    new_regression: Dict[str, str] = {}
    new_per_feature: Dict[str, List[str]] = {}

    if task_type == 'classification':
        for predictor_type in MODEL_ORDER:
            seed_results = results.get(predictor_type, [])
            if not seed_results:
                continue

            def agg(key):
                vals = [r.get(key) for r in seed_results if r.get(key) is not None]
                return (float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0) if vals else (None, None)

            train_acc_macro, train_acc_macro_std = agg('train_accuracy_macro')
            test_acc_macro, test_acc_macro_std = agg('test_accuracy_macro')
            train_f1, train_f1_std = agg('train_f1_macro')
            test_f1, test_f1_std = agg('test_f1_macro')
            train_auroc, train_auroc_std = agg('train_auroc_macro')
            test_auroc, test_auroc_std = agg('test_auroc_macro')
            new_macro[predictor_type] = (
                f"{predictor_type:<12} | {fmt_pct(train_acc_macro, train_acc_macro_std):<12} | {fmt_pct(test_acc_macro, test_acc_macro_std):<12} | "
                f"{fmt_pct(train_f1, train_f1_std):<12} | {fmt_pct(test_f1, test_f1_std):<12} | "
                f"{fmt_pct(train_auroc, train_auroc_std):<14} | {fmt_pct(test_auroc, test_auroc_std):<14}"
            )

            train_acc, train_acc_std = agg('train_accuracy')
            test_acc, test_acc_std = agg('test_accuracy')
            train_f1w, train_f1w_std = agg('train_f1_weighted')
            test_f1w, test_f1w_std = agg('test_f1_weighted')
            train_auroc_w, train_auroc_w_std = agg('train_auroc_weighted')
            test_auroc_w, test_auroc_w_std = agg('test_auroc_weighted')
            new_weighted[predictor_type] = (
                f"{predictor_type:<12} | {fmt_pct(train_acc, train_acc_std):<12} | {fmt_pct(test_acc, test_acc_std):<12} | "
                f"{fmt_pct(train_f1w, train_f1w_std):<12} | {fmt_pct(test_f1w, test_f1w_std):<12} | "
                f"{fmt_pct(train_auroc_w, train_auroc_w_std):<14} | {fmt_pct(test_auroc_w, test_auroc_w_std):<14}"
            )

            pc_lines: List[str] = [f"\n  {predictor_type}:"]
            per_class = seed_results[0].get('per_class_metrics', {})
            train_per_class = seed_results[0].get('train_per_class_metrics', {})
            if per_class or train_per_class:
                pc_header = (
                    f"  {'Class':<12} | {'Train-N':<9} | {'Test-N':<8} | {'Train-Acc':<12} | {'Test-Acc':<12} | "
                    f"{'Train-F1':<12} | {'Test-F1':<12} | {'Train-AUROC':<12} | {'Test-AUROC':<12}"
                )
                pc_lines.append(pc_header)
                pc_lines.append("  " + "-" * (len(pc_header) - 2))
                for class_name in sorted(set(per_class.keys()) | set(train_per_class.keys())):
                    tc = train_per_class.get(class_name, {})
                    tstc = per_class.get(class_name, {})
                    train_n = tc.get('sample_count', 0)
                    test_n = tstc.get('sample_count', 0)
                    train_acc = tc.get('accuracy')
                    test_acc = tstc.get('accuracy')
                    train_f1c = tc.get('f1')
                    test_f1c = tstc.get('f1')
                    train_auroc = tc.get('auroc')
                    test_auroc = tstc.get('auroc')
                    train_acc_str = f"{train_acc*100:>10.2f}%" if train_acc is not None else "N/A".rjust(12)
                    test_acc_str = f"{test_acc*100:>10.2f}%" if test_acc is not None else "N/A".rjust(12)
                    train_f1_str = f"{train_f1c*100:>10.2f}%" if train_f1c is not None else "N/A".rjust(12)
                    test_f1_str = f"{test_f1c*100:>10.2f}%" if test_f1c is not None else "N/A".rjust(12)
                    train_auroc_ok = train_auroc is not None and not (
                        isinstance(train_auroc, float) and np.isnan(train_auroc)
                    )
                    test_auroc_ok = test_auroc is not None and not (
                        isinstance(test_auroc, float) and np.isnan(test_auroc)
                    )
                    train_auroc_str = f"{train_auroc*100:>10.2f}%" if train_auroc_ok else "N/A".rjust(12)
                    test_auroc_str = f"{test_auroc*100:>10.2f}%" if test_auroc_ok else "N/A".rjust(12)
                    pc_lines.append(
                        f"  {class_name:<12} | {train_n:>9} | {test_n:>8} | {train_acc_str} | {test_acc_str} | "
                        f"{train_f1_str} | {test_f1_str} | {train_auroc_str} | {test_auroc_str}"
                    )

            phase_acc = seed_results[0].get('phase_accuracy', {})
            if phase_acc:
                pc_lines.append(f"\n  {predictor_type} - Phase Accuracy (by time stage):")
                for phase in ['phase1', 'phase2', 'phase3']:
                    acc = phase_acc.get(phase, 0) or 0
                    n = phase_acc.get(f'{phase}_examples', 0)
                    label = {'phase1': 'Phase 1 (Early)', 'phase2': 'Phase 2 (Middle)', 'phase3': 'Phase 3 (Late)'}[phase]
                    pc_lines.append(f"    {label}: {acc*100:.2f}% ({n} examples)")
            new_per_class[predictor_type] = pc_lines

        macro_m = {**(prev or {}).get("macro", {}), **new_macro}
        weighted_m = {**(prev or {}).get("weighted", {}), **new_weighted}
        per_class_m = {**(prev or {}).get("per_class", {}), **new_per_class}

        lines.append("Macro-Averaged Metrics (Equal Weight per Class):")
        lines.append(f"{'Model':<12} | {'Train-Acc':<12} | {'Test-Acc':<12} | {'Train-F1':<12} | {'Test-F1':<12} | {'Train-AUROC':<14} | {'Test-AUROC':<14}")
        lines.append("-" * 96)
        for predictor_type in MODEL_ORDER:
            row = macro_m.get(predictor_type)
            if row:
                lines.append(row)
        lines.append("")
        lines.append("Weighted-Averaged Metrics (Weighted by Sample Count):")
        lines.append(f"{'Model':<12} | {'Train-Acc':<12} | {'Test-Acc':<12} | {'Train-F1':<12} | {'Test-F1':<12} | {'Train-AUROC':<14} | {'Test-AUROC':<14}")
        lines.append("-" * 96)
        for predictor_type in MODEL_ORDER:
            row = weighted_m.get(predictor_type)
            if row:
                lines.append(row)
        lines.append("")
        lines.append("Per-Class Metrics:")
        for predictor_type in MODEL_ORDER:
            block = per_class_m.get(predictor_type)
            if block:
                lines.extend(block)

    else:
        for predictor_type in MODEL_ORDER:
            seed_results = results.get(predictor_type, [])
            if not seed_results:
                continue

            def agg(key):
                vals = [r.get(key) for r in seed_results if r.get(key) is not None]
                return (float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0) if vals else (None, None)

            train_rmse, train_rmse_std = agg('train_rmse')
            test_rmse, test_rmse_std = agg('test_rmse')
            train_mae, train_mae_std = agg('train_mae')
            test_mae, test_mae_std = agg('test_mae')

            def fmt(v, s):
                if v is None:
                    return "N/A"
                if s and s > 0:
                    return f"{v:.4f}±{s:.4f}"
                return f"{v:.4f}"

            new_regression[predictor_type] = (
                f"{predictor_type:<12} | {fmt(train_rmse, train_rmse_std):<12} | {fmt(test_rmse, test_rmse_std):<12} | "
                f"{fmt(train_mae, train_mae_std):<12} | {fmt(test_mae, test_mae_std):<12}"
            )

        regression_m = {**(prev or {}).get("regression", {}), **new_regression}

        lines.append(f"{'Model':<12} | {'Train-RMSE':<12} | {'Test-RMSE':<12} | {'Train-MAE':<12} | {'Test-MAE':<12}")
        lines.append("-" * 64)
        for predictor_type in MODEL_ORDER:
            row = regression_m.get(predictor_type)
            if row:
                lines.append(row)

        if str(task_name).startswith("timeseries"):
            # Per-timepoint RMSE/MAE (mean ± std across seeds; same layout as embedding summary)
            def _agg_tp_col(
                seed_results: List[Dict[str, Any]], key: str, t_idx: int
            ) -> Tuple[Optional[float], Optional[float]]:
                vals = [
                    float(sr[key][t_idx])
                    for sr in seed_results
                    if sr.get(key) is not None and len(sr[key]) > t_idx
                ]
                if not vals:
                    return None, None
                return float(np.mean(vals)), float(np.std(vals)) if len(vals) > 1 else 0.0

            def _fmt_tp_cell(v: Optional[float], s: Optional[float]) -> str:
                if v is None:
                    return "N/A"
                if s is not None and s > 0:
                    return f"{v:.4f}±{s:.4f}"
                return f"{v:.4f}"

            tp_header = (
                f"{'Model':<12} | {'Timepoint':<12} | {'Train-RMSE':<12} | {'Test-RMSE':<12} | "
                f"{'Train-MAE':<12} | {'Test-MAE':<12}"
            )
            for predictor_type in MODEL_ORDER:
                seed_results = results.get(predictor_type, [])
                if not seed_results or not seed_results[0].get("train_rmse_per_timepoint"):
                    continue
                n_tp = len(seed_results[0]["train_rmse_per_timepoint"])
                lines.append("")
                lines.append(tp_header)
                lines.append("-" * len(tp_header))
                for t in range(n_tp):
                    tr, trs = _agg_tp_col(seed_results, "train_rmse_per_timepoint", t)
                    ter, ters = _agg_tp_col(seed_results, "test_rmse_per_timepoint", t)
                    tm, tms = _agg_tp_col(seed_results, "train_mae_per_timepoint", t)
                    tem, tems = _agg_tp_col(seed_results, "test_mae_per_timepoint", t)
                    tp_label = f"t+{t + 1}"
                    model_col = predictor_type if t == 0 else ""
                    lines.append(
                        f"{model_col:<12} | {tp_label:<12} | {_fmt_tp_cell(tr, trs):<12} | {_fmt_tp_cell(ter, ters):<12} | "
                        f"{_fmt_tp_cell(tm, tms):<12} | {_fmt_tp_cell(tem, tems):<12}"
                    )

            for predictor_type in MODEL_ORDER:
                seed_results = results.get(predictor_type, [])
                if not seed_results:
                    continue
                individual_errors = seed_results[0].get('individual_errors')
                train_std_per_feat = seed_results[0].get('train_y_std_per_feature', {})
                test_std_per_feat = seed_results[0].get('test_y_std_per_feature', {})
                if not individual_errors:
                    continue
                agg_errors = {}
                for feat_name in individual_errors:
                    train_rmse_list = [r.get('individual_errors', {}).get(feat_name, {}).get('train', {}).get('rmse') for r in seed_results]
                    train_mae_list = [r.get('individual_errors', {}).get(feat_name, {}).get('train', {}).get('mae') for r in seed_results]
                    test_rmse_list = [r.get('individual_errors', {}).get(feat_name, {}).get('test', {}).get('rmse') for r in seed_results]
                    test_mae_list = [r.get('individual_errors', {}).get(feat_name, {}).get('test', {}).get('mae') for r in seed_results]
                    train_rmse_list = [x for x in train_rmse_list if x is not None]
                    train_mae_list = [x for x in train_mae_list if x is not None]
                    test_rmse_list = [x for x in test_rmse_list if x is not None]
                    test_mae_list = [x for x in test_mae_list if x is not None]
                    agg_errors[feat_name] = {
                        'train': {'rmse': float(np.mean(train_rmse_list)) if train_rmse_list else 0.0, 'mae': float(np.mean(train_mae_list)) if train_mae_list else 0.0},
                        'test': {'rmse': float(np.mean(test_rmse_list)) if test_rmse_list else 0.0, 'mae': float(np.mean(test_mae_list)) if test_mae_list else 0.0},
                    }
                pf_lines: List[str] = [f"\n  {predictor_type}:"]
                feat_header = f"  {'Feature':<18} | {'Train-SD':<11} | {'Test-SD':<10} | {'Train-RMSE':<12} | {'Test-RMSE':<11} | {'Train-MAE':<12} | {'Test-MAE':<11}"
                pf_lines.append(feat_header)
                pf_lines.append("  " + "-" * (len(feat_header) - 2))
                for feature_name in sorted(agg_errors.keys()):
                    feat_errors = agg_errors[feature_name]
                    train_rmse = feat_errors.get('train', {}).get('rmse', 0.0)
                    train_mae = feat_errors.get('train', {}).get('mae', 0.0)
                    test_rmse = feat_errors.get('test', {}).get('rmse', 0.0)
                    test_mae = feat_errors.get('test', {}).get('mae', 0.0)
                    std_key = feature_name.replace('gene_', '') if feature_name.startswith('gene_') else feature_name
                    train_sd = train_std_per_feat.get(std_key)
                    test_sd = test_std_per_feat.get(std_key)
                    train_sd_str = f"{train_sd:>8.4f}" if train_sd is not None else "N/A"
                    test_sd_str = f"{test_sd:>7.4f}" if test_sd is not None else "N/A"
                    pf_lines.append(
                        f"  {feature_name:<18} | {train_sd_str} | {test_sd_str} | {train_rmse:>10.4f} | {test_rmse:>9.4f} | {train_mae:>10.4f} | {test_mae:>9.4f}"
                    )
                new_per_feature[predictor_type] = pf_lines

            per_feature_m = {**(prev or {}).get("per_feature", {}), **new_per_feature}
            if any(per_feature_m.get(m) for m in MODEL_ORDER):
                lines.append("")
                lines.append("Per-Feature Errors (RMSE/MAE) and SDs:")
                for predictor_type in MODEL_ORDER:
                    block = per_feature_m.get(predictor_type)
                    if block:
                        lines.extend(block)

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Saved summary to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description='ML baseline (no embeddings) for cellfate, division_time, timeseries with all genes')
    parser.add_argument('--datasets_path', type=str, default=DEFAULT_DATASETS_PATH,
                        help=f'Folder containing train/ and test/ jsonl files (default: {DEFAULT_DATASETS_PATH})')
    parser.add_argument('--output_dir', type=str, default=DEFAULT_OUTPUT_DIR,
                        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR})')
    parser.add_argument('--task', type=str, nargs='+', default=['all'],
                        choices=['cellfate_allgenes', 'division_time_allgenes', 'timeseries_allgenes', 'all'],
                        help='Task(s) to run (default: all)')
    parser.add_argument('--features', type=str, default='age_size_gene', choices=list(FEATURE_SET_PREFIX),
                        help='Input features per time point: age_size_gene (default), '
                             'size_gene (no age) or gene (genes only), matching the heatmap feature-ablation columns.')
    parser.add_argument('--time_index', action='store_true',
                        help='Also include the absolute Time_t index of each input time point as a feature '
                             '(off by default). Results go to *_time folders.')
    parser.add_argument('--save_predictions', type=str, default='test', choices=['all', 'test', 'none'],
                        help='Which per-seed prediction JSONs to write (default: test; "all" also writes the large train JSONs, '
                             'which --regenerate_timeseries_no_embeddings_summary needs).')
    parser.add_argument('--seed_start', type=int, default=42)
    parser.add_argument('--n_seeds', type=int, default=5)
    parser.add_argument('--timeseries_model', type=str, default='single', choices=['single', 'separate'],
                        help='Timeseries: "single" = one multi-output model (fast), "separate" = one model per (feature, timepoint)')
    parser.add_argument(
        '--predictors',
        type=str,
        nargs='+',
        default=['linear', 'mlp_small'],
        choices=['linear', 'mlp_small', 'xgboost'],
        help='Predictor(s) to run (default: linear mlp_small; xgboost runs on CPU if installed).',
    )
    parser.add_argument(
        '--regenerate_timeseries_no_embeddings_summary',
        action='store_true',
        help='Only rewrite timeseries_allgenes_no_embeddings/comparison_summary.txt from saved JSONs (no training).',
    )
    args = parser.parse_args()

    if args.regenerate_timeseries_no_embeddings_summary:
        regenerate_timeseries_no_embeddings_summary_from_disk(args.output_dir)
        print("Done (--regenerate_timeseries_no_embeddings_summary).")
        return

    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    predictor_types = _resolve_predictor_types(args.predictors)
    datasets_path = os.path.abspath(args.datasets_path)
    output_dir = os.path.abspath(args.output_dir)
    tasks = ['cellfate_allgenes', 'division_time_allgenes', 'timeseries_allgenes'] if 'all' in args.task else args.task

    print(f"Datasets: {datasets_path}")
    print(f"Output:   {output_dir}")
    print(f"Tasks: {tasks} | seeds: {seeds} | predictors: {predictor_types} | features: {args.features} | "
          f"time index: {args.time_index}")
    # Non-default feature sets get their own folder so ablation runs never overwrite the main results.
    feat_suffix = "" if args.features == "age_size_gene" else f"_{args.features}"
    include_time = args.time_index
    feat_suffix += "_time" if include_time else ""

    # Fail early with a clear message if any dataset file is missing.
    missing = [
        os.path.join(datasets_path, split, f"{task}_{split}_seed{seed}.jsonl")
        for task in tasks for seed in seeds for split in ("train", "test")
        if not os.path.isfile(os.path.join(datasets_path, split, f"{task}_{split}_seed{seed}.jsonl"))
    ]
    if missing:
        print("Missing dataset files:")
        for path in missing:
            print(f"  {path}")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    for task in tasks:
        print(f"\n{'='*80}")
        print(f"Running {task.upper()} (no embeddings, all genes)")
        print(f"{'='*80}")

        if task == 'cellfate_allgenes':
            subdir = f"cellfate_allgenes_no_embeddings{feat_suffix}"
            results = run_cellfate_no_embeddings(
                datasets_path, output_dir, seeds, predictor_types=predictor_types, output_task_subdir=subdir,
                save_predictions=args.save_predictions, feature_set=args.features, include_time=include_time)
            build_and_save_summary('cellfate_allgenes', 'CELLFATE ALL GENES', results, output_dir,
                                   task_type='classification', output_task_subdir=subdir)
        elif task == 'division_time_allgenes':
            subdir = f"division_time_allgenes_no_embeddings{feat_suffix}"
            results = run_division_time_no_embeddings(
                datasets_path, output_dir, seeds, predictor_types=predictor_types, output_task_subdir=subdir,
                save_predictions=args.save_predictions, feature_set=args.features, include_time=include_time)
            build_and_save_summary('division_time_allgenes', 'DIVISION_TIME ALL GENES', results, output_dir,
                                   task_type='regression', output_task_subdir=subdir)
        elif task == 'timeseries_allgenes':
            subdir = f"timeseries_allgenes_no_embeddings{feat_suffix}"
            results = run_timeseries_no_embeddings(
                datasets_path, output_dir, seeds, predictor_types=predictor_types,
                timeseries_model=args.timeseries_model, output_task_subdir=subdir,
                save_predictions=args.save_predictions, feature_set=args.features, include_time=include_time)
            build_and_save_summary('timeseries_allgenes', 'TIMESERIES ALL GENES', results, output_dir,
                                   task_type='regression', output_task_subdir=subdir)

    print(f"\n{'='*80}")
    print("ML baseline (no embeddings) complete!")
    print(f"Results saved to {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
