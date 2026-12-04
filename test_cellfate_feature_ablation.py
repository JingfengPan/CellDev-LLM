#!/usr/bin/env python3
"""
Purpose:
    Cell fate feature ablation for the embedding models (Methods, "Feature ablations"). Rebuilds the cell fate
    datasets with the same windows and fate-stratified splits as ``generate_dataset.py`` but removes features from
    every input time point: ``genes`` (gene only; age, volume and surface area removed) and
    ``volume_surface_genes`` (size + gene; age removed). For each seed, Gemma 3 embeddings are extracted and linear
    and MLP heads are trained exactly as in ``baseline_embeddings.py``. The full-feature and image settings come
    from ``baseline_results`` instead.

Used in the paper:
    Gene-only and size + gene bars of Fig. 3e and the matching embedding columns of Fig. 2b.

Input:
    - CLI ``--data_folder`` (default ``data/raw``), ``--output_dir`` (default ``cellfate_feature_ablation``),
      ``--input_length`` (default 5), ``--seed_start`` / ``--n_seeds`` (default 42 / 5), ``--gpu``;
      ``--recalculate-metrics-only`` recomputes metrics from saved predictions.

Output:
    - ``<output_dir>/<dataset>/{datasets,results}/`` with per-seed JSONL files and ``results_seed*.json``, and
      ``<output_dir>/summary.json`` read by ``plot_cellfate_feature_ablation.py`` and
      ``generate_comparison_heatmaps_by_task.py``.
"""

import os
import sys
import json
import numpy as np
import argparse
import glob
from typing import Any, Dict, List, Optional, Tuple
from generate_dataset import DatasetProcessor
from baseline_embeddings import BaseEmbeddingExtractor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def _set_cuda_visible_devices_from_argv() -> str:
    """Set CUDA device from command line arguments."""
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
    return gpu_selector

real_gpu_index = _set_cuda_visible_devices_from_argv()

# Bundle names used for dataset folders and summary keys
CELLFATE_ABLATION_DATASET_NAMES = ("genes", "volume_surface_genes")

# predictions_*.json uses "linear" / "mlp"; results use "linear" / "mlp_small"
_PRED_FILE_SUFFIX = {"linear": "linear", "mlp_small": "mlp"}


def collect_all_available_genes(json_folder_path: str) -> List[str]:
    """Collect all available genes from raw JSON files."""
    all_genes = set()
    json_files = glob.glob(os.path.join(json_folder_path, "*.json"))
    for file_path in json_files:
        try:
            if not file_path.endswith('_alive.json'):
                continue
            with open(file_path, 'r') as f:
                file_data = json.load(f)
                for _, cell_time_data in file_data.items():
                    if not isinstance(cell_time_data, dict):
                        continue
                    for _, cell_data in cell_time_data.items():
                        if not isinstance(cell_data, dict):
                            continue
                        promoters = cell_data.get('promoters', {})
                        proteins = cell_data.get('proteins', {})
                        all_genes.update(promoters.keys())
                        all_genes.update(proteins.keys())
        except Exception:
            pass
    return sorted(list(all_genes))


def expand_proba_to_num_classes(
    proba: np.ndarray,
    proba_class_indices: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """
    Map sklearn ``predict_proba`` columns (one per ``estimator.classes_``) to a fixed
    ``num_classes`` × column matrix (0..num_classes-1). Missing classes get probability 0.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.shape[1] == num_classes:
        return proba
    full = np.zeros((proba.shape[0], num_classes), dtype=float)
    for j, c in enumerate(proba_class_indices):
        ci = int(c)
        if 0 <= ci < num_classes:
            full[:, ci] = proba[:, j]
    return full


def compute_f1_and_auroc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: Optional[np.ndarray],
    num_classes: int,
    proba_class_indices: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Macro / weighted F1 and AUROC (multiclass OVR), same spirit as embedding baseline summaries."""
    labels = list(range(num_classes))
    out: Dict[str, Optional[float]] = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "auroc_macro": None,
        "auroc_weighted": None,
    }
    if proba is None:
        return out
    proba = np.asarray(proba, dtype=float)
    if proba_class_indices is not None:
        proba = expand_proba_to_num_classes(proba, np.asarray(proba_class_indices), num_classes)
    elif proba.shape[1] != num_classes:
        return out
    try:
        if num_classes > 2:
            out["auroc_macro"] = float(
                roc_auc_score(y_true, proba, average="macro", multi_class="ovr", labels=labels)
            )
            out["auroc_weighted"] = float(
                roc_auc_score(y_true, proba, average="weighted", multi_class="ovr", labels=labels)
            )
        else:
            auc = float(roc_auc_score(y_true, proba[:, 1]))
            out["auroc_macro"] = auc
            out["auroc_weighted"] = auc
    except ValueError:
        pass
    return out


def compute_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray, unique_labels: List[str], label_to_idx: Dict[str, int]) -> Dict[str, float]:
    """Compute per-class accuracy."""
    per_class_acc = {}
    
    for label in unique_labels:
        label_idx = label_to_idx[label]
        # Find indices where true label is this class
        true_mask = (y_true == label_idx)
        if true_mask.sum() == 0:
            per_class_acc[label] = 0.0
        else:
            # Accuracy for this class: correct predictions / total examples of this class
            correct = (y_pred[true_mask] == label_idx).sum()
            per_class_acc[label] = float(correct / true_mask.sum())
    
    return per_class_acc


def _aggregate_optional_metric(values: List[Optional[float]]) -> Optional[Dict[str, Any]]:
    """Mean/std over non-None entries; ``values`` preserved in output (may include None)."""
    clean = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not clean:
        return None
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "values": values,
    }


def aggregate_seed_results_across_seeds(
    seed_results_dict: Dict[int, Dict[str, Any]],
    seeds: List[int],
) -> Optional[Dict[str, Any]]:
    """Build ``aggregated`` + ``per_seed`` blocks for one dataset (summary.json shape)."""
    if not seed_results_dict:
        return None
    seed_results = [seed_results_dict[s] for s in seeds if s in seed_results_dict]
    if not seed_results:
        return None
    aggregated: Dict[str, Any] = {}
    for predictor_type in ["linear", "mlp_small"]:
        train_accs = [r[predictor_type]["train_accuracy"] for r in seed_results if predictor_type in r]
        test_accs = [r[predictor_type]["test_accuracy"] for r in seed_results if predictor_type in r]
        if not train_accs:
            continue
        first_result = seed_results[0]
        if predictor_type in first_result and "train_per_class_accuracy" in first_result[predictor_type]:
            all_classes = sorted(list(first_result[predictor_type]["train_per_class_accuracy"].keys()))
            train_per_class_agg: Dict[str, Any] = {}
            for class_name in all_classes:
                class_accs = [
                    r[predictor_type]["train_per_class_accuracy"].get(class_name, 0.0)
                    for r in seed_results
                    if predictor_type in r and "train_per_class_accuracy" in r[predictor_type]
                ]
                if class_accs:
                    train_per_class_agg[class_name] = {
                        "mean": float(np.mean(class_accs)),
                        "std": float(np.std(class_accs)),
                        "values": class_accs,
                    }
            test_per_class_agg: Dict[str, Any] = {}
            for class_name in all_classes:
                class_accs = [
                    r[predictor_type]["test_per_class_accuracy"].get(class_name, 0.0)
                    for r in seed_results
                    if predictor_type in r and "test_per_class_accuracy" in r[predictor_type]
                ]
                if class_accs:
                    test_per_class_agg[class_name] = {
                        "mean": float(np.mean(class_accs)),
                        "std": float(np.std(class_accs)),
                        "values": class_accs,
                    }
        else:
            train_per_class_agg = {}
            test_per_class_agg = {}
        aggregated[predictor_type] = {
            "train_accuracy": {
                "mean": float(np.mean(train_accs)),
                "std": float(np.std(train_accs)),
                "values": train_accs,
            },
            "test_accuracy": {
                "mean": float(np.mean(test_accs)),
                "std": float(np.std(test_accs)),
                "values": test_accs,
            },
            "train_per_class_accuracy": train_per_class_agg,
            "test_per_class_accuracy": test_per_class_agg,
        }
        extra_keys = (
            "train_f1_macro",
            "test_f1_macro",
            "train_f1_weighted",
            "test_f1_weighted",
            "train_auroc_macro",
            "test_auroc_macro",
            "train_auroc_weighted",
            "test_auroc_weighted",
        )
        for ek in extra_keys:
            vals = [
                r[predictor_type].get(ek) if predictor_type in r else None for r in seed_results
            ]
            if not vals:
                continue
            packed = _aggregate_optional_metric(vals)
            if packed is not None:
                aggregated[predictor_type][ek] = packed
    return {
        "aggregated": aggregated,
        "per_seed": {f"seed_{s}": seed_results_dict[s] for s in sorted(seed_results_dict.keys())},
    }


def save_cellfate_summary(
    output_dir: str,
    seeds: List[int],
    seed_start: int,
    all_results: Dict[str, Any],
) -> str:
    summary_file = os.path.join(output_dir, "summary.json")
    os.makedirs(output_dir, exist_ok=True)
    summary_data = {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "seed_start": seed_start,
        "results": all_results,
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    return summary_file


def results_dict_from_predictions_json(
    preds: Dict[str, Any],
    classes: List[str],
) -> Dict[str, Any]:
    """Recompute metrics from a loaded ``predictions_seed*.json`` (class indices + optional probas)."""
    n_cls = len(classes)
    label_to_idx = {c: i for i, c in enumerate(classes)}
    train_y = np.asarray(preds["train_labels"], dtype=int)
    test_y = np.asarray(preds["test_labels"], dtype=int)
    out: Dict[str, Any] = {}
    for predictor_type, suffix in _PRED_FILE_SUFFIX.items():
        train_pred = np.asarray(preds[f"train_predictions_{suffix}"], dtype=int)
        test_pred = np.asarray(preds[f"test_predictions_{suffix}"], dtype=int)
        key_tr = f"train_proba_{suffix}"
        key_te = f"test_proba_{suffix}"
        key_cls = f"{suffix}_classes_"
        proba_tr = np.asarray(preds[key_tr], dtype=float) if key_tr in preds else None
        proba_te = np.asarray(preds[key_te], dtype=float) if key_te in preds else None
        cls_order = np.asarray(preds[key_cls], dtype=int) if key_cls in preds else None
        lin_tr = compute_f1_and_auroc(train_y, train_pred, proba_tr, n_cls, cls_order)
        lin_te = compute_f1_and_auroc(test_y, test_pred, proba_te, n_cls, cls_order)
        tr_pc = compute_per_class_accuracy(train_y, train_pred, classes, label_to_idx)
        te_pc = compute_per_class_accuracy(test_y, test_pred, classes, label_to_idx)
        out[predictor_type] = {
            "train_accuracy": float(accuracy_score(train_pred, train_y)),
            "test_accuracy": float(accuracy_score(test_pred, test_y)),
            "train_f1_macro": lin_tr["f1_macro"],
            "test_f1_macro": lin_te["f1_macro"],
            "train_f1_weighted": lin_tr["f1_weighted"],
            "test_f1_weighted": lin_te["f1_weighted"],
            "train_auroc_macro": lin_tr["auroc_macro"],
            "test_auroc_macro": lin_te["auroc_macro"],
            "train_auroc_weighted": lin_tr["auroc_weighted"],
            "test_auroc_weighted": lin_te["auroc_weighted"],
            "train_per_class_accuracy": tr_pc,
            "test_per_class_accuracy": te_pc,
        }
    return out


def recalculate_metrics_from_saved_predictions(
    output_dir: str,
    seeds: List[int],
    seed_start: int,
    dataset_names: Tuple[str, ...] = CELLFATE_ABLATION_DATASET_NAMES,
) -> None:
    """
    Refresh ``results_seed*.json`` and ``summary.json`` from existing ``predictions_seed*.json``.

    F1 (and accuracy / per-class accuracy) always recomputed from stored labels vs predictions.
    AUROC is computed only if ``train_proba_*`` / ``test_proba_*`` are present in the predictions file
    (written by current training runs); otherwise those fields are null.
    """
    all_results: Dict[str, Any] = {}
    for dataset_name in dataset_names:
        results_dir = os.path.join(output_dir, dataset_name, "results")
        seed_results_dict: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            pred_path = os.path.join(results_dir, f"predictions_seed{seed}.json")
            res_path = os.path.join(results_dir, f"results_seed{seed}.json")
            if not os.path.isfile(pred_path):
                print(f"  Skip {dataset_name} seed {seed}: missing {pred_path}")
                continue
            if not os.path.isfile(res_path):
                print(f"  Skip {dataset_name} seed {seed}: missing {res_path} (need classes list)")
                continue
            with open(pred_path, "r", encoding="utf-8") as f:
                preds = json.load(f)
            if "test_proba_linear" not in preds or "test_proba_mlp" not in preds:
                print(
                    f"  Warning {dataset_name} seed {seed}: predictions file has no test_proba_*; "
                    "AUROC will stay null until you re-run the full training pipeline (not --recalculate only)."
                )
            with open(res_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            classes = meta.get("classes")
            if not classes:
                print(f"  Skip {dataset_name} seed {seed}: results file has no 'classes'")
                continue
            new_results = results_dict_from_predictions_json(preds, classes)
            meta["results"] = new_results
            with open(res_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            seed_results_dict[seed] = new_results
            print(f"  Updated {dataset_name} seed {seed}")
        packed = aggregate_seed_results_across_seeds(seed_results_dict, seeds)
        if packed:
            all_results[dataset_name] = packed
        else:
            print(f"  Warning: no seeds updated for {dataset_name}")
    path = save_cellfate_summary(output_dir, seeds, seed_start, all_results)
    print(f"Wrote summary: {path}")


def format_features_custom(features_row: List[float], feature_names: List[str]) -> str:
    """Format feature array as comma-separated string."""
    formatted_parts = []
    for name, value in zip(feature_names, features_row):
        if name == "age":
            formatted_parts.append(f"{name}={int(value)}")
        elif name in ("volume", "surface_area"):
            formatted_parts.append(f"{name}={value:.4f}")
        else:
            if value != 0:
                formatted_parts.append(f"{name}={value:.4f}")
    return ", ".join(formatted_parts)


def save_cellfate_data_with_features(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    feature_config: Dict[str, bool],
    selected_genes: List[str],
    dataset_name: str,
    seed: int = 42
) -> None:
    """Save cellfate data with specific feature configuration."""
    raw_data = processor.load_json_files(state='alive')
    processed_records = []
    
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            if len(time_points) < processor.input_length:
                continue
            
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx:start_idx + processor.input_length]
                current_time = int(window_times[-1])
                
                all_valid = True
                for tp_str in window_times:
                    rec = cell_time_data.get(tp_str)
                    if not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                if not all_valid:
                    continue
                
                current_snapshot = cell_time_data.get(str(current_time), {})
                cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                if cell_fate == 'Unspecified' or cell_fate == 'Other' or cell_fate is None or cell_fate == 'Unknown':
                    continue
                
                processed_records.append({
                    'sample_idx': sample_num,
                    'cell_name': cell_name,
                    'current_time': current_time,
                    'sequence_time_points': [int(tp_str) for tp_str in window_times],
                    'cell_fate': cell_fate,
                })
    
    if len(processed_records) == 0:
        return
    
    # Stratified split by cell fate category
    cells_by_fate: Dict[str, List[Tuple[int, str]]] = {}
    for record in processed_records:
        fate = record.get('cell_fate')
        cell_key = (record['sample_idx'], record['cell_name'])
        if fate not in cells_by_fate:
            cells_by_fate[fate] = []
        if cell_key not in cells_by_fate[fate]:
            cells_by_fate[fate].append(cell_key)
    
    train_cells = set()
    test_cells = set()
    
    for fate, cells in cells_by_fate.items():
        unique_cells = sorted(list(set(cells)))
        n_cells = len(unique_cells)
        
        if n_cells == 1:
            train_cells.add(unique_cells[0])
        elif n_cells == 2:
            train_cells.add(unique_cells[0])
            test_cells.add(unique_cells[1])
        else:
            cell_indices = np.arange(n_cells)
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
            if len(train_idx) == 0:
                train_idx = np.array([0])
                test_idx = test_idx[test_idx != 0]
            if len(test_idx) == 0:
                test_idx = np.array([n_cells - 1])
                train_idx = train_idx[train_idx != (n_cells - 1)]
            for idx in train_idx:
                train_cells.add(unique_cells[int(idx)])
            for idx in test_idx:
                test_cells.add(unique_cells[int(idx)])
    
    train_path = os.path.join(train_dir, f"cellfate_{dataset_name}_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"cellfate_{dataset_name}_test_seed{seed}.jsonl")
    
    with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
        for record in processed_records:
            input_text_parts = []
            sample_raw = {sidx: sample for sidx, sample in raw_data}.get(record['sample_idx'], {})
            cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
            
            for t in record['sequence_time_points']:
                rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                if not isinstance(rec, dict):
                    continue
                
                volume = rec.get('volume', 0.0) if rec.get('volume') is not None else 0.0
                surface_area = rec.get('surface_area', 0.0) if rec.get('surface_area') is not None else 0.0
                age = rec.get('age', 0.0) if rec.get('age') is not None else 0.0
                
                promoters = rec.get('promoters', {})
                proteins = rec.get('proteins', {})
                gene_values = {}
                for gene in selected_genes:
                    gene_value = promoters.get(gene)
                    if gene_value is None:
                        gene_value = proteins.get(gene)
                    gene_values[gene] = gene_value if gene_value is not None else 0.0
                
                features_row = []
                feature_names = []
                
                if feature_config.get('volume', False):
                    features_row.append(volume)
                    feature_names.append('volume')
                if feature_config.get('surface_area', False):
                    features_row.append(surface_area)
                    feature_names.append('surface_area')
                if feature_config.get('age', False):
                    features_row.append(age)
                    feature_names.append('age')
                if feature_config.get('genes', False):
                    for gene in selected_genes:
                        features_row.append(gene_values.get(gene, 0.0))
                        feature_names.append(f'gene_{gene}')
                
                input_text_parts.append(f"Time_{int(t)}: " + format_features_custom(features_row, feature_names))
            
            input_text = " | ".join(input_text_parts)
            entry = {
                "sample": record['sample_idx'],
                "cell": record['cell_name'],
                "input": input_text,
                "output": record.get('cell_fate'),
            }
            
            if (record['sample_idx'], record['cell_name']) in train_cells:
                f_train.write(json.dumps(entry) + "\n")
            elif (record['sample_idx'], record['cell_name']) in test_cells:
                f_test.write(json.dumps(entry) + "\n")


def test_cellfate_with_features(
    extractor: BaseEmbeddingExtractor,
    dataset_name: str,
    base_dir: str,
    split_seed: int = 42
) -> Dict[str, float]:
    """Test cellfate with a specific feature configuration."""
    results_dir = os.path.join(base_dir, dataset_name, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    
    print(f"    Extracting embeddings...")
    
    data_dir = os.path.join(base_dir, dataset_name, "datasets")
    train_path = os.path.join(data_dir, "train", f"cellfate_{dataset_name}_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"cellfate_{dataset_name}_test_seed{split_seed}.jsonl")
    
    train_data = []
    test_data = []
    with open(train_path, 'r') as f:
        for line in f:
            train_data.append(json.loads(line))
    with open(test_path, 'r') as f:
        for line in f:
            test_data.append(json.loads(line))
    
    train_inputs = [item["input"] for item in train_data]
    test_inputs = [item["input"] for item in test_data]
    train_outputs = [item["output"] for item in train_data]
    test_outputs = [item["output"] for item in test_data]
    
    train_embeddings = extractor.extract_embeddings(train_inputs, pooling="mean")
    test_embeddings = extractor.extract_embeddings(test_inputs, pooling="mean")
    
    print(f"    Training predictors...")
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    unique_labels = sorted(list(set(train_outputs + test_outputs)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    train_y = np.array([label_to_idx[label] for label in train_outputs])
    test_y = np.array([label_to_idx[label] for label in test_outputs])
    
    # Train linear predictor (use split_seed for reproducibility, but different seeds will still give different splits)
    linear_predictor = LogisticRegression(max_iter=1000, random_state=split_seed)
    linear_predictor.fit(train_X, train_y)
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    train_proba_linear = linear_predictor.predict_proba(train_X)
    test_proba_linear = linear_predictor.predict_proba(test_X)

    # Train MLP predictor (use split_seed for reproducibility, but different seeds will still give different splits)
    mlp_predictor = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=split_seed, early_stopping=True)
    mlp_predictor.fit(train_X, train_y)
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    train_proba_mlp = mlp_predictor.predict_proba(train_X)
    test_proba_mlp = mlp_predictor.predict_proba(test_X)

    n_cls = len(unique_labels)
    lin_tr = compute_f1_and_auroc(
        train_y, train_pred_linear, train_proba_linear, n_cls, linear_predictor.classes_
    )
    lin_te = compute_f1_and_auroc(
        test_y, test_pred_linear, test_proba_linear, n_cls, linear_predictor.classes_
    )
    mlp_tr = compute_f1_and_auroc(
        train_y, train_pred_mlp, train_proba_mlp, n_cls, mlp_predictor.classes_
    )
    mlp_te = compute_f1_and_auroc(
        test_y, test_pred_mlp, test_proba_mlp, n_cls, mlp_predictor.classes_
    )
    
    print(f"    Saving predictions...")
    
    # Save predictions
    predictions_file = os.path.join(results_dir, f"predictions_seed{split_seed}.json")
    pred_payload = {
        "train_predictions_linear": train_pred_linear.tolist(),
        "test_predictions_linear": test_pred_linear.tolist(),
        "train_predictions_mlp": train_pred_mlp.tolist(),
        "test_predictions_mlp": test_pred_mlp.tolist(),
        "train_labels": train_y.tolist(),
        "test_labels": test_y.tolist(),
        # For ``--recalculate-metrics-only`` AUROC without retraining
        "train_proba_linear": train_proba_linear.tolist(),
        "test_proba_linear": test_proba_linear.tolist(),
        "train_proba_mlp": train_proba_mlp.tolist(),
        "test_proba_mlp": test_proba_mlp.tolist(),
        # Column order for each proba matrix (maps to class index 0..n-1)
        "linear_classes_": linear_predictor.classes_.tolist(),
        "mlp_classes_": mlp_predictor.classes_.tolist(),
    }
    with open(predictions_file, "w", encoding="utf-8") as f:
        json.dump(pred_payload, f, indent=2)
    
    # Compute per-class accuracies
    linear_train_per_class = compute_per_class_accuracy(train_y, train_pred_linear, unique_labels, label_to_idx)
    linear_test_per_class = compute_per_class_accuracy(test_y, test_pred_linear, unique_labels, label_to_idx)
    mlp_train_per_class = compute_per_class_accuracy(train_y, train_pred_mlp, unique_labels, label_to_idx)
    mlp_test_per_class = compute_per_class_accuracy(test_y, test_pred_mlp, unique_labels, label_to_idx)
    
    results = {
        'linear': {
            'train_accuracy': float(accuracy_score(train_pred_linear, train_y)),
            'test_accuracy': float(accuracy_score(test_pred_linear, test_y)),
            'train_f1_macro': lin_tr['f1_macro'],
            'test_f1_macro': lin_te['f1_macro'],
            'train_f1_weighted': lin_tr['f1_weighted'],
            'test_f1_weighted': lin_te['f1_weighted'],
            'train_auroc_macro': lin_tr['auroc_macro'],
            'test_auroc_macro': lin_te['auroc_macro'],
            'train_auroc_weighted': lin_tr['auroc_weighted'],
            'test_auroc_weighted': lin_te['auroc_weighted'],
            'train_per_class_accuracy': linear_train_per_class,
            'test_per_class_accuracy': linear_test_per_class
        },
        'mlp_small': {
            'train_accuracy': float(accuracy_score(train_pred_mlp, train_y)),
            'test_accuracy': float(accuracy_score(test_pred_mlp, test_y)),
            'train_f1_macro': mlp_tr['f1_macro'],
            'test_f1_macro': mlp_te['f1_macro'],
            'train_f1_weighted': mlp_tr['f1_weighted'],
            'test_f1_weighted': mlp_te['f1_weighted'],
            'train_auroc_macro': mlp_tr['auroc_macro'],
            'test_auroc_macro': mlp_te['auroc_macro'],
            'train_auroc_weighted': mlp_tr['auroc_weighted'],
            'test_auroc_weighted': mlp_te['auroc_weighted'],
            'train_per_class_accuracy': mlp_train_per_class,
            'test_per_class_accuracy': mlp_test_per_class
        }
    }
    
    with open(results_file, 'w') as f:
        json.dump({
            'dataset_name': dataset_name,
            'num_classes': len(unique_labels),
            'classes': unique_labels,
            'train_samples': len(train_data),
            'test_samples': len(test_data),
            'results': results
        }, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate and test cellfate datasets with different feature combinations, "
        "or recompute metrics from saved predictions."
    )
    parser.add_argument(
        "--recalculate-metrics-only",
        action="store_true",
        help=(
            "Do not generate data or train models. Recompute accuracy, F1, and AUROC from saved "
            "predictions (requires test_proba_linear/mlp and train_proba_*; optional linear_classes_/mlp_classes_ "
            "when sklearn omits classes from training). Rewrites results_seed*.json and summary.json."
        ),
    )
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--output_dir', type=str, default='cellfate_feature_ablation',
                       help='Output directory for datasets (default: cellfate_feature_ablation)')
    parser.add_argument('--input_length', type=int, default=5,
                       help='Number of input time points (default: 5)')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for train/test splits (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5,
                       help='Number of different seeds to test (default: 5)')
    args = parser.parse_args()

    # Generate seeds list
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    if args.recalculate_metrics_only:
        print("Recalculate metrics only (from predictions_*.json, no training)")
        recalculate_metrics_from_saved_predictions(
            os.path.abspath(args.output_dir),
            seeds,
            args.seed_start,
        )
        print("Done.")
        return
    
    # Initialize processor
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task='cellfate',
        input_length=args.input_length,
        output_length=3,
        datasets_path=args.output_dir
    )
    
    print("Step 1: Collecting genes...")
    all_genes = collect_all_available_genes(args.data_folder)
    print(f"  Found {len(all_genes)} genes (all genes used when genes are included)")
    
    # genes only; size + genes (full baseline: see baseline_results/comparison_summary.txt, CELLFATE_ALLGENES)
    datasets = [
        {'name': 'genes', 'config': {'volume': False, 'surface_area': False, 'age': False, 'genes': True}, 'genes': all_genes},
        {'name': 'volume_surface_genes', 'config': {'volume': True, 'surface_area': True, 'age': False, 'genes': True}, 'genes': all_genes},
    ]
    
    print("\nStep 2: Generating datasets...")
    print(f"  Using {len(seeds)} seeds: {seeds}")
    for dataset in datasets:
        dataset_name = dataset['name']
        
        dataset_dir = os.path.join(args.output_dir, dataset_name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Generate datasets for each seed
        for seed in seeds:
            print(f"  Generating dataset: {dataset_name} (seed {seed})")
            save_cellfate_data_with_features(
                processor, train_dir, test_dir,
                dataset['config'], dataset['genes'],
                dataset_name, seed=seed
            )
    
    print("\nStep 3: Initializing embedding extractor...")
    extractor = BaseEmbeddingExtractor()
    
    print("\nStep 4: Testing datasets...")
    all_results = {}
    for dataset in datasets:
        dataset_name = dataset['name']
        print(f"  Testing: {dataset_name}")
        
        # Collect results for all seeds
        seed_results_dict = {}
        for seed in seeds:
            print(f"    Seed {seed}...")
            try:
                results = test_cellfate_with_features(
                        extractor, dataset_name, args.output_dir, seed
                )
                seed_results_dict[seed] = results
            except Exception as e:
                print(f"      Error: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if seed_results_dict:
            packed = aggregate_seed_results_across_seeds(seed_results_dict, seeds)
            if packed:
                all_results[dataset_name] = packed
        else:
            print(f"    Warning: No successful results for {dataset_name}")

    print("\nStep 5: Saving final summary...")
    summary_file = save_cellfate_summary(args.output_dir, seeds, args.seed_start, all_results)
    print(f"  Summary saved to: {summary_file}")
    print(f"  Tested {len(seeds)} seeds: {seeds}")

    print("\nDone!")


if __name__ == "__main__":
    main()
