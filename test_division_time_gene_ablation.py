#!/usr/bin/env python3
"""
Purpose:
    Leave-one-gene-out division-time experiments analogous to ``test_cellfate_gene_ablation`` but with regression metrics.

Input:
    - CLI ``--data_folder``, ``--output_dir`` default ``division_time_gene_ablation``, ``--input_length``, ``--seed``, gene-range filters, ``--summary_only``.

Output:
    - Serialized metrics suitable for lineage dashboards within ``output_dir``.
"""

import os
import sys
import json
import numpy as np
import argparse
import glob
import csv
from typing import Dict, List, Tuple, Set, TYPE_CHECKING
from generate_dataset import DatasetProcessor

if TYPE_CHECKING:
    from baseline_embeddings import BaseEmbeddingExtractor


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


def get_unified_cell_split_division_time(
    processor: DatasetProcessor,
    seed: int = 42
) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
    """Get unified train/test split for division_time using cells that meet the minimum requirements."""
    from sklearn.model_selection import train_test_split

    raw_data = processor.load_json_files(state='alive')
    
    # Load lineage tree to find division times
    lineage_path = os.path.join(os.path.dirname(processor.json_folder_path), 'lineage_tree_children.csv')
    parent_to_children = {}
    if os.path.exists(lineage_path):
        with open(lineage_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                parent = row['parent']
                child1 = row['child1']
                child2 = row['child2']
                if child1 and child2:
                    parent_to_children[parent] = [child1, child2]
    else:
        print(f"    Warning: Lineage tree file not found at {lineage_path}")
        return set(), set()
    
    # Find first time for each cell
    cell_first_time = {}
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if isinstance(cell_time_data, dict):
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) > 0:
                    cell_first_time[(sample_num, cell_name)] = int(time_points[0])
    
    # Collect valid cells (cells that have children and meet minimum requirements)
    valid_cells = []
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            # Only process cells that have children (i.e., will divide)
            if cell_name not in parent_to_children:
                continue
            
            children = parent_to_children[cell_name]
            child_first_times = []
            for child_name in children:
                first_time = cell_first_time.get((sample_num, child_name))
                if first_time is not None:
                    child_first_times.append(first_time)
            
            if len(child_first_times) != len(children):
                continue
            
            time_points = sorted(cell_time_data.keys(), key=int)
            time_points = [tp for tp in time_points if int(tp) > 10]
            
            if len(time_points) < processor.input_length:
                continue
            
            division_time = min(child_first_times)
            
            # Check if cell has at least one valid window
            has_valid_window = False
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx:start_idx + processor.input_length]
                current_time = int(window_times[-1])
                
                # Skip if current time is at or after division
                if current_time >= division_time:
                    continue
                
                all_valid = True
                for tp_str in window_times:
                    rec = cell_time_data.get(tp_str)
                    if not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                
                if all_valid:
                    has_valid_window = True
                    break
            
            if has_valid_window:
                valid_cells.append((sample_num, cell_name))
    
    if len(valid_cells) == 0:
        return set(), set()
    
    # Use sorted order so the split matches generate_dataset's division_time_allgenes (same seed → same train/test cells)
    valid_cells = sorted(set(valid_cells))
    cell_indices = np.arange(len(valid_cells))
    train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
    train_cells = {valid_cells[int(i)] for i in train_idx}
    test_cells = {valid_cells[int(i)] for i in test_idx}
    
    return train_cells, test_cells


def save_division_time_data_without_gene(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    all_genes: List[str],
    excluded_gene: str,
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42
) -> None:
    """Save division_time data excluding one specific gene."""
    raw_data = processor.load_json_files(state='alive')
    
    # Use all genes except the excluded one
    selected_genes = [g for g in all_genes if g != excluded_gene]
    
    # Load lineage tree to find division times
    lineage_path = os.path.join(os.path.dirname(processor.json_folder_path), 'lineage_tree_children.csv')
    parent_to_children = {}
    if os.path.exists(lineage_path):
        with open(lineage_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                parent = row['parent']
                child1 = row['child1']
                child2 = row['child2']
                if child1 and child2:
                    parent_to_children[parent] = [child1, child2]
    else:
        print(f"    Warning: Lineage tree file not found at {lineage_path}")
        return
    
    # Find first time for each cell
    cell_first_time = {}
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if isinstance(cell_time_data, dict):
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) > 0:
                    cell_first_time[(sample_num, cell_name)] = int(time_points[0])
    
    processed_records = []
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            # Only process cells that have children (i.e., will divide)
            if cell_name not in parent_to_children:
                continue
            
            children = parent_to_children[cell_name]
            child_first_times = []
            for child_name in children:
                first_time = cell_first_time.get((sample_num, child_name))
                if first_time is not None:
                    child_first_times.append(first_time)
            
            if len(child_first_times) != len(children):
                continue
            
            time_points = sorted(cell_time_data.keys(), key=int)
            time_points = [tp for tp in time_points if int(tp) > 10]
            
            if len(time_points) < processor.input_length:
                continue
            
            division_time = min(child_first_times)
            
            # Create sliding windows
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx:start_idx + processor.input_length]
                current_time = int(window_times[-1])
                
                # Skip if current time is at or after division
                if current_time >= division_time:
                    continue
                
                all_valid = True
                for tp_str in window_times:
                    rec = cell_time_data.get(tp_str)
                    if not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                if not all_valid:
                    continue
                
                relative_division_time = division_time - current_time
                
                processed_records.append({
                    'sample_idx': sample_num,
                    'cell_name': cell_name,
                    'current_time': current_time,
                    'sequence_time_points': [int(tp_str) for tp_str in window_times],
                    'relative_division_time': relative_division_time,
                })
    
    if len(processed_records) == 0:
        return
    
    train_path = os.path.join(train_dir, f"division_time_no_{excluded_gene}_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"division_time_no_{excluded_gene}_test_seed{seed}.jsonl")
    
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
                
                # Always include volume, surface_area, age
                features_row.append(volume)
                feature_names.append('volume')
                features_row.append(surface_area)
                feature_names.append('surface_area')
                features_row.append(age)
                feature_names.append('age')
                
                # Include all genes except excluded one
                for gene in selected_genes:
                    features_row.append(gene_values.get(gene, 0.0))
                    feature_names.append(f'gene_{gene}')
                
                input_text_parts.append(f"Time_{int(t)}: " + format_features_custom(features_row, feature_names))
            
            input_text = " | ".join(input_text_parts)
            entry = {
                "sample": record['sample_idx'],
                "cell": record['cell_name'],
                "input": input_text,
                "output": record.get('relative_division_time', -1),
            }
            
            cell_key = (record['sample_idx'], record['cell_name'])
            if cell_key in train_cells:
                f_train.write(json.dumps(entry) + "\n")
            elif cell_key in test_cells:
                f_test.write(json.dumps(entry) + "\n")


def save_division_time_data_all_genes(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    all_genes: List[str],
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42
) -> None:
    """Save division_time data with all genes (baseline). Same split as gene ablation experiments."""
    raw_data = processor.load_json_files(state='alive')
    
    lineage_path = os.path.join(os.path.dirname(processor.json_folder_path), 'lineage_tree_children.csv')
    parent_to_children = {}
    if os.path.exists(lineage_path):
        with open(lineage_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                parent = row['parent']
                child1 = row['child1']
                child2 = row['child2']
                if child1 and child2:
                    parent_to_children[parent] = [child1, child2]
    else:
        print(f"    Warning: Lineage tree file not found at {lineage_path}")
        return
    
    cell_first_time = {}
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if isinstance(cell_time_data, dict):
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) > 0:
                    cell_first_time[(sample_num, cell_name)] = int(time_points[0])
    
    processed_records = []
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            if cell_name not in parent_to_children:
                continue
            children = parent_to_children[cell_name]
            child_first_times = []
            for child_name in children:
                first_time = cell_first_time.get((sample_num, child_name))
                if first_time is not None:
                    child_first_times.append(first_time)
            if len(child_first_times) != len(children):
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            time_points = [tp for tp in time_points if int(tp) > 10]
            if len(time_points) < processor.input_length:
                continue
            division_time = min(child_first_times)
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx:start_idx + processor.input_length]
                current_time = int(window_times[-1])
                if current_time >= division_time:
                    continue
                all_valid = True
                for tp_str in window_times:
                    rec = cell_time_data.get(tp_str)
                    if not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                if not all_valid:
                    continue
                relative_division_time = division_time - current_time
                processed_records.append({
                    'sample_idx': sample_num,
                    'cell_name': cell_name,
                    'current_time': current_time,
                    'sequence_time_points': [int(tp_str) for tp_str in window_times],
                    'relative_division_time': relative_division_time,
                })
    
    if len(processed_records) == 0:
        return
    
    train_path = os.path.join(train_dir, f"division_time_allgenes_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"division_time_allgenes_test_seed{seed}.jsonl")
    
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
                for gene in all_genes:
                    gene_value = promoters.get(gene)
                    if gene_value is None:
                        gene_value = proteins.get(gene)
                    gene_values[gene] = gene_value if gene_value is not None else 0.0
                
                features_row = []
                feature_names = []
                features_row.append(volume)
                feature_names.append('volume')
                features_row.append(surface_area)
                feature_names.append('surface_area')
                features_row.append(age)
                feature_names.append('age')
                for gene in all_genes:
                    features_row.append(gene_values.get(gene, 0.0))
                    feature_names.append(f'gene_{gene}')
                
                input_text_parts.append(f"Time_{int(t)}: " + format_features_custom(features_row, feature_names))
            
            input_text = " | ".join(input_text_parts)
            entry = {
                "sample": record['sample_idx'],
                "cell": record['cell_name'],
                "input": input_text,
                "output": record.get('relative_division_time', -1),
            }
            cell_key = (record['sample_idx'], record['cell_name'])
            if cell_key in train_cells:
                f_train.write(json.dumps(entry) + "\n")
            elif cell_key in test_cells:
                f_test.write(json.dumps(entry) + "\n")


def test_division_time_all_genes(
    extractor: "BaseEmbeddingExtractor",
    base_dir: str,
    split_seed: int = 42
) -> Dict[str, any]:
    """Test division_time with all genes (baseline)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor

    data_dir = os.path.join(base_dir, "datasets")
    train_path = os.path.join(data_dir, "train", f"division_time_allgenes_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"division_time_allgenes_test_seed{split_seed}.jsonl")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"    Warning: Baseline dataset files not found in {data_dir}")
        return {}
    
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
    train_outputs = np.array([float(item["output"]) for item in train_data])
    test_outputs = np.array([float(item["output"]) for item in test_data])
    
    train_valid = train_outputs >= 0
    test_valid = test_outputs >= 0
    train_outputs = train_outputs[train_valid]
    test_outputs = test_outputs[test_valid]
    train_inputs = [train_inputs[i] for i in range(len(train_inputs)) if train_valid[i]]
    test_inputs = [test_inputs[i] for i in range(len(test_inputs)) if test_valid[i]]
    
    train_embeddings = extractor.extract_embeddings(train_inputs, pooling="mean")
    test_embeddings = extractor.extract_embeddings(test_inputs, pooling="mean")
    
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    results = {}
    linear_predictor = Ridge(alpha=1.0, random_state=split_seed)
    linear_predictor.fit(train_X, train_outputs)
    test_pred_linear = linear_predictor.predict(test_X)
    results['linear'] = {
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_linear))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_linear)),
    }
    
    mlp_predictor = MLPRegressor(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=split_seed,
        early_stopping=True
    )
    mlp_predictor.fit(train_X, train_outputs)
    test_pred_mlp = mlp_predictor.predict(test_X)
    results['mlp_small'] = {
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_mlp))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_mlp)),
    }
    return results


def test_division_time_without_gene(
    extractor: "BaseEmbeddingExtractor",
    excluded_gene: str,
    base_dir: str,
    split_seed: int = 42
) -> Dict[str, any]:
    """Test division_time with a specific gene excluded."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    
    
    print(f"    Extracting embeddings...")
    
    data_dir = os.path.join(base_dir, "datasets")
    train_path = os.path.join(data_dir, "train", f"division_time_no_{excluded_gene}_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"division_time_no_{excluded_gene}_test_seed{split_seed}.jsonl")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"    Warning: Dataset files not found")
        return {}
    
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
    train_outputs = np.array([float(item["output"]) for item in train_data])
    test_outputs = np.array([float(item["output"]) for item in test_data])
    
    # Filter out invalid values
    train_valid = train_outputs >= 0
    test_valid = test_outputs >= 0
    train_outputs = train_outputs[train_valid]
    test_outputs = test_outputs[test_valid]
    train_inputs = [train_inputs[i] for i in range(len(train_inputs)) if train_valid[i]]
    test_inputs = [test_inputs[i] for i in range(len(test_inputs)) if test_valid[i]]
    
    train_embeddings = extractor.extract_embeddings(train_inputs, pooling="mean")
    test_embeddings = extractor.extract_embeddings(test_inputs, pooling="mean")
    
    print(f"    Training predictors...")
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    results = {}
    
    # Train linear predictor
    linear_predictor = Ridge(alpha=1.0, random_state=split_seed)
    linear_predictor.fit(train_X, train_outputs)
    
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    
    # Compute metrics
    results['linear'] = {
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_linear))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_linear)),
    }
    
    # Train MLP predictor
    mlp_predictor = MLPRegressor(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=split_seed,
        early_stopping=True
    )
    mlp_predictor.fit(train_X, train_outputs)
    
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    
    # Compute metrics
    results['mlp_small'] = {
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_mlp))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_mlp)),
    }
    
    return results


def _normalize_baseline(baseline: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Ensure baseline has 'rmse' and 'mae' keys (handles 'test_rmse'/'test_mae' from saved files)."""
    out = {}
    for k, v in baseline.items():
        out[k] = {
            'rmse': v.get('rmse', v.get('test_rmse')),
            'mae': v.get('mae', v.get('test_mae')),
        }
    return out


def load_baseline_division_time(output_dir: str = None, seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Load baseline RMSE and MAE for division_time with all genes.
    
    Prefer loading directly from baseline_results files for the requested seed so
    this baseline stays aligned with the current saved baseline pipeline outputs.
    Falls back to legacy constants if files are unavailable.
    
    Returns:
        Dictionary with format: {predictor_type: {'rmse': value, 'mae': value}}
    """
    baseline_dir_candidates = [
        os.path.join("baseline_results", "division_time_allgenes"),
    ]
    if output_dir:
        baseline_dir_candidates.append(
            os.path.join(os.path.dirname(output_dir), "baseline_results", "division_time_allgenes")
        )

    baseline_dir = None
    for candidate in baseline_dir_candidates:
        if os.path.isdir(candidate):
            baseline_dir = candidate
            break

    if baseline_dir is not None:
        loaded = {}
        for predictor_type in ["linear", "mlp_small"]:
            test_file = os.path.join(
                baseline_dir, f"{predictor_type}_division_time_allgenes_seed{seed}_test.json"
            )
            if not os.path.exists(test_file):
                continue
            try:
                with open(test_file, "r") as f:
                    data = json.load(f)
                y = np.array(data.get("test_y", []), dtype=float)
                pred = np.array(data.get("test_pred", []), dtype=float)
                if len(y) == 0 or len(pred) == 0:
                    continue
                valid = (y >= 0) & (pred >= 0)
                y = y[valid]
                pred = pred[valid]
                if len(y) == 0:
                    continue
                diff = pred - y
                rmse = float(np.sqrt(np.mean(diff ** 2)))
                mae = float(np.mean(np.abs(diff)))
                loaded[predictor_type] = {"rmse": rmse, "mae": mae}
            except Exception:
                continue
        if "linear" in loaded and "mlp_small" in loaded:
            return loaded

    # Legacy fallback: same computation as above on
    # baseline_results/division_time_allgenes/*_division_time_allgenes_seed42_test.json
    # (matches default --seed 42 when result files are missing). Multi-seed means differ; see
    # baseline_results/comparison_summary.txt TASK: DIVISION_TIME_ALLGENES.
    return {
        "linear": {"rmse": 8.048938230471947, "mae": 5.608310108943502},
        "mlp_small": {"rmse": 7.468945928373889, "mae": 5.144160121611351},
    }


def main():
    parser = argparse.ArgumentParser(description='Test division_time prediction by removing each gene individually')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--output_dir', type=str, default='division_time_gene_ablation',
                       help='Output directory for datasets (default: division_time_gene_ablation)')
    parser.add_argument('--input_length', type=int, default=5,
                       help='Number of input time points (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Seed for train/test splits (default: 42)')
    parser.add_argument('--start_gene_idx', type=int, default=0,
                       help='Start index for gene list (for resuming, default: 0)')
    parser.add_argument('--end_gene_idx', type=int, default=None,
                       help='End index for gene list (for parallel processing, default: None = all)')
    parser.add_argument('--summary_only', action='store_true',
                       help='Only recompute summary from existing summary_seed{seed}.json; do not rerun experiments')
    args = parser.parse_args()
    
    summary_file = os.path.join(args.output_dir, f"summary_seed{args.seed}.json")

    if args.summary_only:
        if not os.path.isfile(summary_file):
            print(f"Error: --summary_only requires existing {summary_file}")
            return
        print(f"Loading existing results from {summary_file}...")
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
        all_results = summary_data.get('results', {})
        # Prefer baseline file for latest; recompute differences with current baseline
        baseline = load_baseline_division_time(args.output_dir, args.seed)
        baseline = _normalize_baseline(baseline)
        # Recompute test_rmse_difference and test_mae_difference for each result (baseline may have changed)
        for gene, result in all_results.items():
            if result:
                for predictor_type in ['linear', 'mlp_small']:
                    if predictor_type in result and predictor_type in baseline:
                        result[predictor_type]['test_rmse_difference'] = (
                            result[predictor_type]['test_rmse'] - baseline[predictor_type]['rmse']
                        )
                        result[predictor_type]['test_mae_difference'] = (
                            result[predictor_type]['test_mae'] - baseline[predictor_type]['mae']
                        )
        summary_data['baseline'] = baseline
        summary_data['results'] = all_results
        with open(summary_file, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"  Loaded {len(all_results)} gene results. Recomputed differences, updated JSON. Recomputing summary TXT.")
    else:
        # Initialize processor
        processor = DatasetProcessor(
            json_folder_path=args.data_folder,
            task='division_time',
            input_length=args.input_length,
            output_length=1,
            datasets_path=args.output_dir
        )
        
        print("Step 1: Collecting all genes...")
        all_genes = collect_all_available_genes(args.data_folder)
        print(f"  Found {len(all_genes)} total genes")
        
        # Limit gene range if specified
        if args.end_gene_idx is not None:
            all_genes = all_genes[args.start_gene_idx:args.end_gene_idx]
        else:
            all_genes = all_genes[args.start_gene_idx:]
        
        print(f"  Testing {len(all_genes)} genes (indices {args.start_gene_idx} to {args.start_gene_idx + len(all_genes) - 1})")
        
        # Create directories
        dataset_dir = os.path.join(args.output_dir, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Get unified cell split (same split for baseline and ablation)
        print("\nStep 2: Generating unified cell split...")
        train_cells, test_cells = get_unified_cell_split_division_time(processor, seed=args.seed)
        print(f"  Train cells: {len(train_cells)}, Test cells: {len(test_cells)}")
        
        print("\nStep 3: Initializing embedding extractor...")
        from baseline_embeddings import BaseEmbeddingExtractor
        extractor = BaseEmbeddingExtractor()
        
        # Load baseline (division_time_allgenes; hardcoded, no file needed)
        print("\nStep 4: Loading baseline (division_time with all genes)...")
        baseline = load_baseline_division_time(args.output_dir, args.seed)
        print(f"  Linear: RMSE={baseline['linear']['rmse']:.4f}, MAE={baseline['linear']['mae']:.4f}")
        
        print("\nStep 5: Testing each gene (ablation)...")
        all_results = {}
        if os.path.isfile(summary_file):
            print(f"  Loading existing results from {summary_file} (resume)...")
            try:
                with open(summary_file, 'r') as f:
                    prev = json.load(f)
                all_results = prev.get('results', {})
                print(f"  Resuming: {len(all_results)} genes already completed")
            except Exception as e:
                print(f"  Could not load previous results: {e}")
    
    if not args.summary_only:
        genes_to_run = [g for g in all_genes if g not in all_results]
        if len(genes_to_run) < len(all_genes):
            print(f"  Skipping {len(all_genes) - len(genes_to_run)} already completed genes")

        def save_summary_incremental():
            """Save current ablation progress to disk (call after each gene)."""
            os.makedirs(args.output_dir, exist_ok=True)
            summary_data = {
                'seed': args.seed,
                'baseline': baseline,
                'n_genes_tested': len(all_results),
                'gene_indices': {
                    'start': args.start_gene_idx,
                    'end': args.start_gene_idx + len(all_genes) - 1
                },
                'results': all_results
            }
            with open(summary_file, 'w') as f:
                json.dump(summary_data, f, indent=2)

        for idx, excluded_gene in enumerate(genes_to_run):
            print(f"\n  [{len(all_results)+idx+1}/{len(all_genes)}] Testing without gene: {excluded_gene}")
            
            try:
                # Generate dataset without this gene
                print(f"    Generating dataset...")
                save_division_time_data_without_gene(
                    processor, train_dir, test_dir,
                    all_genes, excluded_gene,
                    train_cells, test_cells, seed=args.seed
                )
                
                # Test
                print(f"    Testing...")
                results = test_division_time_without_gene(
                    extractor, excluded_gene, args.output_dir, args.seed
                )
                
                if results:
                    # Compute differences from baseline
                    for predictor_type in ['linear', 'mlp_small']:
                        if predictor_type in results:
                            rmse_diff = results[predictor_type]['test_rmse'] - baseline[predictor_type]['rmse']
                            mae_diff = results[predictor_type]['test_mae'] - baseline[predictor_type]['mae']
                            
                            results[predictor_type]['test_rmse_difference'] = rmse_diff
                            results[predictor_type]['test_mae_difference'] = mae_diff
                    
                    all_results[excluded_gene] = results
                    print(f"    ✓ Completed")
                else:
                    print(f"    ✗ Failed to get results")
                    all_results[excluded_gene] = None
                save_summary_incremental()
                    
            except Exception as e:
                print(f"    ✗ Error: {e}")
                import traceback
                traceback.print_exc()
                all_results[excluded_gene] = None
                save_summary_incremental()
                continue
    
    print("\nStep 6: Saving summary...")
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.summary_only:
        summary_data = {
            'seed': args.seed,
            'baseline': baseline,
            'n_genes_tested': len(all_results),
            'gene_indices': {'start': args.start_gene_idx, 'end': args.start_gene_idx + len(all_genes) - 1},
            'results': all_results
        }
        with open(summary_file, 'w') as f:
            json.dump(summary_data, f, indent=2)
        print(f"  Summary JSON saved to: {summary_file}")
    
    # Generate summary text (top 20 by positive difference: removal hurt RMSE/MAE most = most important genes)
    summary_lines = []
    summary_lines.append("="*80)
    summary_lines.append("RESULTS SUMMARY")
    summary_lines.append("="*80)
    
    for predictor_type in ['linear', 'mlp_small']:
        summary_lines.append(f"\n{predictor_type.upper()} - Top 20 genes with largest positive impact on RMSE:")
        
        gene_impacts_rmse = []
        for gene, result in all_results.items():
            if result and predictor_type in result:
                rmse_diff = result[predictor_type]['test_rmse_difference']
                gene_impacts_rmse.append((gene, rmse_diff))
        
        # Sort by positive RMSE difference
        gene_impacts_rmse.sort(key=lambda x: x[1], reverse=True)
        
        for gene, rmse_diff in gene_impacts_rmse[:20]:
            baseline_rmse = baseline[predictor_type]['rmse']
            current_rmse = baseline_rmse + rmse_diff
            summary_lines.append(f"  {gene:20s}: {baseline_rmse:.4f} → {current_rmse:.4f} ({rmse_diff:+.4f})")
        
        summary_lines.append(f"\n{predictor_type.upper()} - Top 20 genes with largest positive impact on MAE:")
        
        gene_impacts_mae = []
        for gene, result in all_results.items():
            if result and predictor_type in result:
                mae_diff = result[predictor_type]['test_mae_difference']
                gene_impacts_mae.append((gene, mae_diff))
        
        # Sort by positive MAE difference (descending)
        gene_impacts_mae.sort(key=lambda x: x[1], reverse=True)
        
        for gene, mae_diff in gene_impacts_mae[:20]:
            baseline_mae = baseline[predictor_type]['mae']
            current_mae = baseline_mae + mae_diff
            summary_lines.append(f"  {gene:20s}: {baseline_mae:.4f} → {current_mae:.4f} ({mae_diff:+.4f})")
    
    summary_lines.append(f"\n{'='*80}")
    
    # Save summary to text file
    summary_txt_file = os.path.join(args.output_dir, f"summary_seed{args.seed}.txt")
    with open(summary_txt_file, 'w') as f:
        f.write('\n'.join(summary_lines))
    print(f"  Summary text saved to: {summary_txt_file}")
    print("Done!")


if __name__ == "__main__":
    main()
