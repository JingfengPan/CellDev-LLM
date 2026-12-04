#!/usr/bin/env python3
"""
Purpose:
    Sweep input-window lengths for cellfate and/or division-time pipelines, caching embeddings/tensors per sweep into structured summaries.

Used in the paper:
    Input-length analysis (Methods): Figs. 3g and 4e. Uses cells with at least one window of 10 consecutive valid time
    points, one unstratified 80/20 cell-level split per seed shared by all lengths, windows that end at the same time
    points for every length, predictors with a fixed random state, and (for division) unstandardized targets with
    unrounded, unclipped predictions.

Input:
    - CLI ``--data_folder`` (default ``data/raw``), ``--base_dir`` (default ``varying_input_lengths``), ``--seed_start`` / ``--n_seeds``,
      ``--task`` ``cellfate`` | ``division_time`` | ``both``, ``--embedding_max_length``, ``--embedding_batch_size``, ``--summary-only``
      (rebuild ``summary.json`` from existing ``results_seed*.json`` without retraining).
    - Input lengths swept are fixed in code as ``[1, 2, …, 10]`` timepoints (not CLI-configurable).

Output:
    - Per-seed JSON artifacts plus aggregated ``summary.json`` under ``base_dir`` for ``plot_varying_input_lengths.py``.
"""

import copy
import os
import sys
import json
import numpy as np
import argparse
from typing import List, Dict, Tuple, Set, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor

# Import from existing modules
from generate_dataset import DatasetProcessor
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
    print(f"Using GPU selector '{gpu_selector}' (CUDA_VISIBLE_DEVICES={gpu_selector})")
    return gpu_selector

real_gpu_index = _set_cuda_visible_devices_from_argv()


def generate_balanced_windows_varying_input(
    time_points: List[str],
    input_lengths: List[int]
) -> Dict[int, List[List[str]]]:
    """Generate balanced windows for varying input lengths.
    
    Ensures all input lengths have exactly the same number of windows per cell
    by making all windows end at the same positions (truncating the head for smaller inputs).
    
    Args:
        time_points: List of timepoint strings, sorted by time
        input_lengths: List of input lengths to test
    
    Returns:
        Dictionary mapping input_length -> list of window timepoint lists
        where each window is a list of time strings
    
    Raises:
        AssertionError: If sample counts are not equal across all input lengths
    """
    if len(input_lengths) == 0:
        return {}
    
    T = len(time_points)
    max_input_length = max(input_lengths)
    
    # Determine valid window end positions (using max_input_length)
    # Windows end at position t, so they start at t - input_length + 1
    # For max_input_length: need t >= max_input_length - 1, so t can be from max_input_length-1 to T-1
    valid_end_positions = list(range(max_input_length - 1, T))
    
    result = {}
    
    # Generate windows for each input_length
    # All windows end at the same positions (valid_end_positions)
    for L_in in input_lengths:
        windows = []
        for end_pos in valid_end_positions:
            # Window starts at end_pos - L_in + 1
            start_pos = end_pos - L_in + 1
            
            # Verify bounds
            if start_pos < 0:
                continue
            
            window = time_points[start_pos:end_pos + 1]
            if len(window) == L_in:
                windows.append(window)
        
        result[L_in] = windows
    
    # Assert that all input lengths have the same number of windows
    if len(result) > 0:
        sample_counts = [len(windows) for windows in result.values()]
        assert len(set(sample_counts)) == 1, (
            f"Sample counts must be equal across all input lengths. "
            f"Got counts: {dict(zip(result.keys(), sample_counts))}"
        )
    
    return result


def get_unified_cell_split(processor: DatasetProcessor, max_input_length: int, seed: int = 42) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
    """Get unified train/test split using cells that meet the maximum requirements.
    
    This ensures all input_length combinations use the same cell set for fair comparison.
    
    Args:
        processor: DatasetProcessor instance
        max_input_length: Maximum input length to test
        seed: Seed for train/test split
    
    Returns:
        Tuple of (train_cells, test_cells) sets
    """
    # Load raw JSON files (alive cells)
    raw_data = processor.load_json_files(state='alive')
    
    # Collect all cells that meet the minimum requirements
    # For cellfate and division_time, we need at least max_input_length timepoints
    min_required_timepoints = max_input_length
    
    valid_cell_data = []
    for sample_idx, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            time_points = sorted(cell_time_data.keys(), key=int)
            
            # Must have at least min_required_timepoints
            if len(time_points) < min_required_timepoints:
                continue
            
            # Check if cell has at least one valid window of minimum size
            has_valid_window = False
            for start_idx in range(len(time_points) - min_required_timepoints + 1):
                window_times = time_points[start_idx:start_idx + min_required_timepoints]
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
                valid_cell_data.append((sample_idx, cell_name, cell_time_data))
    
    if len(valid_cell_data) == 0:
        return set(), set()
    
    # Create unified train/test split
    unique_cells = [(sidx, cname) for sidx, cname, _ in valid_cell_data]
    cell_indices = np.arange(len(unique_cells))
    train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
    train_cells = {unique_cells[int(i)] for i in train_idx}
    test_cells = {unique_cells[int(i)] for i in test_idx}
    
    return train_cells, test_cells


def save_cellfate_data_balanced(
    processor: DatasetProcessor,
    base_dir: str,
    input_lengths: List[int],
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42
) -> Dict[int, Tuple[int, int]]:
    """Save cellfate data for all input lengths with balanced windows.
    
    Generates balanced windows for all input lengths to ensure they share
    the same temporal support and have equal sample counts.
    
    Args:
        processor: DatasetProcessor instance
        base_dir: Base directory for datasets
        input_lengths: List of input lengths to test
        train_cells: Pre-determined set of train cells
        test_cells: Pre-determined set of test cells
        seed: Seed for filename
    
    Returns:
        Dictionary mapping input_length -> (num_train_samples, num_test_samples)
    """
    # Load raw JSON files (alive cells)
    raw_data = processor.load_json_files(state='alive')
    all_available_genes = processor._collect_all_available_genes(raw_data)
    
    # Collect windows for all cells, organized by input_length
    all_windows = {}  # {input_length: [(sample_idx, cell_name, is_train, is_test, window_times, cell_time_data), ...]}
    
    for sample_idx, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            # Only process cells in the unified split
            is_train = (sample_idx, cell_name) in train_cells
            is_test = (sample_idx, cell_name) in test_cells
            if not is_train and not is_test:
                continue
            
            # Get alive cell timepoints
            time_points = sorted(cell_time_data.keys(), key=int)
            
            if len(time_points) < max(input_lengths):
                continue
            
            # Generate balanced windows for all input lengths
            try:
                windows_dict = generate_balanced_windows_varying_input(
                    time_points,
                    input_lengths
                )
            except (ValueError, AssertionError):
                # If window generation fails, skip this cell
                continue
            
            # Pre-validate window positions: check if ALL timepoints in the range are valid
            max_input_length = max(input_lengths)
            valid_end_positions = set()
            
            # Check all potential end positions (windows end at position t)
            for end_pos in range(max_input_length - 1, len(time_points)):
                # Check if all timepoints that could be used by any input_length are valid
                # The maximum window would start at end_pos - max_input_length + 1
                start_pos = end_pos - max_input_length + 1
                window_timepoints = time_points[start_pos:end_pos + 1]
                
                all_valid = True
                for tp_str in window_timepoints:
                    rec = cell_time_data.get(tp_str)
                    if rec is None or not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                
                if all_valid:
                    valid_end_positions.add(end_pos)
            
            # Filter windows to only keep those from valid positions
            filtered_windows_dict = {}
            for L_in, windows in windows_dict.items():
                filtered_windows = []
                for window in windows:
                    # Window ends at the last timepoint
                    end_tp = window[-1]
                    try:
                        end_pos = time_points.index(end_tp)
                        if end_pos in valid_end_positions:
                            filtered_windows.append(window)
                    except ValueError:
                        continue
                
                if len(filtered_windows) > 0:
                    filtered_windows_dict[L_in] = filtered_windows
            
            # Verify balance is maintained after filtering
            if len(filtered_windows_dict) > 0:
                sample_counts_after_filter = [len(windows) for windows in filtered_windows_dict.values()]
                if len(set(sample_counts_after_filter)) > 1:
                    # Balance broken - skip this cell entirely
                    continue
                if len(filtered_windows_dict) < len(input_lengths):
                    # Missing some input_lengths - skip cell to maintain balance
                    continue
            
            # Store filtered windows with cell metadata
            for L_in, windows in filtered_windows_dict.items():
                if L_in not in all_windows:
                    all_windows[L_in] = []
                
                for window_times in windows:
                    current_time = int(window_times[-1])
                    
                    # Get cell fate at current time
                    current_snapshot = cell_time_data.get(str(current_time), {})
                    cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                    if cell_fate == 'Unspecified' or cell_fate == 'Other' or cell_fate is None or cell_fate == 'Unknown':
                        continue
                    
                    all_windows[L_in].append((
                        sample_idx, cell_name, is_train, is_test,
                        window_times, cell_time_data
                    ))
    
    # Save windows for each input_length
    sample_counts = {}
    
    for input_length, windows_list in all_windows.items():
        # Create directory for this input length
        combo_dir = f"input_{input_length}"
        data_dir = os.path.join(base_dir, "cellfate", combo_dir, "datasets")
        train_dir = os.path.join(data_dir, "train")
        test_dir = os.path.join(data_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Open output files
        train_path = os.path.join(train_dir, f"cellfate_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"cellfate_test_seed{seed}.jsonl")
        
        train_count = 0
        test_count = 0
        
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for sample_idx, cell_name, is_train, is_test, window_times, cell_time_data in windows_list:
                target_file = f_train if is_train else f_test
                
                # Build input text (all genes)
                input_parts = []
                for t_str in window_times:
                    rec = cell_time_data.get(t_str)
                    feats = processor._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_parts.append(f"Time_{int(t_str)}: " + processor._format_features_allgenes(features_row, all_available_genes))
                
                input_text = " | ".join(input_parts)
                
                # Get cell fate at current time
                current_time = int(window_times[-1])
                current_snapshot = cell_time_data.get(str(current_time), {})
                cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                
                entry = {
                    "sample": sample_idx,
                    "cell": cell_name,
                    "input": input_text,
                    "output": cell_fate,
                }
                
                target_file.write(json.dumps(entry) + "\n")
                
                if is_train:
                    train_count += 1
                elif is_test:
                    test_count += 1
        
        sample_counts[input_length] = (train_count, test_count)
    
    return sample_counts


def save_division_time_data_balanced(
    processor: DatasetProcessor,
    base_dir: str,
    input_lengths: List[int],
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42
) -> Dict[int, Tuple[int, int]]:
    """Save division_time data for all input lengths with balanced windows.
    
    Generates balanced windows for all input lengths to ensure they share
    the same temporal support and have equal sample counts.
    
    Args:
        processor: DatasetProcessor instance
        base_dir: Base directory for datasets
        input_lengths: List of input lengths to test
        train_cells: Pre-determined set of train cells
        test_cells: Pre-determined set of test cells
        seed: Seed for filename
    
    Returns:
        Dictionary mapping input_length -> (num_train_samples, num_test_samples)
    """
    import csv
    
    # Load raw JSON files (alive cells)
    raw_data = processor.load_json_files(state='alive')
    all_available_genes = processor._collect_all_available_genes(raw_data)
    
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
        return {}
    
    # Find first time for each cell
    cell_first_time = {}
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if isinstance(cell_time_data, dict):
                time_points = sorted(cell_time_data.keys(), key=int)
                if len(time_points) > 0:
                    cell_first_time[(sample_num, cell_name)] = int(time_points[0])
    
    # Collect windows for all cells, organized by input_length
    all_windows = {}  # {input_length: [(sample_idx, cell_name, is_train, is_test, window_times, division_time, cell_time_data), ...]}
    
    for sample_idx, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            # Only process cells in the unified split
            is_train = (sample_idx, cell_name) in train_cells
            is_test = (sample_idx, cell_name) in test_cells
            if not is_train and not is_test:
                continue
            
            # Only process cells that have children (i.e., will divide)
            if cell_name not in parent_to_children:
                continue
            
            children = parent_to_children[cell_name]
            child_first_times = []
            for child_name in children:
                first_time = cell_first_time.get((sample_idx, child_name))
                if first_time is not None:
                    child_first_times.append(first_time)
            
            if len(child_first_times) != len(children):
                continue
            
            # Compute division time from when children first appear
            division_time = min(child_first_times)
            
            # Get alive cell timepoints
            time_points = sorted(cell_time_data.keys(), key=int)
            
            if len(time_points) < max(input_lengths):
                continue
            
            # Generate balanced windows for all input lengths
            try:
                windows_dict = generate_balanced_windows_varying_input(
                    time_points,
                    input_lengths
                )
            except (ValueError, AssertionError):
                # If window generation fails, skip this cell
                continue
            
            # Pre-validate window positions: check if ALL timepoints in the range are valid
            # AND if the window end time is before division_time
            max_input_length = max(input_lengths)
            valid_end_positions = set()
            
            # Check all potential end positions (windows end at position t)
            for end_pos in range(max_input_length - 1, len(time_points)):
                end_time = int(time_points[end_pos])
                
                # Skip if end time is at or after division
                if end_time >= division_time:
                    continue
                
                # Check if all timepoints that could be used by any input_length are valid
                start_pos = end_pos - max_input_length + 1
                window_timepoints = time_points[start_pos:end_pos + 1]
                
                all_valid = True
                for tp_str in window_timepoints:
                    rec = cell_time_data.get(tp_str)
                    if rec is None or not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                
                if all_valid:
                    valid_end_positions.add(end_pos)
            
            # Filter windows to only keep those from valid positions
            filtered_windows_dict = {}
            for L_in, windows in windows_dict.items():
                filtered_windows = []
                for window in windows:
                    # Window ends at the last timepoint
                    end_tp = window[-1]
                    try:
                        end_pos = time_points.index(end_tp)
                        if end_pos in valid_end_positions:
                            filtered_windows.append(window)
                    except ValueError:
                        continue
                
                if len(filtered_windows) > 0:
                    filtered_windows_dict[L_in] = filtered_windows
            
            # Verify balance is maintained after filtering
            if len(filtered_windows_dict) > 0:
                sample_counts_after_filter = [len(windows) for windows in filtered_windows_dict.values()]
                if len(set(sample_counts_after_filter)) > 1:
                    # Balance broken - skip this cell entirely
                    continue
                if len(filtered_windows_dict) < len(input_lengths):
                    # Missing some input_lengths - skip cell to maintain balance
                    continue
            
            # Store filtered windows with cell metadata
            for L_in, windows in filtered_windows_dict.items():
                if L_in not in all_windows:
                    all_windows[L_in] = []
                
                for window_times in windows:
                    all_windows[L_in].append((
                        sample_idx, cell_name, is_train, is_test,
                        window_times, division_time, cell_time_data
                    ))
    
    # Save windows for each input_length
    sample_counts = {}
    
    for input_length, windows_list in all_windows.items():
        # Create directory for this input length
        combo_dir = f"input_{input_length}"
        data_dir = os.path.join(base_dir, "division_time", combo_dir, "datasets")
        train_dir = os.path.join(data_dir, "train")
        test_dir = os.path.join(data_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Open output files
        train_path = os.path.join(train_dir, f"division_time_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"division_time_test_seed{seed}.jsonl")
        
        train_count = 0
        test_count = 0
        
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for sample_idx, cell_name, is_train, is_test, window_times, division_time, cell_time_data in windows_list:
                target_file = f_train if is_train else f_test
                
                current_time = int(window_times[-1])
                
                # Compute relative division time
                relative_division_time = division_time - current_time
                
                # Build input text (all genes)
                input_parts = []
                for t_str in window_times:
                    rec = cell_time_data.get(t_str)
                    feats = processor._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_parts.append(f"Time_{int(t_str)}: " + processor._format_features_allgenes(features_row, all_available_genes))
                
                input_text = " | ".join(input_parts)
                
                entry = {
                    "sample": sample_idx,
                    "cell": cell_name,
                    "input": input_text,
                    "output": relative_division_time,
                }
                
                target_file.write(json.dumps(entry) + "\n")
                
                if is_train:
                    train_count += 1
                elif is_test:
                    test_count += 1
        
        sample_counts[input_length] = (train_count, test_count)
    
    return sample_counts


def test_cellfate_with_input_length(
    extractor: BaseEmbeddingExtractor,
    input_length: int,
    base_dir: str,
    split_seed: int = 42,
    embedding_max_length: int = None,
    embedding_batch_size: int = 1
) -> Dict[str, float]:
    """Test cellfate with a specific input length.
    
    Args:
        extractor: BaseEmbeddingExtractor instance
        input_length: Number of input time points
        base_dir: Base directory for datasets
        split_seed: Seed for filename
    
    Returns:
        Dictionary with accuracy results
    """
    # Create directories for this input length
    combo_dir = f"input_{input_length}"
    data_dir = os.path.join(base_dir, "cellfate", combo_dir, "datasets")
    results_dir = os.path.join(base_dir, "cellfate", combo_dir, "results")
    
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")
    
    # Load data (already saved by save_cellfate_data_balanced)
    train_path = os.path.join(train_dir, f"cellfate_train_seed{split_seed}.jsonl")
    test_path = os.path.join(test_dir, f"cellfate_test_seed{split_seed}.jsonl")
    
    train_data = []
    test_data = []
    if os.path.exists(train_path):
        with open(train_path, 'r') as f:
            for line in f:
                train_data.append(json.loads(line))
    if os.path.exists(test_path):
        with open(test_path, 'r') as f:
            for line in f:
                test_data.append(json.loads(line))
    
    train_count = len(train_data)
    test_count = len(test_data)
    
    # Extract embeddings
    print(f"  Extracting embeddings...")
    train_inputs = [item["input"] for item in train_data]
    test_inputs = [item["input"] for item in test_data]
    train_outputs = [item["output"] for item in train_data]
    test_outputs = [item["output"] for item in test_data]
    
    train_embeddings = extractor.extract_embeddings(
        train_inputs,
        pooling="mean",
        batch_size=embedding_batch_size,
        max_length=embedding_max_length,
    )
    test_embeddings = extractor.extract_embeddings(
        test_inputs,
        pooling="mean",
        batch_size=embedding_batch_size,
        max_length=embedding_max_length,
    )
    
    # Standardize
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    # Encode labels
    unique_labels = sorted(list(set(train_outputs + test_outputs)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    train_y = np.array([label_to_idx[label] for label in train_outputs])
    test_y = np.array([label_to_idx[label] for label in test_outputs])
    
    results = {}
    
    # Train linear predictor
    # Use fixed random_state=42 for reproducibility - seeds only vary train/test split
    print(f"  Training linear predictor...")
    linear_predictor = LogisticRegression(max_iter=1000, random_state=42)
    linear_predictor.fit(train_X, train_y)
    
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    linear_test_auroc_weighted = None
    if hasattr(linear_predictor, "predict_proba"):
        try:
            linear_test_proba = linear_predictor.predict_proba(test_X)
            if len(unique_labels) > 2:
                linear_test_auroc_weighted = float(
                    roc_auc_score(
                        test_y,
                        linear_test_proba,
                        average='weighted',
                        multi_class='ovr',
                        labels=list(range(len(unique_labels))),
                    )
                )
            else:
                linear_test_auroc_weighted = float(roc_auc_score(test_y, linear_test_proba[:, 1]))
        except Exception:
            linear_test_auroc_weighted = None
    
    results['linear'] = {
        'train_accuracy': float(accuracy_score(train_y, train_pred_linear)),
        'test_accuracy': float(accuracy_score(test_y, test_pred_linear)),
        'test_auroc_weighted': linear_test_auroc_weighted,
    }
    
    # Train MLP predictor
    # Use fixed random_state=42 for reproducibility - seeds only vary train/test split
    print(f"  Training MLP predictor...")
    mlp_predictor = MLPClassifier(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    mlp_predictor.fit(train_X, train_y)
    
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    mlp_test_auroc_weighted = None
    if hasattr(mlp_predictor, "predict_proba"):
        try:
            mlp_test_proba = mlp_predictor.predict_proba(test_X)
            if len(unique_labels) > 2:
                mlp_test_auroc_weighted = float(
                    roc_auc_score(
                        test_y,
                        mlp_test_proba,
                        average='weighted',
                        multi_class='ovr',
                        labels=list(range(len(unique_labels))),
                    )
                )
            else:
                mlp_test_auroc_weighted = float(roc_auc_score(test_y, mlp_test_proba[:, 1]))
        except Exception:
            mlp_test_auroc_weighted = None
    
    results['mlp_small'] = {
        'train_accuracy': float(accuracy_score(train_y, train_pred_mlp)),
        'test_accuracy': float(accuracy_score(test_y, test_pred_mlp)),
        'test_auroc_weighted': mlp_test_auroc_weighted,
    }
    
    # Save results
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    with open(results_file, 'w') as f:
        json.dump({
            'input_length': input_length,
            'task': 'cellfate',
            'train_samples': train_count,
            'test_samples': test_count,
            'num_classes': len(unique_labels),
            'classes': unique_labels,
            'results': results
        }, f, indent=2)
    
    return results


def test_division_time_with_input_length(
    extractor: BaseEmbeddingExtractor,
    input_length: int,
    base_dir: str,
    split_seed: int = 42,
    embedding_max_length: int = None,
    embedding_batch_size: int = 1
) -> Dict[str, float]:
    """Test division_time with a specific input length.
    
    Args:
        extractor: BaseEmbeddingExtractor instance
        input_length: Number of input time points
        base_dir: Base directory for datasets
        split_seed: Seed for filename
    
    Returns:
        Dictionary with MSE, RMSE, MAE results
    """
    # Create directories for this input length
    combo_dir = f"input_{input_length}"
    data_dir = os.path.join(base_dir, "division_time", combo_dir, "datasets")
    results_dir = os.path.join(base_dir, "division_time", combo_dir, "results")
    
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")
    
    # Load data (already saved by save_division_time_data_balanced)
    train_path = os.path.join(train_dir, f"division_time_train_seed{split_seed}.jsonl")
    test_path = os.path.join(test_dir, f"division_time_test_seed{split_seed}.jsonl")
    
    train_data = []
    test_data = []
    if os.path.exists(train_path):
        with open(train_path, 'r') as f:
            for line in f:
                train_data.append(json.loads(line))
    if os.path.exists(test_path):
        with open(test_path, 'r') as f:
            for line in f:
                test_data.append(json.loads(line))
    
    train_count = len(train_data)
    test_count = len(test_data)
    
    # Extract embeddings
    print(f"  Extracting embeddings...")
    train_inputs = [item["input"] for item in train_data]
    test_inputs = [item["input"] for item in test_data]
    train_outputs = np.array([item["output"] for item in train_data])
    test_outputs = np.array([item["output"] for item in test_data])
    
    train_embeddings = extractor.extract_embeddings(
        train_inputs,
        pooling="mean",
        batch_size=embedding_batch_size,
        max_length=embedding_max_length,
    )
    test_embeddings = extractor.extract_embeddings(
        test_inputs,
        pooling="mean",
        batch_size=embedding_batch_size,
        max_length=embedding_max_length,
    )
    
    # Standardize
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    results = {}
    
    # Train linear predictor
    # Use fixed random_state=42 for reproducibility - seeds only vary train/test split
    print(f"  Training linear predictor...")
    linear_predictor = Ridge(alpha=1.0, random_state=42)
    linear_predictor.fit(train_X, train_outputs)
    
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    
    results['linear'] = {
        'train_mse': float(mean_squared_error(train_outputs, train_pred_linear)),
        'train_rmse': float(np.sqrt(mean_squared_error(train_outputs, train_pred_linear))),
        'train_mae': float(mean_absolute_error(train_outputs, train_pred_linear)),
        'test_mse': float(mean_squared_error(test_outputs, test_pred_linear)),
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_linear))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_linear))
    }
    
    # Train MLP predictor
    # Use fixed random_state=42 for reproducibility - seeds only vary train/test split
    print(f"  Training MLP predictor...")
    mlp_predictor = MLPRegressor(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    mlp_predictor.fit(train_X, train_outputs)
    
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    
    results['mlp_small'] = {
        'train_mse': float(mean_squared_error(train_outputs, train_pred_mlp)),
        'train_rmse': float(np.sqrt(mean_squared_error(train_outputs, train_pred_mlp))),
        'train_mae': float(mean_absolute_error(train_outputs, train_pred_mlp)),
        'test_mse': float(mean_squared_error(test_outputs, test_pred_mlp)),
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_mlp))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_mlp))
    }
    
    # Save results
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    with open(results_file, 'w') as f:
        json.dump({
            'input_length': input_length,
            'task': 'division_time',
            'train_samples': train_count,
            'test_samples': test_count,
            'results': results
        }, f, indent=2)
    
    return results


ALL_SUMMARY_TASKS = ("cellfate", "division_time")


def results_json_path(base_dir: str, task: str, input_length: int, seed: int) -> str:
    return os.path.join(
        base_dir, task, f"input_{input_length}", "results", f"results_seed{seed}.json"
    )


def load_result_payload_from_file(path: str) -> Dict:
    with open(path, "r") as f:
        doc = json.load(f)
    return doc["results"]


def build_all_results_from_disk(
    base_dir: str,
    tasks: List[str],
    input_lengths: List[int],
    seeds: List[int],
) -> Dict:
    """
    Reconstruct all_results from results_seed*.json (same shape as in-memory runs).
    """
    all_results: Dict = {}
    for task in tasks:
        all_results[task] = {}
        for input_length in input_lengths:
            seed_payloads: List[Dict] = []
            for seed in seeds:
                p = results_json_path(base_dir, task, input_length, seed)
                if os.path.isfile(p):
                    try:
                        seed_payloads.append(load_result_payload_from_file(p))
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"  WARNING: could not load {p}: {e} (treat as missing)")
            if seed_payloads:
                all_results[task][input_length] = {
                    "linear": {},
                    "mlp_small": {},
                    "seed_results": seed_payloads,
                }
    return all_results


def summary_tasks_from_all_results(all_results: Dict) -> List[str]:
    """Stable task list for summary.json: tasks with at least one input_length that has seed_results."""
    out: List[str] = []
    for t in ALL_SUMMARY_TASKS:
        block = all_results.get(t)
        if not isinstance(block, dict):
            continue
        if any(
            isinstance(v, dict) and v.get("seed_results")
            for v in block.values()
        ):
            out.append(t)
    return out


def build_aggregated_results(
    all_results: Dict[str, Dict[int, Dict[str, List[Dict[str, Dict[str, float]]]]]],
    seeds: List[int]
) -> Dict[str, Dict[int, Optional[Dict[str, Dict[str, float]]]]]:
    """Aggregate per-seed results into mean/std metrics."""
    final_results = {}
    for task in all_results:
        final_results[task] = {}
        for input_length in all_results[task]:
            if 'seed_results' in all_results[task][input_length]:
                seed_results = all_results[task][input_length]['seed_results']
                if seed_results:
                    if task == 'cellfate':
                        linear_aurocs = [r['linear'].get('test_auroc_weighted') for r in seed_results if r['linear'].get('test_auroc_weighted') is not None]
                        mlp_aurocs = [r['mlp_small'].get('test_auroc_weighted') for r in seed_results if r['mlp_small'].get('test_auroc_weighted') is not None]
                        final_results[task][input_length] = {
                            'linear': {
                                'train_accuracy_mean': float(np.mean([r['linear']['train_accuracy'] for r in seed_results])),
                                'train_accuracy_std': float(np.std([r['linear']['train_accuracy'] for r in seed_results])),
                                'test_accuracy_mean': float(np.mean([r['linear']['test_accuracy'] for r in seed_results])),
                                'test_accuracy_std': float(np.std([r['linear']['test_accuracy'] for r in seed_results])),
                                'test_auroc_weighted_mean': float(np.mean(linear_aurocs)) if linear_aurocs else None,
                                'test_auroc_weighted_std': float(np.std(linear_aurocs)) if linear_aurocs else None,
                            },
                            'mlp_small': {
                                'train_accuracy_mean': float(np.mean([r['mlp_small']['train_accuracy'] for r in seed_results])),
                                'train_accuracy_std': float(np.std([r['mlp_small']['train_accuracy'] for r in seed_results])),
                                'test_accuracy_mean': float(np.mean([r['mlp_small']['test_accuracy'] for r in seed_results])),
                                'test_accuracy_std': float(np.std([r['mlp_small']['test_accuracy'] for r in seed_results])),
                                'test_auroc_weighted_mean': float(np.mean(mlp_aurocs)) if mlp_aurocs else None,
                                'test_auroc_weighted_std': float(np.std(mlp_aurocs)) if mlp_aurocs else None,
                            }
                        }
                    elif task == 'division_time':
                        final_results[task][input_length] = {
                            'linear': {
                                'train_mse_mean': float(np.mean([r['linear']['train_mse'] for r in seed_results])),
                                'train_mse_std': float(np.std([r['linear']['train_mse'] for r in seed_results])),
                                'train_rmse_mean': float(np.mean([r['linear']['train_rmse'] for r in seed_results])),
                                'train_rmse_std': float(np.std([r['linear']['train_rmse'] for r in seed_results])),
                                'train_mae_mean': float(np.mean([r['linear']['train_mae'] for r in seed_results])),
                                'train_mae_std': float(np.std([r['linear']['train_mae'] for r in seed_results])),
                                'test_mse_mean': float(np.mean([r['linear']['test_mse'] for r in seed_results])),
                                'test_mse_std': float(np.std([r['linear']['test_mse'] for r in seed_results])),
                                'test_rmse_mean': float(np.mean([r['linear']['test_rmse'] for r in seed_results])),
                                'test_rmse_std': float(np.std([r['linear']['test_rmse'] for r in seed_results])),
                                'test_mae_mean': float(np.mean([r['linear']['test_mae'] for r in seed_results])),
                                'test_mae_std': float(np.std([r['linear']['test_mae'] for r in seed_results])),
                            },
                            'mlp_small': {
                                'train_mse_mean': float(np.mean([r['mlp_small']['train_mse'] for r in seed_results])),
                                'train_mse_std': float(np.std([r['mlp_small']['train_mse'] for r in seed_results])),
                                'train_rmse_mean': float(np.mean([r['mlp_small']['train_rmse'] for r in seed_results])),
                                'train_rmse_std': float(np.std([r['mlp_small']['train_rmse'] for r in seed_results])),
                                'train_mae_mean': float(np.mean([r['mlp_small']['train_mae'] for r in seed_results])),
                                'train_mae_std': float(np.std([r['mlp_small']['train_mae'] for r in seed_results])),
                                'test_mse_mean': float(np.mean([r['mlp_small']['test_mse'] for r in seed_results])),
                                'test_mse_std': float(np.std([r['mlp_small']['test_mse'] for r in seed_results])),
                                'test_rmse_mean': float(np.mean([r['mlp_small']['test_rmse'] for r in seed_results])),
                                'test_rmse_std': float(np.std([r['mlp_small']['test_rmse'] for r in seed_results])),
                                'test_mae_mean': float(np.mean([r['mlp_small']['test_mae'] for r in seed_results])),
                                'test_mae_std': float(np.std([r['mlp_small']['test_mae'] for r in seed_results])),
                            }
                        }
                else:
                    final_results[task][input_length] = None
            else:
                final_results[task][input_length] = None
    return final_results


def save_summary(
    summary_file: str,
    input_lengths: List[int],
    tasks: List[str],
    seeds: List[int],
    seed_start: int,
    all_results: Dict[str, Dict[int, Dict[str, List[Dict[str, Dict[str, float]]]]]],
) -> None:
    """Persist aggregated summary to disk, merging with existing summary.json when needed.

    Any task that has no new aggregated block (empty on-disk rebuild, or not present in
    ``all_results``) keeps its previous ``results[task]`` from the existing file so a
    cellfate-only or division_time-only run does not wipe the other task's metrics.

    The ``tasks`` argument is kept for call-site compatibility; written ``tasks`` are
    derived from merged ``results`` (stable order: cellfate, then division_time).
    """
    _ = tasks  # callers still pass which run was active; merge output does not depend on it
    new_final = build_aggregated_results(all_results, seeds)
    merged_results: Dict = {}
    if os.path.isfile(summary_file):
        try:
            with open(summary_file, "r") as f:
                prev_doc = json.load(f)
            pr = prev_doc.get("results")
            if isinstance(pr, dict):
                merged_results = copy.deepcopy(pr)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARNING: could not read existing summary for merge ({summary_file}): {e}")

    for _task, block in new_final.items():
        if block:
            merged_results[_task] = block

    tasks_out = [t for t in ALL_SUMMARY_TASKS if merged_results.get(t)]
    with open(summary_file, "w") as f:
        json.dump(
            {
                "input_lengths": input_lengths,
                "tasks": tasks_out,
                "seeds": seeds,
                "n_seeds": len(seeds),
                "seed_start": seed_start,
                "results": merged_results,
            },
            f,
            indent=2,
        )


def main():
    parser = argparse.ArgumentParser(description='Test cellfate and division_time accuracy with varying input lengths')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--base_dir', type=str, default='varying_input_lengths',
                       help='Base directory for generated data')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for train/test splits (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5,
                       help='Number of different seeds to test (default: 5)')
    parser.add_argument('--task', type=str, choices=['cellfate', 'division_time', 'both'], default='both',
                       help='Task to test: cellfate, division_time, or both (default: both)')
    parser.add_argument(
        '--embedding_max_length',
        type=int,
        default=None,
        help=(
            'Tokenizer max_length. '
            'If set: same fixed value for every input_length.'
        ),
    )
    parser.add_argument(
        '--embedding_batch_size',
        type=int,
        default=1,
        help='Batch size for embedding extraction (lower avoids OOM)'
    )
    parser.add_argument(
        '--summary-only',
        action='store_true',
        help=(
            'Only rebuild summary.json from existing results_seed*.json on disk; '
            'no data generation, no embedding or model training.'
        ),
    )
    args = parser.parse_args()
    
    # Input lengths to test
    input_lengths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    
    # Determine which tasks to run
    if args.task == 'both':
        tasks = ['cellfate', 'division_time']
    else:
        tasks = [args.task]

    os.makedirs(args.base_dir, exist_ok=True)
    summary_file = os.path.join(args.base_dir, "summary.json")

    if args.summary_only:
        print("=" * 80)
        print("SUMMARY ONLY: rebuilding summary.json from disk")
        print("=" * 80)
        print(f"Base data directory: {args.base_dir}")
        print(f"Seeds: {seeds}")
        all_results = build_all_results_from_disk(
            args.base_dir, list(ALL_SUMMARY_TASKS), input_lengths, seeds
        )
        st = summary_tasks_from_all_results(all_results)
        if not st:
            print("No results_seed*.json found; summary not written.")
            return
        save_summary(
            summary_file=summary_file,
            input_lengths=input_lengths,
            tasks=st,
            seeds=seeds,
            seed_start=args.seed_start,
            all_results=all_results,
        )
        print(f"Summary written for tasks {st} -> {summary_file}")
        return

    print("="*80)
    print("TESTING CELLFATE AND DIVISION_TIME WITH VARYING INPUT LENGTHS")
    print("="*80)
    print(f"Input lengths: {input_lengths}")
    print(f"Tasks: {tasks}")
    print(f"Number of seeds: {args.n_seeds} (seeds: {seeds})")
    print(f"Data folder: {args.data_folder}")
    print(f"Base data directory: {args.base_dir}")
    if len(tasks) < len(ALL_SUMMARY_TASKS):
        keep = [t for t in ALL_SUMMARY_TASKS if t not in tasks]
        print(f"Merge mode: preserving on-disk results for {keep} (only {tasks} will be re-run)")
    print("="*80)
    
    # Initialize processor
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task='cellfate',  # Will be used for both tasks
        input_length=5,  # Default, will be overridden per test
        output_length=5,  # Not used for these tasks
        datasets_path=args.base_dir
    )
    
    # Initialize extractor
    print("\nInitializing embedding extractor...")
    extractor = BaseEmbeddingExtractor()
    
    # When truncating, keep the tail (latest timepoints) rather than the head.
    if hasattr(extractor, "tokenizer") and hasattr(extractor.tokenizer, "truncation_side"):
        extractor.tokenizer.truncation_side = "left"
    if hasattr(extractor, "processor") and hasattr(extractor.processor, "tokenizer"):
        if hasattr(extractor.processor.tokenizer, "truncation_side"):
            extractor.processor.tokenizer.truncation_side = "left"
    
    # Get maximum input length to determine unified cell set
    max_input_length = max(input_lengths)
    
    print(f"\n{'='*80}")
    print(f"ESTABLISHING UNIFIED CELL SPLIT")
    print(f"{'='*80}")
    print(f"Using cells with at least {max_input_length} timepoints")
    print(f"This ensures all configurations use the same cell set for fair comparison")
    print(f"{'='*80}")
    print("BALANCED WINDOW GENERATION:")
    print("  - All input lengths share the same temporal support")
    print("  - All input lengths have exactly the same number of samples")
    print("  - No random subsampling, no leakage across windows")
    print("="*80)
    
    if len(tasks) < len(ALL_SUMMARY_TASKS):
        all_results = build_all_results_from_disk(
            args.base_dir, list(ALL_SUMMARY_TASKS), input_lengths, seeds
        )
        for t in tasks:
            all_results[t] = {}
    else:
        all_results = {}

    print(f"\nProcessing {len(seeds)} seeds: {seeds}")
    print(f"Each seed will generate independent train/test splits and results will be aggregated.\n")
    
    for seed_idx, seed in enumerate(seeds, 1):
        print(f"\n{'='*80}")
        print(f"PROCESSING SEED {seed} ({seed_idx}/{len(seeds)})")
        print(f"{'='*80}")
        
        # Get unified cell split for this seed
        train_cells, test_cells = get_unified_cell_split(
            processor, max_input_length, seed=seed
        )
        
        if len(train_cells) == 0 or len(test_cells) == 0:
            print(f"Warning: No valid cells found for unified split with seed {seed}")
            print(f"Skipping seed {seed} and continuing to next seed...")
            continue
        
        print(f"Using {len(train_cells)} train cells, {len(test_cells)} test cells")
        
        # Generate balanced data for all tasks and input lengths
        for task in tasks:
            print(f"\n{'='*80}")
            print(f"GENERATING BALANCED DATA: {task.upper()}")
            print(f"{'='*80}")
            
            try:
                if task == 'cellfate':
                    print("  Generating balanced windows and saving data...")
                    sample_counts = save_cellfate_data_balanced(
                        processor, args.base_dir,
                        input_lengths=input_lengths,
                        train_cells=train_cells,
                        test_cells=test_cells,
                        seed=seed
                    )
                    
                    # Verify sample counts are equal across all input lengths
                    if sample_counts:
                        counts = [train + test for train, test in sample_counts.values()]
                        train_counts = [train for train, test in sample_counts.values()]
                        test_counts = [test for train, test in sample_counts.values()]
                        if len(set(counts)) > 1:
                            print(f"  WARNING: Sample counts differ: {sample_counts}")
                        else:
                            print(f"  ✓ All input lengths have {counts[0]} total samples ({train_counts[0]} train, {test_counts[0]} test)")
                            if len(set(train_counts)) > 1 or len(set(test_counts)) > 1:
                                print(f"  WARNING: Train/test counts differ: train={train_counts}, test={test_counts}")
                
                elif task == 'division_time':
                    print("  Generating balanced windows and saving data...")
                    sample_counts = save_division_time_data_balanced(
                        processor, args.base_dir,
                        input_lengths=input_lengths,
                        train_cells=train_cells,
                        test_cells=test_cells,
                        seed=seed
                    )
                    
                    # Verify sample counts are equal across all input lengths
                    if sample_counts:
                        counts = [train + test for train, test in sample_counts.values()]
                        train_counts = [train for train, test in sample_counts.values()]
                        test_counts = [test for train, test in sample_counts.values()]
                        if len(set(counts)) > 1:
                            print(f"  WARNING: Sample counts differ: {sample_counts}")
                        else:
                            print(f"  ✓ All input lengths have {counts[0]} total samples ({train_counts[0]} train, {test_counts[0]} test)")
                            if len(set(train_counts)) > 1 or len(set(test_counts)) > 1:
                                print(f"  WARNING: Train/test counts differ: train={train_counts}, test={test_counts}")
            except Exception as e:
                print(f"  Error generating balanced data for {task} with seed {seed}: {e}")
                import traceback
                traceback.print_exc()
                print(f"  Skipping {task} for seed {seed}")
                continue
        
        # Test all input lengths for all tasks
        for task in tasks:
            if task not in all_results:
                all_results[task] = {}
            
            for input_length in input_lengths:
                print(f"\n  Testing {task} with input_length={input_length}...")
                # Leave tokenizer max_length unset unless user explicitly provides one.
                embedding_max_length = args.embedding_max_length
                try:
                    if task == 'cellfate':
                        results = test_cellfate_with_input_length(
                            extractor, input_length,
                            args.base_dir, split_seed=seed,
                            embedding_max_length=embedding_max_length,
                            embedding_batch_size=args.embedding_batch_size
                        )
                    elif task == 'division_time':
                        results = test_division_time_with_input_length(
                            extractor, input_length,
                            args.base_dir, split_seed=seed,
                            embedding_max_length=embedding_max_length,
                            embedding_batch_size=args.embedding_batch_size
                        )
                    else:
                        continue
                    
                    # Store results
                    if input_length not in all_results[task]:
                        all_results[task][input_length] = {'linear': {}, 'mlp_small': {}}
                    
                    # Initialize if needed
                    if 'linear' not in all_results[task][input_length]:
                        all_results[task][input_length]['linear'] = {}
                        all_results[task][input_length]['mlp_small'] = {}
                    
                    # Aggregate across seeds (will compute mean/std later)
                    if 'seed_results' not in all_results[task][input_length]:
                        all_results[task][input_length]['seed_results'] = []
                    all_results[task][input_length]['seed_results'].append(results)

                    # Persist progress after each input_length completes so runs can resume safely.
                    save_summary(
                        summary_file=summary_file,
                        input_lengths=input_lengths,
                        tasks=summary_tasks_from_all_results(all_results),
                        seeds=seeds,
                        seed_start=args.seed_start,
                        all_results=all_results,
                    )
                    print(f"    Incremental summary saved to: {summary_file}")
                    
                except Exception as e:
                    print(f"    Error testing {task} with input_length={input_length}, seed={seed}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    
    # Aggregate results across seeds (mean ± std)
    print(f"\n{'='*80}")
    print("AGGREGATING RESULTS ACROSS SEEDS")
    print(f"{'='*80}")
    
    # Count how many seeds contributed results for each combination
    for task in all_results:
        for input_length in all_results[task]:
            if 'seed_results' in all_results[task][input_length]:
                seed_results = all_results[task][input_length]['seed_results']
                if seed_results:
                    print(f"  {task} input_length={input_length}: {len(seed_results)} seeds")
    
    final_results = build_aggregated_results(all_results, seeds)
    for task in all_results:
        for input_length in all_results[task]:
            if 'seed_results' in all_results[task][input_length]:
                seed_results = all_results[task][input_length]['seed_results']
                if seed_results and len(seed_results) < len(seeds):
                    print(f"  WARNING: {task} input_length={input_length} has results from {len(seed_results)}/{len(seeds)} seeds")

    # Save final summary (also written incrementally during execution)
    save_summary(
        summary_file=summary_file,
        input_lengths=input_lengths,
        tasks=summary_tasks_from_all_results(all_results),
        seeds=seeds,
        seed_start=args.seed_start,
        all_results=all_results,
    )
    
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE")
    print(f"Tested {len(input_lengths)} input lengths for {len(tasks)} task(s)")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
