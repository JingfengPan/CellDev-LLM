#!/usr/bin/env python3
"""
Purpose:
    Sweep temporal window lengths / horizons for rolling timeseries supervision while tracking embedding-assisted MAE curves across seeds.

Input:
    - CLI ``--data_folder`` ``data/raw``, ``--base_dir`` default ``varying_window_sizes``, seeds, iterable window/output-length combos described near argparse definitions.

Output:
    - Aggregated ``summary.json`` consumed by ``plot_timeseries_varying_window_sizes.py``.
"""

import os
import sys
import json
import numpy as np
import argparse
from typing import List, Dict, Tuple, Set, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

# Import from existing modules
from generate_dataset import DatasetProcessor
from baseline_embeddings import (
    BaseEmbeddingExtractor,
    get_gene_order_from_outputs,
    parse_timeseries_output,
)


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

def generate_balanced_windows(
    cell_timeseries: List[Tuple[str, Any]],
    t_in_list: List[int],
    t_out_list: List[int],
) -> Dict[Tuple[int, int], List[Tuple[List[str], List[str]]]]:
    """Generate balanced windows for t_in_t_out protocol using a common window set.
    
    Uses only start positions valid for the hardest config (max t_in, max t_out), so
    every (t_in, t_out) gets exactly the same number of samples per cell.
    
    For each (t_in, t_out): input [t:t+t_in), output single timepoint at horizon t_out.
    
    Args:
        cell_timeseries: List of (time_str, record) tuples, sorted by time
        t_in_list: List of input lengths {1,...,10}
        t_out_list: List of output horizons {1,...,10}. Output is single timepoint at horizon t_out.
    
    Returns:
        Dictionary mapping (t_in, t_out) -> list of (input_window, output_window) tuples.
        All keys have the same list length (common window set).
    """
    time_strings = [t for t, _ in cell_timeseries]
    T = len(time_strings)
    max_L_in = max(t_in_list)
    max_t_out = max(t_out_list)
    # Common starts: only positions valid for (max_L_in, max_t_out) so all configs get same count
    valid_starts_common = list(range(max(0, T - max_L_in - max_t_out + 1)))
    result = {}
    for L_in in t_in_list:
        for t_out in t_out_list:
            windows = []
            for t in valid_starts_common:
                input_window = time_strings[t:t+L_in]
                output_window = time_strings[t+L_in+t_out-1:t+L_in+t_out]
                windows.append((input_window, output_window))
            result[(L_in, t_out)] = windows
    return result


def get_unified_cell_split(processor: DatasetProcessor, seed: int = 42,
                           min_required_timepoints: int = 20) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
    """Get unified train/test split using cells that meet the minimum requirements.
    
    Uses cells with at least min_required_timepoints to support the configured
    t_in/t_out protocol and keeps train/test cells consistent across all tested
    output gaps.
    
    Args:
        processor: DatasetProcessor instance
        seed: Seed for train/test split
    
    Returns:
        Tuple of (train_cells, test_cells) sets
    """
    # Load raw JSON files (alive cells only)
    raw_data = processor.load_json_files(state='alive')
    
    # Collect all cells that meet the minimum requirements
    valid_cell_data = []
    for sample_idx, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            
            time_points = sorted(cell_time_data.keys(), key=int)
            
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


def save_timeseries_data_balanced_sweep(
    processor: DatasetProcessor,
    base_dir: str,
    t_in_list: List[int],
    t_out_list: List[int],
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42,
) -> Dict[Tuple[int, int], Tuple[int, int]]:
    """Save timeseries data for t_in_t_out protocol.
    
    Uses a common window set (valid for max t_in + max t_out) so every (t_in, t_out)
    experiment gets exactly the same number of samples.
    
    Args:
        processor: DatasetProcessor instance
        base_dir: Base directory for datasets
        t_in_list: List of input lengths {1,...,10}
        t_out_list: List of output horizons {1,...,10}
        train_cells: Pre-determined set of train cells
        test_cells: Pre-determined set of test cells
        seed: Seed for filename
    
    Returns:
        Dictionary mapping (t_in, t_out) -> (num_train_samples, num_test_samples)
    """
    raw_data = processor.load_json_files(state='alive')
    all_available_genes = processor._collect_all_available_genes(raw_data)
    print(f"  Using all genes for timeseries sweep: {len(all_available_genes)}")
    all_windows: Dict[Tuple[int, int], List] = {}
    max_L_in = max(t_in_list)
    max_t_out = max(t_out_list)
    min_required = max_L_in + max_t_out

    for sample_idx, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            is_train = (sample_idx, cell_name) in train_cells
            is_test = (sample_idx, cell_name) in test_cells
            if not is_train and not is_test:
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            if len(time_points) < min_required:
                continue
            cell_timeseries = [(tp, cell_time_data.get(tp)) for tp in time_points]
            try:
                windows_dict = generate_balanced_windows(
                    cell_timeseries,
                    t_in_list=t_in_list,
                    t_out_list=t_out_list,
                )
            except (ValueError, AssertionError):
                continue
            # Common valid starts: all timepoints in [t, t+max_L_in+max_t_out) must be valid
            # So every (t_in, t_out) uses the same set and gets the same count
            valid_t_common = set()
            for t in range(len(time_points) - max_L_in - max_t_out + 1):
                window_timepoints = time_points[t:t+max_L_in+max_t_out]
                if all(
                    processor.is_valid_timepoint(cell_time_data.get(tp))
                    for tp in window_timepoints
                ):
                    valid_t_common.add(t)
            if not valid_t_common:
                continue
            filtered_windows_dict = {}
            for (L_in, t_out), windows in windows_dict.items():
                filtered = [
                    (input_window, output_window)
                    for input_window, output_window in windows
                    if (input_window[0] in time_points and
                        time_points.index(input_window[0]) in valid_t_common)
                ]
                if filtered:
                    filtered_windows_dict[(L_in, t_out)] = filtered
            expected = len(t_in_list) * len(t_out_list)
            if len(filtered_windows_dict) < expected:
                continue
            for (L_in, t_out), windows in filtered_windows_dict.items():
                if (L_in, t_out) not in all_windows:
                    all_windows[(L_in, t_out)] = []
                for input_window, output_window in windows:
                    all_windows[(L_in, t_out)].append((
                        sample_idx, cell_name, is_train, is_test,
                        input_window, output_window, cell_time_data
                    ))
    
    # Save windows for each (L_in, L_out) combination
    sample_counts = {}
    
    for (t_in, t_out), windows_list in all_windows.items():
        # Create directory for this combination
        combo_dir = f"input_{t_in}_output_{t_out}"
        data_dir = os.path.join(base_dir, combo_dir, "datasets")
        train_dir = os.path.join(data_dir, "train")
        test_dir = os.path.join(data_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Open output files
        train_path = os.path.join(train_dir, f"timeseries_train_seed{seed}.jsonl")
        test_path = os.path.join(test_dir, f"timeseries_test_seed{seed}.jsonl")
        
        train_count = 0
        test_count = 0
        
        with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
            for sample_idx, cell_name, is_train, is_test, input_window, output_window, cell_time_data in windows_list:
                target_file = f_train if is_train else f_test
                
                # Build input text
                input_parts = []
                for t_str in input_window:
                    rec = cell_time_data.get(t_str)
                    feats = processor._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    input_parts.append(
                        f"Time_{int(t_str)}: " + processor._format_features_allgenes(features_row, all_available_genes)
                    )
                
                # Build output text
                output_parts = []
                for t_str in output_window:
                    rec = cell_time_data.get(t_str)
                    feats = processor._extract_all_genes(rec)
                    features_row = [feats['volume'], feats['surface_area'], feats['age']] + [
                        feats.get(f'gene_{gene}', 0.0) for gene in all_available_genes
                    ]
                    output_parts.append(
                        f"Time_{int(t_str)}: " + processor._format_features_allgenes(features_row, all_available_genes)
                    )
                
                entry = {
                    "sample": sample_idx,
                    "cell": cell_name,
                    "input": " | ".join(input_parts),
                    "output": " | ".join(output_parts),
                }
                target_file.write(json.dumps(entry) + "\n")
                
                if is_train:
                    train_count += 1
                elif is_test:
                    test_count += 1
        
        sample_counts[(t_in, t_out)] = (train_count, test_count)
    # Common window set guarantees all (t_in, t_out) have the same total count
    if sample_counts:
        total_counts = [train_n + test_n for (train_n, test_n) in sample_counts.values()]
        assert len(set(total_counts)) == 1, (
            f"Common window set should give equal counts; got {set(total_counts)}"
        )
    return sample_counts


def test_timeseries_window_config(
    extractor: BaseEmbeddingExtractor,
    input_length: int,
    output_gap: int,
    base_dir: str,
    split_seed: int = 42,
    embedding_max_length: Optional[int] = None,
    embedding_batch_size: int = 1,
) -> Dict[str, Any]:
    """Test a single (t_in, t_out) config with single-point output."""
    # Create directories for this input/output length combination
    combo_dir = f"input_{input_length}_output_{output_gap}"
    data_dir = os.path.join(base_dir, combo_dir, "datasets")
    results_dir = os.path.join(base_dir, combo_dir, "results")
    
    # Load data (already saved by save_timeseries_data_balanced_sweep)
    def load_data_custom(task: str, seed: int, data_dir: str) -> Tuple[List[Dict], List[Dict]]:
        """Load data from custom directory."""
        train_path = os.path.join(data_dir, "train", f"{task}_train_seed{seed}.jsonl")
        test_path = os.path.join(data_dir, "test", f"{task}_test_seed{seed}.jsonl")
        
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
        
        return train_data, test_data
    
    train_data, test_data = load_data_custom('timeseries', split_seed, data_dir)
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
    
    # Parse outputs to vectors
    gene_order = get_gene_order_from_outputs(train_outputs + test_outputs)
    train_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in train_outputs])
    test_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in test_outputs])
    
    vec_dim = 3 + len(gene_order)
    feature_names = ['volume', 'surface_area', 'age'] + [f'gene_{gene}' for gene in gene_order]
    if train_y.shape[1] != vec_dim:
        n_samples = train_y.shape[0]
        n_vals = train_y.shape[1]
        if n_vals % vec_dim == 0:
            n_tp = n_vals // vec_dim
            train_y = train_y.reshape(n_samples, n_tp, vec_dim)[:, -1, :]
            test_y = test_y.reshape(len(test_y), n_tp, vec_dim)[:, -1, :]
        else:
            raise ValueError(f"Expected output dim {vec_dim}, got {n_vals}")

    def _apply_constraints(pred: np.ndarray) -> np.ndarray:
        pred = pred.copy()
        pred[:, 0] = np.maximum(pred[:, 0], 10.0)  # volume
        pred[:, 1] = np.maximum(pred[:, 1], 10.0)  # surface_area
        pred[:, 2] = np.maximum(pred[:, 2], 0.0)   # age
        pred[:, 3:] = np.maximum(pred[:, 3:], 0)   # genes
        return pred

    def _train_unified_model(pred_type: str):
        # Unified model: predict all features at once (multi-output regression),
        # aligned with baseline_embeddings timeseries single-model protocol.
        y_scaler = StandardScaler()
        train_y_scaled = y_scaler.fit_transform(train_y)
        if pred_type == "linear":
            model = Ridge(alpha=1.0, random_state=42)
        else:
            model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=42, early_stopping=True)

        model.fit(train_X, train_y_scaled)
        train_pred = y_scaler.inverse_transform(model.predict(train_X))
        test_pred = y_scaler.inverse_transform(model.predict(test_X))
        train_pred = _apply_constraints(train_pred)
        test_pred = _apply_constraints(test_pred)
        per_feature_mse = [
            float(mean_squared_error(test_y[:, d], test_pred[:, d]))
            for d in range(vec_dim)
        ]
        return train_pred, test_pred, per_feature_mse

    results = {}
    for model_name in ("linear", "mlp_small"):
        train_pred, test_pred, per_feat_mse = _train_unified_model(model_name)
        results[model_name] = {
            'train_mse_per_timepoint': [float(mean_squared_error(train_y, train_pred))],
            'train_rmse_per_timepoint': [float(np.sqrt(mean_squared_error(train_y, train_pred)))],
            'train_mae_per_timepoint': [float(mean_absolute_error(train_y, train_pred))],
            'test_mse_per_timepoint': [float(mean_squared_error(test_y, test_pred))],
            'test_rmse_per_timepoint': [float(np.sqrt(mean_squared_error(test_y, test_pred)))],
            'test_mae_per_timepoint': [float(mean_absolute_error(test_y, test_pred))],
            'test_per_timepoint_per_feature_mse': [per_feat_mse],
            'feature_names': feature_names,
        }
    
    # Save results
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    with open(results_file, 'w') as f:
        json.dump({
            'input_length': input_length,
            'output_length': output_gap,
            'train_samples': train_count,
            'test_samples': test_count,
            'results': results
        }, f, indent=2)
    
    return results


def aggregate_timeseries_results(
    all_results_by_combo: Dict[Tuple[int, int], List[Dict[str, Any]]],
) -> Dict[int, Dict[int, Any]]:
    """Mean/std over seeds for each (t_in, t_out)."""
    final_results: Dict[int, Dict[int, Any]] = {}
    for t_in, output_gap in sorted(all_results_by_combo.keys()):
        seed_results = all_results_by_combo[(t_in, output_gap)]
        if not seed_results:
            final_results.setdefault(t_in, {})[output_gap] = None
            continue

        def _aggregate_metric(model_key: str, metric_key: str) -> Tuple[List[float], List[float]]:
            n_timepoints = len(seed_results[0][model_key][metric_key])
            mean_vals = []
            std_vals = []
            for t in range(n_timepoints):
                vals = [r[model_key][metric_key][t] for r in seed_results]
                mean_vals.append(float(np.mean(vals)))
                std_vals.append(float(np.std(vals)))
            return mean_vals, std_vals

        lin_mse_mean, lin_mse_std = _aggregate_metric('linear', 'test_mse_per_timepoint')
        lin_rmse_mean, lin_rmse_std = _aggregate_metric('linear', 'test_rmse_per_timepoint')
        lin_mae_mean, lin_mae_std = _aggregate_metric('linear', 'test_mae_per_timepoint')
        mlp_mse_mean, mlp_mse_std = _aggregate_metric('mlp_small', 'test_mse_per_timepoint')
        mlp_rmse_mean, mlp_rmse_std = _aggregate_metric('mlp_small', 'test_rmse_per_timepoint')
        mlp_mae_mean, mlp_mae_std = _aggregate_metric('mlp_small', 'test_mae_per_timepoint')

        final_results.setdefault(t_in, {})[output_gap] = {
            'linear': {
                'test_mse_per_timepoint_mean': lin_mse_mean,
                'test_mse_per_timepoint_std': lin_mse_std,
                'test_rmse_per_timepoint_mean': lin_rmse_mean,
                'test_rmse_per_timepoint_std': lin_rmse_std,
                'test_mae_per_timepoint_mean': lin_mae_mean,
                'test_mae_per_timepoint_std': lin_mae_std,
            },
            'mlp_small': {
                'test_mse_per_timepoint_mean': mlp_mse_mean,
                'test_mse_per_timepoint_std': mlp_mse_std,
                'test_rmse_per_timepoint_mean': mlp_rmse_mean,
                'test_rmse_per_timepoint_std': mlp_rmse_std,
                'test_mae_per_timepoint_mean': mlp_mae_mean,
                'test_mae_per_timepoint_std': mlp_mae_std,
            }
        }
    return final_results


def save_timeseries_summary(
    summary_file: str,
    all_results_by_combo: Dict[Tuple[int, int], List[Dict[str, Any]]],
    *,
    print_incremental: bool = False,
) -> None:
    """Merge aggregated results from this run into summary.json (string keys for JSON)."""
    final_results = aggregate_timeseries_results(all_results_by_combo)
    summary_dir = os.path.dirname(summary_file)
    if summary_dir:
        os.makedirs(summary_dir, exist_ok=True)

    existing_summary: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(summary_file):
        try:
            with open(summary_file, 'r') as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                for t_in_key, out_map in loaded.items():
                    if isinstance(out_map, dict):
                        existing_summary[str(t_in_key)] = {
                            str(t_out_key): val for t_out_key, val in out_map.items()
                        }
        except Exception as e:
            print(f"Warning: Could not load existing summary at {summary_file}: {e}")
            print("Proceeding to overwrite with current run results.")

    for t_in_key, out_map in final_results.items():
        t_in_str = str(t_in_key)
        if t_in_str not in existing_summary:
            existing_summary[t_in_str] = {}
        for t_out_key, val in out_map.items():
            existing_summary[t_in_str][str(t_out_key)] = val

    with open(summary_file, 'w') as f:
        json.dump(existing_summary, f, indent=2)
    if print_incremental:
        print(f"    Incremental summary saved to: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description='Test timeseries with varying window sizes')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--base_dir', type=str, default='varying_window_sizes',
                       help='Base directory for generated data')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for train/test splits (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5,
                       help='Number of different seeds to test (default: 5)')
    parser.add_argument(
        '--experiment',
        type=str,
        default='both',
        choices=['fixed_t_in', 'fixed_t_out', 'both'],
        help='Which sweep to run: fixed_t_in (t_in=5, t_out=1..10), '
             'fixed_t_out (t_out=5, t_in=1..10), or both (default)',
    )
    parser.add_argument(
        '--embedding_max_length',
        type=int,
        default=15420,
        help=(
            'Tokenizer max_length for embeddings. Default 15420 = max token length of 5x5 window. '
            'If set: same fixed cap for every combo.'
        ),
    )
    parser.add_argument(
        '--embedding_batch_size',
        type=int,
        default=1,
        help='Batch size for embedding extraction.',
    )
    args = parser.parse_args()
    
    # Two sweeps:
    # 1) fix t_in=5, sweep t_out in {1,...,10}
    # 2) fix t_out=5, sweep t_in in {1,...,10}
    sweep_configs = [
        {
            "name": "fixed_t_in",
            "t_in_list": [5],
            "t_out_list": list(range(1, 11)),
            "description": "Fix t_in=5, vary t_out=1..10",
        },
        {
            "name": "fixed_t_out",
            "t_in_list": list(range(1, 11)),
            "t_out_list": [5],
            "description": "Fix t_out=5, vary t_in=1..10",
        },
    ]
    if args.experiment != 'both':
        sweep_configs = [cfg for cfg in sweep_configs if cfg["name"] == args.experiment]
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    
    print("="*80)
    print("TESTING TIMESERIES WITH VARYING WINDOW SIZES")
    print("="*80)
    print("Protocol sweeps to run:")
    for cfg in sweep_configs:
        print(f"  - {cfg['description']}")
    print(f"Input X: D x t_in, embedding z, for each feature d and t_out predict scalar y[d,t_out]")
    total_requested = sum(len(cfg["t_in_list"]) * len(cfg["t_out_list"]) for cfg in sweep_configs)
    print(f"Total requested (t_in, t_out) evaluations: {total_requested}")
    print(f"Number of seeds: {args.n_seeds} (seeds: {seeds})")
    print(f"Data folder: {args.data_folder}")
    print(f"Base data directory: {args.base_dir}")
    if args.embedding_max_length is not None:
        print(f"Embedding: fixed max_length={args.embedding_max_length} for all (t_in, t_out).")
    else:
        print(f"Embedding: max_length=None (no truncation); batch_size={args.embedding_batch_size}")
    print("="*80)
    print("BALANCED WINDOW GENERATION (t_in_t_out mode):")
    print("  - For each t_in, all t_out values share the same input windows")
    print("  - Within each t_in, sample counts are equal across t_out")
    print("  - One model per (feature d, t_out) predicting scalar y[d,t_out]")
    print("="*80)
    
    # Initialize processor (input_length/output_length only for DatasetProcessor API; actual windows use t_in_list, t_out_list)
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task='timeseries',
        input_length=5,
        output_length=5,
        datasets_path=args.base_dir
    )
    
    # Initialize extractor
    print("\nInitializing embedding extractor...")
    extractor = BaseEmbeddingExtractor()
    # When embedding_max_length is set, HF truncation uses this side (keep recent tokens).
    if hasattr(extractor, "tokenizer") and hasattr(extractor.tokenizer, "truncation_side"):
        extractor.tokenizer.truncation_side = "left"
    if hasattr(extractor, "processor") and hasattr(extractor.processor, "tokenizer"):
        if hasattr(extractor.processor.tokenizer, "truncation_side"):
            extractor.processor.tokenizer.truncation_side = "left"

    os.makedirs(args.base_dir, exist_ok=True)
    summary_file = os.path.join(args.base_dir, "summary.json")

    # Collect results by (t_in, t_out) across seeds
    all_results_by_combo: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    
    print(f"\nProcessing {len(seeds)} seeds: {seeds}")
    print(f"Each seed will generate independent train/test splits and results will be aggregated.\n")
    
    for seed_idx, seed in enumerate(seeds, 1):
        print(f"\n{'='*80}")
        print(f"PROCESSING SEED {seed} ({seed_idx}/{len(seeds)})")
        print(f"{'='*80}")
        
        # Get unified cell split for this seed
        # Need enough timepoints for the most demanding configured sweep.
        min_required_timepoints = max(
            max(cfg["t_in_list"]) + max(cfg["t_out_list"]) for cfg in sweep_configs
        )
        train_cells, test_cells = get_unified_cell_split(
            processor,
            seed=seed,
            min_required_timepoints=min_required_timepoints,
        )
        
        if len(train_cells) == 0 or len(test_cells) == 0:
            print(f"Warning: No valid cells found for unified split with seed {seed}")
            print(f"Skipping seed {seed} and continuing to next seed...")
            continue
        
        print(f"Using {len(train_cells)} train cells, {len(test_cells)} test cells")
        
        tested_combos_this_seed: Set[Tuple[int, int]] = set()

        for cfg in sweep_configs:
            t_in_list = cfg["t_in_list"]
            t_out_list = cfg["t_out_list"]

            print(f"\n{'='*80}")
            print(f"GENERATING DATA: {cfg['description']}")
            print(f"  t_in ∈ {t_in_list}, t_out ∈ {t_out_list}")
            print(f"{'='*80}")

            print("  Generating balanced windows and saving data...")
            try:
                sample_counts_dict = save_timeseries_data_balanced_sweep(
                    processor, args.base_dir,
                    t_in_list=t_in_list,
                    t_out_list=t_out_list,
                    train_cells=train_cells,
                    test_cells=test_cells,
                    seed=seed,
                )

                if sample_counts_dict:
                    sample_t_in = t_in_list[len(t_in_list)//2]
                    sample_t_out = t_out_list[len(t_out_list)//2]
                    if (sample_t_in, sample_t_out) in sample_counts_dict:
                        train_n, test_n = sample_counts_dict[(sample_t_in, sample_t_out)]
                        print(
                            f"  ✓ Example (t_in={sample_t_in}, t_out={sample_t_out}): "
                            f"{train_n} train, {test_n} test"
                        )
            except Exception as e:
                print(f"  Error generating data for seed {seed} ({cfg['name']}): {e}")
                import traceback
                traceback.print_exc()
                continue

            all_combinations = sorted(sample_counts_dict.keys())
            for input_length, output_gap in all_combinations:
                combo = (input_length, output_gap)
                if combo in tested_combos_this_seed:
                    continue

                print(f"\n  Testing t_in={input_length}, t_out={output_gap}...")
                embedding_max_length = args.embedding_max_length
                if embedding_max_length is not None:
                    print(f"    embedding_max_length={embedding_max_length}, batch_size={args.embedding_batch_size}")
                else:
                    print(f"    embedding_max_length=None (no truncation), batch_size={args.embedding_batch_size}")
                try:
                    results = test_timeseries_window_config(
                        extractor,
                        input_length,
                        output_gap,
                        args.base_dir,
                        split_seed=seed,
                        embedding_max_length=embedding_max_length,
                        embedding_batch_size=args.embedding_batch_size,
                    )
                    all_results_by_combo.setdefault(combo, []).append(results)
                    tested_combos_this_seed.add(combo)
                    save_timeseries_summary(
                        summary_file,
                        all_results_by_combo,
                        print_incremental=True,
                    )
                except Exception as e:
                    print(f"    Error testing input={input_length}, output={output_gap}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    
    # Aggregate results across seeds (mean ± std)
    print(f"\n{'='*80}")
    print("AGGREGATING RESULTS ACROSS SEEDS")
    print(f"{'='*80}")
    
    # Count how many seeds contributed results for each (t_in, t_out)
    for t_in, output_gap in sorted(all_results_by_combo.keys()):
        seed_results = all_results_by_combo[(t_in, output_gap)]
        print(f"  ({t_in}, {output_gap}): {len(seed_results)} seeds")
        if seed_results and len(seed_results) < len(seeds):
            print(
                f"  WARNING: ({t_in}, {output_gap}) has results from "
                f"{len(seed_results)}/{len(seeds)} seeds"
            )

    save_timeseries_summary(summary_file, all_results_by_combo, print_incremental=False)

    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()

