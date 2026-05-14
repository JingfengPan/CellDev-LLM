#!/usr/bin/env python3
"""
Purpose:
    Mirror ``test_cellfate_feature_ablation`` but target division-time regression objectives across engineered features.

Input:
    - CLI ``--data_folder``, ``--output_dir`` default ``division_time_feature_ablation``, ``--input_length``, ``--seed_start`` / ``--n_seeds``.

Output:
    - JSON summaries plus prediction caches consumed by division-time plotting utilities.
"""

import os
import sys
import json
import csv
import glob
import numpy as np
import argparse
from typing import Dict, List, Set, Tuple
from generate_dataset import DatasetProcessor
from baseline_embeddings import BaseEmbeddingExtractor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr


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
    """Get unified train/test split for division_time using cells that meet the minimum requirements.
    
    This ensures all feature configurations use the same cell set for fair comparison.
    
    Args:
        processor: DatasetProcessor instance
        seed: Seed for train/test split
    
    Returns:
        Tuple of (train_cells, test_cells) sets
    """
    import csv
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
    
    # Create unified train/test split
    cell_indices = np.arange(len(valid_cells))
    train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=seed)
    train_cells = {valid_cells[int(i)] for i in train_idx}
    test_cells = {valid_cells[int(i)] for i in test_idx}
    
    return train_cells, test_cells


def save_division_time_data_with_features(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    feature_config: Dict[str, bool],
    selected_genes: List[str],
    dataset_name: str,
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42
) -> None:
    """Save division_time data with specific feature configuration.
    
    Args:
        processor: DatasetProcessor instance
        train_dir: Directory for train data
        test_dir: Directory for test data
        feature_config: Feature configuration dict
        selected_genes: List of genes to include
        dataset_name: Name of the dataset
        train_cells: Pre-determined set of train cells
        test_cells: Pre-determined set of test cells
        seed: Seed for filename
    """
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
        print(f"    Warning: No processed records found for {dataset_name}")
        return
    
    # Use pre-determined train/test split (passed as arguments)
    train_path = os.path.join(train_dir, f"division_time_{dataset_name}_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"division_time_{dataset_name}_test_seed{seed}.jsonl")
    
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
                "output": record.get('relative_division_time', -1),
            }
            
            cell_key = (record['sample_idx'], record['cell_name'])
            if cell_key in train_cells:
                f_train.write(json.dumps(entry) + "\n")
            elif cell_key in test_cells:
                f_test.write(json.dumps(entry) + "\n")


def test_division_time_with_features(
    extractor: BaseEmbeddingExtractor,
    dataset_name: str,
    base_dir: str,
    split_seed: int = 42
) -> Dict[str, any]:
    """Test division_time with a specific feature configuration.
    
    Trains models and returns predictions along with accuracy metrics.
    """
    results_dir = os.path.join(base_dir, dataset_name, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    
    print(f"    Extracting embeddings...")
    
    data_dir = os.path.join(base_dir, dataset_name, "datasets")
    train_path = os.path.join(data_dir, "train", f"division_time_{dataset_name}_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"division_time_{dataset_name}_test_seed{split_seed}.jsonl")
    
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
    print(f"      Training linear predictor...")
    linear_predictor = Ridge(alpha=1.0, random_state=split_seed)
    linear_predictor.fit(train_X, train_outputs)
    
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    
    # Compute metrics
    train_pearson, _ = pearsonr(train_outputs, train_pred_linear)
    test_pearson, _ = pearsonr(test_outputs, test_pred_linear)
    train_spearman, _ = spearmanr(train_outputs, train_pred_linear)
    test_spearman, _ = spearmanr(test_outputs, test_pred_linear)
    
    results['linear'] = {
        'train_mse': float(mean_squared_error(train_outputs, train_pred_linear)),
        'train_rmse': float(np.sqrt(mean_squared_error(train_outputs, train_pred_linear))),
        'train_mae': float(mean_absolute_error(train_outputs, train_pred_linear)),
        'train_pearson_r': float(train_pearson),
        'train_spearman_rho': float(train_spearman),
        'test_mse': float(mean_squared_error(test_outputs, test_pred_linear)),
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_linear))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_linear)),
        'test_pearson_r': float(test_pearson),
        'test_spearman_rho': float(test_spearman),
    }
    
    # Train MLP predictor
    print(f"      Training MLP predictor...")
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
    train_pearson, _ = pearsonr(train_outputs, train_pred_mlp)
    test_pearson, _ = pearsonr(test_outputs, test_pred_mlp)
    train_spearman, _ = spearmanr(train_outputs, train_pred_mlp)
    test_spearman, _ = spearmanr(test_outputs, test_pred_mlp)
    
    results['mlp_small'] = {
        'train_mse': float(mean_squared_error(train_outputs, train_pred_mlp)),
        'train_rmse': float(np.sqrt(mean_squared_error(train_outputs, train_pred_mlp))),
        'train_mae': float(mean_absolute_error(train_outputs, train_pred_mlp)),
        'train_pearson_r': float(train_pearson),
        'train_spearman_rho': float(train_spearman),
        'test_mse': float(mean_squared_error(test_outputs, test_pred_mlp)),
        'test_rmse': float(np.sqrt(mean_squared_error(test_outputs, test_pred_mlp))),
        'test_mae': float(mean_absolute_error(test_outputs, test_pred_mlp)),
        'test_pearson_r': float(test_pearson),
        'test_spearman_rho': float(test_spearman),
    }
    
    # Save predictions
    predictions_file = os.path.join(results_dir, f"predictions_seed{split_seed}.json")
    with open(predictions_file, 'w') as f:
        json.dump({
            'train_predictions_linear': train_pred_linear.tolist(),
            'test_predictions_linear': test_pred_linear.tolist(),
            'train_predictions_mlp': train_pred_mlp.tolist(),
            'test_predictions_mlp': test_pred_mlp.tolist(),
            'train_outputs': train_outputs.tolist(),
            'test_outputs': test_outputs.tolist(),
        }, f, indent=2)
    
    with open(results_file, 'w') as f:
        json.dump({
            'dataset_name': dataset_name,
            'train_samples': len(train_data),
            'test_samples': len(test_data),
            'results': results
        }, f, indent=2)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Generate division_time datasets with feature ablation and train models')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--output_dir', type=str, default='division_time_feature_ablation',
                       help='Output directory for datasets (default: division_time_feature_ablation)')
    parser.add_argument('--input_length', type=int, default=5,
                       help='Number of input time points (default: 5)')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for train/test splits (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5,
                       help='Number of different seeds to test (default: 5)')
    args = parser.parse_args()

    # Set GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu).strip() or "0"

    # Generate seeds list
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    # Initialize processor
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task='division_time',
        input_length=args.input_length,
        output_length=1,
        datasets_path=args.output_dir
    )

    print("Step 0: Collecting genes...")
    all_genes = collect_all_available_genes(args.data_folder)
    print(f"  Found {len(all_genes)} genes (all genes used when genes are included)")

    datasets = [
        {'name': 'genes', 'config': {'volume': False, 'surface_area': False, 'age': False, 'genes': True}, 'genes': all_genes, 'description': 'genes only'},
        {'name': 'volume_surface_genes', 'config': {'volume': True, 'surface_area': True, 'age': False, 'genes': True}, 'genes': all_genes, 'description': 'volume + surface_area + genes'},
    ]
    
    print("\nStep 1: Generating unified cell splits...")
    print(f"  Using {len(seeds)} seeds: {seeds}")
    # Generate unified cell splits for each seed (same cells across all configurations)
    seed_cell_splits = {}
    for seed in seeds:
        print(f"  Generating unified cell split for seed {seed}...")
        train_cells, test_cells = get_unified_cell_split_division_time(processor, seed=seed)
        seed_cell_splits[seed] = (train_cells, test_cells)
        print(f"    Train cells: {len(train_cells)}, Test cells: {len(test_cells)}")
    
    print("\nStep 2: Generating datasets...")
    for dataset in datasets:
        dataset_name = dataset['name']
        
        print(f"  Generating dataset: {dataset_name} ({dataset['description']})")
        
        dataset_dir = os.path.join(args.output_dir, dataset_name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        # Generate datasets for each seed
        for seed in seeds:
            print(f"    Seed {seed}...")
            train_cells, test_cells = seed_cell_splits[seed]
            save_division_time_data_with_features(
                processor, train_dir, test_dir,
                dataset['config'], dataset['genes'],
                dataset_name, train_cells, test_cells, seed=seed
            )

    
    print("\nStep 3: Initializing embedding extractor...")
    extractor = BaseEmbeddingExtractor()
    
    print("\nStep 4: Training models and computing accuracy...")
    all_results = {}
    
    for dataset in datasets:
        dataset_name = dataset['name']
        print(f"  Processing: {dataset_name}")
        
        # Train models for all seeds
        seed_results = {}
        for seed in seeds:
            print(f"    Seed {seed}...")
            try:
                results = test_division_time_with_features(
                    extractor, dataset_name, args.output_dir, seed
                )
                seed_results[seed] = results
            except Exception as e:
                print(f"      Error: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Aggregate accuracy metrics across seeds
        if seed_results:
            aggregated_metrics = {}
            for predictor_type in ['linear', 'mlp_small']:
                metrics_to_agg = ['train_mse', 'train_rmse', 'train_mae', 'train_pearson_r', 'train_spearman_rho',
                                 'test_mse', 'test_rmse', 'test_mae', 'test_pearson_r', 'test_spearman_rho']
                aggregated_metrics[predictor_type] = {}
                for metric in metrics_to_agg:
                    values = [seed_results[seed][predictor_type][metric] 
                             for seed in seeds if seed in seed_results and predictor_type in seed_results[seed]]
                    if values:
                        aggregated_metrics[predictor_type][metric] = {
                            'mean': float(np.mean(values)),
                            'std': float(np.std(values)),
                            'values': values
                        }
            
            all_results[dataset_name] = {
                'description': dataset['description'],
                'aggregated_metrics': aggregated_metrics,
                'per_seed_metrics': {f'seed_{seed}': seed_results.get(seed, {}) for seed in seeds}
            }
        else:
            print(f"    Warning: No successful results for {dataset_name}")
    
    print("\nStep 5: Saving summary...")
    summary_file = os.path.join(args.output_dir, "summary.json")
    os.makedirs(args.output_dir, exist_ok=True)
    summary_data = {
        'seeds': seeds,
        'n_seeds': len(seeds),
        'seed_start': args.seed_start,
        'results': all_results
    }
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    print(f"  Summary saved to: {summary_file}")

    # Print summary statistics
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    for dataset_name, dataset_results in all_results.items():
        print(f"\n{dataset_name} ({dataset_results['description']}):")
        
        # Print accuracy metrics
        aggregated_metrics = dataset_results.get('aggregated_metrics', {})
        for predictor_type in ['linear', 'mlp_small']:
            if predictor_type in aggregated_metrics:
                print(f"  {predictor_type.upper()} - Test Metrics (mean ± std):")
                metrics = aggregated_metrics[predictor_type]
                if 'test_pearson_r' in metrics:
                    print(f"    Pearson r: {metrics['test_pearson_r']['mean']:.4f} ± {metrics['test_pearson_r']['std']:.4f}")
                if 'test_spearman_rho' in metrics:
                    print(f"    Spearman ρ: {metrics['test_spearman_rho']['mean']:.4f} ± {metrics['test_spearman_rho']['std']:.4f}")
                if 'test_rmse' in metrics:
                    print(f"    RMSE: {metrics['test_rmse']['mean']:.4f} ± {metrics['test_rmse']['std']:.4f}")
    
    print(f"\n{'='*80}")
    print("Done!")


if __name__ == "__main__":
    main()
