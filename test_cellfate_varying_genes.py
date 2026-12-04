#!/usr/bin/env python3
"""
Purpose:
    Cell fate accuracy versus gene-panel size (Methods, "Feature ablations"). Keeps age, volume and surface area and
    serializes only a random subset of genes; five random subsets are drawn for each panel size of
    2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200 and 400 genes, all evaluated on the fate-stratified split of one seed
    (default 42). Embeddings and linear / MLP heads follow ``baseline_embeddings.py``. The 412-gene point is the main
    ``cellfate_allgenes`` result and is not rerun here.

Used in the paper:
    Fig. 3f.

Input:
    - CLI ``--data_folder`` (default ``data/raw``), ``--base_dir`` (default ``varying_genes``), ``--input_length``
      (default 5), ``--split_seed`` (default 42), ``--force-recompute``, ``--summary-only``, ``--gpu``.
      Panel sizes and the number of subsets (5) are fixed in ``main()``.

Output:
    - Per-subset datasets and results under ``base_dir``, and ``<base_dir>/summary.json`` read by
      ``plot_cellfate_varying_genes.py``.
"""

import os
import sys
import json
import numpy as np
import argparse
import random
from typing import List, Dict, Tuple, TYPE_CHECKING

# Import from existing modules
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
    print(f"Using GPU selector '{gpu_selector}' (CUDA_VISIBLE_DEVICES={gpu_selector})")
    return gpu_selector

real_gpu_index = _set_cuda_visible_devices_from_argv()


def collect_all_available_genes(json_folder_path: str) -> List[str]:
    """Collect all available genes from raw JSON files."""
    import glob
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
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return sorted(list(all_genes))


def save_cellfate_data_with_gene_subset(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    selected_genes: List[str],
    seed: int = 42,
    split_seed: int = 42
) -> Dict[str, int]:
    """Save cellfate data with a specific subset of genes.
    
    Args:
        processor: DatasetProcessor instance
        train_dir: Directory for training data
        test_dir: Directory for test data
        selected_genes: List of genes to include
        seed: Seed for filename
        split_seed: Seed for train/test split
    
    Returns:
        Fate mapping dictionary
    """
    
    from sklearn.model_selection import train_test_split

    # Load raw JSON files (alive cells)
    raw_data = processor.load_json_files(state='alive')
    
    # Process all cells
    processed_records = []
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
                
            time_points = sorted(cell_time_data.keys(), key=int)
            
            
            if len(time_points) < processor.input_length:
                continue
            
            # Create sliding windows
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx:start_idx + processor.input_length]
                current_time = int(window_times[-1])
                
                # Validate all time points in this window
                all_valid = True
                for tp_str in window_times:
                    rec = cell_time_data.get(tp_str)
                    if not processor.is_valid_timepoint(rec):
                        all_valid = False
                        break
                
                if not all_valid:
                    continue
                
                # Get cell fate
                current_snapshot = cell_time_data.get(str(current_time), {})
                cell_fate = current_snapshot.get('cell_fate') if isinstance(current_snapshot, dict) else 'Unknown'
                
                # Skip records with Unspecified or Other cell fate
                if cell_fate == 'Unspecified' or cell_fate == 'Other' or cell_fate is None or cell_fate == 'Unknown':
                    continue
                
                record_info = {
                    'sample_idx': sample_num,
                    'cell_name': cell_name,
                    'current_time': current_time,
                    'sequence_time_points': [int(tp_str) for tp_str in window_times],
                    'cell_fate': cell_fate,
                }
                processed_records.append(record_info)
    
    if len(processed_records) == 0:
        print("No cell records found for cellfate")
        return {}
    
    # Build fate mapping
    fate_mapping: Dict[str, int] = {}
    next_id = 0
    for record in processed_records:
        fate = record.get('cell_fate')
        if fate not in fate_mapping:
            fate_mapping[fate] = next_id
            next_id += 1
    
    # Use stratified split by cell fate category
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
    
    # Split each fate category separately
    for fate, cells in cells_by_fate.items():
        unique_cells = sorted(list(set(cells)))
        n_cells = len(unique_cells)
        
        fate_train_cells = []
        fate_test_cells = []
        
        if n_cells == 1:
            fate_train_cells.append(unique_cells[0])
        elif n_cells == 2:
            fate_train_cells.append(unique_cells[0])
            fate_test_cells.append(unique_cells[1])
        else:
            cell_indices = np.arange(n_cells)
            train_idx, test_idx = train_test_split(cell_indices, test_size=0.2, random_state=split_seed)
            
            if len(train_idx) == 0:
                train_idx = np.array([0])
                test_idx = test_idx[test_idx != 0]
            if len(test_idx) == 0:
                test_idx = np.array([n_cells - 1])
                train_idx = train_idx[train_idx != (n_cells - 1)]
            
            for idx in train_idx:
                fate_train_cells.append(unique_cells[int(idx)])
            for idx in test_idx:
                fate_test_cells.append(unique_cells[int(idx)])
        
        train_cells.update(fate_train_cells)
        test_cells.update(fate_test_cells)
    
    # Open files with seed suffix
    train_path = os.path.join(train_dir, f"cellfate_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"cellfate_test_seed{seed}.jsonl")
    
    with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
        for record in processed_records:
            input_text_parts = []
            sample_raw = {sidx: sample for sidx, sample in raw_data}.get(record['sample_idx'], {})
            cell_time_data = sample_raw.get(record['cell_name'], {}) if isinstance(sample_raw, dict) else {}
            
            for t in record['sequence_time_points']:
                rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
                if not isinstance(rec, dict):
                    continue
                
                # Extract features with selected genes only
                # Custom extraction for selected genes
                volume = rec.get('volume', 0.0) if rec.get('volume') is not None else 0.0
                surface_area = rec.get('surface_area', 0.0) if rec.get('surface_area') is not None else 0.0
                age = rec.get('age', 0.0) if rec.get('age') is not None else 0.0
                
                # Extract gene expression from promoters and proteins
                promoters = rec.get('promoters', {})
                proteins = rec.get('proteins', {})
                gene_values = {}
                for gene in selected_genes:
                    gene_value = promoters.get(gene)
                    if gene_value is None:
                        gene_value = proteins.get(gene)
                    gene_values[gene] = gene_value if gene_value is not None else 0.0
                
                # Build features row with selected genes
                features_row = [volume, surface_area, age] + [
                    gene_values.get(gene, 0.0) for gene in selected_genes
                ]
                
                # Format features (only include non-zero genes)
                formatted_parts = []
                feature_names = ["volume", "surface_area", "age"] + [f"gene_{gene}" for gene in selected_genes]
                for name, value in zip(feature_names, features_row):
                    if name == "age":
                        formatted_parts.append(f"{name}={int(value)}")
                    elif name in ("volume", "surface_area"):
                        formatted_parts.append(f"{name}={value:.4f}")
                    elif value != 0:
                        formatted_parts.append(f"{name}={value:.4f}")
                
                input_text_parts.append(f"Time_{int(t)}: " + ", ".join(formatted_parts))
            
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


def test_cellfate_with_gene_count(
    processor: DatasetProcessor,
    extractor: "BaseEmbeddingExtractor",
    all_genes: List[str],
    num_genes: int,
    sampling_idx: int,
    base_dir: str,
    split_seed: int = 42,
    force_recompute: bool = False,
) -> Dict[str, float]:
    """Test cellfate with a specific number of genes.
    
    Args:
        processor: DatasetProcessor instance
        extractor: BaseEmbeddingExtractor instance
        all_genes: List of all available genes
        num_genes: Number of genes to use
        sampling_idx: Index of this random sampling (0-4)
        base_dir: Base directory for datasets
        split_seed: Seed for train/test split
    
    Returns:
        Dictionary with accuracy results
    """
    from sklearn.metrics import accuracy_score, roc_auc_score

    # Randomly sample genes
    random.seed(42 + sampling_idx)  # Use fixed seed for reproducibility
    np.random.seed(42 + sampling_idx)
    selected_genes = sorted(random.sample(all_genes, min(num_genes, len(all_genes))))
    
    print(f"\n  Sampling {sampling_idx + 1}/5: Using {len(selected_genes)} genes")
    print(f"    Selected genes: {', '.join(selected_genes[:10])}{'...' if len(selected_genes) > 10 else ''}")
    
    # Create directories for this gene count and sampling
    gene_count_dir = f"genes_{num_genes}"
    sampling_dir = f"sampling_{sampling_idx + 1}"
    data_dir = os.path.join(base_dir, gene_count_dir, sampling_dir, "datasets")
    results_dir = os.path.join(base_dir, gene_count_dir, sampling_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Check if results already exist - if so, load and return them unless force recompute
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    if os.path.exists(results_file) and not force_recompute:
        print(f"  Results already exist for sampling {sampling_idx + 1}, loading...")
        with open(results_file, 'r') as f:
            saved_data = json.load(f)
        return saved_data.get('results', {})
    
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Generate dataset with selected genes (or overwrite when force recompute is enabled)
    train_path = os.path.join(train_dir, f"cellfate_train_seed{split_seed}.jsonl")
    test_path = os.path.join(test_dir, f"cellfate_test_seed{split_seed}.jsonl")
    
    if force_recompute or not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"  Generating dataset...")
        save_cellfate_data_with_gene_subset(
            processor, train_dir, test_dir, selected_genes, 
            seed=split_seed, split_seed=split_seed
        )
    else:
        print(f"  Dataset already exists, skipping generation...")
    
    # Load data
    def load_data_custom(task: str, seed: int, data_dir: str) -> Tuple[List[Dict], List[Dict]]:
        """Load data from custom directory."""
        train_path = os.path.join(data_dir, "train", f"{task}_train_seed{seed}.jsonl")
        test_path = os.path.join(data_dir, "test", f"{task}_test_seed{seed}.jsonl")
        
        train_data = []
        test_data = []
        
        with open(train_path, 'r') as f:
            for line in f:
                train_data.append(json.loads(line))
        
        with open(test_path, 'r') as f:
            for line in f:
                test_data.append(json.loads(line))
        
        return train_data, test_data
    
    train_data, test_data = load_data_custom('cellfate', split_seed, data_dir)
    print(f"  Loaded {len(train_data)} train, {len(test_data)} test samples")
    
    # Extract embeddings
    print(f"  Extracting embeddings...")
    train_inputs = [item["input"] for item in train_data]
    test_inputs = [item["input"] for item in test_data]
    train_outputs = [item["output"] for item in train_data]
    test_outputs = [item["output"] for item in test_data]
    
    train_embeddings = extractor.extract_embeddings(train_inputs, pooling="mean")
    test_embeddings = extractor.extract_embeddings(test_inputs, pooling="mean")
    
    # Standardize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    # Prepare labels
    unique_labels = sorted(list(set(train_outputs + test_outputs)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    train_y = np.array([label_to_idx[label] for label in train_outputs])
    test_y = np.array([label_to_idx[label] for label in test_outputs])
    
    results = {}
    
    # Train linear predictor
    print(f"  Training linear predictor...")
    from sklearn.linear_model import LogisticRegression
    linear_predictor = LogisticRegression(max_iter=1000, random_state=42)
    linear_predictor.fit(train_X, train_y)
    
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    
    train_acc_linear = float(accuracy_score(train_pred_linear, train_y))
    test_acc_linear = float(accuracy_score(test_pred_linear, test_y))
    linear_test_auroc_weighted = None
    if hasattr(linear_predictor, "predict_proba"):
        try:
            linear_test_proba = linear_predictor.predict_proba(test_X)
            n_cls = len(unique_labels)
            if n_cls > 2:
                linear_test_auroc_weighted = float(
                    roc_auc_score(
                        test_y,
                        linear_test_proba,
                        average="weighted",
                        multi_class="ovr",
                        labels=list(range(n_cls)),
                    )
                )
            else:
                linear_test_auroc_weighted = float(roc_auc_score(test_y, linear_test_proba[:, 1]))
        except Exception:
            linear_test_auroc_weighted = None

    results['linear'] = {
        'train_accuracy': train_acc_linear,
        'test_accuracy': test_acc_linear,
        'test_auroc_weighted': linear_test_auroc_weighted,
    }
    
    # Train MLP predictor
    print(f"  Training MLP predictor...")
    from sklearn.neural_network import MLPClassifier
    mlp_predictor = MLPClassifier(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=42,
        early_stopping=True
    )
    mlp_predictor.fit(train_X, train_y)
    
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    
    train_acc_mlp = float(accuracy_score(train_pred_mlp, train_y))
    test_acc_mlp = float(accuracy_score(test_pred_mlp, test_y))
    mlp_test_auroc_weighted = None
    if hasattr(mlp_predictor, "predict_proba"):
        try:
            mlp_test_proba = mlp_predictor.predict_proba(test_X)
            n_cls = len(unique_labels)
            if n_cls > 2:
                mlp_test_auroc_weighted = float(
                    roc_auc_score(
                        test_y,
                        mlp_test_proba,
                        average="weighted",
                        multi_class="ovr",
                        labels=list(range(n_cls)),
                    )
                )
            else:
                mlp_test_auroc_weighted = float(roc_auc_score(test_y, mlp_test_proba[:, 1]))
        except Exception:
            mlp_test_auroc_weighted = None

    results['mlp_small'] = {
        'train_accuracy': train_acc_mlp,
        'test_accuracy': test_acc_mlp,
        'test_auroc_weighted': mlp_test_auroc_weighted,
    }
    
    # Save results (results_dir already created earlier)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")
    with open(results_file, 'w') as f:
        json.dump({
            'num_genes': num_genes,
            'sampling_idx': sampling_idx,
            'selected_genes': selected_genes,
            'num_classes': len(unique_labels),
            'classes': unique_labels,
            'train_samples': len(train_data),
            'test_samples': len(test_data),
            'results': results
        }, f, indent=2)
    
    return results


def aggregate_summary_from_saved_results(
    base_dir: str,
    gene_counts: List[int],
    num_samplings: int,
    split_seed: int,
) -> Dict[int, Dict[str, Dict[str, float]]]:
    """Build summary metrics from existing per-sampling result files."""
    all_results = {}

    for num_genes in gene_counts:
        gene_results = []
        missing_files = 0

        for sampling_idx in range(num_samplings):
            results_file = os.path.join(
                base_dir,
                f"genes_{num_genes}",
                f"sampling_{sampling_idx + 1}",
                "results",
                f"results_seed{split_seed}.json",
            )
            if not os.path.exists(results_file):
                missing_files += 1
                continue

            try:
                with open(results_file, "r") as f:
                    saved_data = json.load(f)
                loaded_results = saved_data.get("results", {})
                if loaded_results:
                    gene_results.append(loaded_results)
            except Exception as e:
                print(f"  Warning: failed to load {results_file}: {e}")

        if missing_files > 0:
            print(
                f"  {num_genes} genes: {missing_files}/{num_samplings} sampling result files missing"
            )

        if not gene_results:
            continue

        linear_aurocs = [
            r["linear"].get("test_auroc_weighted")
            for r in gene_results
            if r.get("linear") and r["linear"].get("test_auroc_weighted") is not None
        ]
        mlp_aurocs = [
            r["mlp_small"].get("test_auroc_weighted")
            for r in gene_results
            if r.get("mlp_small") and r["mlp_small"].get("test_auroc_weighted") is not None
        ]
        all_results[num_genes] = {
            "linear": {
                "train_accuracy_mean": float(np.mean([r["linear"]["train_accuracy"] for r in gene_results])),
                "train_accuracy_std": float(np.std([r["linear"]["train_accuracy"] for r in gene_results])),
                "test_accuracy_mean": float(np.mean([r["linear"]["test_accuracy"] for r in gene_results])),
                "test_accuracy_std": float(np.std([r["linear"]["test_accuracy"] for r in gene_results])),
                "test_auroc_weighted_mean": float(np.mean(linear_aurocs)) if linear_aurocs else None,
                "test_auroc_weighted_std": float(np.std(linear_aurocs)) if linear_aurocs else None,
            },
            "mlp_small": {
                "train_accuracy_mean": float(np.mean([r["mlp_small"]["train_accuracy"] for r in gene_results])),
                "train_accuracy_std": float(np.std([r["mlp_small"]["train_accuracy"] for r in gene_results])),
                "test_accuracy_mean": float(np.mean([r["mlp_small"]["test_accuracy"] for r in gene_results])),
                "test_accuracy_std": float(np.std([r["mlp_small"]["test_accuracy"] for r in gene_results])),
                "test_auroc_weighted_mean": float(np.mean(mlp_aurocs)) if mlp_aurocs else None,
                "test_auroc_weighted_std": float(np.std(mlp_aurocs)) if mlp_aurocs else None,
            },
        }

    return all_results


def main():
    parser = argparse.ArgumentParser(description='Test cellfate accuracy with varying numbers of genes')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--base_dir', type=str, default='varying_genes',
                       help='Base directory for generated data')
    parser.add_argument('--input_length', type=int, default=5,
                       help='Number of input time points (default: 5)')
    parser.add_argument('--split_seed', type=int, default=42,
                       help='Seed for train/test split (default: 42)')
    parser.add_argument(
        '--force-recompute',
        action='store_true',
        help='Force recomputation by ignoring saved datasets/results',
    )
    parser.add_argument(
        '--summary-only',
        action='store_true',
        help='Only aggregate summary from existing per-sampling result files (no experiment rerun)',
    )
    args = parser.parse_args()
    
    # Gene counts to test
    # 412 (all genes) is taken from the main cellfate_allgenes result, so it is not re-run here.
    gene_counts = [2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400]
    num_samplings = 5
    
    print("="*80)
    print("TESTING CELLFATE WITH VARYING NUMBERS OF GENES")
    print("="*80)
    print(f"Gene counts: {gene_counts}")
    print(f"Number of random samplings per count: {num_samplings}")
    print(f"Data folder: {args.data_folder}")
    print(f"Base data directory: {args.base_dir}")
    print(f"Force recompute: {args.force_recompute}")
    print(f"Summary only: {args.summary_only}")
    print("="*80)

    if args.summary_only:
        print("\nAggregating summary from saved sampling result files...")
        all_results = aggregate_summary_from_saved_results(
            base_dir=args.base_dir,
            gene_counts=gene_counts,
            num_samplings=num_samplings,
            split_seed=args.split_seed,
        )
    else:
        # Initialize processor
        processor = DatasetProcessor(
            json_folder_path=args.data_folder,
            task='cellfate',
            input_length=args.input_length,
            output_length=5,  # Not used for cellfate
            datasets_path=args.base_dir
        )

        # Collect all available genes
        print("\nCollecting all available genes...")
        all_genes = collect_all_available_genes(args.data_folder)
        print(f"Found {len(all_genes)} unique genes")

        # Initialize extractor
        print("\nInitializing embedding extractor...")
        from baseline_embeddings import BaseEmbeddingExtractor
        extractor = BaseEmbeddingExtractor()

        # Test each gene count
        all_results = {}
    
        for num_genes in gene_counts:
            if num_genes > len(all_genes):
                print(f"\nSkipping {num_genes} genes (only {len(all_genes)} available)")
                continue

            print(f"\n{'='*80}")
            print(f"Testing with {num_genes} genes")
            print(f"{'='*80}")

            gene_results = []

            for sampling_idx in range(num_samplings):
                try:
                    results = test_cellfate_with_gene_count(
                        processor, extractor, all_genes, num_genes, sampling_idx,
                        args.base_dir, args.split_seed, args.force_recompute
                    )
                    gene_results.append(results)
                except Exception as e:
                    print(f"  Error in sampling {sampling_idx + 1}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            # Aggregate results across samplings
            if gene_results:
                linear_aurocs = [
                    r["linear"].get("test_auroc_weighted")
                    for r in gene_results
                    if r.get("linear") and r["linear"].get("test_auroc_weighted") is not None
                ]
                mlp_aurocs = [
                    r["mlp_small"].get("test_auroc_weighted")
                    for r in gene_results
                    if r.get("mlp_small") and r["mlp_small"].get("test_auroc_weighted") is not None
                ]
                all_results[num_genes] = {
                    'linear': {
                        'train_accuracy_mean': float(np.mean([r['linear']['train_accuracy'] for r in gene_results])),
                        'train_accuracy_std': float(np.std([r['linear']['train_accuracy'] for r in gene_results])),
                        'test_accuracy_mean': float(np.mean([r['linear']['test_accuracy'] for r in gene_results])),
                        'test_accuracy_std': float(np.std([r['linear']['test_accuracy'] for r in gene_results])),
                        'test_auroc_weighted_mean': float(np.mean(linear_aurocs)) if linear_aurocs else None,
                        'test_auroc_weighted_std': float(np.std(linear_aurocs)) if linear_aurocs else None,
                    },
                    'mlp_small': {
                        'train_accuracy_mean': float(np.mean([r['mlp_small']['train_accuracy'] for r in gene_results])),
                        'train_accuracy_std': float(np.std([r['mlp_small']['train_accuracy'] for r in gene_results])),
                        'test_accuracy_mean': float(np.mean([r['mlp_small']['test_accuracy'] for r in gene_results])),
                        'test_accuracy_std': float(np.std([r['mlp_small']['test_accuracy'] for r in gene_results])),
                        'test_auroc_weighted_mean': float(np.mean(mlp_aurocs)) if mlp_aurocs else None,
                        'test_auroc_weighted_std': float(np.std(mlp_aurocs)) if mlp_aurocs else None,
                    }
                }
    
    # Save summary
    summary_file = os.path.join(args.base_dir, "summary.json")
    os.makedirs(args.base_dir, exist_ok=True)
    with open(summary_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE")
    print(f"Summary saved to: {summary_file}")


if __name__ == "__main__":
    main()

