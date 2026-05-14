#!/usr/bin/env python3
"""
Purpose:
    Systematically drop individual genes from cellfate supervision to quantify sensitivity maps across embedding heads.

Input:
    - CLI ``--data_folder``, ``--output_dir`` default ``cellfate_gene_ablation``, ``--input_length``, ``--seed``, optional gene slice ``--start_gene_idx`` / ``--end_gene_idx``,
      batching/part controls ``--batch_size``, ``--part_suffix``, ``--merge_parts``, ``--summary_only``.

Output:
    - Partial/per-gene metric JSON entries plus aggregated summaries consumed by downstream plotting notebooks.
"""

import os
import sys
import json
import numpy as np
import argparse
import glob
from typing import Dict, List, Tuple
from generate_dataset import DatasetProcessor
from baseline_embeddings import BaseEmbeddingExtractor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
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


def compute_per_class_counts(y_true: np.ndarray, unique_labels: List[str], label_to_idx: Dict[str, int]) -> Dict[str, int]:
    """Compute per-class sample counts."""
    per_class_counts = {}
    
    for label in unique_labels:
        label_idx = label_to_idx[label]
        count = (y_true == label_idx).sum()
        per_class_counts[label] = int(count)
    
    return per_class_counts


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


def save_cellfate_data_without_gene(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    all_genes: List[str],
    excluded_gene: str,
    dataset_name: str,
    seed: int = 42,
    raw_data: List[Tuple[int, Dict]] = None
) -> None:
    """Save cellfate data excluding one specific gene.
    
    Args:
        raw_data: Pre-loaded raw data from processor.load_json_files(state='alive').
                  If None, loads from disk (slower when called repeatedly).
    """
    if raw_data is None:
        raw_data = processor.load_json_files(state='alive')
    processed_records = []
    
    # Use all genes except the excluded one
    selected_genes = [g for g in all_genes if g != excluded_gene]
    
    for sample_num, sample in raw_data:
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            time_points = [tp for tp in time_points if int(tp) > 10]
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
    
    train_path = os.path.join(train_dir, f"cellfate_no_{excluded_gene}_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"cellfate_no_{excluded_gene}_test_seed{seed}.jsonl")
    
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
                "output": record.get('cell_fate'),
            }
            
            if (record['sample_idx'], record['cell_name']) in train_cells:
                f_train.write(json.dumps(entry) + "\n")
            elif (record['sample_idx'], record['cell_name']) in test_cells:
                f_test.write(json.dumps(entry) + "\n")


def test_cellfate_without_gene(
    extractor: BaseEmbeddingExtractor,
    excluded_gene: str,
    base_dir: str,
    split_seed: int = 42,
    batch_size: int = 1
) -> Dict[str, any]:
    """Test cellfate with a specific gene excluded."""
    
    print(f"    Extracting embeddings (batch_size={batch_size})...")
    
    data_dir = os.path.join(base_dir, "datasets")
    train_path = os.path.join(data_dir, "train", f"cellfate_no_{excluded_gene}_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"cellfate_no_{excluded_gene}_test_seed{split_seed}.jsonl")
    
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
    train_outputs = [item["output"] for item in train_data]
    test_outputs = [item["output"] for item in test_data]
    
    train_embeddings = extractor.extract_embeddings(train_inputs, pooling="mean", batch_size=batch_size)
    test_embeddings = extractor.extract_embeddings(test_inputs, pooling="mean", batch_size=batch_size)
    
    print(f"    Training predictors...")
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)
    
    unique_labels = sorted(list(set(train_outputs + test_outputs)))
    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
    train_y = np.array([label_to_idx[label] for label in train_outputs])
    test_y = np.array([label_to_idx[label] for label in test_outputs])
    
    # Train linear predictor
    linear_predictor = LogisticRegression(max_iter=1000, random_state=split_seed)
    linear_predictor.fit(train_X, train_y)
    train_pred_linear = linear_predictor.predict(train_X)
    test_pred_linear = linear_predictor.predict(test_X)
    linear_cm = confusion_matrix(test_y, test_pred_linear, labels=list(range(len(unique_labels))))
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
    
    # Compute per-class accuracies
    linear_test_per_class = compute_per_class_accuracy(test_y, test_pred_linear, unique_labels, label_to_idx)
    test_per_class_counts = compute_per_class_counts(test_y, unique_labels, label_to_idx)
    linear_test_macro = np.mean(list(linear_test_per_class.values()))
    linear_test_weighted = accuracy_score(test_y, test_pred_linear)
    
    results = {
        'linear': {
            'test_accuracy_macro': float(linear_test_macro),
            'test_accuracy_weighted': float(linear_test_weighted),
            'test_auroc_weighted': linear_test_auroc_weighted,
            'test_per_class_accuracy': linear_test_per_class,
            'test_per_class_counts': test_per_class_counts,
            'confusion_matrix': {
                'labels': unique_labels,
                'matrix': linear_cm.tolist()
            }
        }
    }
    
    # Train MLP predictor
    mlp_predictor = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=split_seed, early_stopping=True)
    mlp_predictor.fit(train_X, train_y)
    train_pred_mlp = mlp_predictor.predict(train_X)
    test_pred_mlp = mlp_predictor.predict(test_X)
    mlp_cm = confusion_matrix(test_y, test_pred_mlp, labels=list(range(len(unique_labels))))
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
    mlp_test_per_class = compute_per_class_accuracy(test_y, test_pred_mlp, unique_labels, label_to_idx)
    mlp_test_macro = np.mean(list(mlp_test_per_class.values()))
    mlp_test_weighted = accuracy_score(test_y, test_pred_mlp)
    results['mlp_small'] = {
        'test_accuracy_macro': float(mlp_test_macro),
        'test_accuracy_weighted': float(mlp_test_weighted),
        'test_auroc_weighted': mlp_test_auroc_weighted,
        'test_per_class_accuracy': mlp_test_per_class,
        'test_per_class_counts': test_per_class_counts,
        'confusion_matrix': {
            'labels': unique_labels,
            'matrix': mlp_cm.tolist()
        }
        }
    
    return results


def load_baseline_per_class_accuracy() -> Dict[str, Dict[str, float]]:
    """Load baseline per-class accuracies from cellfate_allgenes.
    
    Returns:
        Dictionary with format: {predictor_type: {class_name: accuracy, 'weighted': weighted_acc, 'macro': macro_acc}}
    """
    # baseline_results/comparison_summary.txt — TASK: CELLFATE_ALLGENES, pooling MEAN, test set
    # Per-class: Test-Acc columns; weighted: Weighted-Averaged Test-Acc (linear 69.27%, mlp_small 73.89%)
    # Macro: mean of per-class test accuracies (matches summary macro test-acc ~61.98% / ~63.83%)
    baseline_linear = {
        'Death': 32.12 / 100.0,
        'Germline': 51.87 / 100.0,
        'Intestine': 98.52 / 100.0,
        'Muscle': 67.28 / 100.0,
        'Neuron': 79.61 / 100.0,
        'Pharynx': 36.71 / 100.0,
        'Skin': 67.76 / 100.0,
    }
    baseline_mlp = {
        'Death': 28.79 / 100.0,
        'Germline': 48.95 / 100.0,
        'Intestine': 97.58 / 100.0,
        'Muscle': 75.94 / 100.0,
        'Neuron': 86.03 / 100.0,
        'Pharynx': 39.38 / 100.0,
        'Skin': 70.11 / 100.0,
    }
    
    baseline = {
        'linear': {
            **baseline_linear,
            'weighted': 69.27 / 100.0,
            'macro': np.mean(list(baseline_linear.values()))
        },
        'mlp_small': {
            **baseline_mlp,
            'weighted': 73.89 / 100.0,
            'macro': np.mean(list(baseline_mlp.values()))
        }
    }
    return baseline


def _baseline_fate_class_count(baseline: Dict[str, Dict[str, float]], predictor: str = "linear") -> int:
    """Count cell-fate labels only (exclude aggregate keys like weighted/macro)."""
    skip = {"weighted", "macro"}
    return sum(1 for k in baseline[predictor].keys() if k not in skip)


def main():
    parser = argparse.ArgumentParser(description='Test cellfate prediction by removing each gene individually')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--data_folder', type=str, default='data/raw',
                       help='Path to folder containing raw JSON files (default: data/raw)')
    parser.add_argument('--output_dir', type=str, default='cellfate_gene_ablation',
                       help='Output directory for datasets (default: cellfate_gene_ablation)')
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
    parser.add_argument(
        '--force-recompute',
        action='store_true',
        help='Ignore existing summary JSON and rerun every gene (fresh embeddings and metrics)',
    )
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for embedding extraction')
    parser.add_argument('--part_suffix', type=str, default=None,
                       help='Suffix for output file when running in parallel (e.g. _part0). Saves to summary_seed{seed}{suffix}.json')
    parser.add_argument('--merge_parts', action='store_true',
                       help='Merge part files (summary_seed*_part*.json) into full summary_seed{seed}.json')
    args = parser.parse_args()
    
    # Initialize processor
    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task='cellfate',
        input_length=args.input_length,
        output_length=5,
        datasets_path=args.output_dir
    )
    
    summary_file = os.path.join(
        args.output_dir,
        f"summary_seed{args.seed}{args.part_suffix or ''}.json"
    )

    if args.force_recompute and args.summary_only:
        print("Error: --force-recompute cannot be used with --summary_only")
        return

    if args.merge_parts:
        # Merge part files into full summary
        part_pattern = os.path.join(args.output_dir, f"summary_seed{args.seed}_part*.json")
        part_files = sorted(glob.glob(part_pattern))
        if not part_files:
            print(f"Error: No part files found matching {part_pattern}")
            return
        print(f"Merging {len(part_files)} part files...")
        merged_results = {}
        baseline = None
        for pf in part_files:
            with open(pf, 'r') as f:
                data = json.load(f)
            merged_results.update(data.get('results', {}))
            if baseline is None:
                baseline = data.get('baseline', load_baseline_per_class_accuracy())
        merged_summary = {
            'seed': args.seed,
            'baseline': baseline,
            'n_genes_tested': len(merged_results),
            'results': merged_results
        }
        out_path = os.path.join(args.output_dir, f"summary_seed{args.seed}.json")
        with open(out_path, 'w') as f:
            json.dump(merged_summary, f, indent=2)
        print(f"Merged {len(merged_results)} genes to {out_path}")
        all_results = merged_results
    elif args.summary_only:
        if not os.path.isfile(summary_file):
            print(f"Error: --summary_only requires existing {summary_file}")
            return
        print(f"Loading existing results from {summary_file}...")
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
        all_results = summary_data.get('results', {})
        baseline = summary_data.get('baseline', load_baseline_per_class_accuracy())
        print(f"  Loaded {len(all_results)} gene results. Recomputing summary only.")
    else:
        print("Step 1: Collecting all genes...")
        all_genes = collect_all_available_genes(args.data_folder)
        print(f"  Found {len(all_genes)} total genes")
        
        # Limit gene range if specified
        if args.end_gene_idx is not None:
            all_genes = all_genes[args.start_gene_idx:args.end_gene_idx]
        else:
            all_genes = all_genes[args.start_gene_idx:]
        
        print(f"  Testing {len(all_genes)} genes (indices {args.start_gene_idx} to {args.start_gene_idx + len(all_genes) - 1})")
        print(f"  Force recompute: {args.force_recompute}")
        
        # Load baseline
        print("\nStep 2: Loading baseline (cellfate_allgenes)...")
        baseline = load_baseline_per_class_accuracy()
        n_fate = _baseline_fate_class_count(baseline, "linear")
        print(
            f"  Baseline loaded for {n_fate} cell-fate classes "
            f"(reference dict also has weighted/macro aggregates)"
        )
        
        # Create directories
        dataset_dir = os.path.join(args.output_dir, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        
        print("\nStep 3: Initializing embedding extractor (text-only, no vision processor)...")
        extractor = BaseEmbeddingExtractor(text_only=True)
        
        print("\nStep 4: Testing each gene...")
        # Load existing results for resume (incremental save), unless forcing full recompute
        all_results = {}
        if args.force_recompute and os.path.isfile(summary_file):
            print(f"  --force-recompute: not loading {summary_file}; rerunning all genes")
        elif os.path.isfile(summary_file):
            print(f"  Loading existing results from {summary_file} (resume)...")
            try:
                with open(summary_file, 'r') as f:
                    prev = json.load(f)
                all_results = prev.get('results', {})
                print(f"  Resuming: {len(all_results)} genes already completed")
            except Exception as e:
                print(f"  Could not load previous results: {e}")
    
    if not args.summary_only and not args.merge_parts:
        # Pre-load raw data once (avoids 412x JSON loads)
        print("\n  Pre-loading raw data...")
        raw_data = processor.load_json_files(state='alive')
        print(f"  Loaded {len(raw_data)} samples")
        
        # Skip genes already completed (resume)
        genes_to_run = [g for g in all_genes if g not in all_results]
        if len(genes_to_run) < len(all_genes):
            print(f"  Skipping {len(all_genes) - len(genes_to_run)} already completed genes")
        
        def save_summary_incremental():
            """Save current results to disk (call after each gene)."""
            os.makedirs(args.output_dir, exist_ok=True)
            summary_data = {
                'seed': args.seed,
                'baseline': baseline,
                'n_genes_tested': len(all_results),
                'gene_indices': {'start': args.start_gene_idx, 'end': args.start_gene_idx + len(all_genes) - 1},
                'results': all_results
            }
            with open(summary_file, 'w') as f:
                json.dump(summary_data, f, indent=2)
        
        for idx, excluded_gene in enumerate(genes_to_run):
            print(f"\n  [{len(all_results)+idx+1}/{len(all_genes)}] Testing without gene: {excluded_gene}")
            
            try:
                # Generate dataset without this gene
                print(f"    Generating dataset...")
                save_cellfate_data_without_gene(
                    processor, train_dir, test_dir,
                    all_genes, excluded_gene,
                    f"no_{excluded_gene}", seed=args.seed,
                    raw_data=raw_data
                )
                
                # Test
                print(f"    Testing...")
                results = test_cellfate_without_gene(
                    extractor, excluded_gene, args.output_dir, args.seed,
                    batch_size=args.batch_size
                )
                
                if results:
                    # Compute differences from baseline
                    for predictor_type in ['linear', 'mlp_small']:
                        if predictor_type in results:
                            per_class_diff = {}
                            per_class_acc = results[predictor_type]['test_per_class_accuracy']
                            baseline_acc = baseline[predictor_type]
                            
                            for class_name in baseline_acc.keys():
                                if class_name == 'weighted':
                                    current_acc = results[predictor_type]['test_accuracy_weighted']
                                elif class_name == 'macro':
                                    current_acc = results[predictor_type]['test_accuracy_macro']
                                else:
                                    current_acc = per_class_acc.get(class_name, 0.0)
                                baseline_acc_val = baseline_acc[class_name]
                                diff = current_acc - baseline_acc_val
                                per_class_diff[class_name] = {
                                    'baseline': baseline_acc_val,
                                    'current': current_acc,
                                    'difference': diff,
                                    'difference_pct': diff * 100.0
                                }
                            
                            results[predictor_type]['test_per_class_difference'] = per_class_diff
                    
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
    
    print("\nStep 5: Saving summary...")
    os.makedirs(args.output_dir, exist_ok=True)
    if not args.summary_only and not args.merge_parts:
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
    
    # Generate summary text (top 20 by decreasing weighted accuracy: most negative drop first)
    summary_lines = []
    summary_lines.append("="*80)
    summary_lines.append("RESULTS SUMMARY")
    summary_lines.append("="*80)
    
    predictor_types = [p for p in ['linear', 'mlp_small'] if any(r and p in r for r in all_results.values())]
    for predictor_type in predictor_types:
        summary_lines.append(f"\n{predictor_type.upper()} - Top 20 genes by decreasing weighted accuracy (baseline → ablation):")
        
        gene_impacts = []
        for gene, result in all_results.items():
            if result and predictor_type in result:
                weighted_diff = result[predictor_type]['test_accuracy_weighted'] - baseline[predictor_type]['weighted']
                gene_impacts.append((gene, weighted_diff, result[predictor_type]['test_accuracy_weighted']))
        
        # Sort by weighted_diff ascending: most negative first (genes that hurt accuracy most when ablated)
        gene_impacts.sort(key=lambda x: x[1], reverse=False)
        
        baseline_weighted_pct = baseline[predictor_type]['weighted'] * 100.0
        for gene, weighted_diff, ablation_weighted in gene_impacts[:20]:
            ablation_pct = ablation_weighted * 100.0
            summary_lines.append(f"  {gene:20s}: {baseline_weighted_pct:.2f}% → {ablation_pct:.2f}% ({weighted_diff*100:+.2f}%)")
        
        summary_lines.append(f"\n{predictor_type.upper()} - Top 20 genes by decreasing per-class accuracy:")
        for class_name in ['Neuron', 'Muscle', 'Intestine', 'Death', 'Germline', 'Pharynx', 'Skin']:
            class_impacts = []
            for gene, result in all_results.items():
                if result and predictor_type in result and 'test_per_class_difference' in result[predictor_type]:
                    diff_data = result[predictor_type]['test_per_class_difference'].get(class_name)
                    if diff_data:
                        class_impacts.append((gene, diff_data))
            
            # Sort by difference ascending: most negative first (genes that hurt this class most when ablated)
            # Use stored 'current' so ranking is correct; diff may have been computed with old baseline
            baseline_class = baseline[predictor_type].get(class_name, 0.0)
            class_impacts.sort(key=lambda x: x[1]['current'] - baseline_class, reverse=False)
            summary_lines.append(f"\n  {class_name}:")
            for gene, diff_data in class_impacts[:20]:
                baseline_val = baseline[predictor_type].get(class_name, 0.0)
                # Use stored ablation accuracy (always in [0,1]); recompute diff vs current baseline
                current_val = diff_data['current']
                diff = current_val - baseline_val
                summary_lines.append(f"    {gene:20s}: {baseline_val*100:.2f}% → {current_val*100:.2f}% ({diff*100:+.2f}%)")
    
    summary_lines.append(f"\n{'='*80}")
    
    # Save summary to text file
    summary_txt_file = os.path.join(args.output_dir, f"summary_seed{args.seed}.txt")
    with open(summary_txt_file, 'w') as f:
        f.write('\n'.join(summary_lines))
    print(f"  Summary text saved to: {summary_txt_file}")
    print("Done!")


if __name__ == "__main__":
    main()
