#!/usr/bin/env python3
"""
Purpose:
    Time-series feature ablation for the embedding models. Input windows drop features from every time point
    (``genes``: gene only; ``volume_surface_genes``: size + gene), while the prediction targets always comprise all
    415 features (volume, surface area, age and 412 genes) of the next ``--output_length`` time points. Uses the
    unified cell-level splits of ``generate_dataset.py``, Gemma 3 embeddings and one multioutput linear / MLP head
    with standardized targets, as in ``baseline_embeddings.py``.

Used in the paper:
    Gene-only and size + gene bars of Fig. 5b.

Input:
    - CLI ``--data_folder`` (default ``data/raw``), ``--output_dir`` (default ``timeseries_feature_ablation``),
      ``--input_length`` / ``--output_length`` (default 5 / 5), ``--seed_start`` / ``--n_seeds`` (default 42 / 5),
      ``--embedding_batch_size`` (default 1), ``--embedding_max_length`` (default: no truncation), ``--gpu``.

Output:
    - Per-dataset datasets and ``results_seed*.json`` under ``<output_dir>/<dataset>/``, and
      ``<output_dir>/summary.json`` read by ``plot_timeseries_feature_ablation.py``.
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Set, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr

from generate_dataset import DatasetProcessor
from baseline_embeddings import BaseEmbeddingExtractor, parse_timeseries_output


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
    return gpu_selector


real_gpu_index = _set_cuda_visible_devices_from_argv()


def format_features_custom(features_row: List[float], feature_names: List[str]) -> str:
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


def get_unified_cell_split_timeseries(
    processor: DatasetProcessor,
    seed: int = 42,
) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]]]:
    """Return the main dataset's train/test cell split (same as ``generate_dataset.py``).

    Uses ``DatasetProcessor._get_unified_train_test_split`` so the ablation bundles are evaluated on exactly the
    same train/test cells as ``timeseries_allgenes`` in ``baseline_results`` (paired comparison).
    """
    return processor._get_unified_train_test_split(seed=seed)


def save_timeseries_data_with_features(
    processor: DatasetProcessor,
    train_dir: str,
    test_dir: str,
    feature_config: Dict[str, bool],
    all_genes: List[str],
    dataset_name: str,
    train_cells: Set[Tuple[int, str]],
    test_cells: Set[Tuple[int, str]],
    seed: int = 42,
) -> None:
    """Write timeseries jsonl: ablated input, full allgenes output text."""
    raw_data = processor.load_json_files(state='alive')

    train_path = os.path.join(train_dir, f"timeseries_{dataset_name}_train_seed{seed}.jsonl")
    test_path = os.path.join(test_dir, f"timeseries_{dataset_name}_test_seed{seed}.jsonl")

    with open(train_path, "w") as f_train, open(test_path, "w") as f_test:
        for sample_idx, sample in raw_data:
            for cell_name, cell_time_data in sample.items():
                if not isinstance(cell_time_data, dict):
                    continue
                cell_key = (sample_idx, cell_name)
                if cell_key in train_cells:
                    target_file = f_train
                elif cell_key in test_cells:
                    target_file = f_test
                else:
                    continue

                time_points = sorted(cell_time_data.keys(), key=int)
                min_span = processor.input_length + processor.output_length
                if len(time_points) < min_span:
                    continue

                for i in range(len(time_points) - min_span + 1):
                    input_times = time_points[i : i + processor.input_length]
                    output_times = time_points[
                        i + processor.input_length : i + processor.input_length + processor.output_length
                    ]
                    skip_window = False
                    for t_str in input_times + output_times:
                        rec = cell_time_data.get(t_str)
                        if not processor.is_valid_timepoint(rec):
                            skip_window = True
                            break
                    if skip_window:
                        continue

                    input_parts = []
                    for t_str in input_times:
                        rec = cell_time_data.get(t_str)
                        if not isinstance(rec, dict):
                            skip_window = True
                            break
                        volume = rec.get("volume", 0.0) if rec.get("volume") is not None else 0.0
                        surface_area = (
                            rec.get("surface_area", 0.0) if rec.get("surface_area") is not None else 0.0
                        )
                        age = rec.get("age", 0.0) if rec.get("age") is not None else 0.0
                        promoters = rec.get("promoters", {})
                        proteins = rec.get("proteins", {})
                        gene_values = {}
                        for gene in all_genes:
                            gv = promoters.get(gene)
                            if gv is None:
                                gv = proteins.get(gene)
                            gene_values[gene] = gv if gv is not None else 0.0

                        features_row: List[float] = []
                        feature_names: List[str] = []
                        if feature_config.get("volume", False):
                            features_row.append(volume)
                            feature_names.append("volume")
                        if feature_config.get("surface_area", False):
                            features_row.append(surface_area)
                            feature_names.append("surface_area")
                        if feature_config.get("age", False):
                            features_row.append(age)
                            feature_names.append("age")
                        if feature_config.get("genes", False):
                            for gene in all_genes:
                                features_row.append(gene_values.get(gene, 0.0))
                                feature_names.append(f"gene_{gene}")

                        input_parts.append(f"Time_{int(t_str)}: " + format_features_custom(features_row, feature_names))

                    if skip_window:
                        continue

                    output_parts = []
                    for t_str in output_times:
                        rec = cell_time_data.get(t_str)
                        if not isinstance(rec, dict):
                            skip_window = True
                            break
                        feats = processor._extract_all_genes(rec)
                        features_row = [feats["volume"], feats["surface_area"], feats["age"]] + [
                            feats.get(f"gene_{gene}", 0.0) for gene in all_genes
                        ]
                        output_parts.append(
                            f"Time_{int(t_str)}: " + processor._format_features_allgenes(features_row, all_genes)
                        )

                    if skip_window:
                        continue

                    entry = {
                        "sample": sample_idx,
                        "cell": cell_name,
                        "input": " | ".join(input_parts),
                        "output": " | ".join(output_parts),
                    }
                    target_file.write(json.dumps(entry) + "\n")


def _regression_metrics_flat(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_t = y_true.reshape(-1)
    y_p = y_pred.reshape(-1)
    mse = mean_squared_error(y_t, y_p)
    pr, _ = pearsonr(y_t, y_p)
    sr, _ = spearmanr(y_t, y_p)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "pearson_r": float(pr),
        "spearman_rho": float(sr),
    }


def _fit_predict_timeseries(model, train_X, test_X, train_y, vec_dim):
    """Fit on per-output standardized targets and apply the baseline output constraints.

    Matches ``baseline_embeddings.train_timeseries_single_model`` (target StandardScaler, inverse transform,
    volume / surface area >= 10, age and genes >= 0) so ablation and baseline numbers are comparable.
    """
    y_scaler = StandardScaler()
    model.fit(train_X, y_scaler.fit_transform(train_y))

    def _predict(X):
        pred = y_scaler.inverse_transform(model.predict(X))
        for start in range(0, pred.shape[1], vec_dim):
            pred[:, start:start + 2] = np.maximum(pred[:, start:start + 2], 10.0)
            pred[:, start + 2:start + vec_dim] = np.maximum(pred[:, start + 2:start + vec_dim], 0.0)
        return pred

    return _predict(train_X), _predict(test_X)


def test_timeseries_with_features(
    extractor: BaseEmbeddingExtractor,
    dataset_name: str,
    base_dir: str,
    gene_order: List[str],
    split_seed: int = 42,
    embedding_max_length: int = None,
    embedding_batch_size: int = 1,
) -> Dict[str, Dict]:
    results_dir = os.path.join(base_dir, dataset_name, "results")
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"results_seed{split_seed}.json")

    data_dir = os.path.join(base_dir, dataset_name, "datasets")
    train_path = os.path.join(data_dir, "train", f"timeseries_{dataset_name}_train_seed{split_seed}.jsonl")
    test_path = os.path.join(data_dir, "test", f"timeseries_{dataset_name}_test_seed{split_seed}.jsonl")

    if not os.path.isfile(train_path) or not os.path.isfile(test_path):
        print("    Warning: Dataset files not found")
        return {}

    train_data = []
    test_data = []
    with open(train_path, "r") as f:
        for line in f:
            train_data.append(json.loads(line))
    with open(test_path, "r") as f:
        for line in f:
            test_data.append(json.loads(line))

    train_inputs = [item["input"] for item in train_data]
    test_inputs = [item["input"] for item in test_data]
    train_y = np.vstack([parse_timeseries_output(item["output"], genes=gene_order) for item in train_data])
    test_y = np.vstack([parse_timeseries_output(item["output"], genes=gene_order) for item in test_data])

    print("    Extracting embeddings...")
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

    print("    Training predictors...")
    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_embeddings)
    test_X = scaler.transform(test_embeddings)

    results: Dict[str, Dict] = {}

    print("      Training linear predictor...")
    linear_predictor = Ridge(alpha=1.0, random_state=split_seed)
    train_pred_linear, test_pred_linear = _fit_predict_timeseries(
        linear_predictor, train_X, test_X, train_y, vec_dim=3 + len(gene_order)
    )

    tr_lin = _regression_metrics_flat(train_y, train_pred_linear)
    te_lin = _regression_metrics_flat(test_y, test_pred_linear)
    results["linear"] = {
        "train_mse": tr_lin["mse"],
        "train_rmse": tr_lin["rmse"],
        "train_mae": tr_lin["mae"],
        "train_pearson_r": tr_lin["pearson_r"],
        "train_spearman_rho": tr_lin["spearman_rho"],
        "test_mse": te_lin["mse"],
        "test_rmse": te_lin["rmse"],
        "test_mae": te_lin["mae"],
        "test_pearson_r": te_lin["pearson_r"],
        "test_spearman_rho": te_lin["spearman_rho"],
    }

    print("      Training MLP predictor...")
    mlp_predictor = MLPRegressor(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=split_seed,
        early_stopping=True,
    )
    train_pred_mlp, test_pred_mlp = _fit_predict_timeseries(
        mlp_predictor, train_X, test_X, train_y, vec_dim=3 + len(gene_order)
    )

    tr_mlp = _regression_metrics_flat(train_y, train_pred_mlp)
    te_mlp = _regression_metrics_flat(test_y, test_pred_mlp)
    results["mlp_small"] = {
        "train_mse": tr_mlp["mse"],
        "train_rmse": tr_mlp["rmse"],
        "train_mae": tr_mlp["mae"],
        "train_pearson_r": tr_mlp["pearson_r"],
        "train_spearman_rho": tr_mlp["spearman_rho"],
        "test_mse": te_mlp["mse"],
        "test_rmse": te_mlp["rmse"],
        "test_mae": te_mlp["mae"],
        "test_pearson_r": te_mlp["pearson_r"],
        "test_spearman_rho": te_mlp["spearman_rho"],
    }

    predictions_file = os.path.join(results_dir, f"predictions_seed{split_seed}.json")
    with open(predictions_file, "w") as f:
        json.dump(
            {
                "gene_order": gene_order,
                "train_predictions_linear": train_pred_linear.tolist(),
                "test_predictions_linear": test_pred_linear.tolist(),
                "train_predictions_mlp": train_pred_mlp.tolist(),
                "test_predictions_mlp": test_pred_mlp.tolist(),
                "train_outputs": train_y.tolist(),
                "test_outputs": test_y.tolist(),
            },
            f,
            indent=2,
        )

    with open(results_file, "w") as f:
        json.dump(
            {
                "dataset_name": dataset_name,
                "train_samples": len(train_data),
                "test_samples": len(test_data),
                "output_dim": train_y.shape[1],
                "results": results,
            },
            f,
            indent=2,
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Timeseries feature ablation (input ablated, output full allgenes)")
    parser.add_argument("--gpu", type=str, default="0", help="GPU selector to use (index, GPU-UUID, or MIG-UUID)")
    parser.add_argument("--data_folder", type=str, default="data/raw", help="Raw JSON folder")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="timeseries_feature_ablation",
        help="Output directory for datasets and results",
    )
    parser.add_argument("--input_length", type=int, default=5, help="Input timepoints per example")
    parser.add_argument("--output_length", type=int, default=5, help="Output timepoints per example (full features each)")
    parser.add_argument("--seed_start", type=int, default=42, help="First train/test split seed")
    parser.add_argument("--n_seeds", type=int, default=5, help="Number of seeds")
    parser.add_argument(
        "--embedding_max_length",
        type=int,
        default=None,
        help="Tokenizer max_length for embedding extraction",
    )
    parser.add_argument(
        "--embedding_batch_size",
        type=int,
        default=1,
        help="Batch size for embedding extraction",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu).strip() or "0"
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    processor = DatasetProcessor(
        json_folder_path=args.data_folder,
        task="timeseries_allgenes",
        input_length=args.input_length,
        output_length=args.output_length,
        datasets_path=args.output_dir,
    )

    raw_data = processor.load_json_files(state="alive")
    all_genes = processor._collect_all_available_genes(raw_data)
    print(f"Found {len(all_genes)} genes (order matches dataset builder)")

    datasets = [
        {
            "name": "genes",
            "config": {"volume": False, "surface_area": False, "age": False, "genes": True},
            "description": "genes only (input); output = full allgenes",
        },
        {
            "name": "volume_surface_genes",
            "config": {"volume": True, "surface_area": True, "age": False, "genes": True},
            "description": "volume + surface_area + genes (input); output = full allgenes",
        },
        # Full feature set on the same ablation split and heads, so all three bars are directly comparable.
        {
            "name": "age_volume_surface_genes",
            "config": {"volume": True, "surface_area": True, "age": True, "genes": True},
            "description": "age + volume + surface_area + genes (input); output = full allgenes",
        },
    ]

    print(f"\nGenerating unified cell splits for seeds: {seeds}")
    seed_cell_splits = {}
    for seed in seeds:
        train_cells, test_cells = get_unified_cell_split_timeseries(processor, seed=seed)
        seed_cell_splits[seed] = (train_cells, test_cells)
        print(f"  seed {seed}: train_cells={len(train_cells)}, test_cells={len(test_cells)}")

    print("\nGenerating datasets...")
    for ds in datasets:
        name = ds["name"]
        dataset_dir = os.path.join(args.output_dir, name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        for seed in seeds:
            print(f"  {name} seed {seed}...")
            tr, te = seed_cell_splits[seed]
            save_timeseries_data_with_features(
                processor,
                train_dir,
                test_dir,
                ds["config"],
                all_genes,
                name,
                tr,
                te,
                seed=seed,
            )

    print("\nInitializing embedding extractor...")
    extractor = BaseEmbeddingExtractor()
    if hasattr(extractor, "tokenizer") and hasattr(extractor.tokenizer, "truncation_side"):
        extractor.tokenizer.truncation_side = "left"
    if hasattr(extractor, "processor") and hasattr(extractor.processor, "tokenizer"):
        tok = extractor.processor.tokenizer
        if hasattr(tok, "truncation_side"):
            tok.truncation_side = "left"

    all_results = {}
    for ds in datasets:
        name = ds["name"]
        print(f"\nTraining: {name}")
        seed_results = {}
        for seed in seeds:
            print(f"  seed {seed}...")
            try:
                seed_results[seed] = test_timeseries_with_features(
                    extractor,
                    name,
                    args.output_dir,
                    gene_order=all_genes,
                    split_seed=seed,
                    embedding_max_length=args.embedding_max_length,
                    embedding_batch_size=args.embedding_batch_size,
                )
            except Exception as e:
                print(f"    Error: {e}")
                import traceback

                traceback.print_exc()
                continue

        if seed_results:
            aggregated_metrics = {}
            for predictor_type in ["linear", "mlp_small"]:
                metrics_to_agg = [
                    "train_mse",
                    "train_rmse",
                    "train_mae",
                    "train_pearson_r",
                    "train_spearman_rho",
                    "test_mse",
                    "test_rmse",
                    "test_mae",
                    "test_pearson_r",
                    "test_spearman_rho",
                ]
                aggregated_metrics[predictor_type] = {}
                for metric in metrics_to_agg:
                    values = [
                        seed_results[s][predictor_type][metric]
                        for s in seeds
                        if s in seed_results and predictor_type in seed_results[s]
                    ]
                    if values:
                        aggregated_metrics[predictor_type][metric] = {
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values)),
                            "values": values,
                        }
            all_results[name] = {
                "description": ds["description"],
                "aggregated_metrics": aggregated_metrics,
                "per_seed_metrics": {f"seed_{s}": seed_results.get(s, {}) for s in seeds},
            }
        else:
            print(f"  Warning: No successful results for {name}")

    summary_file = os.path.join(args.output_dir, "summary.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(summary_file, "w") as f:
        json.dump(
            {
                "input_length": args.input_length,
                "output_length": args.output_length,
                "seeds": seeds,
                "n_seeds": len(seeds),
                "seed_start": args.seed_start,
                "num_genes": len(all_genes),
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nSummary saved to: {summary_file}")
    print("Done!")


if __name__ == "__main__":
    main()
