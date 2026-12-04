#!/usr/bin/env python3
"""
Purpose:
    Generate feature-ablated datasets per bundle (genes-only vs geometry-aware stacks) and train ML-only baselines across tasks before merging metrics into ``summary.json``.

Used in the paper:
    Gene-only and size + gene columns of the conventional rows in Fig. 2b.

Input:
    - CLI roots ``--output_root`` default ``ml_feature_ablation_no_embeddings``, optional overrides ``--datasets_root``, ``--ml_output_dir``, ``--summary_json``,
      ``--task`` filters, toggles ``--skip_generate``, sliding lengths, ``--timeseries_model``, ``--predictors``, ``--gpu``.

Output:
    - Nested directories under ``output_root`` containing datasets, sklearn artifacts, aggregated ``summary.json`` consumed by comparison heatmaps.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

DEFAULT_OUTPUT_ROOT = "ml_feature_ablation_no_embeddings"

# Subdirectory under each ``<task>/<bundle>/`` for ML outputs (predictions + comparison_summary).
ABLATION_ML_SUBDIR = "results"


def _bundle_ml_output_dir(datasets_root: str, task: str, bundle_name: str) -> str:
    """Bundle root: ``<datasets_root>/<task>/<bundle>/`` (``datasets/`` and ``results/`` live here)."""
    return os.path.join(datasets_root, task, bundle_name)


ABLATION_BUNDLES: List[Tuple[str, Dict[str, bool], str]] = [
    ("genes", {"volume": False, "surface_area": False, "age": False, "genes": True}, "genes only"),
    (
        "volume_surface_genes",
        {"volume": True, "surface_area": True, "age": False, "genes": True},
        "volume + surface_area + genes",
    ),
    # Full feature set on the same ablation split, so all bundles are directly comparable.
    (
        "age_volume_surface_genes",
        {"volume": True, "surface_area": True, "age": True, "genes": True},
        "age + volume + surface_area + genes",
    ),
]


def _aggregate_list(seed_rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in keys:
        vals = [r[key] for r in seed_rows if r.get(key) is not None]
        if not vals:
            continue
        arr = np.array(vals, dtype=float)
        out[key] = {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "values": vals}
    return out


def _build_ml_ablation_summary(
    seeds: List[int],
    predictors: List[str],
    output_root: str,
    datasets_root: str,
    tasks_ran: List[str],
    cellfate: Dict[str, Dict[str, List[Dict]]],
    division: Dict[str, Dict[str, List[Dict]]],
    timeseries: Dict[str, Dict[str, List[Dict]]],
) -> Dict[str, Any]:
    cls_keys = [
        "test_accuracy",
        "test_f1_weighted",
        "test_auroc_weighted",
        "test_f1_macro",
        "test_auroc_macro",
    ]
    reg_keys = ["test_mae", "test_rmse", "test_mse"]

    def pack_task(task_results: Dict[str, Dict[str, List[Dict]]], desc_map: Dict[str, str], kind: str) -> Dict[str, Any]:
        packed: Dict[str, Any] = {}
        for bundle_name, pred_map in task_results.items():
            desc = desc_map.get(bundle_name, bundle_name)
            agg_metrics: Dict[str, Any] = {}
            for pred in predictors:
                rows = pred_map.get(pred) or []
                if not rows:
                    continue
                keys = cls_keys if kind == "classification" else reg_keys
                agg_metrics[pred] = _aggregate_list(rows, keys)
            packed[bundle_name] = {"description": desc, "aggregated_metrics": agg_metrics}
        return packed

    desc_map = {b[0]: b[2] for b in ABLATION_BUNDLES}
    results_out: Dict[str, Any] = {}
    if "cellfate" in tasks_ran:
        results_out["cellfate"] = pack_task(cellfate, desc_map, "classification")
    if "division_time" in tasks_ran:
        results_out["division_time"] = pack_task(division, desc_map, "regression")
    if "timeseries" in tasks_ran:
        results_out["timeseries"] = pack_task(timeseries, desc_map, "regression")
    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "predictors": predictors,
        "output_root": output_root,
        "datasets_root": datasets_root,
        "ml_output_layout": "per_task_bundle",
        "tasks": tasks_ran,
        "results": results_out,
    }


def _generate_cellfate(
    data_folder: str,
    datasets_root: str,
    seeds: List[int],
    input_length: int,
) -> None:
    from test_cellfate_feature_ablation import collect_all_available_genes, save_cellfate_data_with_features
    from generate_dataset import DatasetProcessor

    processor = DatasetProcessor(
        json_folder_path=data_folder,
        task="cellfate",
        input_length=input_length,
        output_length=3,
        datasets_path=datasets_root,
    )
    all_genes = collect_all_available_genes(data_folder)
    print(f"  Cellfate: {len(all_genes)} genes")
    for bundle_name, config, desc in ABLATION_BUNDLES:
        dataset_dir = os.path.join(datasets_root, "cellfate", bundle_name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        print(f"  Cellfate dataset {bundle_name} ({desc})")
        for seed in seeds:
            save_cellfate_data_with_features(
                processor, train_dir, test_dir, config, all_genes, bundle_name, seed=seed
            )


def _generate_division_time(
    data_folder: str,
    datasets_root: str,
    seeds: List[int],
    input_length: int,
) -> None:
    from test_division_time_feature_ablation import (
        collect_all_available_genes,
        get_unified_cell_split_division_time,
        save_division_time_data_with_features,
    )
    from generate_dataset import DatasetProcessor

    processor = DatasetProcessor(
        json_folder_path=data_folder,
        task="division_time",
        input_length=input_length,
        output_length=1,
        datasets_path=datasets_root,
    )
    all_genes = collect_all_available_genes(data_folder)
    print(f"  Division time: {len(all_genes)} genes")
    splits = {seed: get_unified_cell_split_division_time(processor, seed=seed) for seed in seeds}
    for seed, (tr, te) in splits.items():
        print(f"    seed {seed}: train_cells={len(tr)}, test_cells={len(te)}")
    for bundle_name, config, desc in ABLATION_BUNDLES:
        dataset_dir = os.path.join(datasets_root, "division_time", bundle_name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        print(f"  Division dataset {bundle_name} ({desc})")
        for seed in seeds:
            tr, te = splits[seed]
            save_division_time_data_with_features(
                processor, train_dir, test_dir, config, all_genes, bundle_name, tr, te, seed=seed
            )


def _generate_timeseries(
    data_folder: str,
    datasets_root: str,
    seeds: List[int],
    input_length: int,
    output_length: int,
) -> None:
    from test_timeseries_feature_ablation import get_unified_cell_split_timeseries, save_timeseries_data_with_features
    from generate_dataset import DatasetProcessor

    processor = DatasetProcessor(
        json_folder_path=data_folder,
        task="timeseries_allgenes",
        input_length=input_length,
        output_length=output_length,
        datasets_path=datasets_root,
    )
    raw_data = processor.load_json_files(state="alive")
    all_genes = processor._collect_all_available_genes(raw_data)
    print(f"  Timeseries: {len(all_genes)} genes")
    splits = {seed: get_unified_cell_split_timeseries(processor, seed=seed) for seed in seeds}
    for seed, (tr, te) in splits.items():
        print(f"    seed {seed}: train_cells={len(tr)}, test_cells={len(te)}")
    for bundle_name, config, desc in ABLATION_BUNDLES:
        dataset_dir = os.path.join(datasets_root, "timeseries", bundle_name, "datasets")
        train_dir = os.path.join(dataset_dir, "train")
        test_dir = os.path.join(dataset_dir, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        print(f"  Timeseries dataset {bundle_name} ({desc})")
        for seed in seeds:
            tr, te = splits[seed]
            save_timeseries_data_with_features(
                processor, train_dir, test_dir, config, all_genes, bundle_name, tr, te, seed=seed
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ML (no embeddings) feature ablation: genes and volume+surface+genes"
    )
    parser.add_argument("--data_folder", type=str, default="data/raw", help="Raw JSON folder")
    parser.add_argument(
        "--output_root",
        type=str,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Root for <task>/<bundle>/datasets, <task>/<bundle>/{ABLATION_ML_SUBDIR}/, and summary.json (default: {DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--datasets_root",
        type=str,
        default=None,
        help="Override jsonl dataset root (default: same as --output_root)",
    )
    parser.add_argument(
        "--ml_output_dir",
        type=str,
        default=None,
        help="If set, all ML runs write under this single directory (default: per <output_root>/<task>/<bundle>/)",
    )
    parser.add_argument(
        "--summary_json",
        type=str,
        default=None,
        help="Override path for aggregated metrics JSON (default: <output_root>/summary.json)",
    )
    parser.add_argument(
        "--task",
        type=str,
        nargs="+",
        default=["all"],
        choices=["all", "cellfate", "division_time", "timeseries"],
        help="Which tasks to generate data for and train",
    )
    parser.add_argument("--skip_generate", action="store_true", help="Skip dataset generation; only train ML")
    parser.add_argument("--seed_start", type=int, default=42)
    parser.add_argument("--n_seeds", type=int, default=5)
    parser.add_argument("--input_length", type=int, default=5)
    parser.add_argument("--output_length", type=int, default=5, help="Timeseries output length only")
    parser.add_argument(
        "--timeseries_model",
        type=str,
        default="single",
        choices=["single", "separate"],
        help="Passed to run_timeseries_no_embeddings",
    )
    parser.add_argument(
        "--predictors",
        type=str,
        nargs="+",
        default=["linear", "mlp_small"],
        choices=["linear", "mlp_small", "xgboost"],
        help="Predictor(s) to run (default: linear mlp_small, as in the paper; xgboost is optional and unused).",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="CUDA_VISIBLE_DEVICES selector (XGBoost / consistency with other scripts)",
    )
    args = parser.parse_args()

    gpu = str(args.gpu).strip() or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    print(f"Using GPU selector '{gpu}' (CUDA_VISIBLE_DEVICES={gpu})")

    from run_ml_baseline_no_embeddings import (
        build_and_save_summary,
        run_cellfate_no_embeddings,
        run_division_time_no_embeddings,
        run_timeseries_no_embeddings,
        _resolve_predictor_types,
    )

    predictors = _resolve_predictor_types(args.predictors)
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    tasks = ["cellfate", "division_time", "timeseries"] if "all" in args.task else args.task

    output_root = os.path.abspath(os.path.join(_SCRIPT_DIR, args.output_root))
    os.makedirs(output_root, exist_ok=True)

    if args.datasets_root:
        datasets_root = args.datasets_root
        if not os.path.isabs(datasets_root):
            datasets_root = os.path.abspath(os.path.join(_SCRIPT_DIR, datasets_root))
    else:
        datasets_root = output_root

    use_global_ml_dir = bool(args.ml_output_dir)
    if use_global_ml_dir:
        ml_output_dir_global = args.ml_output_dir
        if not os.path.isabs(ml_output_dir_global):
            ml_output_dir_global = os.path.abspath(os.path.join(_SCRIPT_DIR, ml_output_dir_global))
        os.makedirs(ml_output_dir_global, exist_ok=True)
    else:
        ml_output_dir_global = None

    os.makedirs(datasets_root, exist_ok=True)
    print(f"Output root: {output_root}")
    print(f"  datasets: {datasets_root}")
    if use_global_ml_dir:
        print(f"  ML runs (single dir): {ml_output_dir_global}")
    else:
        print(f"  ML runs: <datasets_root>/<task>/<bundle>/{ABLATION_ML_SUBDIR}/")

    if args.summary_json:
        summary_path = args.summary_json
        if not os.path.isabs(summary_path):
            summary_path = os.path.abspath(os.path.join(_SCRIPT_DIR, summary_path))
    else:
        summary_path = os.path.join(output_root, "summary.json")

    if not args.skip_generate:
        if "cellfate" in tasks:
            print("\n=== Generating cellfate ablation datasets ===")
            _generate_cellfate(args.data_folder, datasets_root, seeds, args.input_length)
        if "division_time" in tasks:
            print("\n=== Generating division_time ablation datasets ===")
            _generate_division_time(args.data_folder, datasets_root, seeds, args.input_length)
        if "timeseries" in tasks:
            print("\n=== Generating timeseries ablation datasets ===")
            _generate_timeseries(
                args.data_folder, datasets_root, seeds, args.input_length, args.output_length
            )
    else:
        print("Skipping dataset generation (--skip_generate).")

    cellfate_results: Dict[str, Dict[str, List[Dict]]] = {}
    division_results: Dict[str, Dict[str, List[Dict]]] = {}
    timeseries_results: Dict[str, Dict[str, List[Dict]]] = {}

    def _ml_out(task: str, bundle_name: str) -> str:
        if use_global_ml_dir:
            return ml_output_dir_global  # type: ignore[return-value]
        os.makedirs(_bundle_ml_output_dir(datasets_root, task, bundle_name), exist_ok=True)
        return _bundle_ml_output_dir(datasets_root, task, bundle_name)

    if "cellfate" in tasks:
        print("\n=== ML (no embeddings): cellfate ablations ===")
        for bundle_name, _, desc in ABLATION_BUNDLES:
            data_path = os.path.join(datasets_root, "cellfate", bundle_name, "datasets")
            task_prefix = f"cellfate_{bundle_name}"
            ml_out = _ml_out("cellfate", bundle_name)
            print(f"  {task_prefix} ({desc}) <- {data_path}  |  ML out: {os.path.join(ml_out, ABLATION_ML_SUBDIR)}")
            res = run_cellfate_no_embeddings(
                data_path,
                ml_out,
                seeds,
                predictors,
                task=task_prefix,
                output_task_subdir=ABLATION_ML_SUBDIR,
            )
            cellfate_results[bundle_name] = res
            build_and_save_summary(
                task_prefix,
                f"CELLFATE {bundle_name.upper().replace('_', ' ')}",
                res,
                ml_out,
                task_type="classification",
                output_task_subdir=ABLATION_ML_SUBDIR,
            )

    if "division_time" in tasks:
        print("\n=== ML (no embeddings): division_time ablations ===")
        for bundle_name, _, desc in ABLATION_BUNDLES:
            data_path = os.path.join(datasets_root, "division_time", bundle_name, "datasets")
            task_prefix = f"division_time_{bundle_name}"
            ml_out = _ml_out("division_time", bundle_name)
            print(f"  {task_prefix} ({desc}) <- {data_path}  |  ML out: {os.path.join(ml_out, ABLATION_ML_SUBDIR)}")
            res = run_division_time_no_embeddings(
                data_path,
                ml_out,
                seeds,
                predictors,
                task=task_prefix,
                output_task_subdir=ABLATION_ML_SUBDIR,
            )
            division_results[bundle_name] = res
            build_and_save_summary(
                task_prefix,
                f"DIVISION_TIME {bundle_name.upper().replace('_', ' ')}",
                res,
                ml_out,
                task_type="regression",
                output_task_subdir=ABLATION_ML_SUBDIR,
            )

    if "timeseries" in tasks:
        print("\n=== ML (no embeddings): timeseries ablations ===")
        for bundle_name, _, desc in ABLATION_BUNDLES:
            data_path = os.path.join(datasets_root, "timeseries", bundle_name, "datasets")
            task_prefix = f"timeseries_{bundle_name}"
            ml_out = _ml_out("timeseries", bundle_name)
            print(f"  {task_prefix} ({desc}) <- {data_path}  |  ML out: {os.path.join(ml_out, ABLATION_ML_SUBDIR)}")
            res = run_timeseries_no_embeddings(
                data_path,
                ml_out,
                seeds,
                predictors,
                timeseries_model=args.timeseries_model,
                task=task_prefix,
                output_task_subdir=ABLATION_ML_SUBDIR,
            )
            timeseries_results[bundle_name] = res
            build_and_save_summary(
                task_prefix,
                f"TIMESERIES {bundle_name.upper().replace('_', ' ')}",
                res,
                ml_out,
                task_type="regression",
                output_task_subdir=ABLATION_ML_SUBDIR,
            )

    summary_obj = _build_ml_ablation_summary(
        seeds,
        predictors,
        output_root,
        datasets_root,
        tasks,
        cellfate_results,
        division_results,
        timeseries_results,
    )
    if use_global_ml_dir:
        summary_obj["ml_output_dir"] = ml_output_dir_global
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, indent=2)
    print(f"\nWrote aggregated summary: {summary_path}")
    print("Done.")


if __name__ == "__main__":
    main()
