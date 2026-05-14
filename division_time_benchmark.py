#!/usr/bin/env python3
"""
Purpose:
    Compare lineage-based division-time baselines (two analytical lineage formulas and optional pooled
    embedding heads fit inside lineage strata) against ``division_time_allgenes`` embedding predictions
    read from prior ``baseline_embeddings.py`` outputs.

Input:
    - CLI: comma ``--seeds``; ``--datasets-path`` default ``data/datasets``; ``--predictors`` (comma-separated,
      sklearn types used inside baseline_embeddings-style heads); ``--pooling``; optional ``--embeddings-load-dir``
      or default ``baseline_results/embeddings/<pooling>``; ``--baseline-results-dir`` for predictor JSONs;
    flags ``--include-lineage-embedding`` / ``--include-lineage-label-embedding``; paths ``--output-json``,
      ``--output-csv``, ``--lineage-metrics-csv``, ``--output-png`` defaulting under ``benchmark_experiments/division_time_benchmark/``;
      ``--plot-only`` / ``--skip-plots`` / ``--input-json`` for figure regeneration.

Output:
    - JSON metrics plus CSV predictions and lineage-fit metrics at the configured paths; optional PNG comparison plot.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


TASK = "division_time_allgenes"
BENCHMARK_DIR = "benchmark_experiments"
BENCHMARK_RESULTS_DIR = os.path.join(BENCHMARK_DIR, "division_time_benchmark")
DEFAULT_OUTPUT_JSON = os.path.join(BENCHMARK_RESULTS_DIR, "division_time_comparison.json")
DEFAULT_OUTPUT_CSV = os.path.join(BENCHMARK_RESULTS_DIR, "division_time_predictions.csv")
DEFAULT_LINEAGE_METRICS_CSV = os.path.join(BENCHMARK_RESULTS_DIR, "division_time_lineage_metrics.csv")
DEFAULT_OUTPUT_PNG = os.path.join(BENCHMARK_RESULTS_DIR, "division_time_comparison.png")

DEFAULT_PREDICTORS: Tuple[str, ...] = ("mlp_small",)
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_BASELINE_RESULTS_DIR = "baseline_results"


@dataclass
class SnapshotFeatures:
    volume: float
    age: float


@dataclass
class FormulaFit:
    lineage_group: str
    a: float
    b: float
    n: int
    rmse_train: float
    mae_train: float
    r2_train: float
    fallback_group: Optional[str] = None


@dataclass
class InverseVolumeFit:
    lineage_group: str
    tau_m: float
    alpha: float
    n: int
    rmse_train: float
    mae_train: float
    r2_train: float
    fallback_group: Optional[str] = None


def _abs_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(_SCRIPT_DIR, path)


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_seeds(seed_text: str) -> List[int]:
    seeds: List[int] = []
    for part in str(seed_text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s.strip())
            end = int(end_s.strip())
            step = 1 if end >= start else -1
            seeds.extend(range(start, end + step, step))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def _parse_last_snapshot(input_text: str) -> SnapshotFeatures:
    """Extract volume and age from the final ``Time_*`` block in a dataset input."""
    blocks = [b.strip() for b in re.split(r"\s*\|\s*", input_text or "") if b.strip()]
    if not blocks:
        raise ValueError("input has no Time blocks")
    last = blocks[-1]
    vol_match = re.search(r"\bvolume=([-+0-9.eE]+)", last)
    age_match = re.search(r"\bage=([-+0-9.eE]+)", last)
    if vol_match is None or age_match is None:
        raise ValueError(f"could not parse volume/age from final block: {last[:120]}")
    return SnapshotFeatures(volume=float(vol_match.group(1)), age=float(age_match.group(1)))


def lineage_group_for_cell(cell_name: str) -> str:
    """Group cells by founder lineage, matching the paper-style pooled fits."""
    cell = (cell_name or "").strip()
    if cell.startswith("AB") or cell.startswith("A") or cell.startswith("B"):
        return "AB"
    if cell == "EMS" or cell.startswith("MS"):
        return "MS"
    if cell.startswith("E"):
        return "E"
    if cell.startswith("C"):
        return "C"
    if cell.startswith("D"):
        return "D"
    if cell.startswith("P") or cell.startswith("Z"):
        return "P"
    return "other"


def _load_data_for_task(task: str, seed: int, datasets_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_path = os.path.join(datasets_path, "train", f"{task}_train_seed{seed}.jsonl")
    test_path = os.path.join(datasets_path, "test", f"{task}_test_seed{seed}.jsonl")

    def read_jsonl(path: str) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    return read_jsonl(train_path), read_jsonl(test_path)


def _valid_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for original_index, item in enumerate(records):
        y = _safe_float(item.get("output"))
        if not np.isfinite(y) or y < 0:
            continue
        snap = _parse_last_snapshot(str(item.get("input", "")))
        group = lineage_group_for_cell(str(item.get("cell", "")))
        out.append(
            {
                **item,
                "original_index": original_index,
                "target_duration": float(y),
                "last_volume": snap.volume,
                "last_age": snap.age,
                "total_cycle_time": float(y) + snap.age,
                "lineage_group": group,
            }
        )
    return out


def _fit_power_law(group: str, records: Sequence[Dict[str, Any]]) -> FormulaFit:
    x = np.asarray([r["last_volume"] for r in records], dtype=np.float64)
    y = np.asarray([r["total_cycle_time"] for r in records], dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        raise ValueError(f"Need at least two valid samples to fit group {group}; got {x.size}")

    # log(y) = log(a) + b * log(V), equivalent to the double-log paper fit.
    b, log_a = np.polyfit(np.log(x), np.log(y), deg=1)
    a = float(math.exp(log_a))
    pred = a * np.power(x, b)
    err = pred - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return FormulaFit(
        lineage_group=group,
        a=a,
        b=float(b),
        n=int(x.size),
        rmse_train=float(np.sqrt(np.mean(err ** 2))),
        mae_train=float(np.mean(np.abs(err))),
        r2_train=r2,
    )


def fit_article_formula(
    train_records: Sequence[Dict[str, Any]],
    min_group_samples: int = 2,
) -> Dict[str, FormulaFit]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in train_records:
        grouped.setdefault(record["lineage_group"], []).append(record)

    global_fit = _fit_power_law("global", train_records)
    fits: Dict[str, FormulaFit] = {"global": global_fit}
    for group in ("AB", "E", "MS", "C", "D", "P", "other"):
        records = grouped.get(group, [])
        if len(records) >= min_group_samples:
            fits[group] = _fit_power_law(group, records)
        elif records:
            fallback = FormulaFit(**global_fit.__dict__)
            fallback.lineage_group = group
            fallback.fallback_group = "global"
            fits[group] = fallback
    return fits


def _fit_inverse_volume(group: str, records: Sequence[Dict[str, Any]]) -> InverseVolumeFit:
    x = np.asarray([r["last_volume"] for r in records], dtype=np.float64)
    y = np.asarray([r["total_cycle_time"] for r in records], dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        raise ValueError(f"Need at least two valid samples to fit group {group}; got {x.size}")

    inv_v = 1.0 / x
    alpha, tau_m = np.polyfit(inv_v, y, deg=1)
    pred = tau_m + alpha * inv_v
    err = pred - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return InverseVolumeFit(
        lineage_group=group,
        tau_m=float(tau_m),
        alpha=float(alpha),
        n=int(x.size),
        rmse_train=float(np.sqrt(np.mean(err ** 2))),
        mae_train=float(np.mean(np.abs(err))),
        r2_train=r2,
    )


def fit_njp_formula(
    train_records: Sequence[Dict[str, Any]],
    min_group_samples: int = 2,
) -> Dict[str, InverseVolumeFit]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in train_records:
        grouped.setdefault(record["lineage_group"], []).append(record)

    global_fit = _fit_inverse_volume("global", train_records)
    fits: Dict[str, InverseVolumeFit] = {"global": global_fit}
    for group in ("AB", "E", "MS", "C", "D", "P", "other"):
        records = grouped.get(group, [])
        if len(records) >= min_group_samples:
            fits[group] = _fit_inverse_volume(group, records)
        elif records:
            fallback = InverseVolumeFit(**global_fit.__dict__)
            fallback.lineage_group = group
            fallback.fallback_group = "global"
            fits[group] = fallback
    return fits


def predict_power_law_duration(record: Dict[str, Any], fits: Dict[str, FormulaFit]) -> float:
    fit = fits.get(record["lineage_group"], fits["global"])
    total = fit.a * math.pow(float(record["last_volume"]), fit.b)
    return float(max(total - float(record["last_age"]), 0.0))


def predict_njp_duration(record: Dict[str, Any], fits: Dict[str, InverseVolumeFit]) -> float:
    fit = fits.get(record["lineage_group"], fits["global"])
    total = fit.tau_m + fit.alpha / float(record["last_volume"])
    return float(max(total - float(record["last_age"]), 0.0))


def _clip_division_predictions(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.clip(np.round(np.maximum(arr, 0.0)), 0.0, 100.0)


def _load_baseline_pooled_predictions(
    pred_type: str,
    seed: int,
    baseline_results_dir: str,
) -> np.ndarray:
    path = os.path.join(
        baseline_results_dir,
        TASK,
        f"{pred_type}_{TASK}_seed{seed}_test.json",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing baseline pooled prediction file: {path}. "
            "Run baseline_embeddings.py first, or pass --baseline-results-dir."
        )
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)
    preds = [
        _safe_float(row.get("pred_output"))
        for row in blob.get("predictions", [])
    ]
    return _clip_division_predictions(preds)


def _load_saved_embedding_arrays(embeddings_load_dir: str, seed: int) -> Dict[str, Any]:
    expected_path = os.path.join(
        embeddings_load_dir,
        f"{TASK}_seed{seed}_embeddings.npz",
    )
    if not os.path.isfile(expected_path):
        raise FileNotFoundError(
            "Saved embeddings are required for this benchmark. "
            f"Expected: {expected_path}. "
            "Create them with baseline_embeddings.py, or pass the directory with "
            "--embeddings-load-dir."
        )
    print(f"Loading saved embeddings from {expected_path}", flush=True)
    with np.load(expected_path, allow_pickle=True) as data:
        return {
            "train_embeddings": np.asarray(data["train_embeddings"]),
            "test_embeddings": np.asarray(data["test_embeddings"]),
        }


def _fit_embedding_regressor(
    train_x: np.ndarray,
    train_y: np.ndarray,
    pred_type: str,
    seed: int,
) -> Dict[str, Any]:
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(train_x)
    y_scaler = StandardScaler()
    y_train = y_scaler.fit_transform(train_y.reshape(-1, 1)).ravel()

    if pred_type == "linear":
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=1.0, random_state=seed)
    elif pred_type == "mlp_small":
        model = MLPRegressor(
            hidden_layer_sizes=(64,),
            max_iter=500,
            random_state=seed,
            early_stopping=True,
        )
    else:
        raise ValueError(
            f"Unsupported predictor for lineage-specific saved-embedding benchmark: {pred_type}. "
            "Use linear or mlp_small."
        )
    model.fit(x_train, y_train)
    return {"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler}


def _predict_embedding_regressor(fit: Dict[str, Any], x: np.ndarray) -> np.ndarray:
    pred_scaled = fit["model"].predict(fit["x_scaler"].transform(x))
    pred = fit["y_scaler"].inverse_transform(np.asarray(pred_scaled).reshape(-1, 1)).ravel()
    return _clip_division_predictions(pred)


def _append_lineage_one_hot(x: np.ndarray, records: Sequence[Dict[str, Any]]) -> np.ndarray:
    lineages = ("AB", "MS", "E", "C", "D", "P")
    lineage_to_idx = {lineage: i for i, lineage in enumerate(lineages)}
    one_hot = np.zeros((len(records), len(lineages)), dtype=np.float32)
    for i, record in enumerate(records):
        idx = lineage_to_idx.get(str(record.get("lineage_group", "")))
        if idx is not None:
            one_hot[i, idx] = 1.0
    return np.concatenate([x.astype(np.float32), one_hot], axis=1)


def run_embedding_predictors(
    predictors: Sequence[str],
    seed: int,
    embeddings_load_dir: str,
    baseline_results_dir: str,
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    include_lineage_embedding: bool,
    include_lineage_label_embedding: bool,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    train_x = test_x = train_y = None
    if include_lineage_embedding or include_lineage_label_embedding:
        arrays = _load_saved_embedding_arrays(embeddings_load_dir, seed)
        train_embeddings = arrays["train_embeddings"]
        test_embeddings = arrays["test_embeddings"]
        train_indices = np.asarray([int(r["original_index"]) for r in train_records], dtype=int)
        test_indices = np.asarray([int(r["original_index"]) for r in test_records], dtype=int)
        train_x = train_embeddings[train_indices]
        test_x = test_embeddings[test_indices]
        train_y = np.asarray([float(r["target_duration"]) for r in train_records], dtype=np.float64)

    for pred_type in predictors:
        pooled_pred = _load_baseline_pooled_predictions(pred_type, seed, baseline_results_dir)
        if len(pooled_pred) != len(test_records):
            raise RuntimeError(
                f"Baseline pooled predictions for {pred_type} seed {seed} have {len(pooled_pred)} rows; "
                f"expected {len(test_records)} valid test rows."
            )
        out[f"embedding_{pred_type}"] = {"test_pred": pooled_pred.tolist()}

        if include_lineage_label_embedding:
            print(f"Training embedding_{pred_type}_lineage_label (seed={seed})", flush=True)
            assert train_x is not None and test_x is not None and train_y is not None
            train_x_lineage = _append_lineage_one_hot(train_x, train_records)
            test_x_lineage = _append_lineage_one_hot(test_x, test_records)
            lineage_fit = _fit_embedding_regressor(
                train_x_lineage,
                train_y,
                pred_type=pred_type,
                seed=seed,
            )
            lineage_pred = _predict_embedding_regressor(lineage_fit, test_x_lineage)
            out[f"embedding_{pred_type}_lineage_label"] = {"test_pred": lineage_pred.tolist()}

        if not include_lineage_embedding:
            continue

        assert train_x is not None and test_x is not None and train_y is not None
        group_pred = np.full(len(test_records), np.nan, dtype=np.float64)
        for group in ("AB", "MS", "E", "C", "D", "P"):
            group_train_pos = [i for i, r in enumerate(train_records) if r["lineage_group"] == group]
            group_test_pos = [i for i, r in enumerate(test_records) if r["lineage_group"] == group]
            if not group_test_pos:
                continue
            print(
                f"Training embedding_{pred_type}_by_lineage for {group} "
                f"(seed={seed}, train={len(group_train_pos)}, test={len(group_test_pos)})",
                flush=True,
            )
            if len(group_train_pos) < 2:
                group_pred[np.asarray(group_test_pos, dtype=int)] = pooled_pred[
                    np.asarray(group_test_pos, dtype=int)
                ]
                continue
            gx_train = train_x[np.asarray(group_train_pos, dtype=int)]
            gy_train = train_y[np.asarray(group_train_pos, dtype=int)]
            gx_test = test_x[np.asarray(group_test_pos, dtype=int)]
            fit = _fit_embedding_regressor(
                gx_train,
                gy_train,
                pred_type=pred_type,
                seed=seed,
            )
            group_pred[np.asarray(group_test_pos, dtype=int)] = _predict_embedding_regressor(fit, gx_test)
        out[f"embedding_{pred_type}_by_lineage"] = {"test_pred": group_pred.tolist()}
    return out


def _metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    if yt.size == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "corr": float("nan")}
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    corr = float(np.corrcoef(yt, yp)[0, 1]) if yt.size > 1 and np.std(yt) > 0 and np.std(yp) > 0 else float("nan")
    return {
        "n": int(yt.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "corr": corr,
    }


def _summary_by_group(rows: Sequence[Dict[str, Any]], method_key: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    groups = sorted({str(row["lineage_group"]) for row in rows})
    for group in groups:
        subset = [row for row in rows if row["lineage_group"] == group]
        out[group] = _metrics(
            [row["target_duration"] for row in subset],
            [row[method_key] for row in subset],
        )
    return out


def _macro_average_lineage_metrics(
    summary_by_lineage: Dict[str, Dict[str, Dict[str, float]]],
) -> Dict[str, Dict[str, float]]:
    lineages = ("AB", "MS", "E", "C", "D", "P")
    out: Dict[str, Dict[str, float]] = {}
    for method, by_lineage in summary_by_lineage.items():
        method_out: Dict[str, float] = {}
        for metric in ("mae", "rmse", "r2", "corr"):
            vals = np.asarray(
                [by_lineage.get(group, {}).get(metric, float("nan")) for group in lineages],
                dtype=np.float64,
            )
            vals = vals[np.isfinite(vals)]
            method_out[metric] = float(np.mean(vals)) if vals.size else float("nan")
        method_out["n"] = int(
            sum(int(by_lineage.get(group, {}).get("n", 0) or 0) for group in lineages)
        )
        out[method] = method_out
    return out


def _write_csv(rows: Sequence[Dict[str, Any]], output_csv: str, prediction_keys: Sequence[str]) -> None:
    fieldnames = [
        "seed",
        "split",
        "sample",
        "cell",
        "lineage_group",
        "last_volume",
        "last_age",
        "target_duration",
        "frontiers_power_law_pred",
        "njp_inverse_volume_pred",
    ] + list(prediction_keys)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _write_lineage_metrics_csv(results: Dict[str, Any], output_csv: str) -> None:
    summary = results.get("summary", {}).get("by_lineage", {})
    methods, _, labels = _method_specs(results)
    label_by_method = dict(zip(methods, labels))
    lineages = ["AB", "MS", "E", "C", "D", "P"]
    fieldnames = ["method", "method_label", "lineage", "n", "rmse", "mae", "r2", "corr"]
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method in methods:
            by_lineage = summary.get(method, {})
            for lineage in lineages:
                metrics = by_lineage.get(lineage, {})
                writer.writerow(
                    {
                        "method": method,
                        "method_label": label_by_method.get(method, method),
                        "lineage": lineage,
                        "n": metrics.get("n", ""),
                        "rmse": metrics.get("rmse", ""),
                        "mae": metrics.get("mae", ""),
                        "r2": metrics.get("r2", ""),
                        "corr": metrics.get("corr", ""),
                    }
                )


def _method_specs(results: Dict[str, Any]) -> Tuple[List[str], List[str], List[str]]:
    formula_methods = ["frontiers_power_law", "njp_inverse_volume"]
    formula_keys = ["frontiers_power_law_pred", "njp_inverse_volume_pred"]
    formula_labels = ["Frontiers power law", "NJP inverse volume"]
    methods = formula_methods + list(results.get("embedding_predictors", []))
    method_keys = formula_keys + [f"{name}_pred" for name in results.get("embedding_predictors", [])]
    label_map = {
        "embedding_mlp_small": "Embedding + MLP",
        "embedding_mlp_small_lineage_label": "Embedding + MLP + lineage label",
        "embedding_mlp_small_by_lineage": "Embedding + MLP by lineage",
        "embedding_linear": "Embedding + linear",
        "embedding_linear_lineage_label": "Embedding + linear + lineage label",
        "embedding_linear_by_lineage": "Embedding + linear by lineage",
    }
    labels = formula_labels + [
        label_map.get(name, name.replace("embedding_", "Embedding + ").replace("_", " "))
        for name in results.get("embedding_predictors", [])
    ]
    return methods, method_keys, labels


def _global_formula_text(results: Dict[str, Any]) -> str:
    """Compact annotation: global fit mean across seeds; predictions use lineage-specific fits."""
    per_seed = results.get("per_seed", {})
    if not isinstance(per_seed, dict) or not per_seed:
        fits = results.get("formula_fits", {})
        power = ((fits.get("frontiers_power_law") or {}).get("global") or {})
        inv = ((fits.get("njp_inverse_volume") or {}).get("global") or {})
        if power and inv:
            return (
                "Global fits shown; predictions use lineage-specific fits\n"
                f"Frontiers: T = {power.get('a', float('nan')):.3g} * V^{power.get('b', float('nan')):.3g}\n"
                f"NJP: T = {inv.get('tau_m', float('nan')):.3g} + {inv.get('alpha', float('nan')):.3g} / V"
            )
        return "Predictions use lineage-specific fitted formulas"

    power_a: List[float] = []
    power_b: List[float] = []
    inv_tau: List[float] = []
    inv_alpha: List[float] = []
    for seed_blob in per_seed.values():
        fits = seed_blob.get("formula_fits", {}) if isinstance(seed_blob, dict) else {}
        power = ((fits.get("frontiers_power_law") or {}).get("global") or {})
        inv = ((fits.get("njp_inverse_volume") or {}).get("global") or {})
        if power:
            power_a.append(float(power.get("a", float("nan"))))
            power_b.append(float(power.get("b", float("nan"))))
        if inv:
            inv_tau.append(float(inv.get("tau_m", float("nan"))))
            inv_alpha.append(float(inv.get("alpha", float("nan"))))

    def mean(vals: Sequence[float]) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.mean(arr)) if arr.size else float("nan")

    return (
        "Global mean fits across seeds shown; predictions use lineage-specific fits\n"
        f"Frontiers: T = {mean(power_a):.3g} * V^{mean(power_b):.3g}\n"
        f"NJP: T = {mean(inv_tau):.3g} + {mean(inv_alpha):.3g} / V"
    )


def _formula_text_by_method(results: Dict[str, Any]) -> Dict[str, str]:
    """Readable lineage-specific fit annotation for each formula method."""
    lineages = ("AB", "MS", "E", "C", "D", "P")
    per_seed = results.get("per_seed", {})
    if not isinstance(per_seed, dict) or not per_seed:
        fits = results.get("formula_fits", {})
        power_fits = fits.get("frontiers_power_law") or {}
        inv_fits = fits.get("njp_inverse_volume") or {}
        return {
            "frontiers_power_law": "\n".join(
                f"{g}: T={power_fits[g].get('a', float('nan')):.3g}*V^{power_fits[g].get('b', float('nan')):.3g}"
                for g in lineages
                if g in power_fits
            ),
            "njp_inverse_volume": "\n".join(
                f"{g}: T={inv_fits[g].get('tau_m', float('nan')):.3g}+{inv_fits[g].get('alpha', float('nan')):.3g}/V"
                for g in lineages
                if g in inv_fits
            ),
        }

    power_a: Dict[str, List[float]] = {g: [] for g in lineages}
    power_b: Dict[str, List[float]] = {g: [] for g in lineages}
    inv_tau: Dict[str, List[float]] = {g: [] for g in lineages}
    inv_alpha: Dict[str, List[float]] = {g: [] for g in lineages}
    for seed_blob in per_seed.values():
        fits = seed_blob.get("formula_fits", {}) if isinstance(seed_blob, dict) else {}
        power_fits = fits.get("frontiers_power_law") or {}
        inv_fits = fits.get("njp_inverse_volume") or {}
        for group in lineages:
            power = power_fits.get(group) or {}
            inv = inv_fits.get(group) or {}
            if power:
                power_a[group].append(float(power.get("a", float("nan"))))
                power_b[group].append(float(power.get("b", float("nan"))))
            if inv:
                inv_tau[group].append(float(inv.get("tau_m", float("nan"))))
                inv_alpha[group].append(float(inv.get("alpha", float("nan"))))

    def mean(vals: Sequence[float]) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        return float(np.mean(arr)) if arr.size else float("nan")

    return {
        "frontiers_power_law": "\n".join(
            f"{g}: T={mean(power_a[g]):.3g}*V^{mean(power_b[g]):.3g}" for g in lineages
        ),
        "njp_inverse_volume": "\n".join(
            f"{g}: T={mean(inv_tau[g]):.3g}+{mean(inv_alpha[g]):.3g}/V" for g in lineages
        ),
    }


def plot_results(results: Dict[str, Any], output_png: str) -> List[str]:
    import matplotlib.pyplot as plt

    try:
        from plot_style import DIV_TS_SQUARE_PANEL_IN, PLOT_FONT_SIZE, apply_plot_style

        apply_plot_style()
    except Exception:
        DIV_TS_SQUARE_PANEL_IN = 8.0
        PLOT_FONT_SIZE = 24

    rows = results.get("test_predictions", [])
    if not rows:
        raise ValueError("No test predictions available to plot.")
    methods, method_keys, labels = _method_specs(results)
    plot_specs = [
        (method, key, label)
        for method, key, label in zip(methods, method_keys, labels)
        if method != "embedding_mlp_small_by_lineage"
    ]
    methods, method_keys, labels = [list(values) for values in zip(*plot_specs)]

    n_methods = len(methods)
    x = np.arange(n_methods)

    base, ext = os.path.splitext(output_png)
    ext = ext or ".png"
    bar_png = f"{base}_bar{ext}"
    macro_bar_png = f"{base}_macro_bar{ext}"
    scatter_png = f"{base}_scatter{ext}"
    lineage_png = f"{base}_by_lineage{ext}"
    written: List[str] = []

    def draw_error_bar(metric_summary: Dict[str, Dict[str, float]], path: str) -> None:
        mae = [metric_summary.get(method, {}).get("mae", float("nan")) for method in methods]
        bar_w = max(16.0, 4.2 * n_methods + 4.0)
        bar_h = 10.0
        fig_bar, ax_bar = plt.subplots(1, 1, figsize=(bar_w, bar_h))
        bars_mae = ax_bar.bar(x, mae, width=0.5, label="MAE")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, rotation=18, ha="right")
        ax_bar.set_ylabel("MAE (timepoints)")
        ax_bar.grid(True, axis="y", alpha=0.3)
        ymax = np.nanmax(np.asarray(mae, dtype=np.float64))
        if np.isfinite(ymax):
            ax_bar.set_ylim(0.0, ymax * 1.22)
        for bar in bars_mae:
            height = float(bar.get_height())
            if not np.isfinite(height):
                continue
            ax_bar.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=max(PLOT_FONT_SIZE - 6, 10),
            )
        fig_bar.tight_layout()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig_bar.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig_bar)

    draw_error_bar(results.get("summary", {}).get("overall", {}), bar_png)
    written.append(bar_png)
    draw_error_bar(results.get("summary", {}).get("lineage_macro_average", {}), macro_bar_png)
    written.append(macro_bar_png)

    y_true = np.asarray([row["target_duration"] for row in rows], dtype=np.float64)
    panel = float(DIV_TS_SQUARE_PANEL_IN)
    fig_scatter, axes = plt.subplots(
        1,
        n_methods,
        figsize=(panel * n_methods, panel + 2.4),
        sharex=True,
        sharey=True,
    )
    if n_methods == 1:
        axes = [axes]

    all_pred = [np.asarray([row[key] for row in rows], dtype=np.float64) for key in method_keys]
    finite_values = [y_true[np.isfinite(y_true)]]
    finite_values.extend(arr[np.isfinite(arr)] for arr in all_pred)
    finite_concat = np.concatenate([arr for arr in finite_values if arr.size])
    hi = float(np.nanmax(finite_concat))
    lo = 0.0
    pad = max(hi * 0.05, 0.5)
    hi += pad

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]
    formula_text_by_method = _formula_text_by_method(results)
    overall_metrics = results.get("summary", {}).get("overall", {})
    for i, (ax, key, label) in enumerate(zip(axes, method_keys, labels)):
        y_pred = np.asarray([row[key] for row in rows], dtype=np.float64)
        ax.scatter(y_true, y_pred, s=10, alpha=0.25, color=colors[i % len(colors)], edgecolors="none")
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.5, linestyle="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Time to cell division in reality")
        if i == 0:
            ax.set_ylabel("Time to cell division in prediction")
        goodness = overall_metrics.get(methods[i], {}).get("r2", float("nan"))
        annotation_lines = [label, f"Goodness of fit (R2) = {goodness:.3f}"]
        if methods[i] in formula_text_by_method:
            annotation_lines.append("Lineage fits (mean)")
            annotation_lines.append(formula_text_by_method[methods[i]])
        ax.text(
            0.04,
            0.96,
            "\n".join(annotation_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=max(PLOT_FONT_SIZE - 12, 10),
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    fig_scatter.tight_layout(rect=(0.0, 0.08, 1.0, 1.0), w_pad=2.2)
    os.makedirs(os.path.dirname(scatter_png) or ".", exist_ok=True)
    fig_scatter.savefig(scatter_png, dpi=200, bbox_inches="tight")
    plt.close(fig_scatter)
    written.append(scatter_png)

    lineages = ["AB", "MS", "E", "C", "D", "P"]
    by_lineage = results.get("summary", {}).get("by_lineage", {})
    rmse_matrix = np.asarray(
        [
            [by_lineage.get(method, {}).get(lineage, {}).get("rmse", float("nan")) for lineage in lineages]
            for method in methods
        ],
        dtype=np.float64,
    )
    mae_matrix = np.asarray(
        [
            [by_lineage.get(method, {}).get(lineage, {}).get("mae", float("nan")) for lineage in lineages]
            for method in methods
        ],
        dtype=np.float64,
    )

    fig_hm, hm_axes = plt.subplots(
        2,
        1,
        figsize=(max(16.0, 2.4 * len(lineages) + 4.0), max(10.0, 2.2 * len(methods) + 5.0)),
        constrained_layout=True,
    )
    matrices = [rmse_matrix, mae_matrix]
    metric_names = ["RMSE (timepoints)", "MAE (timepoints)"]
    vmax = float(np.nanmax(np.concatenate([rmse_matrix.ravel(), mae_matrix.ravel()])))
    for ax, matrix, metric_name in zip(hm_axes, matrices, metric_names):
        # Error heatmap: darker red means larger error (worse performance).
        im = ax.imshow(matrix, cmap="Reds", vmin=0.0, vmax=vmax if np.isfinite(vmax) else None, aspect="auto")
        ax.set_xticks(np.arange(len(lineages)))
        ax.set_xticklabels(lineages)
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_ylabel(metric_name)
        ax.tick_params(axis="x", top=False, bottom=True, labeltop=False, labelbottom=True)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if not np.isfinite(value):
                    text = "NA"
                else:
                    text = f"{value:.2f}"
                ax.text(j, i, text, ha="center", va="center", color="black", fontsize=max(PLOT_FONT_SIZE - 8, 10))
        cbar = fig_hm.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cbar.ax.set_ylabel("Timepoints", rotation=270, labelpad=22)
    hm_axes[-1].set_xlabel("Lineage group")
    os.makedirs(os.path.dirname(lineage_png) or ".", exist_ok=True)
    fig_hm.savefig(lineage_png, dpi=200, bbox_inches="tight")
    plt.close(fig_hm)
    written.append(lineage_png)
    return written


def run_experiment(
    seed: int,
    datasets_path: str,
    predictors: Sequence[str],
    pooling: str,
    embeddings_load_dir: str,
    baseline_results_dir: str,
    include_lineage_embedding: bool,
    include_lineage_label_embedding: bool,
) -> Dict[str, Any]:
    train_data, test_data = _load_data_for_task(TASK, seed=seed, datasets_path=datasets_path)
    train_records = _valid_records(train_data)
    test_records = _valid_records(test_data)
    if not train_records or not test_records:
        raise RuntimeError("No valid division-time records found in train/test split.")

    power_law_fits = fit_article_formula(train_records)
    njp_fits = fit_njp_formula(train_records)
    embedding_results = run_embedding_predictors(
        predictors=predictors,
        seed=seed,
        embeddings_load_dir=embeddings_load_dir,
        baseline_results_dir=baseline_results_dir,
        train_records=train_records,
        test_records=test_records,
        include_lineage_embedding=include_lineage_embedding,
        include_lineage_label_embedding=include_lineage_label_embedding,
    )

    rows: List[Dict[str, Any]] = []
    for record in test_records:
        rows.append(
            {
                "seed": seed,
                "split": "test",
                "sample": record.get("sample"),
                "cell": record.get("cell"),
                "lineage_group": record["lineage_group"],
                "last_volume": record["last_volume"],
                "last_age": record["last_age"],
                "target_duration": record["target_duration"],
                "frontiers_power_law_pred": predict_power_law_duration(record, power_law_fits),
                "njp_inverse_volume_pred": predict_njp_duration(record, njp_fits),
            }
        )

    embedding_names: List[str] = []
    for name, res in embedding_results.items():
        pred = _clip_division_predictions(res.get("test_pred", []))
        if len(pred) != len(rows):
            raise RuntimeError(
                f"Prediction alignment failed for {name}: {len(pred)} predictions for {len(rows)} rows."
            )
        pred_key = f"{name}_pred"
        for row, value in zip(rows, pred):
            row[pred_key] = float(value)
        embedding_names.append(name)

    summary_overall: Dict[str, Dict[str, float]] = {
        "frontiers_power_law": _metrics(
            [r["target_duration"] for r in rows],
            [r["frontiers_power_law_pred"] for r in rows],
        ),
        "njp_inverse_volume": _metrics(
            [r["target_duration"] for r in rows],
            [r["njp_inverse_volume_pred"] for r in rows],
        ),
    }
    summary_by_lineage: Dict[str, Dict[str, Dict[str, float]]] = {
        "frontiers_power_law": _summary_by_group(rows, "frontiers_power_law_pred"),
        "njp_inverse_volume": _summary_by_group(rows, "njp_inverse_volume_pred"),
    }
    for name in embedding_names:
        key = f"{name}_pred"
        summary_overall[name] = _metrics([r["target_duration"] for r in rows], [r[key] for r in rows])
        summary_by_lineage[name] = _summary_by_group(rows, key)

    return {
        "task": TASK,
        "seed": seed,
        "datasets_path": datasets_path,
        "overall_metric_aggregation": "sample_weighted_across_all_test_rows",
        "formulas": {
            "frontiers_power_law": "Duration + Age = a * Volume ** b; predicted Duration = max(a * Volume ** b - Age, 0)",
            "njp_inverse_volume": "Duration + Age = tau_m + alpha / Volume; predicted Duration = max(tau_m + alpha / Volume - Age, 0)",
        },
        "lineage_grouping": {
            "AB": "cell names starting AB/A/B",
            "E": "cell names starting E",
            "MS": "EMS and cell names starting MS",
            "C": "cell names starting C",
            "D": "cell names starting D",
            "P": "cell names starting P or Z",
        },
        "formula_fits": {
            "frontiers_power_law": {k: v.__dict__ for k, v in power_law_fits.items()},
            "njp_inverse_volume": {k: v.__dict__ for k, v in njp_fits.items()},
        },
        "embedding_predictors": embedding_names,
        "n_train_valid": len(train_records),
        "n_test_valid": len(test_records),
        "summary": {
            "overall": summary_overall,
            "by_lineage": summary_by_lineage,
            "lineage_macro_average": _macro_average_lineage_metrics(summary_by_lineage),
        },
        "test_predictions": rows,
    }


def _recompute_summary(rows: Sequence[Dict[str, Any]], embedding_names: Sequence[str]) -> Dict[str, Any]:
    summary_overall: Dict[str, Dict[str, float]] = {
        "frontiers_power_law": _metrics(
            [r["target_duration"] for r in rows],
            [r["frontiers_power_law_pred"] for r in rows],
        ),
        "njp_inverse_volume": _metrics(
            [r["target_duration"] for r in rows],
            [r["njp_inverse_volume_pred"] for r in rows],
        ),
    }
    summary_by_lineage: Dict[str, Dict[str, Dict[str, float]]] = {
        "frontiers_power_law": _summary_by_group(rows, "frontiers_power_law_pred"),
        "njp_inverse_volume": _summary_by_group(rows, "njp_inverse_volume_pred"),
    }
    for name in embedding_names:
        key = f"{name}_pred"
        summary_overall[name] = _metrics([r["target_duration"] for r in rows], [r[key] for r in rows])
        summary_by_lineage[name] = _summary_by_group(rows, key)
    return {
        "overall": summary_overall,
        "by_lineage": summary_by_lineage,
        "lineage_macro_average": _macro_average_lineage_metrics(summary_by_lineage),
    }


def run_seed_range(
    seeds: Sequence[int],
    datasets_path: str,
    predictors: Sequence[str],
    pooling: str,
    embeddings_load_dir: str,
    baseline_results_dir: str,
    include_lineage_embedding: bool,
    include_lineage_label_embedding: bool,
) -> Dict[str, Any]:
    per_seed: Dict[str, Any] = {}
    all_rows: List[Dict[str, Any]] = []
    embedding_names: List[str] = []
    n_train_valid_by_seed: Dict[str, int] = {}
    n_test_valid_by_seed: Dict[str, int] = {}

    for seed in seeds:
        print(f"\nRunning division-time benchmark for seed {seed}", flush=True)
        blob = run_experiment(
            seed=seed,
            datasets_path=datasets_path,
            predictors=predictors,
            pooling=pooling,
            embeddings_load_dir=embeddings_load_dir,
            baseline_results_dir=baseline_results_dir,
            include_lineage_embedding=include_lineage_embedding,
            include_lineage_label_embedding=include_lineage_label_embedding,
        )
        seed_key = str(seed)
        per_seed[seed_key] = {
            "formula_fits": blob["formula_fits"],
            "summary": blob["summary"],
            "n_train_valid": blob["n_train_valid"],
            "n_test_valid": blob["n_test_valid"],
        }
        n_train_valid_by_seed[seed_key] = int(blob["n_train_valid"])
        n_test_valid_by_seed[seed_key] = int(blob["n_test_valid"])
        all_rows.extend(blob["test_predictions"])
        if not embedding_names:
            embedding_names = list(blob.get("embedding_predictors", []))

    return {
        "task": TASK,
        "seeds": list(seeds),
        "datasets_path": datasets_path,
        "overall_metric_aggregation": "sample_weighted_across_all_test_rows",
        "lineage_macro_average_note": "summary.lineage_macro_average is an unweighted mean of AB, MS, E, C, D, and P metrics.",
        "formulas": {
            "frontiers_power_law": "Duration + Age = a * Volume ** b; predicted Duration = max(a * Volume ** b - Age, 0)",
            "njp_inverse_volume": "Duration + Age = tau_m + alpha / Volume; predicted Duration = max(tau_m + alpha / Volume - Age, 0)",
        },
        "lineage_grouping": {
            "AB": "cell names starting AB/A/B",
            "E": "cell names starting E",
            "MS": "EMS and cell names starting MS",
            "C": "cell names starting C",
            "D": "cell names starting D",
            "P": "cell names starting P or Z",
        },
        "embedding_predictors": embedding_names,
        "n_train_valid_by_seed": n_train_valid_by_seed,
        "n_test_valid_by_seed": n_test_valid_by_seed,
        "n_test_valid_total": len(all_rows),
        "summary": _recompute_summary(all_rows, embedding_names),
        "per_seed": per_seed,
        "test_predictions": all_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two lineage division-time formulas with division_time_allgenes embedding predictions."
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated seeds or ranges. Default: 42,43,44,45,46.",
    )
    parser.add_argument("--datasets-path", type=str, default="data/datasets")
    parser.add_argument(
        "--predictors",
        type=str,
        default=",".join(DEFAULT_PREDICTORS),
        help="Comma-separated baseline_embeddings predictor types, e.g. linear,mlp_small,xgboost.",
    )
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "last"])
    parser.add_argument(
        "--embeddings-load-dir",
        type=str,
        default=None,
        help=(
            "Directory containing saved embeddings, e.g. baseline_results/embeddings/mean. "
            "If omitted, defaults to baseline_results/embeddings/<pooling>."
        ),
    )
    parser.add_argument(
        "--baseline-results-dir",
        type=str,
        default=DEFAULT_BASELINE_RESULTS_DIR,
        help="Directory containing baseline_embeddings.py prediction JSON files.",
    )
    parser.add_argument(
        "--include-lineage-embedding",
        action="store_true",
        help=(
            "Also train exact baseline-style sklearn heads separately within each lineage. "
            "This is slow for mlp_small because baseline_embeddings.py was originally pooled."
        ),
    )
    parser.add_argument(
        "--include-lineage-label-embedding",
        action="store_true",
        help="Also train one pooled embedding head with a one-hot lineage label appended to each embedding.",
    )
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-csv", type=str, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--lineage-metrics-csv", type=str, default=DEFAULT_LINEAGE_METRICS_CSV)
    parser.add_argument("--output-png", type=str, default=DEFAULT_OUTPUT_PNG)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--input-json", type=str, default=DEFAULT_OUTPUT_JSON)
    args = parser.parse_args()

    out_png = _abs_path(args.output_png)
    if args.plot_only:
        input_json = _abs_path(args.input_json)
        if not os.path.isfile(input_json):
            raise SystemExit(f"--plot-only: file not found: {input_json}")
        with open(input_json, "r", encoding="utf-8") as f:
            blob = json.load(f)
        lineage_metrics_csv = _abs_path(args.lineage_metrics_csv)
        _write_lineage_metrics_csv(blob, lineage_metrics_csv)
        written = plot_results(blob, out_png)
        print(f"Read {input_json}")
        print(f"Wrote {lineage_metrics_csv}")
        for path in written:
            print(f"Wrote {path}")
        return

    datasets_path = _abs_path(args.datasets_path)
    embeddings_load_dir = (
        _abs_path(args.embeddings_load_dir)
        if args.embeddings_load_dir
        else _abs_path(os.path.join("baseline_results", "embeddings", args.pooling))
    )
    baseline_results_dir = _abs_path(args.baseline_results_dir)
    predictors = [p.strip() for p in args.predictors.split(",") if p.strip()]
    seeds = _parse_seeds(args.seeds)
    blob = run_seed_range(
        seeds=seeds,
        datasets_path=datasets_path,
        predictors=predictors,
        pooling=args.pooling,
        embeddings_load_dir=embeddings_load_dir,
        baseline_results_dir=baseline_results_dir,
        include_lineage_embedding=args.include_lineage_embedding,
        include_lineage_label_embedding=args.include_lineage_label_embedding,
    )

    out_json = _abs_path(args.output_json)
    out_csv = _abs_path(args.output_csv)
    lineage_metrics_csv = _abs_path(args.lineage_metrics_csv)
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=2)
    _write_csv(
        blob["test_predictions"],
        out_csv,
        [f"{name}_pred" for name in blob.get("embedding_predictors", [])],
    )
    _write_lineage_metrics_csv(blob, lineage_metrics_csv)
    written = [] if args.skip_plots else plot_results(blob, out_png)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_csv}")
    print(f"Wrote {lineage_metrics_csv}")
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
