#!/usr/bin/env python3
"""
Purpose:
    Rolling-window Pearson diagnostics comparing embedding-driven forecasts vs curated lineage references on alive-cell trajectories serialized as JSON.

Input:
    - CLI ``--gpu`` (ignored when plotting only), ``--raw-json`` default ``data/raw/sample_1_alive.json``, comma ``--cells``, chunk ``--chunk``, benchmark ``--seeds``,
      serialized outputs ``--output-json`` / ``--output-png``, rerender switches ``--plot-only`` / ``--input-json``.

Output:
    - Seed-specific rolling-correlation JSON plus dual lineage PNG panels saved adjacent to benchmark constants under ``benchmark_experiments/timeseries_benchmark``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from generate_dataset import DatasetProcessor  # noqa: E402


def _parse_seeds_csv(value: str) -> List[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise ValueError("No seeds in comma-separated list.")
    return [int(p) for p in parts]


def _append_seed_suffix(path: str, seed: int) -> str:
    base, ext = os.path.splitext(path)
    return f"{base}_seed{seed}{ext}"


def _apply_gpu_selector(gpu: str) -> str:
    """Match baseline_embeddings.py: set CUDA_VISIBLE_DEVICES before loading torch."""
    gpu_selector = str(gpu).strip() or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_selector
    print(f"Using GPU selector '{gpu_selector}' (CUDA_VISIBLE_DEVICES={gpu_selector})", flush=True)
    return gpu_selector


def _collect_raw_data_single(path: str) -> List[Tuple[int, Dict[str, Any]]]:
    print(f"Loading {path} ...", flush=True)
    with open(path, "r", encoding="utf-8") as f:
        sample = json.load(f)
    print("  done.", flush=True)
    return [(1, sample)]


def _feature_row_from_record(cell_data: Dict[str, Any], gene_list: Sequence[str]) -> np.ndarray:
    vol = cell_data.get("volume")
    sa = cell_data.get("surface_area")
    age = cell_data.get("age")
    v = float(vol) if vol is not None else 0.0
    s = float(sa) if sa is not None else 0.0
    a = float(age) if age is not None else 0.0
    a = float(int(round(a)))
    promoters = cell_data.get("promoters", {}) or {}
    proteins = cell_data.get("proteins", {}) or {}
    out: List[float] = [v, s, a]
    for g in gene_list:
        gv = promoters.get(g)
        if gv is None:
            gv = proteins.get(g)
        out.append(float(gv) if gv is not None else 0.0)
    return np.asarray(out, dtype=np.float64)


def _apply_timeseries_constraints_row(
    vec: np.ndarray, vec_dim: int, n_timepoints: int
) -> np.ndarray:
    x = vec.reshape(-1).copy()
    for t in range(n_timepoints):
        start = t * vec_dim
        x[start] = max(x[start], 10.0)
        x[start + 1] = max(x[start + 1], 10.0)
        x[start + 2] = float(max(int(round(x[start + 2])), 0))
        x[start + 3 : start + vec_dim] = np.maximum(x[start + 3 : start + vec_dim], 0.0)
    return x


def _pearson_paired_features(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    if a.size < 2 or a.shape != b.shape:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def build_trajectory(
    proc: DatasetProcessor,
    cell_time_data: Dict[str, Any],
    gene_list: Sequence[str],
) -> Tuple[List[str], np.ndarray]:
    time_keys = sorted(cell_time_data.keys(), key=int)
    rows: List[np.ndarray] = []
    keys_kept: List[str] = []
    for tk in time_keys:
        rec = cell_time_data.get(tk)
        if not isinstance(rec, dict):
            continue
        if not proc.is_valid_timepoint(rec):
            continue
        rows.append(_feature_row_from_record(rec, gene_list))
        keys_kept.append(tk)
    if not rows:
        return [], np.zeros((0, 3 + len(gene_list)), dtype=np.float64)
    return keys_kept, np.vstack(rows)


def format_timeseries_input_string(
    proc: DatasetProcessor,
    cell_time_data: Dict[str, Any],
    gene_list: Sequence[str],
    window_time_keys: Sequence[str],
) -> str:
    """Same ``input`` layout as ``timeseries_allgenes`` jsonl (``generate_dataset``)."""
    gene_names = list(gene_list)
    parts: List[str] = []
    for tk in window_time_keys:
        rec = cell_time_data.get(str(tk))
        if not isinstance(rec, dict):
            continue
        feats = proc._extract_all_genes(rec)
        row = [feats["volume"], feats["surface_area"], feats["age"]] + [
            float(feats.get(f"gene_{g}", 0.0)) for g in gene_names
        ]
        parts.append(f"Time_{int(tk)}: " + proc._format_features_allgenes(row, gene_names))
    return " | ".join(parts)


def format_timeseries_input_from_feature_matrix(
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    window_time_keys: Sequence[str],
    feat_rows: np.ndarray,
) -> str:
    """Build the same ``timeseries_allgenes`` input string from a (chunk, vec_dim) numeric array."""
    gene_names = list(gene_list)
    parts: List[str] = []
    for j, tk in enumerate(window_time_keys):
        if j >= feat_rows.shape[0]:
            break
        row = feat_rows[j]
        frow = [float(row[0]), float(row[1]), float(row[2])] + [
            float(row[3 + k]) for k in range(len(gene_names))
        ]
        parts.append(f"Time_{int(tk)}: " + proc._format_features_allgenes(frow, gene_names))
    return " | ".join(parts)


@dataclass
class EmbeddingHeadPack:
    """Sklearn heads + scalers (baseline-style)."""

    model: Any
    x_scaler: Any
    y_scaler: Any
    name: str


def _fit_embedding_heads(
    train_emb: np.ndarray,
    train_y: np.ndarray,
    seed: int,
) -> Tuple[EmbeddingHeadPack, EmbeddingHeadPack]:
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    x_scaler = StandardScaler()
    x_tr = x_scaler.fit_transform(train_emb)
    y_scaler = StandardScaler()
    y_tr = y_scaler.fit_transform(train_y)

    ridge = Ridge(alpha=1.0, random_state=seed)
    ridge.fit(x_tr, y_tr)
    mlp = MLPRegressor(
        hidden_layer_sizes=(64,),
        max_iter=500,
        random_state=seed,
        early_stopping=True,
    )
    mlp.fit(x_tr, y_tr)

    return (
        EmbeddingHeadPack(model=ridge, x_scaler=x_scaler, y_scaler=y_scaler, name="embedding_linear"),
        EmbeddingHeadPack(model=mlp, x_scaler=x_scaler, y_scaler=y_scaler, name="embedding_mlp"),
    )


def _predict_head(pack: EmbeddingHeadPack, emb: np.ndarray) -> np.ndarray:
    xs = pack.x_scaler.transform(emb)
    ys = pack.model.predict(xs)
    return pack.y_scaler.inverse_transform(ys)


def collect_sliding_window_training(
    sample: Dict[str, Any],
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    chunk: int,
) -> Tuple[List[str], np.ndarray]:
    """All (input_text, y_vector) pairs with ground-truth input windows: keys[s:s+chunk] -> feats[s+chunk:s+2*chunk]."""
    texts: List[str] = []
    ys: List[np.ndarray] = []
    for cell_name, cell_time_data in sample.items():
        if not isinstance(cell_time_data, dict):
            continue
        keys, feats = build_trajectory(proc, cell_time_data, gene_list)
        n = len(keys)
        if n < 2 * chunk:
            continue
        for s in range(0, n - 2 * chunk + 1):
            inp = format_timeseries_input_string(proc, cell_time_data, gene_list, keys[s : s + chunk])
            y = feats[s + chunk : s + 2 * chunk].reshape(1, -1)
            texts.append(inp)
            ys.append(y)
    if not texts:
        return [], np.zeros((0, chunk * (3 + len(gene_list))), dtype=np.float64)
    return texts, np.vstack(ys)


def train_and_eval_cell_embedding_autoregressive(
    time_keys: List[str],
    feats: np.ndarray,
    cell_time_data: Dict[str, Any],
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    vec_dim: int,
    chunk: int,
    packs: List[EmbeddingHeadPack],
    extractor: Any,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Autoregressive eval: first step uses GT input; later steps embed **previous predictions** (per head)."""
    n = feats.shape[0]
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if n < 2 * chunk:
        for pack in packs:
            out[pack.name] = (np.zeros(0, dtype=int), np.zeros(0, dtype=np.float64))
        return out

    for pack in packs:
        times_out: List[int] = []
        corrs_out: List[float] = []
        cursor = chunk
        step = 0
        prev_pred_block: Optional[np.ndarray] = None

        while cursor < n:
            m = min(chunk, n - cursor)
            if step == 0:
                text = format_timeseries_input_string(
                    proc, cell_time_data, gene_list, time_keys[0:chunk]
                )
            else:
                assert prev_pred_block is not None
                text = format_timeseries_input_from_feature_matrix(
                    proc,
                    gene_list,
                    time_keys[cursor - chunk : cursor],
                    prev_pred_block,
                )
            emb = extractor.extract_embeddings(
                [text],
                images=None,
                pooling="mean",
                batch_size=1,
                max_length=None,
            )
            pred_flat = _predict_head(pack, emb).ravel()
            pred_block_flat = _apply_timeseries_constraints_row(pred_flat, vec_dim, chunk)
            pred_block = pred_block_flat.reshape(chunk, vec_dim)

            for j in range(m):
                yt = feats[cursor + j]
                yp = pred_block[j]
                times_out.append(int(time_keys[cursor + j]))
                corrs_out.append(_pearson_paired_features(yt, yp))

            prev_pred_block = pred_block.copy()
            cursor += chunk
            step += 1

        out[pack.name] = (
            np.asarray(times_out, dtype=int),
            np.asarray(corrs_out, dtype=np.float64),
        )
    return out


PREDICTORS: Tuple[str, ...] = ("embedding_linear", "embedding_mlp")
# Figures only draw this subset (JSON still stores all ``PREDICTORS``).
PLOT_PREDICTORS: Tuple[str, ...] = ("embedding_mlp",)

# Two developmental paths from the reference figure (P0 is not a key in sample_*_alive.json).
REFERENCE_PATH1: Tuple[str, ...] = (
    "AB",
    "ABp",
    "ABpl",
    "ABplp",
    "ABplpa",
    "ABplpaa",
    "ABplpaaa",
    "ABplpaaaa",
    "ABplpaaaap",
    "ABplpaaaapa",
)
REFERENCE_PATH2: Tuple[str, ...] = (
    "P1",
    "P2",
    "P3",
    "D",
    "Da",
    "Dap",
    "Dapp",
    "Dappp",
    "Dapppa",
)
DEFAULT_REFERENCE_CELLS: str = ",".join(REFERENCE_PATH1 + REFERENCE_PATH2)

# Default artifact paths (under repo root unless absolute)
BENCHMARK_DIR = "benchmark_experiments"
BENCHMARK_RESULTS_DIR = os.path.join(BENCHMARK_DIR, "timeseries_benchmark")
DEFAULT_OUTPUT_JSON = os.path.join(BENCHMARK_RESULTS_DIR, "timeseries_rolling_corr.json")
DEFAULT_OUTPUT_PNG = os.path.join(BENCHMARK_RESULTS_DIR, "timeseries_rolling_corr.png")


def run_experiment(
    raw_json: str,
    cells: Sequence[str],
    chunk: int,
    seed: int,
    gpu: str = "0",
) -> Dict[str, Any]:
    proc = DatasetProcessor(
        json_folder_path=os.path.dirname(raw_json) or ".",
        task="timeseries_allgenes",
        input_length=chunk,
        output_length=chunk,
        datasets_path="/tmp",
    )
    raw_data = _collect_raw_data_single(raw_json)
    _, sample = raw_data[0]

    print("Collecting gene names from entire sample (timeseries_allgenes union) ...", flush=True)
    gene_list = proc._collect_all_available_genes(raw_data)
    print(f"  {len(gene_list)} genes.", flush=True)
    vec_dim = 3 + len(gene_list)

    _apply_gpu_selector(gpu)
    try:
        from baseline_embeddings import BaseEmbeddingExtractor
    except ImportError as e:
        raise ImportError(
            "Requires baseline_embeddings (torch, transformers). " + str(e)
        ) from e

    # Same constructor as baseline_embeddings.py main (default model_path on class)
    print("Loading BaseEmbeddingExtractor() ...", flush=True)
    extractor = BaseEmbeddingExtractor()

    train_texts, train_y = collect_sliding_window_training(sample, proc, gene_list, chunk)
    if len(train_texts) < 2:
        raise RuntimeError(
            f"Sliding-window training needs >=2 supervised windows across the sample; "
            f"found {len(train_texts)}."
        )
    print(
        f"Sliding-window training: {len(train_texts)} windows (GT input {chunk} -> next {chunk}).",
        flush=True,
    )
    train_emb = extractor.extract_embeddings(
        train_texts,
        images=None,
        pooling="mean",
        batch_size=1,
        max_length=None,
    )
    pack_linear, pack_mlp = _fit_embedding_heads(train_emb, train_y, seed=seed)
    embedding_packs = [pack_linear, pack_mlp]
    n_train_windows = len(train_texts)

    results: Dict[str, Any] = {
        "raw_json": raw_json,
        "chunk": chunk,
        "n_genes": len(gene_list),
        "vec_dim": vec_dim,
        "predictors": list(PREDICTORS),
        "train_mode": "sliding_ground_truth_windows",
        "eval_mode": "autoregressive",
        "train_sliding_windows": n_train_windows,
        "cells": {},
    }

    for cell in cells:
        if cell not in sample:
            results["cells"][cell] = {"error": "missing_cell"}
            continue
        cell_time_data = sample[cell]
        if not isinstance(cell_time_data, dict):
            results["cells"][cell] = {"error": "invalid_cell_data"}
            continue
        keys, feats = build_trajectory(proc, cell_time_data, gene_list)
        if len(keys) < 2 * chunk:
            results["cells"][cell] = {
                "error": "insufficient_valid_timepoints",
                "n_valid": len(keys),
                "min_required": 2 * chunk,
            }
            continue

        cell_blob: Dict[str, Any] = {"n_valid_timepoints": len(keys)}
        emb_eval = train_and_eval_cell_embedding_autoregressive(
            keys,
            feats,
            cell_time_data,
            proc,
            gene_list,
            vec_dim,
            chunk,
            embedding_packs,
            extractor,
        )
        for name, (t_arr, c_arr) in emb_eval.items():
            cell_blob[name] = {
                "time": t_arr.tolist(),
                "correlation": c_arr.tolist(),
            }

        results["cells"][cell] = cell_blob

    return results


def plot_results(results: Dict[str, Any], output_png: str) -> List[str]:
    """Save figure(s); returns list of PNG paths written. Only ``PLOT_PREDICTORS`` are drawn."""
    import matplotlib.pyplot as plt

    from plot_style import DIV_TS_H_1X2_METRICS, DIV_TS_SUBPLOT_ROW_H, apply_plot_style, div_ts_figsize

    apply_plot_style()
    cells_data = results["cells"]
    predictors = list(PLOT_PREDICTORS)

    cell_names = [
        k
        for k, v in cells_data.items()
        if isinstance(v, dict) and "error" not in v and any(p in v for p in predictors)
    ]
    if not cell_names:
        raise ValueError("No cells with predictor series to plot.")

    ref_set = set(REFERENCE_PATH1) | set(REFERENCE_PATH2)
    path1_in = [c for c in REFERENCE_PATH1 if c in cell_names]
    path2_in = [c for c in REFERENCE_PATH2 if c in cell_names]
    other = [c for c in cell_names if c not in ref_set]

    if not other and (path1_in or path2_in):
        return _plot_reference_paths_split(cells_data, path1_in, path2_in, predictors, output_png, plt)

    n = len(cell_names)
    fig_h = max(DIV_TS_SUBPLOT_ROW_H * n * 1.25, DIV_TS_H_1X2_METRICS * 1.2)
    fig, axes = plt.subplots(n, 1, figsize=div_ts_figsize(fig_h), sharex=False, sharey=True)
    if n == 1:
        axes = [axes]

    pred_colors = {
        "embedding_linear": "#ff7f0e",
        "embedding_mlp": "#2ca02c",
    }
    pred_labels = {
        "embedding_linear": "Embedding + linear",
        "embedding_mlp": "Embedding + MLP",
    }

    for ax, cell_name in zip(axes, cell_names):
        data = cells_data[cell_name]
        for pred in predictors:
            block = data.get(pred)
            if not isinstance(block, dict):
                continue
            corr = block.get("correlation") or []
            tt = block.get("time") or []
            if not corr:
                continue
            ax.plot(
                np.asarray(tt, dtype=int),
                np.asarray(corr, dtype=np.float64),
                color=pred_colors.get(pred, "#333333"),
                linewidth=2,
                label=pred_labels.get(pred, pred),
            )
        ax.set_ylabel("Correlation (r)")
        ax.set_title(cell_name)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

    axes[-1].set_xlabel("Time")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return [output_png]


def _plot_reference_paths_split(
    cells_data: Dict[str, Any],
    path1_in: List[str],
    path2_in: List[str],
    predictors: List[str],
    output_png: str,
    plt: Any,
) -> List[str]:
    """One figure per lineage path (path 1 / path 2); shared ``plot_style`` sizing."""
    base, ext = os.path.splitext(output_png)
    out_dir = os.path.dirname(output_png) or "."
    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []

    if path1_in:
        p1 = f"{base}_path1{ext}"
        _plot_single_reference_path(
            cells_data,
            path1_in,
            predictors,
            terminal=REFERENCE_PATH1[-1],
            output_png=p1,
            plt=plt,
            color_offset=0,
        )
        written.append(p1)
    if path2_in:
        p2 = f"{base}_path2{ext}"
        _plot_single_reference_path(
            cells_data,
            path2_in,
            predictors,
            terminal=REFERENCE_PATH2[-1],
            output_png=p2,
            plt=plt,
            color_offset=0,
        )
        written.append(p2)
    return written


def _plot_single_reference_path(
    cells_data: Dict[str, Any],
    path_cells: List[str],
    predictors: List[str],
    terminal: str,
    output_png: str,
    plt: Any,
    color_offset: int,
) -> None:
    """One row: data panels + dedicated legend column (GridSpec, vertically aligned)."""
    from plot_style import PLOT_FONT_SIZE, benchmark_rolling_path_figsize

    pred_labels = {
        "embedding_linear": "Embedding + linear",
        "embedding_mlp": "Embedding + MLP",
    }
    n_cols = len(predictors)
    # Last column is legend only; width_ratios use this for the legend slice.
    legend_ratio = 0.32
    base_w, fig_h = benchmark_rolling_path_figsize()
    # ``benchmark_rolling_path_figsize`` is tuned for two predictor columns + legend.
    # With fewer columns (e.g. MLP-only plots), shrink width so the right side is not empty.
    ref_predictor_cols = 2.0
    fig_w = base_w * (float(n_cols) + legend_ratio) / (ref_predictor_cols + legend_ratio)
    fig_w *= 1.00

    fig = plt.figure(figsize=(fig_w, fig_h), constrained_layout=True)
    # Data columns share most width; last column is legend only (same row height as panels).
    width_ratios = [1.0] * n_cols + [legend_ratio]
    gs = fig.add_gridspec(1, n_cols + 1, width_ratios=width_ratios, wspace=0.06)

    axes: List[Any] = []
    for j in range(n_cols):
        axes.append(fig.add_subplot(gs[0, j]))
    ax_leg = fig.add_subplot(gs[0, n_cols])
    ax_leg.set_axis_off()

    for j in range(1, n_cols):
        axes[j].sharey(axes[0])

    cmap = plt.cm.tab20

    def color_for(idx: int) -> Any:
        return cmap(((color_offset + idx) % 20) / 20.0)

    for col, pred in enumerate(predictors):
        ax = axes[col]
        for i, cell_name in enumerate(path_cells):
            block = cells_data.get(cell_name, {}).get(pred)
            if not isinstance(block, dict):
                continue
            tt, corr = block.get("time") or [], block.get("correlation") or []
            if not corr:
                continue
            plot_kw: Dict[str, Any] = {
                "color": color_for(i),
                "linewidth": 2.5,
            }
            if col == 0:
                plot_kw["label"] = cell_name
            ax.plot(
                np.asarray(tt, dtype=int),
                np.asarray(corr, dtype=np.float64),
                **plot_kw,
            )
        ax.set_ylabel("Correlation (r)" if col == 0 else "")
        ax.set_xlabel("Time")
        ax.set_title(f"{pred_labels.get(pred, pred)}")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    lines = axes[0].get_lines()
    leg_labels = [ln.get_label() for ln in lines if ln.get_label() and not ln.get_label().startswith("_")]
    leg_handles = [ln for ln in lines if ln.get_label() and not ln.get_label().startswith("_")]
    if leg_handles:
        # Legend lives in the last grid cell: vertically centered with the subplots.
        ax_leg.legend(
            leg_handles,
            leg_labels,
            loc="center left",
            bbox_to_anchor=(0.0, 0.5),
            bbox_transform=ax_leg.transAxes,
            borderaxespad=0.0,
            fontsize=PLOT_FONT_SIZE,
            frameon=True,
        )

    fig.suptitle(f"P0 $\\rightarrow$ {terminal}", fontsize=PLOT_FONT_SIZE)

    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rolling timeseries correlation: embedding + linear and embedding + MLP only."
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="GPU selector to use: index, GPU-UUID, or MIG-UUID (same as baseline_embeddings.py). Ignored with --plot-only.",
    )
    parser.add_argument("--raw-json", type=str, default="data/raw/sample_1_alive.json")
    parser.add_argument(
        "--cells",
        type=str,
        default=DEFAULT_REFERENCE_CELLS,
        help=(
            "Comma-separated cell names to evaluate. Default: both reference paths from the paper "
            "(P0 omitted; not present as a key in raw alive JSON): AB lineage + P/D lineage."
        ),
    )
    parser.add_argument("--chunk", type=int, default=5)
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46",
        help=(
            "Comma-separated seeds (default: 42,43,44,45,46). "
            "Runs one full benchmark per seed and writes seed-suffixed outputs."
        ),
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Where to save results (default: {DEFAULT_OUTPUT_JSON}).",
    )
    parser.add_argument(
        "--output-png",
        type=str,
        default=DEFAULT_OUTPUT_PNG,
        help=(
            f"Base path for the figure (default: {DEFAULT_OUTPUT_PNG}). "
            "Reference lineages: writes <base>_path1.png and <base>_path2.png."
        ),
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip the experiment: load --input-json and only regenerate --output-png (no GPU).",
    )
    parser.add_argument(
        "--input-json",
        type=str,
        default=DEFAULT_OUTPUT_JSON,
        help=f"Results JSON to load when using --plot-only (default: {DEFAULT_OUTPUT_JSON}).",
    )
    args = parser.parse_args()
    seeds = _parse_seeds_csv(args.seeds)

    out_png = args.output_png
    if not os.path.isabs(out_png):
        out_png = os.path.join(_SCRIPT_DIR, out_png)

    if args.plot_only:
        input_json = args.input_json
        if not os.path.isabs(input_json):
            input_json = os.path.join(_SCRIPT_DIR, input_json)
        if not os.path.isfile(input_json):
            raise SystemExit(f"--plot-only: file not found: {input_json}")
        with open(input_json, "r", encoding="utf-8") as f:
            blob = json.load(f)
        if not isinstance(blob, dict) or "cells" not in blob:
            raise SystemExit(f"--plot-only: invalid results JSON (missing top-level 'cells'): {input_json}")
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        written = plot_results(blob, out_png)
        print(f"Read {input_json}")
        for p in written:
            print(f"Wrote {p}")
        return

    raw_path = args.raw_json
    if not os.path.isabs(raw_path):
        raw_path = os.path.join(_SCRIPT_DIR, raw_path)
    cell_list = [c.strip() for c in args.cells.split(",") if c.strip()]

    out_json_base = args.output_json
    if not os.path.isabs(out_json_base):
        out_json_base = os.path.join(_SCRIPT_DIR, out_json_base)

    for seed in seeds:
        print(f"\n=== Running seed {seed} ===", flush=True)
        blob = run_experiment(
            raw_path,
            cell_list,
            chunk=args.chunk,
            seed=seed,
            gpu=args.gpu,
        )

        if len(seeds) > 1:
            out_json = _append_seed_suffix(out_json_base, seed)
            out_png_seed = _append_seed_suffix(out_png, seed)
        else:
            out_json = out_json_base
            out_png_seed = out_png

        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=2)

        os.makedirs(os.path.dirname(out_png_seed) or ".", exist_ok=True)
        written = plot_results(blob, out_png_seed)

        print(f"Wrote {out_json}")
        for p in written:
            print(f"Wrote {p}")


if __name__ == "__main__":
    main()
