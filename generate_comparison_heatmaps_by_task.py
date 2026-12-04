#!/usr/bin/env python3
"""
Purpose:
    Build publication-style comparison heatmaps across feature bundles (tabular ML vs embedding pipelines) using merged
    metrics from ``baseline_results/comparison_summary.txt`` plus per-task ``summary.json`` files from feature-ablation suites.

Used in the paper:
    Fig. 2b (cell fate and cell division heatmaps).

Input (paths relative to the repo root, i.e. this script's directory):
    - ``baseline_results/comparison_summary.txt``: Gemma-embedding rows and conventional ML rows. Conventional
      gene / size + gene columns are read from ``*_NO_EMBEDDINGS_GENE`` / ``*_NO_EMBEDDINGS_SIZE_GENE`` blocks when
      present; otherwise from ``ml_feature_ablation_no_embeddings/summary.json``.
    - ``cellfate_feature_ablation/summary.json``, ``division_time_feature_ablation/summary.json``,
      ``timeseries_feature_ablation/summary.json``: Gemma gene / size + gene columns.

Output:
    - Raster heatmaps written under ``plots/comparison_heatmaps`` (see ``PLOTS_DIR``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable

from plot_style import (
    COMPARISON_HEATMAP_FIG_H,
    COMPARISON_HEATMAP_FIG_W,
    PLOT_FONT_SIZE,
    apply_plot_style,
)

FONT_SIZE = PLOT_FONT_SIZE
DPI = 220
# Repo root (this script lives in the repo root, not plots/).
REPO_ROOT = Path(__file__).resolve().parent
# Applied after heatmap + colorbar so the sidebar stays aligned with the heatmap.
# Slightly wider left margin for y-label text (Tabular / Gemma-emb).
# Extra bottom room for rotated x-axis feature labels.
SUBPLOT_ADJUST = dict(left=0.16, right=1.0, bottom=0.22, top=0.96)
DEFAULT_SUMMARY = REPO_ROOT / "baseline_results" / "comparison_summary.txt"
CELLFATE_ABLATION_SUMMARY = REPO_ROOT / "cellfate_feature_ablation" / "summary.json"
DIVISION_ABLATION_SUMMARY = REPO_ROOT / "division_time_feature_ablation" / "summary.json"
TIMESERIES_ABLATION_SUMMARY = REPO_ROOT / "timeseries_feature_ablation" / "summary.json"
ML_NO_EMBEDDINGS_ABLATION_SUMMARY = (
    REPO_ROOT / "ml_feature_ablation_no_embeddings" / "summary.json"
)
PLOTS_DIR = REPO_ROOT / "plots" / "comparison_heatmaps"


METRIC_SLUG = {
    "Accuracy (%)": "accuracy",
    "F1 (%)": "f1",
    "AUROC (%)": "auroc",
    "MAE": "mae",
    "RMSE": "rmse",
}

# Ablation bundle keys -> heatmap column index (gene, size + gene)
ABLATION_BUNDLE_TO_COL = {"genes": 0, "volume_surface_genes": 1}

# Keys under results[...] in ml_feature_ablation_no_embeddings/summary.json
TASK_PREFIX_TO_ML_SUMMARY_TASK = {
    "CELLFATE": "cellfate",
    "DIVISION_TIME": "division_time",
    "TIMESERIES": "timeseries",
}

FEATURE_LABELS = [
    "gene",
    "size + gene",
    "age + size + gene",
    "age + size + gene \n+ raw image",
    "age + size + gene \n+ segmented image",
]

ROW_LABELS = [
    "Machine learning\n(linear)",
    "Machine learning\n(multi-layer perceptron)",
    "Large language model\n(embedding + linear)",
    "Large language model\n(embedding +\nmulti-layer perceptron)",
]
# Row indices: 0–1 = tabular ML (no text encoder); 2–3 = frozen Gemma 3 embeddings + linear/MLP head.
ROW_NO_EMB_LINEAR = 0
ROW_NO_EMB_MLP = 1
ROW_EMB_LINEAR = 2
ROW_EMB_MLP = 3


def _figure_title(task_prefix: str, metric_label: str) -> str:
    """Human-readable title, e.g. Cell fate accuracy (%), Division time MAE."""
    if task_prefix == "CELLFATE":
        return {
            "Accuracy (%)": "Cell fate accuracy (%)",
            "F1 (%)": "Cell fate F1 (%)",
            "AUROC (%)": "Cell fate AUROC (%)",
        }[metric_label]
    if task_prefix == "DIVISION_TIME":
        return {"MAE": "Cell division MAE", "RMSE": "Cell division RMSE"}[metric_label]
    if task_prefix == "TIMESERIES":
        return {"MAE": "Timeseries MAE", "RMSE": "Timeseries RMSE"}[metric_label]
    raise ValueError(f"Unknown task_prefix {task_prefix!r}")


# task_name_in_file -> column index in FEATURE_LABELS
TASK_TO_COL = {
    "CELLFATE_ALLGENES": 2,
    "CELLFATE_ALLGENES_NO_EMBEDDINGS": 2,
    "CELLFATE_ALLGENES_NO_EMBEDDINGS_GENE": 0,
    "CELLFATE_ALLGENES_NO_EMBEDDINGS_SIZE_GENE": 1,
    "CELLFATE_IMAGE_ALLGENES_RAWMEMB": 3,
    "CELLFATE_IMAGE_ALLGENES_SEGMENTATION": 4,
    "DIVISION_TIME_ALLGENES": 2,
    "DIVISION_TIME_ALLGENES_NO_EMBEDDINGS": 2,
    "DIVISION_TIME_ALLGENES_NO_EMBEDDINGS_GENE": 0,
    "DIVISION_TIME_ALLGENES_NO_EMBEDDINGS_SIZE_GENE": 1,
    "DIVISION_TIME_IMAGE_ALLGENES_RAWMEMB": 3,
    "DIVISION_TIME_IMAGE_ALLGENES_SEGMENTATION": 4,
    "TIMESERIES_ALLGENES": 2,
    "TIMESERIES_ALLGENES_NO_EMBEDDINGS": 2,
    "TIMESERIES_ALLGENES_NO_EMBEDDINGS_GENE": 0,
    "TIMESERIES_ALLGENES_NO_EMBEDDINGS_SIZE_GENE": 1,
    "TIMESERIES_IMAGE_ALLGENES_RAWMEMB": 3,
    "TIMESERIES_IMAGE_ALLGENES_SEGMENTATION": 4,
}


def _parse_mean(s: str) -> float:
    s = s.strip().replace("%", "")
    if "±" in s:
        s = s.split("±")[0]
    return float(s)


def _split_task_blocks(text: str) -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    pattern = re.compile(r"^TASK:\s*(\S+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        blocks[name] = text[start:end]
    return blocks


def _first_mean_pooling_section(block: str) -> str:
    idx = block.find("### Pooling: MEAN ###")
    if idx < 0:
        return block
    next_pool = block.find("### Pooling:", idx + 1)
    if next_pool < 0:
        return block[idx:]
    return block[idx:next_pool]


def _parse_cellfate_weighted(section: str) -> Dict[str, Dict[str, float]]:
    """Weighted-averaged table -> model -> acc, f1, auroc (test, percent scale)."""
    marker = "Weighted-Averaged Metrics (Weighted by Sample Count):"
    i = section.find(marker)
    if i < 0:
        return {}
    sub = section[i:]
    lines = sub.splitlines()
    out: Dict[str, Dict[str, float]] = {}
    header_seen = False
    for line in lines[1:]:
        if not line.strip():
            continue
        ls = line.strip()
        if ls.startswith("Model ") and "|" in line:
            header_seen = True
            continue
        if not header_seen:
            continue
        # Dash-only rule lines appear under the header; must skip, not stop (or we never read data rows).
        if set(ls) <= {"-", "|"}:
            continue
        if "|" not in line:
            # Wrapped header: "Test-AUROC" sometimes appears alone on the next line (no '|').
            if re.match(r"^(Test|Train)-AUROC\s*$", ls, re.I):
                continue
            break
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 7:
            continue
        model = parts[0].strip()
        if model not in ("linear", "mlp_small", "xgboost"):
            continue
        out[model] = {
            "accuracy": _parse_mean(parts[2]),
            "f1": _parse_mean(parts[4]),
            "auroc": _parse_mean(parts[6]),
        }
    return out


def _parse_division_time(section: str) -> Dict[str, Dict[str, float]]:
    lines = section.splitlines()
    out: Dict[str, Dict[str, float]] = {}
    header = False
    for line in lines:
        ls = line.strip()
        if ls.startswith("Model ") and "Test-RMSE" in ls:
            header = True
            continue
        if not header or "|" not in line:
            continue
        if set(ls) <= {"-", "|"}:
            break
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        model = parts[0].strip()
        if model not in ("linear", "mlp_small", "xgboost"):
            continue
        out[model] = {"rmse": _parse_mean(parts[2]), "mae": _parse_mean(parts[4])}
    return out


def _parse_timeseries_mean_test(section: str) -> Dict[str, Dict[str, float]]:
    """Mean Test-RMSE and Test-MAE over t+1..t+5 per model."""
    lines = section.splitlines()
    rmse_lists: Dict[str, List[float]] = {}
    mae_lists: Dict[str, List[float]] = {}
    current: Optional[str] = None
    tp_re = re.compile(r"t\+(\d+)")
    for line in lines:
        if "Timepoint" in line and "Test-RMSE" in line:
            current = None
            continue
        if set(line.strip()) <= {"-", "|"} and "Timepoint" not in line:
            continue
        if "|" not in line or "t+" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 6:
            continue
        m = tp_re.search(parts[1])
        if not m:
            continue
        model_field = parts[0].strip()
        if model_field:
            current = model_field
        if current not in ("linear", "mlp_small", "xgboost"):
            continue
        rmse_lists.setdefault(current, []).append(_parse_mean(parts[3]))
        mae_lists.setdefault(current, []).append(_parse_mean(parts[5]))
    out: Dict[str, Dict[str, float]] = {}
    for m in ("linear", "mlp_small", "xgboost"):
        if m in rmse_lists and rmse_lists[m]:
            out[m] = {
                "rmse": float(np.mean(rmse_lists[m])),
                "mae": float(np.mean(mae_lists[m])),
            }
    return out


def _parse_timeseries_no_embeddings_simple(section: str) -> Dict[str, Dict[str, float]]:
    """TIMESERIES_*_NO_EMBEDDINGS: single table Model | Train-RMSE | Test-RMSE | Train-MAE | Test-MAE (no t+ rows)."""
    lines = section.splitlines()
    header = False
    out: Dict[str, Dict[str, float]] = {}
    for line in lines:
        ls = line.strip()
        if ls.startswith("Model ") and "Test-RMSE" in ls and "Timepoint" not in ls:
            header = True
            continue
        if not header:
            continue
        if not ls or set(ls) <= {"-", "|"}:
            continue
        if "|" not in line:
            break
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        model = parts[0].strip()
        if model not in ("linear", "mlp_small", "xgboost"):
            continue
        out[model] = {"rmse": _parse_mean(parts[2]), "mae": _parse_mean(parts[4])}
    return out


def load_summary(path: Union[Path, str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """task_name -> model -> metric_dict."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = _split_task_blocks(text)
    parsed: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task_name, raw in blocks.items():
        section = _first_mean_pooling_section(raw)
        if task_name.startswith("CELLFATE"):
            p = _parse_cellfate_weighted(section)
        elif task_name.startswith("DIVISION_TIME"):
            p = _parse_division_time(section)
        elif task_name.startswith("TIMESERIES"):
            # Prefer per-horizon tables (mean over t+1..t+5) so embedding and conventional rows use the same
            # RMSE definition; fall back to the single overall table for older no-embeddings summaries.
            p = _parse_timeseries_mean_test(section)
            if not p and "_NO_EMBEDDINGS" in task_name:
                p = _parse_timeseries_no_embeddings_simple(section)
        else:
            continue
        if p:
            parsed[task_name] = p
    return parsed


def _load_json(path: Union[Path, str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _aggregated_like(block: Dict[str, Any]) -> Dict[str, Any]:
    """Feature-ablation summaries use `aggregated` (cellfate) or `aggregated_metrics` (regression / ML no-emb)."""
    return block.get("aggregated") or block.get("aggregated_metrics") or {}


def fill_ml_no_embeddings_rows(
    mat: np.ndarray,
    ml_summary: Dict[str, Any],
    task_prefix: str,
    metric_key: str,
    ablation_kind: str,
) -> None:
    """Rows 0-1 (Tabular linear / MLP), cols 0-1 from ml_feature_ablation_no_embeddings summary.

    Only fills cells still missing, so ``*_NO_EMBEDDINGS_GENE`` / ``*_SIZE_GENE`` blocks in the comparison summary
    take precedence.
    """
    task_key = TASK_PREFIX_TO_ML_SUMMARY_TASK.get(task_prefix.upper())
    if not task_key:
        return
    results = ml_summary.get("results") or {}
    task_block = results.get(task_key) or {}
    if ablation_kind == "cellfate":
        json_key = {"accuracy": "test_accuracy", "f1": "test_f1_weighted", "auroc": "test_auroc_weighted"}.get(
            metric_key
        )
        if not json_key:
            return
        for bundle, col in ABLATION_BUNDLE_TO_COL.items():
            block = task_block.get(bundle) or {}
            agg = _aggregated_like(block)
            for ri, pred in ((ROW_NO_EMB_LINEAR, "linear"), (ROW_NO_EMB_MLP, "mlp_small")):
                node = agg.get(pred) or {}
                m = node.get(json_key) or {}
                if "mean" in m and np.isnan(mat[ri, col]):
                    mat[ri, col] = float(m["mean"]) * 100.0
    elif ablation_kind == "regression":
        field = f"test_{metric_key}"
        for bundle, col in ABLATION_BUNDLE_TO_COL.items():
            block = task_block.get(bundle) or {}
            agg = _aggregated_like(block)
            for ri, pred in ((ROW_NO_EMB_LINEAR, "linear"), (ROW_NO_EMB_MLP, "mlp_small")):
                node = agg.get(pred) or {}
                m = node.get(field) or {}
                if "mean" in m and np.isnan(mat[ri, col]):
                    mat[ri, col] = float(m["mean"])


def fill_ablation_cellfate(mat: np.ndarray, summary: Dict[str, Any], metric_key: str) -> None:
    """Rows 2-3 (Gemma-emb + linear / MLP head), cols 0-1 from ablation summary."""
    json_key = {"accuracy": "test_accuracy", "f1": "test_f1_weighted", "auroc": "test_auroc_weighted"}.get(
        metric_key
    )
    if not json_key:
        return
    results = summary.get("results") or {}
    for bundle, col in ABLATION_BUNDLE_TO_COL.items():
        block = results.get(bundle) or {}
        agg = _aggregated_like(block)
        for ri, mk in ((ROW_EMB_LINEAR, "linear"), (ROW_EMB_MLP, "mlp_small")):
            node = agg.get(mk) or {}
            m = node.get(json_key) or {}
            if "mean" in m:
                mat[ri, col] = float(m["mean"]) * 100.0


def fill_ablation_regression(mat: np.ndarray, summary: Dict[str, Any], metric_key: str) -> None:
    """Rows 2-3 (Gemma-emb + linear / MLP head), cols 0-1; metric_key is mae or rmse."""
    field = f"test_{metric_key}"
    results = summary.get("results") or {}
    for bundle, col in ABLATION_BUNDLE_TO_COL.items():
        block = results.get(bundle) or {}
        agg = _aggregated_like(block)
        for ri, mk in ((ROW_EMB_LINEAR, "linear"), (ROW_EMB_MLP, "mlp_small")):
            node = agg.get(mk) or {}
            m = node.get(field) or {}
            if "mean" in m:
                mat[ri, col] = float(m["mean"])


def build_matrix(
    parsed: Dict[str, Dict[str, Dict[str, float]]],
    task_prefix: str,
    metric_key: str,
) -> np.ndarray:
    """4x5 float matrix; NaN where not in summary."""
    mat = np.full((4, 5), np.nan, dtype=float)
    for task_name, models in parsed.items():
        if not task_name.startswith(task_prefix.upper()):
            continue
        col = TASK_TO_COL.get(task_name)
        if col is None:
            continue
        is_no_emb = "_NO_EMBEDDINGS" in task_name
        for mk in ("linear", "mlp_small"):
            if mk not in models or metric_key not in models[mk]:
                continue
            val = models[mk][metric_key]
            if is_no_emb:
                ri = ROW_NO_EMB_LINEAR if mk == "linear" else ROW_NO_EMB_MLP
            else:
                ri = ROW_EMB_LINEAR if mk == "linear" else ROW_EMB_MLP
            mat[ri, col] = val
    return mat


def build_matrix_with_ablation(
    parsed: Dict[str, Dict[str, Dict[str, float]]],
    task_prefix: str,
    metric_key: str,
    ablation_summary: Optional[Dict[str, Any]],
    ablation_kind: str,
    ml_no_emb_summary: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """ablation_kind: 'cellfate' | 'regression' | 'none'."""
    mat = build_matrix(parsed, task_prefix, metric_key)
    if ml_no_emb_summary is not None and ablation_kind in ("cellfate", "regression"):
        fill_ml_no_embeddings_rows(mat, ml_no_emb_summary, task_prefix, metric_key, ablation_kind)
    if ablation_summary is None:
        return mat
    if ablation_kind == "cellfate":
        fill_ablation_cellfate(mat, ablation_summary, metric_key)
    elif ablation_kind == "regression":
        fill_ablation_regression(mat, ablation_summary, metric_key)
    return mat


def _format_cell(val: float, metric_title: str) -> str:
    if "Accuracy" in metric_title or "F1" in metric_title or "AUROC" in metric_title:
        return f"{val:.2f}"
    return f"{val:.4f}"


# Neutral tile for NaN / missing so "N/A" is visible (not same as lowest colormap color).
_HEATMAP_MISSING_FACE = (0.88, 0.88, 0.88)

# Best-cell highlight (data coords: column j, row i); drawn under text labels.
_BEST_CIRCLE_RADIUS = 0.42
_BEST_CIRCLE_KW = {
    "radius": _BEST_CIRCLE_RADIUS,
    "fill": False,
    "edgecolor": "red",
    "linewidth": 2.5,
    "zorder": 2,
}


def _indices_of_best_values(data: np.ndarray, higher_is_better: bool) -> List[Tuple[int, int]]:
    """Row/col indices (i, j) of all finite cells tied for best; empty if none."""
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return []
    target = float(np.nanmax(data)) if higher_is_better else float(np.nanmin(data))
    out: List[Tuple[int, int]] = []
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isfinite(v):
                continue
            if np.isclose(v, target, rtol=1e-9, atol=1e-12):
                out.append((i, j))
    return out


def _plot_heatmap(
    fig: plt.Figure,
    ax: plt.Axes,
    data: np.ndarray,
    metric_title: str,
    higher_is_better: bool,
    figure_title: str,
) -> None:
    """Draw heatmap + colorbar; colorbar height matches the heatmap axes."""
    fs = FONT_SIZE
    cell_text_color = "black"
    ax.set_title(figure_title, fontsize=fs, pad=10)
    masked = np.ma.masked_invalid(data)
    finite = data[np.isfinite(data)]

    if finite.size == 0:
        norm = Normalize(vmin=0.0, vmax=1.0)
        cmap = plt.cm.Greys
        ax.imshow(np.zeros_like(data, dtype=float), cmap=cmap, norm=norm, aspect="equal")
        ax.text(
            0.5,
            0.5,
            "no data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=fs,
            color=cell_text_color,
        )
    else:
        vmin, vmax = float(finite.min()), float(finite.max())
        if vmin == vmax:
            vmin -= 1e-6
            vmax += 1e-6
        # Red/yellow family: cellfate (higher better) uses YlOrRd so best = dark red; regression uses YlOrRd_r.
        cmap = (plt.cm.YlOrRd if higher_is_better else plt.cm.YlOrRd_r).copy()
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap.set_bad(_HEATMAP_MISSING_FACE)
        ax.imshow(masked, cmap=cmap, norm=norm, aspect="equal", zorder=1)
        for i, j in _indices_of_best_values(data, higher_is_better):
            ax.add_patch(Circle((j, i), **_BEST_CIRCLE_KW))
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if not np.isfinite(v):
                    text = "N/A"
                else:
                    text = _format_cell(v, metric_title)
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=fs,
                    color=cell_text_color,
                    zorder=3,
                )

    ax.set_xticks(np.arange(len(FEATURE_LABELS)))
    ax.set_xticklabels(FEATURE_LABELS, fontsize=fs, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(ROW_LABELS)))
    ax.set_yticklabels(ROW_LABELS, fontsize=fs)
    ax.tick_params(axis="both", labelsize=fs)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.2%", pad=0.12)
    fig.colorbar(sm, cax=cax).ax.tick_params(labelsize=fs)
    fig.subplots_adjust(**SUBPLOT_ADJUST)


def main():
    apply_plot_style()

    parsed = load_summary(DEFAULT_SUMMARY)
    cf_ab = _load_json(CELLFATE_ABLATION_SUMMARY) if CELLFATE_ABLATION_SUMMARY.is_file() else None
    div_ab = _load_json(DIVISION_ABLATION_SUMMARY) if DIVISION_ABLATION_SUMMARY.is_file() else None
    ts_ab = _load_json(TIMESERIES_ABLATION_SUMMARY) if TIMESERIES_ABLATION_SUMMARY.is_file() else None
    ml_no_emb = (
        _load_json(ML_NO_EMBEDDINGS_ABLATION_SUMMARY)
        if ML_NO_EMBEDDINGS_ABLATION_SUMMARY.is_file()
        else None
    )

    specs = [
        (
            "CELLFATE",
            [
                ("Accuracy (%)", True),
                ("F1 (%)", True),
                ("AUROC (%)", True),
            ],
            "heatmap_cellfate",
            "cellfate",
            cf_ab,
        ),
        (
            "DIVISION_TIME",
            [("MAE", False), ("RMSE", False)],
            "heatmap_division_time",
            "regression",
            div_ab,
        ),
        (
            "TIMESERIES",
            [("MAE", False), ("RMSE", False)],
            "heatmap_timeseries",
            "regression",
            ts_ab,
        ),
    ]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    for prefix, metrics, stem, ab_kind, ab_data in specs:
        for mtitle, hib in metrics:
            if prefix == "CELLFATE":
                mkey = {"Accuracy (%)": "accuracy", "F1 (%)": "f1", "AUROC (%)": "auroc"}[mtitle]
            else:
                mkey = {"MAE": "mae", "RMSE": "rmse"}[mtitle]
            data = build_matrix_with_ablation(parsed, prefix, mkey, ab_data, ab_kind, ml_no_emb)
            figsize = (COMPARISON_HEATMAP_FIG_W, COMPARISON_HEATMAP_FIG_H)
            fig, ax = plt.subplots(figsize=figsize)
            _plot_heatmap(fig, ax, data, mtitle, hib, _figure_title(prefix, mtitle))
            slug = METRIC_SLUG[mtitle]
            out = PLOTS_DIR / f"{stem}_{slug}.png"
            fig.savefig(out, dpi=DPI, facecolor="white", bbox_inches=None, pad_inches=0.02)
            plt.close(fig)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
