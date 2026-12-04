#!/usr/bin/env python3
"""
Purpose:
    Whole-lifetime trajectories of single test cells for the time-series task (Fig. 5d). Overlapping five-step
    forecasts of a cell are stitched together by averaging all predictions made for the same time point and compared
    with the observed trajectory (NRMSE = RMSE / range of the observed values). Cells are ranked with the absolute
    similarity score S = exp(-3 RMSE / s), s = max(Q75(|y|), 2 range(y)): genes that are zero or constant throughout
    are excluded, the three genes with the highest S are kept, and cells are ranked by the mean of the average S of
    volume, surface area and age and the average S of the three genes.

Used in the paper:
    Fig. 5d, with ``--ranking_mode absolute --zero_mode include`` (zero-expression periods included in all scores).

Input:
    - ``--results_file`` (default ``baseline_results/timeseries_allgenes/mlp_small_timeseries_allgenes_seed42_test.json``);
      ``--alive_dir`` with ``sample_N_alive.json`` files for matching predictions to cells (default ``data/raw``);
      ``--top_k_genes`` (default 3), ``--candidate_count`` (default 6), ``--min_lifecycle_points`` (default 20).

Output:
    - For each ranking / zero-handling mode, the top-ranked lifecycle PNGs and a score CSV under ``--candidate_dir``
      (default ``plots/timeseries_feature_trends``).
"""

import argparse
import csv
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from plot_style import (
    PLOT_FONT_SIZE,
    DIV_TS_H_3X2_TRENDS,
    apply_plot_style,
    div_ts_figsize,
)

apply_plot_style()

PLOT_WIDTH_SCALE = 1.5
GENE_ZERO_EPS = 1e-8
MIN_ACTIVE_GENE_POINTS = 5
ACTIVE_WINDOW_PADDING = 2
VISUAL_ABSOLUTE_WEIGHT = 0.65
VISUAL_TREND_WEIGHT = 0.35


def italic_gene_label(gene) -> str:
    """'Gene dpy-30' with the gene name in italics and a real hyphen (no math-mode minus)."""
    parts = [p.replace("_", r"\_") for p in str(gene).split("-")]
    return "Gene " + "-".join(rf"$\it{{{p}}}$" for p in parts if p != "")


def load_complete_prediction_records(results_file: str) -> Tuple[List[Dict], bool]:
    """Load complete entries from the leading ``predictions`` array.

    The baseline files in this workspace can be truncated after the predictions
    array has started.  This reader still recovers every complete prediction
    object before the truncated tail, which is sufficient for closest-window
    candidate plots.  The returned boolean is true when the file was truncated.
    """
    with open(results_file, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    key_pos = text.find('"predictions"')
    array_pos = text.find("[", key_pos)
    if key_pos < 0 or array_pos < 0:
        raise ValueError(f"No predictions array found in {results_file}")

    decoder = json.JSONDecoder()
    records: List[Dict] = []
    pos = array_pos + 1
    truncated = False
    while pos < len(text):
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            break
        if text[pos] != "{":
            truncated = True
            break
        try:
            item, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            truncated = True
            break
        if isinstance(item, dict):
            records.append(item)
        pos = end
    return records, truncated


def parse_feature_series(text: str) -> Dict[int, Dict[str, float]]:
    """Parse ``Time_N: key=value`` blocks into time-indexed feature mappings."""
    series: Dict[int, Dict[str, float]] = {}
    for block in text.split("|"):
        time_match = re.search(r"Time_(\d+)", block)
        if not time_match:
            continue
        time_idx = int(time_match.group(1))
        values: Dict[str, float] = {}
        for name, raw_value in re.findall(
            r"(?:^|[:,]\s*)([A-Za-z0-9_.-]+)=([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
            block,
        ):
            clean_name = name[5:] if name.startswith("gene_") else name
            try:
                values[clean_name] = float(raw_value)
            except ValueError:
                continue
        if values:
            series[time_idx] = values
    return series


def visual_similarity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return a 0..1 score favoring lines close in both level and shape."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(valid) < 2:
        return float("-inf")
    y = y_true[valid].astype(float)
    p = y_pred[valid].astype(float)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    scale = max(float(np.percentile(np.abs(y), 75)), 2.0 * float(np.ptp(y)), 1e-8)
    level_score = float(np.exp(-3.0 * rmse / scale))
    if np.std(y) > 1e-12 and np.std(p) > 1e-12:
        corr = float(np.clip(np.corrcoef(y, p)[0, 1], -1.0, 1.0))
        shape_score = 0.5 * (corr + 1.0)
    else:
        shape_score = level_score
    return VISUAL_ABSOLUTE_WEIGHT * level_score + VISUAL_TREND_WEIGHT * shape_score


def absolute_similarity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return 0..1 numerical closeness without any correlation component."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(valid) < 2:
        return float("-inf")
    y = y_true[valid].astype(float)
    p = y_pred[valid].astype(float)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    scale = max(float(np.percentile(np.abs(y), 75)), 2.0 * float(np.ptp(y)), 1e-8)
    return float(np.exp(-3.0 * rmse / scale))


def shape_and_magnitude_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[float, float]:
    """Return Pearson shape correlation and range-normalized RMSE."""
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    if np.sum(valid) < 2:
        return float("-inf"), float("inf")
    y = y_true[valid].astype(float)
    p = y_pred[valid].astype(float)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    nrmse = rmse / max(float(np.ptp(y)), 1e-8)
    if np.std(y) <= 1e-12:
        correlation = 1.0 if np.allclose(y, p, rtol=1e-7, atol=1e-10) else 0.0
    elif np.std(p) <= 1e-12:
        correlation = 0.0
    else:
        correlation = float(np.clip(np.corrcoef(y, p)[0, 1], -1.0, 1.0))
    return correlation, nrmse


def prediction_record_geometry_key(record: Dict) -> Optional[Tuple[int, float, float]]:
    """Return the first output state's time/geometry key for raw-cell matching."""
    truth = parse_feature_series(str(record.get("gold_output", "")))
    for time_idx in sorted(truth):
        values = truth[time_idx]
        if "volume" in values and "surface_area" in values:
            return (
                int(time_idx),
                round(float(values["volume"]), 4),
                round(float(values["surface_area"]), 4),
            )
    return None


def match_prediction_records_to_alive_cells(
    records: List[Dict],
    alive_dir: str,
) -> Dict[int, Tuple[int, str]]:
    """Match all recoverable prediction records to their sample and cell."""
    targets: Dict[Tuple[int, float, float], List[int]] = {}
    for row_index, record in enumerate(records):
        key = prediction_record_geometry_key(record)
        if key is not None:
            targets.setdefault(key, []).append(row_index)
    matches: Dict[int, Tuple[int, str]] = {}
    if not targets or not os.path.isdir(alive_dir):
        return matches

    target_times = {key[0] for key in targets}
    cell_re = re.compile(r'^    "([^"]+)": \{$')
    time_re = re.compile(r'^        "(\d+)": \{$')
    value_re = re.compile(r'^            "(volume|surface_area)":\s*([-+0-9.eE]+)')
    for sample_id in range(1, 9):
        path = os.path.join(alive_dir, f"sample_{sample_id}_alive.json")
        if not os.path.isfile(path):
            continue
        current_cell = ""
        current_time: Optional[int] = None
        volume: Optional[float] = None
        surface_area: Optional[float] = None
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.rstrip("\r\n")
                m_cell = cell_re.match(stripped)
                if m_cell:
                    current_cell = m_cell.group(1)
                    current_time = None
                    continue
                m_time = time_re.match(stripped)
                if m_time:
                    current_time = int(m_time.group(1))
                    volume = None
                    surface_area = None
                    continue
                if current_time is None or current_time not in target_times:
                    continue
                m_value = value_re.match(stripped)
                if not m_value:
                    continue
                value = float(m_value.group(2))
                if m_value.group(1) == "volume":
                    volume = value
                else:
                    surface_area = value
                if volume is None or surface_area is None:
                    continue
                key = (current_time, round(volume, 4), round(surface_area, 4))
                for row_index in targets.get(key, []):
                    matches[row_index] = (sample_id, current_cell)
        if len(matches) == len(records):
            break
    return matches


def _accumulate_feature_series(
    accumulator: Dict[int, Dict[str, List[float]]],
    series: Dict[int, Dict[str, float]],
    gene_features: Optional[set] = None,
) -> None:
    for time_idx, values in series.items():
        time_bucket = accumulator.setdefault(int(time_idx), {})
        for feature, value in values.items():
            time_bucket.setdefault(feature, []).append(float(value))
        # Gene values are serialized sparsely: an omitted gene means exactly
        # zero.  Include those zeros when averaging overlapping windows so the
        # stitched prediction is not biased toward nonzero forecasts.
        if gene_features:
            for feature in gene_features:
                if feature not in values:
                    time_bucket.setdefault(feature, []).append(0.0)


def _mean_feature_series(
    accumulator: Dict[int, Dict[str, List[float]]],
) -> Dict[int, Dict[str, float]]:
    return {
        time_idx: {
            feature: float(np.mean(values))
            for feature, values in features.items()
            if values
        }
        for time_idx, features in accumulator.items()
    }


def gene_active_window(
    values: np.ndarray,
    padding: int = ACTIVE_WINDOW_PADDING,
) -> Optional[Tuple[int, int, int]]:
    """Return index bounds around original nonzero activity plus padding."""
    active = np.flatnonzero(np.abs(values) > GENE_ZERO_EPS)
    if active.size < MIN_ACTIVE_GENE_POINTS:
        return None
    start = max(0, int(active[0]) - padding)
    stop = min(int(values.size), int(active[-1]) + padding + 1)
    return start, stop, int(active.size)


def build_lifecycle_candidates(
    records: List[Dict],
    record_matches: Dict[int, Tuple[int, str]],
    top_k_genes: int,
    min_prediction_points: int,
    zero_mode: str = "include",
    ranking_mode: str = "combined",
) -> List[Dict[str, object]]:
    """Stitch windows and score genes either with zeros or in active windows."""
    if zero_mode not in {"include", "filter"}:
        raise ValueError("zero_mode must be 'include' or 'filter'.")
    if ranking_mode not in {"absolute", "combined", "pearson"}:
        raise ValueError("ranking_mode must be 'absolute', 'combined', or 'pearson'.")
    grouped: Dict[Tuple[int, str], List[int]] = {}
    for row_index, cell_key in record_matches.items():
        grouped.setdefault(cell_key, []).append(row_index)

    candidates: List[Dict[str, object]] = []
    geometry = ("volume", "surface_area", "age")
    for cell_key, row_indices in grouped.items():
        original_acc: Dict[int, Dict[str, List[float]]] = {}
        predicted_acc: Dict[int, Dict[str, List[float]]] = {}
        parsed_rows = []
        gene_features = set()
        for row_index in row_indices:
            record = records[row_index]
            input_series = parse_feature_series(str(record.get("input", "")))
            gold_series = parse_feature_series(str(record.get("gold_output", "")))
            pred_series = parse_feature_series(str(record.get("pred_output", "")))
            parsed_rows.append((input_series, gold_series, pred_series))
            for series in (input_series, gold_series, pred_series):
                for values in series.values():
                    gene_features.update(feature for feature in values if feature not in geometry)

        for input_series, gold_series, pred_series in parsed_rows:
            _accumulate_feature_series(original_acc, input_series, gene_features)
            _accumulate_feature_series(original_acc, gold_series, gene_features)
            _accumulate_feature_series(predicted_acc, pred_series, gene_features)

        original = _mean_feature_series(original_acc)
        predicted = _mean_feature_series(predicted_acc)
        original_times = np.array(sorted(original), dtype=int)
        prediction_times = np.array(sorted(set(original) & set(predicted)), dtype=int)
        if prediction_times.size < min_prediction_points or original_times.size < prediction_times.size:
            continue

        feature_scores: Dict[str, float] = {}
        feature_absolute_scores: Dict[str, float] = {}
        feature_correlations: Dict[str, float] = {}
        feature_nrmse: Dict[str, float] = {}
        aligned_truth: Dict[str, np.ndarray] = {}
        aligned_pred: Dict[str, np.ndarray] = {}
        gene_windows: Dict[str, Tuple[int, int, int]] = {}
        all_features = set()
        for time_idx in prediction_times:
            all_features.update(original[int(time_idx)])
            all_features.update(predicted[int(time_idx)])
        for feature in sorted(all_features):
            is_gene = feature not in geometry
            y = np.array(
                [original[int(t)].get(feature, 0.0 if is_gene else np.nan) for t in prediction_times],
                dtype=float,
            )
            p = np.array(
                [predicted[int(t)].get(feature, 0.0 if is_gene else np.nan) for t in prediction_times],
                dtype=float,
            )
            score_window: Optional[Tuple[int, int, int]] = None
            if is_gene and zero_mode == "filter":
                score_window = gene_active_window(y)
                if score_window is None:
                    continue
                start, stop, _active_count = score_window
                evaluation_y = y[start:stop]
                evaluation_p = p[start:stop]
            else:
                evaluation_y = y
                evaluation_p = p
            combined_score = visual_similarity_score(evaluation_y, evaluation_p)
            absolute_score = absolute_similarity_score(evaluation_y, evaluation_p)
            correlation, nrmse = shape_and_magnitude_metrics(evaluation_y, evaluation_p)
            if ranking_mode == "pearson":
                score = correlation
            elif ranking_mode == "absolute":
                score = absolute_score
            else:
                score = combined_score
            if np.isfinite(score) and np.isfinite(nrmse):
                feature_scores[feature] = score
                feature_absolute_scores[feature] = absolute_score
                feature_correlations[feature] = correlation
                feature_nrmse[feature] = nrmse
                aligned_truth[feature] = y
                aligned_pred[feature] = p
                if score_window is not None:
                    start, stop, active_count = score_window
                    gene_windows[feature] = (
                        int(prediction_times[start]),
                        int(prediction_times[stop - 1]),
                        active_count,
                    )

        if any(feature not in feature_scores for feature in geometry):
            continue
        gene_scores: List[Tuple[str, float]] = []
        for feature, score in feature_scores.items():
            if feature in geometry:
                continue
            y = aligned_truth[feature]
            if np.max(np.abs(y)) <= 1e-6 or np.std(y) <= 1e-7:
                continue
            gene_scores.append((feature, score))
        if ranking_mode == "absolute":
            gene_scores.sort(
                key=lambda item: (item[1], -feature_nrmse[item[0]]),
                reverse=True,
            )
        else:
            gene_scores.sort(key=lambda item: item[1], reverse=True)
        best_genes = gene_scores[:top_k_genes]
        if len(best_genes) < top_k_genes:
            continue

        original_values: Dict[str, np.ndarray] = {}
        predicted_values: Dict[str, np.ndarray] = {}
        selected_features = list(geometry) + [gene for gene, _ in best_genes]
        for feature in selected_features:
            is_gene = feature not in geometry
            original_values[feature] = np.array(
                [original[int(t)].get(feature, 0.0 if is_gene else np.nan) for t in original_times],
                dtype=float,
            )
            predicted_values[feature] = np.array(
                [
                    predicted[int(t)].get(feature, 0.0 if is_gene else np.nan)
                    for t in prediction_times
                ],
                dtype=float,
            )

        geometry_score = float(np.mean([feature_scores[feature] for feature in geometry]))
        gene_score = float(np.mean([score for _, score in best_genes]))
        selected_gene_names = [gene for gene, _ in best_genes]
        geometry_nrmse = float(np.mean([feature_nrmse[feature] for feature in geometry]))
        gene_nrmse = float(np.mean([feature_nrmse[gene] for gene in selected_gene_names]))
        candidates.append(
            {
                "cell_match": cell_key,
                "row_count": len(row_indices),
                "original_times": original_times,
                "prediction_times": prediction_times,
                "original_values": original_values,
                "predicted_values": predicted_values,
                "feature_scores": feature_scores,
                "feature_absolute_scores": feature_absolute_scores,
                "feature_correlations": feature_correlations,
                "feature_nrmse": feature_nrmse,
                "best_genes": best_genes,
                "gene_windows": gene_windows,
                "zero_mode": zero_mode,
                "ranking_mode": ranking_mode,
                "overall_score": 0.5 * geometry_score + 0.5 * gene_score,
                "overall_nrmse": 0.5 * geometry_nrmse + 0.5 * gene_nrmse,
            }
        )
    if ranking_mode == "absolute":
        candidates.sort(
            key=lambda item: (float(item["overall_score"]), -float(item["overall_nrmse"])),
            reverse=True,
        )
    else:
        candidates.sort(key=lambda item: float(item["overall_score"]), reverse=True)
    return candidates


def plot_lifecycle_candidate(
    candidate: Dict[str, object],
    save_path: str,
    candidate_number: int,
    include_input_context: bool = False,
) -> None:
    """Plot the complete reconstructed lifecycle for one selected cell."""
    original_times = np.asarray(candidate["original_times"], dtype=int)
    prediction_times = np.asarray(candidate["prediction_times"], dtype=int)
    original_values = candidate["original_values"]
    predicted_values = candidate["predicted_values"]
    feature_scores = candidate["feature_scores"]
    feature_absolute_scores = candidate.get("feature_absolute_scores", {})
    feature_correlations = candidate.get("feature_correlations", {})
    feature_nrmse = candidate.get("feature_nrmse", {})
    best_genes = candidate["best_genes"]
    gene_windows = candidate.get("gene_windows", {})
    zero_mode = str(candidate.get("zero_mode", "include"))
    ranking_mode = str(candidate.get("ranking_mode", "combined"))
    cell_match = candidate["cell_match"]
    assert isinstance(original_values, dict)
    assert isinstance(predicted_values, dict)
    assert isinstance(feature_scores, dict)
    assert isinstance(feature_absolute_scores, dict)
    assert isinstance(feature_correlations, dict)
    assert isinstance(feature_nrmse, dict)
    assert isinstance(best_genes, list)
    assert isinstance(gene_windows, dict)
    assert isinstance(cell_match, tuple)

    if include_input_context or prediction_times.size == 0:
        original_plot_mask = np.ones(original_times.shape, dtype=bool)
    else:
        # The leading points are model inputs, not forecast targets.  Hide them
        # so both curves begin at the first time for which a prediction exists.
        original_plot_mask = original_times >= int(np.min(prediction_times))
    feature_specs: List[Tuple[str, str]] = [
        ("Volume", "volume"),
        ("Surface area", "surface_area"),
        ("Age", "age"),
    ]
    for gene, _score in best_genes:
        feature_specs.append((italic_gene_label(gene), gene))

    base_w, base_h = div_ts_figsize(DIV_TS_H_3X2_TRENDS)
    fig, axes = plt.subplots(3, 2, figsize=(base_w * PLOT_WIDTH_SCALE, base_h))
    axes = axes.flatten()
    for ax, (title, feature) in zip(axes, feature_specs):
        is_gene = feature not in {"volume", "surface_area", "age"}
        y_all = np.asarray(original_values[feature], dtype=float)
        feature_original_mask = original_plot_mask.copy()
        feature_prediction_mask = np.ones(prediction_times.shape, dtype=bool)
        if zero_mode == "filter" and is_gene:
            window_start, window_end, _active_count = gene_windows[feature]
            feature_original_mask &= (original_times >= window_start) & (original_times <= window_end)
            feature_prediction_mask &= (prediction_times >= window_start) & (prediction_times <= window_end)
        feature_original_times = original_times[feature_original_mask]
        y = y_all[feature_original_mask]
        p_all = np.asarray(predicted_values[feature], dtype=float)
        p = p_all[feature_prediction_mask]
        feature_prediction_times = prediction_times[feature_prediction_mask]
        ax.plot(
            feature_original_times,
            y,
            marker="o",
            markersize=2.5,
            linewidth=1.6,
            label="Observed",
            color="#1f77b4",
        )
        if feature_prediction_times.size:
            full_prediction_times = np.arange(
                int(np.min(feature_prediction_times)),
                int(np.max(feature_prediction_times)) + 1,
                dtype=int,
            )
            full_prediction_values = np.full(full_prediction_times.shape, np.nan, dtype=float)
            by_time = {int(t): float(p[i]) for i, t in enumerate(feature_prediction_times)}
            for i, time_idx in enumerate(full_prediction_times):
                if int(time_idx) in by_time:
                    full_prediction_values[i] = by_time[int(time_idx)]
            ax.plot(
                full_prediction_times,
                full_prediction_values,
                marker="s",
                markersize=3.0,
                linewidth=2.0,
                label="Predicted",
                color="#ff7f0e",
            )
        if ranking_mode == "pearson":
            ax.set_title(
                f"{title}  (Pearson r = {float(feature_correlations[feature]):.3f})"
            )
        elif ranking_mode == "absolute":
            ax.set_title(
                f"{title}  (NRMSE = {float(feature_nrmse[feature]):.3f})"
            )
        else:
            ax.set_title(f"{title}  (Combined similarity = {float(feature_scores[feature]):.3f})")
        ax.xaxis.set_major_locator(MaxNLocator(10, integer=True))
        ax.grid(True, alpha=0.25)
        finite = np.concatenate([y[np.isfinite(y)], p[np.isfinite(p)]])
        if finite.size:
            span = float(np.ptp(finite))
            pad = max(0.10 * span, 0.03 * max(float(np.max(np.abs(finite))), 1e-6))
            ax.set_ylim(float(np.min(finite)) - pad, float(np.max(finite)) + pad)
    for ax in axes[len(feature_specs):]:
        ax.set_visible(False)

    fig.supxlabel("Time point", fontsize=PLOT_FONT_SIZE)
    fig.supylabel("Feature value", fontsize=PLOT_FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(
        f"Cell {cell_match[1]}",
        y=0.955,
        fontsize=PLOT_FONT_SIZE + 2,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.10, top=0.89, wspace=0.14, hspace=0.43)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_closest_lifecycle_candidates(
    results_file: str,
    output_dir: str,
    candidate_count: int,
    top_k_genes: int,
    alive_dir: str,
    min_prediction_points: int,
    zero_mode: str = "include",
    ranking_mode: str = "combined",
    include_input_context: bool = False,
) -> None:
    """Generate ranked whole-cell plots by stitching overlapping forecast windows."""
    records, truncated = load_complete_prediction_records(results_file)
    record_matches = match_prediction_records_to_alive_cells(records, alive_dir)
    candidates = build_lifecycle_candidates(
        records=records,
        record_matches=record_matches,
        top_k_genes=top_k_genes,
        min_prediction_points=min_prediction_points,
        zero_mode=zero_mode,
        ranking_mode=ranking_mode,
    )
    if not candidates:
        raise ValueError(
            "No matched cells had enough overlapping prediction windows for a whole-lifecycle plot."
        )
    selected = candidates[:candidate_count]
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "lifecycle_candidate_scores.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "candidate",
                "ranking_mode",
                "zero_mode",
                "sample",
                "cell",
                "ranking_score",
                "mean_nrmse",
                "original_points",
                "predicted_points",
                "overlapping_windows",
                "genes",
                "gene_active_windows",
                "feature_metrics",
                "output_file",
            ]
        )
        for candidate_number, candidate in enumerate(selected, 1):
            output_name = f"whole_lifecycle_candidate_{candidate_number:02d}.png"
            output_path = os.path.join(output_dir, output_name)
            plot_lifecycle_candidate(
                candidate,
                output_path,
                candidate_number,
                include_input_context=include_input_context,
            )
            sample_id, cell_name = candidate["cell_match"]
            genes = ";".join(gene for gene, _ in candidate["best_genes"])
            gene_windows = candidate.get("gene_windows", {})
            feature_absolute_scores = candidate.get("feature_absolute_scores", {})
            feature_correlations = candidate.get("feature_correlations", {})
            feature_nrmse = candidate.get("feature_nrmse", {})
            window_summary = ";".join(
                f"{gene}:{start}-{end} ({active_count} active)"
                for gene, (start, end, active_count) in gene_windows.items()
                if gene in {selected_gene for selected_gene, _ in candidate["best_genes"]}
            )
            selected_features = ["volume", "surface_area", "age"] + [
                gene for gene, _ in candidate["best_genes"]
            ]
            if ranking_mode == "absolute":
                feature_summary = ";".join(
                    f"{feature}:absolute={float(feature_absolute_scores[feature]):.4f},"
                    f"NRMSE={float(feature_nrmse[feature]):.4f}"
                    for feature in selected_features
                )
            elif ranking_mode == "pearson":
                feature_summary = ";".join(
                    f"{feature}:r={float(feature_correlations[feature]):.4f}"
                    for feature in selected_features
                )
            else:
                feature_summary = ";".join(
                    f"{feature}:r={float(feature_correlations[feature]):.4f},"
                    f"NRMSE={float(feature_nrmse[feature]):.4f}"
                    for feature in selected_features
                )
            original_times = np.asarray(candidate["original_times"], dtype=int)
            prediction_times = np.asarray(candidate["prediction_times"], dtype=int)
            if include_input_context or prediction_times.size == 0:
                plotted_original_points = int(original_times.size)
            else:
                plotted_original_points = int(
                    np.sum(original_times >= int(np.min(prediction_times)))
                )
            writer.writerow(
                [
                    candidate_number,
                    ranking_mode,
                    zero_mode,
                    sample_id,
                    cell_name,
                    f"{float(candidate['overall_score']):.6f}",
                    f"{float(candidate['overall_nrmse']):.6f}",
                    plotted_original_points,
                    len(candidate["prediction_times"]),
                    candidate["row_count"],
                    genes,
                    window_summary,
                    feature_summary,
                    output_name,
                ]
            )
            print(f"Saved lifecycle candidate {candidate_number}: {output_path}")
    print(
        f"Recovered records={len(records)}, matched records={len(record_matches)}, "
        f"eligible lifecycles={len(candidates)}, truncated_file={truncated}"
    )
    print(f"Saved lifecycle candidate summary: {summary_path}")


def main() -> None:
    """Generate whole-lifecycle candidates with the streamlined CLI."""
    parser = argparse.ArgumentParser(
        description=(
            "Stitch overlapping timeseries forecasts into whole-cell lifecycles "
            "and plot the cells with the closest original/predicted curves."
        )
    )
    parser.add_argument(
        "--results_file",
        type=str,
        default="baseline_results/timeseries_allgenes/mlp_small_timeseries_allgenes_seed42_test.json",
        help="Path to the timeseries prediction JSON.",
    )
    parser.add_argument(
        "--top_k_genes",
        type=int,
        default=3,
        help=(
            "Number of non-flat genes selected by the requested ranking metric; "
            "the 3x2 layout supports 1 to 3 (default: 3)."
        ),
    )
    parser.add_argument(
        "--candidate_count",
        type=int,
        default=6,
        help="Number of distinct whole-lifecycle candidates to save (default: 6).",
    )
    parser.add_argument(
        "--candidate_dir",
        type=str,
        default="plots/timeseries_feature_trends",
        help="Parent output directory for the zero-handling comparison folders.",
    )
    parser.add_argument(
        "--zero_mode",
        choices=("both", "include", "filter"),
        default="both",
        help=(
            "Generate both versions (default), include all zero-valued periods, "
            "or score/plot genes only within their original active windows."
        ),
    )
    parser.add_argument(
        "--ranking_mode",
        choices=("both", "absolute", "pearson", "combined"),
        default="both",
        help=(
            "Generate pure absolute and pure Pearson rankings (default), or "
            "generate only one metric family; combined uses the calibrated "
            "65%% absolute + 35%% trend composite."
        ),
    )
    parser.add_argument(
        "--alive_dir",
        type=str,
        default="data/raw",
        help="Directory containing sample_N_alive.json files for cell matching.",
    )
    parser.add_argument(
        "--min_lifecycle_points",
        type=int,
        default=20,
        help="Minimum predicted timepoints required for a candidate (default: 20).",
    )
    parser.add_argument(
        "--include_input_context",
        action="store_true",
        help=(
            "Include original-only input points before the first forecast. "
            "By default, both curves start at the first predicted timepoint."
        ),
    )
    args = parser.parse_args()

    if not os.path.isfile(args.results_file):
        raise FileNotFoundError(f"Results file not found: {args.results_file}")
    if args.candidate_count <= 0:
        raise ValueError("--candidate_count must be positive.")
    if not 1 <= args.top_k_genes <= 3:
        raise ValueError("--top_k_genes must be between 1 and 3.")
    if args.min_lifecycle_points <= 0:
        raise ValueError("--min_lifecycle_points must be positive.")

    zero_modes = ("include", "filter") if args.zero_mode == "both" else (args.zero_mode,)
    output_names = {"include": "with_zeros", "filter": "filtered_zeros"}
    ranking_output_dirs = {
        "absolute": "absolute_ranked",
        "combined": "combined_ranked",
        "pearson": "pearson_ranked",
    }
    ranking_modes = ("absolute", "pearson") if args.ranking_mode == "both" else (args.ranking_mode,)
    for ranking_mode in ranking_modes:
        ranking_subdir = ranking_output_dirs[ranking_mode]
        output_parent = (
            os.path.join(args.candidate_dir, ranking_subdir)
            if ranking_subdir
            else args.candidate_dir
        )
        for zero_mode in zero_modes:
            generate_closest_lifecycle_candidates(
                results_file=args.results_file,
                output_dir=os.path.join(output_parent, output_names[zero_mode]),
                candidate_count=args.candidate_count,
                top_k_genes=args.top_k_genes,
                alive_dir=args.alive_dir,
                min_prediction_points=args.min_lifecycle_points,
                zero_mode=zero_mode,
                ranking_mode=ranking_mode,
                include_input_context=args.include_input_context,
            )


if __name__ == "__main__":
    main()
