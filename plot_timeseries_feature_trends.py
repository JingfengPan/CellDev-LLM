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
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def italic_gene_label(gene) -> str:
    """'Gene dpy-30' with the gene name in italics and a real hyphen (no math-mode minus)."""
    parts = [p.replace("_", r"\_") for p in str(gene).split("-")]
    return "Gene " + "-".join(rf"$\it{{{p}}}$" for p in parts if p != "")

from matplotlib.ticker import MaxNLocator

from plot_style import (
    PLOT_FONT_SIZE,
    DIV_TS_H_3X2_TRENDS,
    apply_plot_style,
    div_ts_figsize,
)

apply_plot_style()

DEFAULT_ALIVE_JSON = os.path.join("data", "raw", "sample_1_alive.json")
DEFAULT_TEST_SEEDS = [42, 43, 44, 45, 46]
MIN_VALID_NONZERO_GENES = 3
PLOT_WIDTH_SCALE = 1.5
GENE_ZERO_EPS = 1e-8
MIN_ACTIVE_GENE_POINTS = 5
ACTIVE_WINDOW_PADDING = 2
VISUAL_ABSOLUTE_WEIGHT = 0.65
VISUAL_TREND_WEIGHT = 0.35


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


def score_prediction_record(
    record: Dict,
    top_k_genes: int,
) -> Optional[Dict[str, object]]:
    """Score one output window and retain its visually closest gene curves."""
    truth = parse_feature_series(str(record.get("gold_output", "")))
    pred = parse_feature_series(str(record.get("pred_output", "")))
    times = sorted(set(truth) & set(pred))
    if len(times) < 3:
        return None

    common_features = set.intersection(
        *(set(truth[t]) & set(pred[t]) for t in times)
    )
    geometry_names = [name for name in ("volume", "surface_area", "age") if name in common_features]
    if len(geometry_names) < 3:
        return None

    feature_scores: Dict[str, float] = {}
    truth_values: Dict[str, np.ndarray] = {}
    pred_values: Dict[str, np.ndarray] = {}
    for feature in sorted(common_features):
        y = np.array([truth[t][feature] for t in times], dtype=float)
        p = np.array([pred[t][feature] for t in times], dtype=float)
        score = visual_similarity_score(y, p)
        if np.isfinite(score):
            feature_scores[feature] = score
            truth_values[feature] = y
            pred_values[feature] = p

    gene_scores: List[Tuple[str, float]] = []
    for feature, score in feature_scores.items():
        if feature in {"volume", "surface_area", "age"}:
            continue
        y = truth_values[feature]
        if np.max(np.abs(y)) <= 1e-6 or np.std(y) <= 1e-7:
            continue
        gene_scores.append((feature, score))
    gene_scores.sort(key=lambda item: item[1], reverse=True)
    best_genes = gene_scores[:top_k_genes]
    if len(best_genes) < top_k_genes:
        return None

    geometry_scores = [feature_scores[name] for name in geometry_names if name in feature_scores]
    if not geometry_scores:
        return None
    overall = 0.5 * float(np.mean(geometry_scores)) + 0.5 * float(
        np.mean([score for _, score in best_genes])
    )
    return {
        "record": record,
        "times": np.array(times, dtype=int),
        "truth_values": truth_values,
        "pred_values": pred_values,
        "feature_scores": feature_scores,
        "best_genes": best_genes,
        "overall_score": overall,
    }


def match_candidates_to_alive_cells(
    candidates: List[Dict[str, object]],
    alive_dir: str,
) -> Dict[int, Tuple[int, str]]:
    """Match candidate output windows to raw sample/cell names using geometry."""
    targets: Dict[Tuple[int, float, float], List[int]] = {}
    for candidate_idx, candidate in enumerate(candidates):
        times = candidate["times"]
        truth_values = candidate["truth_values"]
        if not isinstance(times, np.ndarray) or not isinstance(truth_values, dict):
            continue
        if "volume" not in truth_values or "surface_area" not in truth_values:
            continue
        key = (
            int(times[0]),
            round(float(truth_values["volume"][0]), 4),
            round(float(truth_values["surface_area"][0]), 4),
        )
        targets.setdefault(key, []).append(candidate_idx)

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
                m_cell = cell_re.match(line.rstrip("\r\n"))
                if m_cell:
                    current_cell = m_cell.group(1)
                    current_time = None
                    continue
                m_time = time_re.match(line.rstrip("\r\n"))
                if m_time:
                    current_time = int(m_time.group(1))
                    volume = None
                    surface_area = None
                    continue
                if current_time is None or current_time not in target_times:
                    continue
                m_value = value_re.match(line.rstrip("\r\n"))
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
                for candidate_idx in targets.get(key, []):
                    matches[candidate_idx] = (sample_id, current_cell)
        if len(matches) == len(candidates):
            break
    return matches


def plot_record_candidate(
    candidate: Dict[str, object],
    save_path: str,
    candidate_number: int,
    row_index: int,
    cell_match: Optional[Tuple[int, str]],
) -> None:
    """Plot one closest forecast-window candidate in the reference 3x2 style."""
    times = candidate["times"]
    truth_values = candidate["truth_values"]
    pred_values = candidate["pred_values"]
    feature_scores = candidate["feature_scores"]
    best_genes = candidate["best_genes"]
    assert isinstance(times, np.ndarray)
    assert isinstance(truth_values, dict)
    assert isinstance(pred_values, dict)
    assert isinstance(feature_scores, dict)
    assert isinstance(best_genes, list)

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
        y = np.asarray(truth_values[feature], dtype=float)
        p = np.asarray(pred_values[feature], dtype=float)
        ax.plot(times, y, marker="o", markersize=5, linewidth=2.0, label="Original", color="#1f77b4")
        ax.plot(times, p, marker="s", markersize=5, linewidth=2.0, label="Predicted", color="#ff7f0e")
        ax.fill_between(times, y, p, color="#7f7f7f", alpha=0.10, linewidth=0)
        ax.set_title(f"{title}  (similarity={float(feature_scores[feature]):.3f})")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(True, alpha=0.25)
        finite = np.concatenate([y[np.isfinite(y)], p[np.isfinite(p)]])
        if finite.size:
            span = float(np.ptp(finite))
            pad = max(0.12 * span, 0.04 * max(float(np.max(np.abs(finite))), 1e-6))
            ax.set_ylim(float(np.min(finite)) - pad, float(np.max(finite)) + pad)
    for ax in axes[len(feature_specs):]:
        ax.set_visible(False)

    label = f"row {row_index}"
    if cell_match is not None:
        label = f"sample {cell_match[0]}, cell {cell_match[1]}"
    fig.supxlabel("Time", fontsize=PLOT_FONT_SIZE)
    fig.supylabel("Feature value", fontsize=PLOT_FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle(
        f"Closest-line candidate {candidate_number}: {label} | visual score={float(candidate['overall_score']):.3f}",
        y=0.955,
        fontsize=PLOT_FONT_SIZE + 2,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.10, top=0.89, wspace=0.14, hspace=0.43)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_closest_record_candidates(
    results_file: str,
    output_dir: str,
    candidate_count: int,
    top_k_genes: int,
    alive_dir: str,
) -> None:
    """Rank complete forecast windows and save several visually closest plots."""
    records, truncated = load_complete_prediction_records(results_file)
    scored: List[Tuple[int, Dict[str, object]]] = []
    for row_index, record in enumerate(records):
        candidate = score_prediction_record(record, top_k_genes=top_k_genes)
        if candidate is not None:
            scored.append((row_index, candidate))
    scored.sort(key=lambda item: float(item[1]["overall_score"]), reverse=True)
    if not scored:
        raise ValueError("No prediction windows had enough aligned, non-flat features to plot.")

    pool = scored[: max(candidate_count * 12, candidate_count)]
    cell_matches = match_candidates_to_alive_cells([candidate for _, candidate in pool], alive_dir)
    selected: List[Tuple[int, Dict[str, object], Optional[Tuple[int, str]]]] = []
    seen_cells = set()
    for pool_idx, (row_index, candidate) in enumerate(pool):
        cell_match = cell_matches.get(pool_idx)
        identity = cell_match if cell_match is not None else (0, f"row-{row_index}")
        if identity in seen_cells:
            continue
        seen_cells.add(identity)
        selected.append((row_index, candidate, cell_match))
        if len(selected) >= candidate_count:
            break

    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, "candidate_scores.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate", "row_index", "sample", "cell", "visual_score", "genes", "output_file"])
        for candidate_number, (row_index, candidate, cell_match) in enumerate(selected, 1):
            output_name = f"closest_line_candidate_{candidate_number:02d}.png"
            output_path = os.path.join(output_dir, output_name)
            plot_record_candidate(candidate, output_path, candidate_number, row_index, cell_match)
            genes = ";".join(gene for gene, _ in candidate["best_genes"])
            sample = cell_match[0] if cell_match is not None else ""
            cell = cell_match[1] if cell_match is not None else ""
            writer.writerow([
                candidate_number,
                row_index,
                sample,
                cell,
                f"{float(candidate['overall_score']):.6f}",
                genes,
                output_name,
            ])
            print(f"Saved candidate {candidate_number}: {output_path}")
    print(f"Recovered complete prediction records: {len(records)} (truncated_file={truncated})")
    print(f"Saved candidate summary: {summary_path}")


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


def infer_gene_order_from_outputs(predictions: List[Dict]) -> List[str]:
    """Infer gene order from output texts using the same sorted convention as training scripts."""
    genes = set()
    for item in predictions:
        text = item.get("gold_output", "")
        for block in text.split("|"):
            for gene_name in re.findall(r"gene_([\w.-]+)=", block):
                genes.add(gene_name)
    return sorted(genes)


def _is_valid_alive_record(rec: object) -> bool:
    """Same geometry rule as generate_dataset.DatasetGenerator.is_valid_timepoint."""
    if not isinstance(rec, dict):
        return False
    volume = rec.get("volume")
    surface_area = rec.get("surface_area")
    if volume is None or surface_area is None:
        return False
    if volume == 0 or surface_area == 0:
        return False
    return True


def _alive_record_to_vec(rec: Dict, genes: List[str]) -> np.ndarray:
    """Volume, surface_area, age, then genes (promoters ∪ proteins), matching dataset convention."""
    volume = rec.get("volume")
    surface_area = rec.get("surface_area")
    age = rec.get("age")
    vol_f = float(volume) if volume is not None else 0.0
    sa_f = float(surface_area) if surface_area is not None else 0.0
    age_f = float(int(round(float(age)))) if age is not None else 0.0
    promoters = rec.get("promoters") or {}
    proteins = rec.get("proteins") or {}
    if not isinstance(promoters, dict):
        promoters = {}
    if not isinstance(proteins, dict):
        proteins = {}
    vec: List[float] = [vol_f, sa_f, age_f]
    for g in genes:
        gv = promoters.get(g)
        if gv is None:
            gv = proteins.get(g)
        vec.append(float(gv) if gv is not None else 0.0)
    return np.array(vec, dtype=float)


def load_alive_cell_time_data(alive_path: str, cell_name: str) -> Optional[Dict[str, object]]:
    """Load one cell's time→state map from a large sample_N_alive.json (streams with ijson if available)."""
    if not os.path.isfile(alive_path):
        return None
    try:
        import ijson  # type: ignore
    except ImportError:
        with open(alive_path, "r") as f:
            full = json.load(f)
        if not isinstance(full, dict):
            return None
        raw = full.get(cell_name)
        return raw if isinstance(raw, dict) else None
    with open(alive_path, "rb") as f:
        for k, v in ijson.kvitems(f, ""):
            if k == cell_name and isinstance(v, dict):
                return v
    return None


def load_alive_sample_data(alive_path: str) -> Optional[Dict[str, object]]:
    """Load full sample_N_alive.json once (used to avoid repeated full-file scans)."""
    if not os.path.isfile(alive_path):
        return None
    with open(alive_path, "r") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        return None
    return obj


def alive_cell_dict_to_trajectory(
    cell_time_data: Dict[str, object],
    genes: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (time_indices[T], values[T, vec_dim]) for all geometry-valid timepoints, sorted by time."""
    vec_dim = 3 + len(genes)
    time_points = sorted(cell_time_data.keys(), key=int)
    times_list: List[int] = []
    rows: List[np.ndarray] = []
    for t_str in time_points:
        rec = cell_time_data.get(t_str)
        if not _is_valid_alive_record(rec):
            continue
        times_list.append(int(t_str))
        rows.append(_alive_record_to_vec(rec, genes))  # type: ignore[arg-type]
    if not rows:
        return np.zeros((0,), dtype=int), np.zeros((0, vec_dim), dtype=float)
    return np.array(times_list, dtype=int), np.vstack(rows)


def resolve_alive_json_path(template_path: str, sample_id: int) -> str:
    """Use directory of ``template_path`` and ``sample_{sample_id}_alive.json``."""
    d = os.path.dirname(os.path.abspath(template_path))
    return os.path.join(d, f"sample_{int(sample_id)}_alive.json")


def read_test_jsonl_row(test_jsonl: str, row_index: int) -> Optional[Dict]:
    """Return the JSON object at 0-based line ``row_index`` (same order as baseline test arrays)."""
    if not test_jsonl or not os.path.isfile(test_jsonl):
        return None
    with open(test_jsonl, "r") as f:
        for i, line in enumerate(f):
            if i == row_index:
                return json.loads(line)
    return None


def find_test_jsonl_row_by_gold_output(test_jsonl: str, gold_output: str) -> Optional[Tuple[int, Dict]]:
    """Find a row whose ``output`` field equals ``gold_output`` (whitespace-stripped)."""
    if not test_jsonl or not os.path.isfile(test_jsonl) or not gold_output:
        return None
    gold_norm = gold_output.strip()
    with open(test_jsonl, "r") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if str(row.get("output", "")).strip() == gold_norm:
                return i, row
    return None


def enrich_cell_sample_from_test_jsonl(
    test_jsonl: str,
    sample_idx: int,
    predictions: List[Dict],
) -> Tuple[str, int, Optional[int]]:
    """Fill ``cell`` / ``sample`` from the test jsonl when baseline JSON omits them.

    Returns ``(cell_name, sample_id, jsonl_row_index_used)``.
    Tries same-index row first, then matching ``gold_output`` to jsonl ``output``.
    """
    cell_name = ""
    sample_id = 1
    jsonl_i: Optional[int] = None
    row: Optional[Dict] = None
    if test_jsonl and os.path.isfile(test_jsonl):
        row = read_test_jsonl_row(test_jsonl, sample_idx)
        if row is not None:
            jsonl_i = sample_idx
        elif predictions and 0 <= sample_idx < len(predictions):
            gold = str(predictions[sample_idx].get("gold_output", ""))
            hit = find_test_jsonl_row_by_gold_output(test_jsonl, gold)
            if hit is not None:
                jsonl_i, row = hit
                if jsonl_i != sample_idx:
                    print(
                        f"[WARN] test jsonl row index {jsonl_i} matches gold_output, "
                        f"but differs from results row {sample_idx}. Using jsonl metadata from row {jsonl_i}.",
                        file=sys.stderr,
                    )
    if row:
        c = row.get("cell")
        if c is not None and str(c).strip():
            cell_name = str(c).strip()
        try:
            sample_id = int(row.get("sample", sample_id))
        except (TypeError, ValueError):
            pass
    return cell_name, sample_id, jsonl_i


def load_test_jsonl_metadata(test_jsonl: str) -> List[Dict[str, object]]:
    """Load per-row metadata from test jsonl."""
    rows: List[Dict[str, object]] = []
    if not test_jsonl or not os.path.isfile(test_jsonl):
        return rows
    with open(test_jsonl, "r") as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            rows.append(
                {
                    "row_index": i,
                    "sample": int(rec.get("sample", 1)),
                    "cell": str(rec.get("cell", "")),
                    "output_times": parse_time_indices_from_timeseries_text(str(rec.get("output", ""))),
                }
            )
    return rows


def load_multi_seed_test_metadata(base_dir: str, seeds: List[int]) -> Tuple[List[Dict[str, object]], Dict[Tuple[int, str], List[int]]]:
    """Load seed42 row mapping plus merged output-time coverage from multiple seeds."""
    base_rows: List[Dict[str, object]] = []
    merged_times: Dict[Tuple[int, str], set[int]] = {}
    for seed in seeds:
        p = os.path.join(base_dir, f"timeseries_allgenes_test_seed{seed}.jsonl")
        rows = load_test_jsonl_metadata(p)
        if seed == 42:
            base_rows = rows
        for r in rows:
            key = (int(r["sample"]), str(r["cell"]))
            merged_times.setdefault(key, set()).update(int(t) for t in r["output_times"])  # type: ignore[index]
    merged_times_sorted: Dict[Tuple[int, str], List[int]] = {
        k: sorted(v) for k, v in merged_times.items()
    }
    return base_rows, merged_times_sorted


def _forecast_blocks_for_cell_score(
    y_slice: np.ndarray,
    p_slice: np.ndarray,
    num_timepoints: int,
    vec_dim: int,
    score_scope: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Subset forecast tensors for cell ranking: all features or gene columns only (per time block)."""
    width = num_timepoints * vec_dim
    y_sub = y_slice[:, :width]
    p_sub = p_slice[:, :width]
    if score_scope == "all":
        return y_sub, p_sub
    if score_scope == "genes_only":
        cols: List[int] = []
        for j in range(num_timepoints):
            start = j * vec_dim + 3
            end = (j + 1) * vec_dim
            cols.extend(range(start, end))
        return y_sub[:, cols], p_sub[:, cols]
    raise ValueError(f"Unknown score_scope: {score_scope!r}")


def _cell_aggregate_error(y_s: np.ndarray, p_s: np.ndarray, metric: str) -> float:
    if metric == "mae":
        return float(np.nanmean(np.abs(y_s - p_s)))
    if metric == "rmse":
        return float(np.sqrt(np.nanmean((y_s - p_s) ** 2)))
    if metric == "mse":
        return float(np.nanmean((y_s - p_s) ** 2))
    raise ValueError(f"Unknown cell metric: {metric!r}")


def select_best_cell_key(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    cell_keys: List[Tuple[int, str]],
    num_timepoints: int,
    vec_dim: int,
    metric: str = "mse",
    score_scope: str = "all",
) -> Tuple[Tuple[int, str], float]:
    """Pick (sample_id, cell_name) with the best average forecast error over all its rows."""
    grouped: Dict[Tuple[int, str], List[int]] = {}
    for i, key in enumerate(cell_keys):
        grouped.setdefault(key, []).append(i)
    if not grouped:
        return (1, ""), float("nan")

    best_key: Tuple[int, str] = next(iter(grouped.keys()))
    best_score = float("inf")
    for key, idxs in grouped.items():
        y_slice = test_y[idxs, :]
        p_slice = test_pred[idxs, :]
        y_s, p_s = _forecast_blocks_for_cell_score(
            y_slice, p_slice, num_timepoints, vec_dim, score_scope
        )
        score = _cell_aggregate_error(y_s, p_s, metric)
        if np.isfinite(score) and score < best_score:
            best_score = score
            best_key = key
    return best_key, best_score


def rank_cell_keys_by_error(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    cell_keys: List[Tuple[int, str]],
    num_timepoints: int,
    vec_dim: int,
    metric: str = "mse",
    score_scope: str = "all",
) -> List[Tuple[Tuple[int, str], float]]:
    """Return all unique cell keys sorted by increasing forecast error."""
    grouped: Dict[Tuple[int, str], List[int]] = {}
    for i, key in enumerate(cell_keys):
        grouped.setdefault(key, []).append(i)
    ranked: List[Tuple[Tuple[int, str], float]] = []
    for key, idxs in grouped.items():
        y_slice = test_y[idxs, :]
        p_slice = test_pred[idxs, :]
        y_s, p_s = _forecast_blocks_for_cell_score(
            y_slice, p_slice, num_timepoints, vec_dim, score_scope
        )
        score = _cell_aggregate_error(y_s, p_s, metric)
        ranked.append((key, score))
    ranked.sort(key=lambda x: x[1])
    return ranked


def build_cell_predicted_series(
    row_indices: List[int],
    output_times_per_row: List[List[int]],
    test_y: np.ndarray,
    test_pred: np.ndarray,
    vec_dim: int,
    num_timepoints: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate overlapping row-level predictions into time-indexed series for one cell."""
    truth_acc: Dict[int, List[np.ndarray]] = {}
    pred_acc: Dict[int, List[np.ndarray]] = {}
    width = num_timepoints * vec_dim
    for row_i, r in enumerate(row_indices):
        t_list = output_times_per_row[row_i]
        if len(t_list) < num_timepoints:
            continue
        y_row = test_y[r, :width]
        p_row = test_pred[r, :width]
        for j in range(num_timepoints):
            t = int(t_list[j])
            s = j * vec_dim
            e = s + vec_dim
            truth_acc.setdefault(t, []).append(y_row[s:e])
            pred_acc.setdefault(t, []).append(p_row[s:e])
    times = sorted(truth_acc.keys())
    if not times:
        return (
            np.zeros((0,), dtype=int),
            np.zeros((0, vec_dim), dtype=float),
            np.zeros((0, vec_dim), dtype=float),
        )
    truth_series = np.vstack([np.nanmean(np.vstack(truth_acc[t]), axis=0) for t in times])
    pred_series = np.vstack([np.nanmean(np.vstack(pred_acc[t]), axis=0) for t in times])
    return np.array(times, dtype=int), truth_series, pred_series


def extract_selected_rows_from_json_array(
    json_path: str,
    array_key: str,
    row_indices: List[int],
) -> np.ndarray:
    """Stream-select specific rows from a large top-level JSON array field (e.g., test_pred)."""
    if not row_indices:
        return np.zeros((0, 0), dtype=float)
    try:
        import ijson  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "This operation requires ijson for streaming large JSON files. "
            "Please install ijson."
        ) from e
    targets = sorted(set(int(i) for i in row_indices))
    target_set = set(targets)
    max_target = targets[-1]
    rows_by_idx: Dict[int, np.ndarray] = {}
    with open(json_path, "rb") as f:
        for i, row in enumerate(ijson.items(f, f"{array_key}.item")):
            if i > max_target:
                break
            if i in target_set:
                rows_by_idx[i] = np.array(row, dtype=float)
                if len(rows_by_idx) == len(target_set):
                    break
    ordered = [rows_by_idx[i] for i in row_indices if i in rows_by_idx]
    if not ordered:
        return np.zeros((0, 0), dtype=float)
    return np.vstack(ordered)


def build_cell_pred_series_from_rows(
    pred_rows: np.ndarray,
    output_times_per_row: List[List[int]],
    vec_dim: int,
    num_timepoints: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate row-level predictions into one time-indexed prediction series."""
    pred_acc: Dict[int, List[np.ndarray]] = {}
    for row_i in range(pred_rows.shape[0]):
        t_list = output_times_per_row[row_i]
        max_j = min(num_timepoints, len(t_list), pred_rows.shape[1] // vec_dim)
        for j in range(max_j):
            t = int(t_list[j])
            s = j * vec_dim
            e = s + vec_dim
            pred_acc.setdefault(t, []).append(pred_rows[row_i, s:e])
    times = sorted(pred_acc.keys())
    if not times:
        return np.zeros((0,), dtype=int), np.zeros((0, vec_dim), dtype=float)
    pred_series = np.vstack([np.nanmean(np.vstack(pred_acc[t]), axis=0) for t in times])
    return np.array(times, dtype=int), pred_series


def truth_at_prediction_times_from_alive(
    alive_trajectory: Tuple[np.ndarray, np.ndarray],
    pred_times: np.ndarray,
) -> np.ndarray:
    """Get truth vectors at predicted absolute times from alive trajectory (NaN when missing)."""
    t_alive, y_alive = alive_trajectory
    by_t: Dict[int, np.ndarray] = {int(t): y_alive[i] for i, t in enumerate(t_alive)}
    rows: List[np.ndarray] = []
    vec_dim = y_alive.shape[1]
    for t in pred_times:
        v = by_t.get(int(t))
        if v is None:
            rows.append(np.full((vec_dim,), np.nan, dtype=float))
        else:
            rows.append(v.astype(float))
    return np.vstack(rows)


def select_best_genes_for_cell_series(
    y_series: np.ndarray,
    p_series: np.ndarray,
    genes: List[str],
    selection_metric: str,
    top_k: int,
) -> List[Tuple[str, float]]:
    """Rank genes on a single cell's full predicted time series, skipping all-zero/flat truth genes."""
    scored: List[Tuple[str, float]] = []
    fallback_mae: List[Tuple[str, float]] = []
    if y_series.size == 0 or p_series.size == 0:
        return scored
    for gene_idx, gene_name in enumerate(genes):
        col = 3 + gene_idx
        y = y_series[:, col].astype(float)
        p = p_series[:, col].astype(float)
        # User-requested filtering: skip genes whose truth is effectively all zeros/flat.
        if np.nanmax(np.abs(y)) < 1e-8:
            continue
        if np.nanstd(y) < 1e-10:
            continue
        mae = float(np.nanmean(np.abs(y - p)))
        fallback_mae.append((gene_name, mae))
        if selection_metric == "ccc":
            score = ccc_safe(y, p)
        elif selection_metric == "r2":
            score = r2_score_safe(y, p)
        else:
            score = pearson_corr_safe(y, p)
        if np.isfinite(score):
            scored.append((gene_name, float(score)))
    if scored:
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]
    # Fallback: keep non-zero truth genes and prefer smaller absolute error.
    fallback_mae.sort(key=lambda x: x[1])
    return [(g, -mae) for g, mae in fallback_mae[:top_k]]


def count_valid_nonzero_genes_for_cell_series(
    y_series: np.ndarray,
    p_series: np.ndarray,
    genes: List[str],
    selection_metric: str,
) -> int:
    """Count genes with non-zero/non-flat truth and finite score for this cell."""
    n_valid = 0
    if y_series.size == 0 or p_series.size == 0:
        return 0
    for gene_idx, _gene_name in enumerate(genes):
        col = 3 + gene_idx
        y = y_series[:, col].astype(float)
        p = p_series[:, col].astype(float)
        if np.nanmax(np.abs(y)) < 1e-8:
            continue
        if np.nanstd(y) < 1e-10:
            continue
        if selection_metric == "ccc":
            score = ccc_safe(y, p)
        elif selection_metric == "r2":
            score = r2_score_safe(y, p)
        else:
            score = pearson_corr_safe(y, p)
        if np.isfinite(score):
            n_valid += 1
    return n_valid


def parse_time_indices_from_timeseries_text(text: str) -> List[int]:
    """Ordered Time_* indices from each block in a dataset-style input/output string."""
    blocks = [b.strip() for b in re.split(r"\|", text) if "Time_" in b]
    out: List[int] = []
    for block in blocks:
        m = re.search(r"Time_(\d+)", block)
        if m:
            out.append(int(m.group(1)))
    return out


def parse_timeseries_output(output_text: str, genes: List[str]) -> np.ndarray:
    """Parse Time_* blocks into a flat vector [tp1_vec | tp2_vec | ...] (same as training/eval)."""
    blocks = [b.strip() for b in re.split(r"\|", output_text) if "Time_" in b]
    vec_dim = 3 + len(genes)
    all_vecs: List[np.ndarray] = []
    for block in blocks:
        state: Dict[str, float] = {}
        age = re.search(r"age=([\d.]+)", block)
        if age:
            state["age"] = float(int(round(float(age.group(1)))))
        vol = re.search(r"volume=([\d.]+)", block)
        if vol:
            state["volume"] = float(vol.group(1))
        sa = re.search(r"surface_area=([\d.]+)", block)
        if sa:
            state["surface_area"] = float(sa.group(1))
        for gene_name, gene_value in re.findall(r"gene_([\w.-]+)=([\d.]+)", block):
            state[f"gene_{gene_name}"] = float(gene_value)
        vec = [
            float(state.get("volume", 0.0)),
            float(state.get("surface_area", 0.0)),
            float(state.get("age", 0.0)),
        ]
        for g in genes:
            vec.append(float(state.get(f"gene_{g}", 0.0)))
        all_vecs.append(np.array(vec, dtype=float))
    if not all_vecs:
        return np.zeros((vec_dim,), dtype=float)
    return np.concatenate(all_vecs, axis=0)


def _truth_axis_labels_sequential(n_in: int, n_out: int) -> List[str]:
    """Chronological labels from the first plotted truth step: t+0 .. t+(n_in+n_out-1)."""
    total = n_in + n_out
    return [f"t+{k}" for k in range(total)]


def pick_best_sample_index(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    num_timepoints: int,
    vec_dim: int,
    metric: str = "mse",
) -> Tuple[int, float]:
    """Return (index, score) of the test sample with lowest forecast error (all features × time)."""
    width = num_timepoints * vec_dim
    y_slice = test_y[:, :width]
    p_slice = test_pred[:, :width]
    if metric == "mae":
        err = np.nanmean(np.abs(y_slice - p_slice), axis=1)
    else:
        err = np.nanmean((y_slice - p_slice) ** 2, axis=1)
    if not np.any(np.isfinite(err)):
        return 0, float("nan")
    best_idx = int(np.nanargmin(np.where(np.isfinite(err), err, np.inf)))
    return best_idx, float(err[best_idx])


def _stack_input_truth_matrix(
    predictions: List[Dict],
    genes: List[str],
    vec_dim: int,
    n_in_target: int,
) -> np.ndarray:
    """Rows = samples; columns = n_in_target * vec_dim (first n_in_target blocks of each input)."""
    rows: List[np.ndarray] = []
    for p in predictions:
        v = parse_timeseries_output(str(p.get("input", "")), genes)
        n_i = len(v) // vec_dim if vec_dim else 0
        if n_i >= n_in_target:
            v = v[: n_in_target * vec_dim].copy()
        else:
            pad = np.full((n_in_target - n_i) * vec_dim, np.nan, dtype=float)
            v = np.concatenate([v, pad])
        rows.append(v)
    return np.vstack(rows)


def r2_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R^2 safely; returns -inf when undefined."""
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    if np.sum(valid) < 2:
        return float("-inf")
    y = y_true[valid]
    p = y_pred[valid]
    if np.var(y) < 1e-12:
        return float("-inf")
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst <= 0:
        return float("-inf")
    return 1.0 - sse / sst


def pearson_corr_safe(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation safely; returns -inf when undefined."""
    valid = ~(np.isnan(x) | np.isnan(y))
    if np.sum(valid) < 2:
        return float("-inf")
    xv = x[valid]
    yv = y[valid]
    if np.var(xv) < 1e-12 or np.var(yv) < 1e-12:
        return float("-inf")
    return float(np.corrcoef(xv, yv)[0, 1])


def ccc_safe(x: np.ndarray, y: np.ndarray) -> float:
    """Concordance correlation coefficient (CCC), safe for near-constant vectors."""
    valid = ~(np.isnan(x) | np.isnan(y))
    if np.sum(valid) < 2:
        return float("-inf")
    xv = x[valid]
    yv = y[valid]
    vx = float(np.var(xv))
    vy = float(np.var(yv))
    if vx < 1e-12 and vy < 1e-12:
        return float("-inf")
    mx = float(np.mean(xv))
    my = float(np.mean(yv))
    cov = float(np.mean((xv - mx) * (yv - my)))
    denom = vx + vy + (mx - my) ** 2
    if denom <= 0:
        return float("-inf")
    return float((2.0 * cov) / denom)


def select_best_genes(
    test_y: np.ndarray,
    test_pred: np.ndarray,
    genes: List[str],
    num_timepoints: int,
    selection_metric: str = "trend_pearson",
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """Select top-k genes by specified goodness metric."""
    vec_dim = 3 + len(genes)
    scored = []
    for gene_idx, gene_name in enumerate(genes):
        feature_idx = 3 + gene_idx
        if selection_metric == "r2":
            if test_y.shape[0] == 1:
                y_seq: List[float] = []
                p_seq: List[float] = []
                for tp in range(num_timepoints):
                    col = tp * vec_dim + feature_idx
                    if col >= test_y.shape[1] or col >= test_pred.shape[1]:
                        continue
                    y_seq.append(float(test_y[0, col]))
                    p_seq.append(float(test_pred[0, col]))
                if len(y_seq) >= 2:
                    score = r2_score_safe(np.array(y_seq), np.array(p_seq))
                    if np.isfinite(score):
                        scored.append((gene_name, float(score)))
            else:
                tp_scores = []
                for tp in range(num_timepoints):
                    col = tp * vec_dim + feature_idx
                    if col >= test_y.shape[1] or col >= test_pred.shape[1]:
                        continue
                    tp_scores.append(r2_score_safe(test_y[:, col], test_pred[:, col]))
                valid_tp_scores = [s for s in tp_scores if np.isfinite(s)]
                if valid_tp_scores:
                    scored.append((gene_name, float(np.mean(valid_tp_scores))))
            continue

        y_means = []
        pred_means = []
        for tp in range(num_timepoints):
            col = tp * vec_dim + feature_idx
            if col >= test_y.shape[1] or col >= test_pred.shape[1]:
                continue
            y_means.append(float(np.nanmean(test_y[:, col])))
            pred_means.append(float(np.nanmean(test_pred[:, col])))
        if len(y_means) < 2:
            continue
        y_trend = np.array(y_means, dtype=float)
        pred_trend = np.array(pred_means, dtype=float)
        if selection_metric == "ccc":
            score = ccc_safe(y_trend, pred_trend)
        else:  # trend_pearson
            score = pearson_corr_safe(y_trend, pred_trend)
        if np.isfinite(score):
            scored.append((gene_name, float(score)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def plot_feature_trends(
    genes: List[str],
    best_genes: List[str],
    save_path: str,
    cell_label: str,
    alive_trajectory: Tuple[np.ndarray, np.ndarray],
    predicted_series: Tuple[np.ndarray, np.ndarray, np.ndarray],
):
    """Plot full alive truth and all predicted output timepoints for one selected cell."""
    vec_dim = 3 + len(genes)
    display_genes = list(best_genes)
    feature_specs = [("Volume", 0), ("Surface area", 1), ("Age", 2)]
    for gene in display_genes:
        feature_specs.append((italic_gene_label(gene), 3 + genes.index(gene)))

    base_w, base_h = div_ts_figsize(DIV_TS_H_3X2_TRENDS)
    fig, axes = plt.subplots(3, 2, figsize=(base_w * PLOT_WIDTH_SCALE, base_h))
    axes = axes.flatten()
    t_alive, y_alive = alive_trajectory
    t_pred, _y_truth_pred_times, y_pred_series = predicted_series
    x_truth = t_alive.astype(float)
    x_pred = t_pred.astype(float)

    for ax, (feature_name, feature_idx) in zip(axes, feature_specs):
        y_truth_line = y_alive[:, feature_idx].astype(float)
        y_pred_line = y_pred_series[:, feature_idx].astype(float)
        ax.plot(x_truth, y_truth_line, marker="o", markersize=3, linewidth=1.5, label="Observed", color="#1f77b4")
        # Break prediction line at missing timepoints to avoid misleading interpolation.
        if x_pred.size > 0:
            xp_full = np.arange(int(np.min(x_pred)), int(np.max(x_pred)) + 1, dtype=float)
            yp_full = np.full((xp_full.shape[0],), np.nan, dtype=float)
            idx_map = {int(t): i for i, t in enumerate(x_pred.astype(int))}
            for j, t in enumerate(xp_full.astype(int)):
                src = idx_map.get(t)
                if src is not None:
                    yp_full[j] = y_pred_line[src]
            ax.plot(xp_full, yp_full, marker="o", linewidth=2.0, label="Prediction", color="#ff7f0e")
        else:
            ax.plot(x_pred, y_pred_line, marker="o", linewidth=2.0, label="Prediction", color="#ff7f0e")
        ax.xaxis.set_major_locator(MaxNLocator(10))
        ax.tick_params(axis="x", labelsize=PLOT_FONT_SIZE - 1, rotation=25)
        y_all = np.concatenate([y_truth_line, y_pred_line])

        ax.set_title(feature_name)
        ax.tick_params(axis="y", labelsize=PLOT_FONT_SIZE)
        finite_vals = y_all[np.isfinite(y_all)]
        if finite_vals.size > 0:
            y_max = float(np.max(finite_vals))
            top = max(y_max * 1.20, y_max + 1e-3)
            ax.set_ylim(bottom=0, top=top)
        else:
            ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    for j in range(len(feature_specs), len(axes)):
        axes[j].set_visible(False)
    fig.supxlabel("Time", fontsize=PLOT_FONT_SIZE)
    fig.supylabel("Feature value", fontsize=PLOT_FONT_SIZE)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        prop={"size": PLOT_FONT_SIZE},
    )
    fig.suptitle(f"cell: {cell_label}", y=0.95, fontsize=PLOT_FONT_SIZE + 2)
    fig.subplots_adjust(left=0.07, right=0.995, bottom=0.10, top=0.90, wspace=0.10, hspace=0.40)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def _legacy_main():
    parser = argparse.ArgumentParser(description="Plot timeseries feature trends: prediction vs observed.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["closest_lifecycles", "closest_records", "full_trajectory"],
        default="closest_lifecycles",
        help=(
            "closest_lifecycles stitches overlapping forecast windows into whole-cell plots; "
            "closest_records ranks individual five-step windows; full_trajectory retains the "
            "original complete-array workflow."
        ),
    )
    parser.add_argument(
        "--results_file",
        type=str,
        default="baseline_results/timeseries_allgenes/mlp_small_timeseries_allgenes_seed42_test.json",
        help="Path to timeseries test prediction JSON.",
    )
    parser.add_argument(
        "--num_timepoints",
        type=int,
        default=5,
        help="Number of output timepoints to visualize (default: 5).",
    )
    parser.add_argument(
        "--top_k_genes",
        type=int,
        default=3,
        help="Number of genes shown; candidate modes support up to 3 in the 3x2 layout (default: 3).",
    )
    parser.add_argument(
        "--candidate_count",
        type=int,
        default=6,
        help="Number of distinct closest-line or lifecycle candidates to save (default: 6).",
    )
    parser.add_argument(
        "--candidate_dir",
        type=str,
        default="figures/timeseries/closest_lifecycle_candidates",
        help="Output directory for closest-line candidate PNGs and score table.",
    )
    parser.add_argument(
        "--alive_dir",
        type=str,
        default="local/json",
        help="Directory containing sample_N_alive.json files, used to label candidate cells.",
    )
    parser.add_argument(
        "--min_lifecycle_points",
        type=int,
        default=20,
        help="Minimum predicted timepoints required for a whole-lifecycle candidate (default: 20).",
    )
    parser.add_argument(
        "--include_input_context",
        action="store_true",
        help=(
            "Include original-only input-context points before the first forecast. "
            "By default, lifecycle plots start where predictions begin."
        ),
    )
    parser.add_argument(
        "--selection_metric",
        type=str,
        choices=["trend_pearson", "ccc", "r2"],
        default="trend_pearson",
        help=(
            "Gene ranking metric: trend_pearson (recommended for trend shape), "
            "ccc (shape+bias agreement), or r2."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="baseline_results/timeseries_allgenes/timeseries_feature_trends_mlp_small_seed42.png",
        help="Output plot path.",
    )
    parser.add_argument(
        "--cell_metric",
        type=str,
        choices=["mse", "mae", "rmse"],
        default="mse",
        help="Aggregate error for ranking which cell to plot (MAE, MSE, or RMSE=√MSE over chosen scope).",
    )
    parser.add_argument(
        "--cell_score_scope",
        type=str,
        choices=["all", "genes_only"],
        default="all",
        help=(
            "Which forecast columns count toward --cell_metric: all state dims (vol, SA, age, genes) "
            "or genes_only (exclude geometry/age so the cell is picked for gene trajectories)."
        ),
    )
    args = parser.parse_args()

    if not os.path.exists(args.results_file):
        raise FileNotFoundError(f"Results file not found: {args.results_file}")

    if args.mode in {"closest_lifecycles", "closest_records"}:
        if args.candidate_count <= 0:
            raise ValueError("--candidate_count must be positive.")
        if not 1 <= args.top_k_genes <= 3:
            raise ValueError("candidate modes require --top_k_genes between 1 and 3.")
        if args.mode == "closest_lifecycles":
            if args.min_lifecycle_points <= 0:
                raise ValueError("--min_lifecycle_points must be positive.")
            generate_closest_lifecycle_candidates(
                results_file=args.results_file,
                output_dir=args.candidate_dir,
                candidate_count=args.candidate_count,
                top_k_genes=args.top_k_genes,
                alive_dir=args.alive_dir,
                min_prediction_points=args.min_lifecycle_points,
                include_input_context=args.include_input_context,
            )
        else:
            generate_closest_record_candidates(
                results_file=args.results_file,
                output_dir=args.candidate_dir,
                candidate_count=args.candidate_count,
                top_k_genes=args.top_k_genes,
                alive_dir=args.alive_dir,
            )
        return

    with open(args.results_file, "r") as f:
        data = json.load(f)

    test_y = np.array(data.get("test_y", []), dtype=float)
    test_pred = np.array(data.get("test_pred", []), dtype=float)
    predictions = data.get("predictions", [])

    if test_y.ndim != 2 or test_pred.ndim != 2:
        raise ValueError("Expected 2D arrays for test_y and test_pred in results file.")

    genes = infer_gene_order_from_outputs(predictions)
    if not genes:
        raise ValueError("Could not infer gene names from prediction outputs.")

    vec_dim = 3 + len(genes)
    max_tp_y = test_y.shape[1] // vec_dim
    max_tp_p = test_pred.shape[1] // vec_dim
    num_timepoints = min(args.num_timepoints, max_tp_y, max_tp_p)
    if num_timepoints <= 0:
        raise ValueError("No valid timepoints found from test_y/test_pred shapes.")

    metadata_base_dir = os.path.join("data", "datasets", "test")
    metadata_rows, _merged_times_by_cell = load_multi_seed_test_metadata(
        metadata_base_dir, DEFAULT_TEST_SEEDS
    )
    if len(metadata_rows) != test_y.shape[0]:
        raise ValueError(
            f"seed42 test jsonl rows ({len(metadata_rows)}) must match test_y rows ({test_y.shape[0]})."
        )
    cell_keys: List[Tuple[int, str]] = [(int(r["sample"]), str(r["cell"])) for r in metadata_rows]
    ranked_cells = rank_cell_keys_by_error(
        test_y,
        test_pred,
        cell_keys,
        num_timepoints,
        vec_dim,
        metric=args.cell_metric,
        score_scope=args.cell_score_scope,
    )

    selected_key: Optional[Tuple[int, str]] = None
    cell_score = float("nan")
    pred_series: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
    best_gene_scores: List[Tuple[str, float]] = []
    selected_valid_gene_count = 0
    alive_traj: Optional[Tuple[np.ndarray, np.ndarray]] = None
    alive_path_resolved = ""
    alive_sample_cache: Dict[int, Optional[Dict[str, object]]] = {}

    for key, score in ranked_cells:
        sample_id_try, cell_name_try = key
        row_indices = [i for i, k in enumerate(cell_keys) if k == key]
        output_times_per_row: List[List[int]] = [metadata_rows[i]["output_times"] for i in row_indices]  # type: ignore[index]
        pred_try = build_cell_predicted_series(
            row_indices=row_indices,
            output_times_per_row=output_times_per_row,
            test_y=test_y,
            test_pred=test_pred,
            vec_dim=vec_dim,
            num_timepoints=num_timepoints,
        )
        if pred_try[0].size == 0:
            continue

        alive_path_try = resolve_alive_json_path(DEFAULT_ALIVE_JSON, sample_id_try)
        if sample_id_try not in alive_sample_cache:
            alive_sample_cache[sample_id_try] = load_alive_sample_data(alive_path_try)
        sample_blob = alive_sample_cache[sample_id_try]
        if not isinstance(sample_blob, dict):
            continue
        raw_cell = sample_blob.get(cell_name_try)
        if not isinstance(raw_cell, dict):
            continue
        alive_try = alive_cell_dict_to_trajectory(raw_cell, genes)
        if alive_try[0].size == 0:
            continue

        y_truth_for_pred_times = truth_at_prediction_times_from_alive(alive_try, pred_try[0])
        genes_try = select_best_genes_for_cell_series(
            y_series=y_truth_for_pred_times,
            p_series=pred_try[2],
            genes=genes,
            selection_metric=args.selection_metric,
            top_k=args.top_k_genes,
        )
        valid_gene_count = count_valid_nonzero_genes_for_cell_series(
            y_series=y_truth_for_pred_times,
            p_series=pred_try[2],
            genes=genes,
            selection_metric=args.selection_metric,
        )
        if genes_try and valid_gene_count >= MIN_VALID_NONZERO_GENES:
            selected_key = key
            cell_score = score
            pred_series = pred_try
            alive_traj = alive_try
            best_gene_scores = genes_try
            selected_valid_gene_count = valid_gene_count
            alive_path_resolved = alive_path_try
            break

    if selected_key is None:
        # If no cell has valid non-zero gene trends, still pick best error cell.
        selected_key = ranked_cells[0][0]
        cell_score = ranked_cells[0][1]
        sample_id_try, cell_name_try = selected_key
        row_indices = [i for i, k in enumerate(cell_keys) if k == selected_key]
        output_times_per_row = [metadata_rows[i]["output_times"] for i in row_indices]  # type: ignore[index]
        pred_series = build_cell_predicted_series(
            row_indices=row_indices,
            output_times_per_row=output_times_per_row,
            test_y=test_y,
            test_pred=test_pred,
            vec_dim=vec_dim,
            num_timepoints=num_timepoints,
        )
        alive_path_resolved = resolve_alive_json_path(DEFAULT_ALIVE_JSON, sample_id_try)
        if sample_id_try not in alive_sample_cache:
            alive_sample_cache[sample_id_try] = load_alive_sample_data(alive_path_resolved)
        sample_blob = alive_sample_cache[sample_id_try]
        if not isinstance(sample_blob, dict):
            raise ValueError(f"Could not load alive data from {alive_path_resolved}")
        raw_cell = sample_blob.get(cell_name_try)
        if not isinstance(raw_cell, dict):
            raise ValueError(f"Could not load cell {cell_name_try!r} from {alive_path_resolved}")
        alive_traj = alive_cell_dict_to_trajectory(raw_cell, genes)
        if alive_traj[0].size == 0:
            raise ValueError(f"Cell {cell_name_try!r} in {alive_path_resolved} has no geometry-valid timepoints.")
        y_truth_for_pred_times = truth_at_prediction_times_from_alive(alive_traj, pred_series[0])  # type: ignore[index]
        best_gene_scores = select_best_genes_for_cell_series(
            y_series=y_truth_for_pred_times,
            p_series=pred_series[2],  # type: ignore[index]
            genes=genes,
            selection_metric=args.selection_metric,
            top_k=args.top_k_genes,
        )
        selected_valid_gene_count = count_valid_nonzero_genes_for_cell_series(
            y_series=y_truth_for_pred_times,
            p_series=pred_series[2],  # type: ignore[index]
            genes=genes,
            selection_metric=args.selection_metric,
        )

    sample_id, cell_name = selected_key
    row_indices = [i for i, k in enumerate(cell_keys) if k == selected_key]

    # Average predictions across all seeds for the selected cell only.
    pred_acc_across_seeds: Dict[int, List[np.ndarray]] = {}
    used_seeds: List[int] = []
    for seed in DEFAULT_TEST_SEEDS:
        seed_jsonl = os.path.join(metadata_base_dir, f"timeseries_allgenes_test_seed{seed}.jsonl")
        seed_rows = load_test_jsonl_metadata(seed_jsonl)
        if not seed_rows:
            continue
        seed_indices = [i for i, r in enumerate(seed_rows) if (int(r["sample"]), str(r["cell"])) == selected_key]
        if not seed_indices:
            continue
        seed_output_times: List[List[int]] = [seed_rows[i]["output_times"] for i in seed_indices]  # type: ignore[index]
        seed_results_file = re.sub(r"seed\d+_test\.json$", f"seed{seed}_test.json", args.results_file)
        if not os.path.isfile(seed_results_file):
            continue
        pred_rows = extract_selected_rows_from_json_array(seed_results_file, "test_pred", seed_indices)
        if pred_rows.shape[0] == 0:
            continue
        t_seed, p_seed = build_cell_pred_series_from_rows(
            pred_rows=pred_rows,
            output_times_per_row=seed_output_times,
            vec_dim=vec_dim,
            num_timepoints=num_timepoints,
        )
        if t_seed.size == 0:
            continue
        used_seeds.append(seed)
        for i_t, t in enumerate(t_seed):
            pred_acc_across_seeds.setdefault(int(t), []).append(p_seed[i_t])

    if pred_acc_across_seeds:
        t_avg = np.array(sorted(pred_acc_across_seeds.keys()), dtype=int)
        p_avg = np.vstack([np.nanmean(np.vstack(pred_acc_across_seeds[int(t)]), axis=0) for t in t_avg])
        # Keep tuple shape expected by plot_feature_trends: (times, truth_series_unused, pred_series)
        pred_series = (t_avg, pred_series[1], p_avg)  # type: ignore[index]
    else:
        used_seeds = [42]

    # Re-rank genes using averaged prediction curve (truth still from alive json at same times).
    y_truth_for_pred_times = truth_at_prediction_times_from_alive(alive_traj, pred_series[0])  # type: ignore[index]
    best_gene_scores = select_best_genes_for_cell_series(
        y_series=y_truth_for_pred_times,
        p_series=pred_series[2],  # type: ignore[index]
        genes=genes,
        selection_metric=args.selection_metric,
        top_k=args.top_k_genes,
    )
    selected_valid_gene_count = count_valid_nonzero_genes_for_cell_series(
        y_series=y_truth_for_pred_times,
        p_series=pred_series[2],  # type: ignore[index]
        genes=genes,
        selection_metric=args.selection_metric,
    )
    best_genes = [g for g, _ in best_gene_scores]

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plot_feature_trends(
        genes=genes,
        best_genes=best_genes,
        save_path=args.output,
        cell_label=cell_name,
        alive_trajectory=alive_traj,
        predicted_series=pred_series,
    )

    print(f"Saved trend plot: {args.output}")
    print(
        f"Selected cell (plotting): sample={sample_id}, cell={cell_name!r}, "
        f"rows={len(row_indices)}, cell_score={args.cell_metric.upper()} "
        f"(scope={args.cell_score_scope}), score={cell_score:.6g}"
    )
    print(f"Metadata source: averaged time coverage across seeds {DEFAULT_TEST_SEEDS}")
    print(f"Prediction source for selected cell: averaged across seeds {used_seeds}")
    print(f"Truth source: alive JSON ({os.path.basename(alive_path_resolved)})")
    print(f"Alive file used: {alive_path_resolved}")
    print(f"Predicted timepoints plotted: {len(pred_series[0])} (all available for selected cell)")
    print(
        f"Valid non-zero genes on selected cell: {selected_valid_gene_count} "
        f"(required >= {MIN_VALID_NONZERO_GENES})"
    )
    print(f"Genes ranked by {args.selection_metric} on selected cell (all predicted timepoints):")
    for gene_name, score in best_gene_scores:
        print(f"  {gene_name}: score={score:.4f}")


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
