#!/usr/bin/env python3
"""
Purpose:
    Visualize aggregated metrics from ``run_cellfate_image_seg_experiments.py`` summaries as grouped bars across segmentation-focused experiments.

Input:
    - CLI selecting ``summary_seed*.json`` via ``--summary-json``, ``--summary-dir``, ``--seeds``, optional explicit ``--summaries`` list,
      predictor slice ``--predictor`` ``linear`` | ``mlp_small``.

Output:
    - PNG written to ``--output`` default derived from seeds/paths when unspecified.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from plot_style import apply_plot_style, cellfate_figsize

apply_plot_style()


@dataclass
class ExperimentResult:
    key: str
    label: str
    predictor_type: str
    test_accuracy: float
    test_auroc_weighted: float
    acc_std: float
    auc_std: float
    n_train: int
    n_test: int
    output_json: str


def _parse_csv_ints(value: str) -> List[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return [int(p) for p in parts]


def _parse_csv_paths(value: str) -> List[str]:
    return [p.strip() for p in value.split(",") if p.strip()]


def _std_or_zero(values: List[float]) -> float:
    a = np.asarray(values, dtype=float)
    if a.size < 2:
        return 0.0
    return float(np.std(a, ddof=1))


def plot_grouped_bars(
    experiment_rows: Sequence[ExperimentResult],
    baseline_label: str,
    baseline_acc: float,
    baseline_auc: float,
    baseline_acc_std: float,
    baseline_auc_std: float,
    output_path: str,
) -> None:
    """Grouped bars: Accuracy (left) + AUROC (right) per condition, style like plot_cellfate_feature_ablation."""
    labels = [r.label for r in experiment_rows] + [baseline_label]
    accs = [r.test_accuracy for r in experiment_rows] + [baseline_acc]
    aucs = [r.test_auroc_weighted for r in experiment_rows] + [baseline_auc]
    acc_std = [r.acc_std for r in experiment_rows] + [baseline_acc_std]
    auc_std = [r.auc_std for r in experiment_rows] + [baseline_auc_std]

    x = np.arange(len(labels))
    width = 0.36
    offset = width / 2

    fig_w, fig_h = cellfate_figsize(14)
    fig = plt.figure(figsize=(fig_w, fig_h * 1.12))
    ax = fig.add_subplot(111)

    bars_acc = ax.bar(
        x - offset,
        accs,
        width,
        yerr=acc_std,
        color="lightskyblue",
        capsize=3,
        label="Accuracy",
    )
    bars_auc = ax.bar(
        x + offset,
        aucs,
        width,
        yerr=auc_std,
        color="lightcoral",
        capsize=3,
        label="AUROC (weighted)",
    )
    bar_value_fs = 16
    ax.bar_label(bars_acc, labels=[f"{v:.3f}" for v in accs], padding=2, fontsize=bar_value_fs)
    ax.bar_label(bars_auc, labels=[f"{v:.3f}" for v in aucs], padding=2, fontsize=bar_value_fs)

    ymax = float(np.nanmax(np.r_[np.array(accs) + np.array(acc_std), np.array(aucs) + np.array(auc_std), 0.8]))
    ymin = float(np.nanmin(np.r_[np.array(accs) - np.array(acc_std), np.array(aucs) - np.array(auc_std), 0.55]))
    ax.set_ylim(max(0.0, ymin - 0.05), min(1.00, ymax + 0.05))

    ax.set_ylabel("Prediction score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_path}")


def _load_summary(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def _experiment_auroc(e: dict) -> float:
    if "test_auroc_weighted" in e:
        return float(e["test_auroc_weighted"])
    return float(e["test_auroc_ovr"])


def _baseline_metrics_from_json(path: str) -> Tuple[float, float]:
    """Overall accuracy + weighted OVR AUROC (same as comparison_summary weighted block)."""
    with open(path, "r") as f:
        d = json.load(f)
    if "test_accuracy" in d and "test_auroc_weighted" in d:
        return float(d["test_accuracy"]), float(d["test_auroc_weighted"])
    y = np.asarray(d["test_y_indices"], dtype=int)
    pred = np.asarray(d["test_pred_indices"], dtype=int)
    proba = np.asarray(d["test_proba"], dtype=float)
    acc = float(accuracy_score(y, pred))
    auc = float(roc_auc_score(y, proba, multi_class="ovr", average="weighted"))
    return acc, auc


def aggregate_across_summaries(
    paths: List[str],
    predictor: str,
) -> Tuple[List[ExperimentResult], dict]:
    """Return (experiment rows, baseline dict with means/stds)."""
    order: Dict[str, int] = {
        "first_tp_seg": 0,
        "last_tp_seg": 1,
        "first5_seg": 2,
        "last5_seg": 3,
    }

    by_key: Dict[str, Dict[str, List[float] | str | int | None]] = {
        k: {"acc": [], "auc": [], "label": None, "n_train": None, "n_test": None}
        for k in order
    }
    baseline_accs: List[float] = []
    baseline_aucs: List[float] = []
    seeds_seen: List[int] = []

    for path in paths:
        if not os.path.isfile(path):
            raise SystemExit(f"Summary not found: {path}")
        doc = _load_summary(path)
        seeds_seen.append(int(doc.get("seed", -1)))
        experiments = doc["experiments"]
        experiments = [e for e in experiments if e.get("predictor_type") == predictor]
        if len(experiments) != len(order):
            raise SystemExit(
                f"Expected {len(order)} experiments for predictor={predictor} in {path}, "
                f"found {len(experiments)}."
            )
        for e in experiments:
            k = str(e["key"])
            if k not in by_key:
                raise SystemExit(f"Unknown experiment key {k!r} in {path}")
            cast = by_key[k]
            assert isinstance(cast["acc"], list)
            assert isinstance(cast["auc"], list)
            cast["acc"].append(float(e["test_accuracy"]))
            cast["auc"].append(_experiment_auroc(e))
            cast["label"] = str(e["label"])
            cast["n_train"] = int(e["n_train"])
            cast["n_test"] = int(e["n_test"])

        if "baseline" in doc:
            b = doc["baseline"]
        elif "baseline_by_predictor" in doc:
            if predictor not in doc["baseline_by_predictor"]:
                raise SystemExit(f"Missing baseline for predictor={predictor} in {path}")
            b = doc["baseline_by_predictor"][predictor]
        else:
            raise SystemExit(f"Summary missing baseline fields: {path}")

        bpath = b.get("baseline_json")
        if isinstance(bpath, str) and os.path.isfile(bpath):
            ba, bu = _baseline_metrics_from_json(bpath)
        else:
            ba = float(b["test_accuracy"])
            bu = float(b.get("test_auroc_weighted", b.get("test_auroc_ovr", 0.0)))
        baseline_accs.append(ba)
        baseline_aucs.append(bu)

    exp_results: List[ExperimentResult] = []
    for k in sorted(order.keys(), key=lambda x: order[x]):
        d = by_key[k]
        accs = d["acc"]
        aucs = d["auc"]
        assert isinstance(accs, list) and isinstance(aucs, list)
        label = str(d["label"])
        n_train = int(d["n_train"]) if d["n_train"] is not None else 0
        n_test = int(d["n_test"]) if d["n_test"] is not None else 0
        exp_results.append(
            ExperimentResult(
                key=k,
                label=label,
                predictor_type=predictor,
                test_accuracy=float(np.mean(accs)),
                test_auroc_weighted=float(np.mean(aucs)),
                acc_std=_std_or_zero(accs),
                auc_std=_std_or_zero(aucs),
                n_train=n_train,
                n_test=n_test,
                output_json="",
            )
        )

    baseline_stats = {
        "test_accuracy": float(np.mean(baseline_accs)),
        "test_auroc_weighted": float(np.mean(baseline_aucs)),
        "acc_std": _std_or_zero(baseline_accs),
        "auc_std": _std_or_zero(baseline_aucs),
    }

    return exp_results, baseline_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot cellfate_image seg bar chart from summary JSON.")
    parser.add_argument(
        "--summary-json",
        type=str,
        default=os.path.join("cellfate_image_seg_results", "summary_seed42.json"),
        help="Single summary path (used alone, or as dirname hint with --seeds).",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default="",
        help="Directory containing summary_seed*.json (default: dirname of --summary-json).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="42,43,44,45,46",
        help="Comma-separated seeds; loads summary_seed{N}.json from --summary-dir (or dirname of --summary-json).",
    )
    parser.add_argument(
        "--summaries",
        type=str,
        default="",
        help="Comma-separated summary JSON paths (overrides --summary-json / --seeds if set).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output PNG path (default derived from seeds / single summary).",
    )
    parser.add_argument(
        "--predictor",
        type=str,
        default="mlp_small",
        choices=["linear", "mlp_small"],
        help="Which predictor to plot when summary contains multiple predictors.",
    )
    args = parser.parse_args()

    if args.summaries.strip():
        paths = _parse_csv_paths(args.summaries)
    elif args.seeds.strip():
        seeds = _parse_csv_ints(args.seeds)
        d = args.summary_dir.strip() or os.path.dirname(os.path.abspath(args.summary_json))
        paths = [os.path.join(d, f"summary_seed{s}.json") for s in seeds]
    else:
        paths = [args.summary_json]

    exp_results, baseline_stats = aggregate_across_summaries(paths, args.predictor)

    baseline_display = "All windows, 5 TPs text\n+ 5th TP seg"

    if args.output:
        out_path = args.output
    else:
        out_dir = os.path.dirname(paths[0]) or "."
        if len(paths) == 1:
            doc = _load_summary(paths[0])
            seed = int(doc.get("seed", 42))
            out_path = os.path.join(out_dir, f"cellfate_image_seg_bar_seed{seed}.png")
        else:
            seeds = []
            for p in paths:
                doc = _load_summary(p)
                seeds.append(int(doc.get("seed", -1)))
            if all(s >= 0 for s in seeds) and len(set(seeds)) == len(seeds):
                tag = f"mean_seeds{min(seeds)}-{max(seeds)}"
            else:
                tag = f"mean_n{len(paths)}summaries"
            out_path = os.path.join(out_dir, f"cellfate_image_seg_bar_{tag}_{args.predictor}.png")

    plot_grouped_bars(
        exp_results,
        baseline_display,
        baseline_stats["test_accuracy"],
        baseline_stats["test_auroc_weighted"],
        baseline_stats["acc_std"],
        baseline_stats["auc_std"],
        out_path,
    )


if __name__ == "__main__":
    main()
