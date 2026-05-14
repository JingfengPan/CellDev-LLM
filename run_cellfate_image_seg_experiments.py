#!/usr/bin/env python3
"""
Purpose:
    Execute four segmentation-centric cell-fate embedding experiments per seed (first/last single-timepoint vs multi-timepoint windows),
    mirroring ``baseline_embeddings`` sklearn stacks while logging integrated summaries.

Input:
    - CLI seeds ``--seed`` vs comma ``--seeds``; ``--pooling``; ``--image_type`` ``segmentation`` | ``rawmemb``; dataset root ``--datasets_base_dir`` default ``data/datasets``;
      ``--model_path`` default ``gemma3_4b``; embedding batching ``--batch_size`` / ``--max_length``; runtime ``--device`` / ``--gpu``.

Output:
    - JSON summaries plus per-experiment prediction dumps inside ``--output_dir`` default ``cellfate_image_seg_results`` for downstream plotting.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from baseline_embeddings import BaseEmbeddingExtractor, load_data_for_task


def _set_cuda_from_argv_early() -> None:
    gpu_selector = "0"
    for i, arg in enumerate(sys.argv):
        if arg == "--gpu" and i + 1 < len(sys.argv):
            gpu_selector = str(sys.argv[i + 1]).strip()
            break
        if arg.startswith("--gpu="):
            gpu_selector = str(arg.split("=", 1)[1]).strip()
            break
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_selector or "0"


_set_cuda_from_argv_early()


def configure_runtime_device(device: str, gpu: str) -> str:
    """Apply runtime device preference before model initialization."""
    device = device.strip().lower()
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return "cpu"
    if device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu or "0"
        return f"cuda:{gpu or '0'}"
    # auto
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu or "0"
    return f"auto(gpu={gpu or '0'})"


def split_input_blocks(input_text: str) -> List[str]:
    return [b.strip() for b in input_text.split("|") if b.strip()]


def first_time_from_input(input_text: str) -> int:
    m = re.search(r"Time_(\d+):", input_text)
    if m is None:
        raise ValueError("Could not parse Time_* from input.")
    return int(m.group(1))


def get_image_path(entry: Dict[str, Any], which: str, image_type: str) -> str:
    paths = entry.get("image_paths")
    if not isinstance(paths, list) or len(paths) == 0:
        return ""
    src = paths[0] if which == "first" else paths[-1]
    if not isinstance(src, dict):
        return ""
    p = src.get(image_type)
    if p:
        return str(p)
    return str(src.get("segmentation") or src.get("rawmemb") or "")


def convert_single_timepoint(
    entry: Dict[str, Any], which: str, image_type: str
) -> Dict[str, Any]:
    blocks = split_input_blocks(str(entry["input"]))
    if not blocks:
        raise ValueError("No timepoint blocks in input.")
    chosen = blocks[0] if which == "first" else blocks[-1]
    out = dict(entry)
    out["input"] = chosen
    img = get_image_path(entry, which=which, image_type=image_type)
    if img:
        out["image"] = img
    return out


def convert_full_window_last_image(
    entry: Dict[str, Any], image_type: str
) -> Dict[str, Any]:
    """5 timepoint blocks; use segmentation image for last timepoint in window (matches baseline)."""
    out = dict(entry)
    img = get_image_path(entry, which="last", image_type=image_type)
    if img:
        out["image"] = img
    return out


def filter_rows_per_cell_window(
    rows: Sequence[Dict[str, Any]], which: str
) -> List[Dict[str, Any]]:
    """Keep one row per (sample, cell): earliest window (first) or latest (last)."""
    by_cell: Dict[Tuple[int, str], List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for r in rows:
        key = (int(r["sample"]), str(r["cell"]))
        t0 = first_time_from_input(str(r["input"]))
        by_cell[key].append((t0, dict(r)))
    out: List[Dict[str, Any]] = []
    for key in sorted(by_cell.keys()):
        lst = sorted(by_cell[key], key=lambda x: x[0])
        if which == "first":
            out.append(lst[0][1])
        else:
            out.append(lst[-1][1])
    return out


def lists_from_rows(
    rows: Sequence[Dict[str, Any]], image_type: str
) -> Tuple[List[str], List[str], List[str]]:
    train_inputs: List[str] = []
    train_images: List[str] = []
    train_outputs: List[str] = []
    for r in rows:
        c = convert_full_window_last_image(dict(r), image_type=image_type)
        train_inputs.append(str(c["input"]))
        train_outputs.append(str(c["output"]))
        train_images.append(str(c.get("image", "")))
    return train_inputs, train_images, train_outputs


def lists_single_tp(
    rows: Sequence[Dict[str, Any]], which: str, image_type: str
) -> Tuple[List[str], List[str], List[str]]:
    ins: List[str] = []
    imgs: List[str] = []
    outs: List[str] = []
    for r in rows:
        c = convert_single_timepoint(dict(r), which=which, image_type=image_type)
        ins.append(str(c["input"]))
        outs.append(str(c["output"]))
        imgs.append(str(c.get("image", "")))
    return ins, imgs, outs


def train_and_eval(
    predictor: str,
    seed: int,
    train_X: np.ndarray,
    test_X: np.ndarray,
    train_y: np.ndarray,
    test_y: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    if predictor == "linear":
        clf = LogisticRegression(max_iter=1000, random_state=seed)
    elif predictor == "mlp_small":
        clf = MLPClassifier(hidden_layer_sizes=(256,), max_iter=500, random_state=seed)
    else:
        raise ValueError(predictor)
    clf.fit(train_X, train_y)
    pred = clf.predict(test_X)
    proba = clf.predict_proba(test_X)
    acc = float(accuracy_score(test_y, pred))
    # Match ``baseline_results/comparison_summary.txt`` "Weighted-Averaged" test AUROC (OVR, weighted).
    auc = float(roc_auc_score(test_y, proba, multi_class="ovr", average="weighted"))
    return acc, auc, pred


def load_baseline_metrics(baseline_json: str) -> Tuple[float, float]:
    with open(baseline_json, "r") as f:
        d = json.load(f)
    if "test_accuracy" in d and "test_auroc_weighted" in d:
        return float(d["test_accuracy"]), float(d["test_auroc_weighted"])
    if "test_accuracy" in d and "test_auroc_ovr" in d:
        return float(d["test_accuracy"]), float(d["test_auroc_ovr"])
    y = np.asarray(d["test_y_indices"], dtype=int)
    pred = np.asarray(d["test_pred_indices"], dtype=int)
    proba = np.asarray(d["test_proba"], dtype=float)
    acc = float(accuracy_score(y, pred))
    auc = float(roc_auc_score(y, proba, multi_class="ovr", average="weighted"))
    return acc, auc


@dataclass
class ExperimentResult:
    key: str
    label: str
    predictor_type: str
    test_accuracy: float
    test_auroc_weighted: float
    n_train: int
    n_test: int
    output_json: str


def run_experiment_pipeline(
    extractor: BaseEmbeddingExtractor,
    exp_key: str,
    exp_label: str,
    train_data: List[Dict[str, Any]],
    test_data: List[Dict[str, Any]],
    image_type: str,
    pooling: str,
    batch_size: int,
    max_length: Optional[int],
    predictors: Sequence[str],
    seed: int,
    output_dir: str,
) -> List[ExperimentResult]:
    if exp_key == "first_tp_seg":
        tr_src = filter_rows_per_cell_window(train_data, "first")
        te_src = filter_rows_per_cell_window(test_data, "first")
        tr_in, tr_im, tr_out = lists_single_tp(tr_src, "first", image_type)
        te_in, te_im, te_out = lists_single_tp(te_src, "first", image_type)
    elif exp_key == "last_tp_seg":
        tr_src = filter_rows_per_cell_window(train_data, "last")
        te_src = filter_rows_per_cell_window(test_data, "last")
        tr_in, tr_im, tr_out = lists_single_tp(tr_src, "last", image_type)
        te_in, te_im, te_out = lists_single_tp(te_src, "last", image_type)
    elif exp_key == "first5_seg":
        tr_rows = filter_rows_per_cell_window(train_data, "first")
        te_rows = filter_rows_per_cell_window(test_data, "first")
        tr_in, tr_im, tr_out = lists_from_rows(tr_rows, image_type)
        te_in, te_im, te_out = lists_from_rows(te_rows, image_type)
    elif exp_key == "last5_seg":
        tr_rows = filter_rows_per_cell_window(train_data, "last")
        te_rows = filter_rows_per_cell_window(test_data, "last")
        tr_in, tr_im, tr_out = lists_from_rows(tr_rows, image_type)
        te_in, te_im, te_out = lists_from_rows(te_rows, image_type)
    else:
        raise ValueError(exp_key)

    if any(not p for p in tr_im) or any(not p for p in te_im):
        raise ValueError(f"Missing image paths for experiment {exp_key}")

    print(f"\n=== [{exp_key}] extracting train embeddings (n={len(tr_in)}) ===")
    train_emb = extractor.extract_embeddings(
        tr_in, images=tr_im, pooling=pooling, batch_size=batch_size, max_length=max_length
    )
    print(f"=== [{exp_key}] extracting test embeddings (n={len(te_in)}) ===")
    test_emb = extractor.extract_embeddings(
        te_in, images=te_im, pooling=pooling, batch_size=batch_size, max_length=max_length
    )

    labels = sorted(list(set(tr_out + te_out)))
    lab2i = {lab: i for i, lab in enumerate(labels)}
    train_y = np.asarray([lab2i[x] for x in tr_out], dtype=int)
    test_y = np.asarray([lab2i[x] for x in te_out], dtype=int)

    scaler = StandardScaler()
    train_X = scaler.fit_transform(train_emb)
    test_X = scaler.transform(test_emb)

    results: List[ExperimentResult] = []
    for predictor in predictors:
        acc, auc, pred_idx = train_and_eval(
            predictor, seed, train_X, test_X, train_y, test_y
        )
        pred_labels = [labels[i] for i in pred_idx.tolist()]

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(
            output_dir,
            f"{predictor}_{exp_key}_seed{seed}_test.json",
        )
        payload = {
            "task": "cellfate_image_seg_integrated",
            "experiment_key": exp_key,
            "experiment_label": exp_label,
            "seed": seed,
            "predictor_type": predictor,
            "single_tp_row_scope": "one_per_cell" if exp_key in ("first_tp_seg", "last_tp_seg") else None,
            "pooling": pooling,
            "image_type": image_type,
            "n_train": len(tr_out),
            "n_test": len(te_out),
            "classes": labels,
            "test_accuracy": acc,
            "test_auroc_weighted": auc,
            "test_pred_indices": [int(x) for x in pred_idx.tolist()],
            "test_y_indices": [int(x) for x in test_y.tolist()],
            "predictions": [
                {
                    "input": te_in[i],
                    "image": te_im[i],
                    "gold_output": te_out[i],
                    "pred_output": pred_labels[i],
                }
                for i in range(len(te_out))
            ],
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {out_path}  acc={acc:.4f} auc={auc:.4f}")
        results.append(
            ExperimentResult(
                key=exp_key,
                label=exp_label,
                predictor_type=predictor,
                test_accuracy=acc,
                test_auroc_weighted=auc,
                n_train=len(tr_out),
                n_test=len(te_out),
                output_json=out_path,
            )
        )
    return results


def _parse_seeds_csv(value: str) -> List[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise ValueError("No seeds in comma-separated list.")
    return [int(p) for p in parts]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 4 segmentation image experiments; write JSON summary (plot separately)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Used when --seeds is not set.")
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help=(
            "Comma-separated seeds (e.g. 42,43,44,45,46) matching typical baseline_embeddings runs. "
            "If set, overrides --seed and writes one summary per seed."
        ),
    )
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "last"])
    parser.add_argument(
        "--image_type",
        type=str,
        default="segmentation",
        choices=["segmentation", "rawmemb"],
    )
    parser.add_argument(
        "--datasets_base_dir",
        type=str,
        default=os.path.join("data", "datasets"),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="cellfate_image_seg_results",
        help="Dedicated results folder under the repo (default: cellfate_image_seg_results).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/michorlab/jingfeng/virtual_cell/gemma3_4b",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Embedding runtime device preference. auto picks CUDA if available.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="GPU selector used when --device is auto/cuda (index, UUID, or MIG UUID).",
    )
    args = parser.parse_args()

    seeds = _parse_seeds_csv(args.seeds) if args.seeds.strip() else [args.seed]

    predictors = ["linear", "mlp_small"]

    runtime_device = configure_runtime_device(args.device, args.gpu)
    print(f"Runtime device setting: {runtime_device}")

    experiments: List[Tuple[str, str]] = [
        ("first_tp_seg", "1st timepoint\n+ seg image"),
        ("last_tp_seg", "Last timepoint\n+ seg image"),
        ("first5_seg", "First 5 TPs text\n+ 5th TP seg"),
        ("last5_seg", "Last 5 TPs text\n+ 5th TP seg"),
    ]

    comparability_notes = (
        "Same data loader and classifier stack as baseline_embeddings for cellfate_image_allgenes. "
        "first_tp_seg/last_tp_seg: one_per_cell only (earliest vs latest window per cell), so n matches "
        "first5/last5 respectively. "
        "first5_seg/last5_seg: one window per cell — different n than full baseline eval on all windows."
    )

    extractor = BaseEmbeddingExtractor(model_path=args.model_path, text_only=False)

    for seed in seeds:
        train_data, test_data = load_data_for_task(
            "cellfate_image_allgenes",
            seed=seed,
            base_dir=args.datasets_base_dir,
        )

        baseline_by_predictor: Dict[str, Dict[str, Any]] = {}
        for predictor in predictors:
            baseline_json = os.path.join(
                "baseline_results",
                "cellfate_image_allgenes_segmentation",
                f"{predictor}_cellfate_image_allgenes_segmentation_seed{seed}_test.json",
            )
            if not os.path.isfile(baseline_json):
                raise SystemExit(f"Baseline JSON not found for predictor={predictor}: {baseline_json}")
            base_acc, base_auc = load_baseline_metrics(baseline_json)
            baseline_by_predictor[predictor] = {
                "baseline_json": os.path.abspath(baseline_json),
                "test_accuracy": base_acc,
                "test_auroc_weighted": base_auc,
            }

        results: List[ExperimentResult] = []
        for key, label in experiments:
            results.extend(
                run_experiment_pipeline(
                    extractor=extractor,
                    exp_key=key,
                    exp_label=label,
                    train_data=train_data,
                    test_data=test_data,
                    image_type=args.image_type,
                    pooling=args.pooling,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    predictors=predictors,
                    seed=seed,
                    output_dir=args.output_dir,
                )
            )

        summary_path = os.path.join(args.output_dir, f"summary_seed{seed}.json")
        summary = {
            "seed": seed,
            "seeds": seeds,
            "predictor": predictors[0] if len(predictors) == 1 else "multiple",
            "predictors": predictors,
            "image_type": args.image_type,
            "single_tp_row_scope": "one_per_cell",
            "comparability_notes": comparability_notes,
            "baseline_by_predictor": baseline_by_predictor,
            "experiments": [
                {
                    "key": r.key,
                    "label": r.label,
                    "predictor_type": r.predictor_type,
                    "test_accuracy": r.test_accuracy,
                    "test_auroc_weighted": r.test_auroc_weighted,
                    "n_train": r.n_train,
                    "n_test": r.n_test,
                    "output_json": r.output_json,
                }
                for r in results
            ],
        }
        os.makedirs(args.output_dir, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved summary: {summary_path}")
        print("Plot: python plot_cellfate_image_seg.py " f"--summary-json {summary_path}")


if __name__ == "__main__":
    main()
