"""
Purpose:
    Render a matplotlib table image summarizing per-class cell-fate counts, accuracy (%), and AUROC from one saved test predictions JSON.

Used in the paper:
    Fig. 3b (embedding + MLP, age + size + gene + segmented image, seed 42).

Input:
    - CLI ``--predictions-json`` default ``baseline_results/cellfate_image_allgenes_segmentation/mlp_small_*_seed42_test.json``;
      ``--output`` PNG destination alongside baseline outputs.

Output:
    - PNG table graphic suitable for supplementary figures (see defaults under ``baseline_results/cellfate_image_allgenes_segmentation``).
"""

import argparse
import json
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from plot_style import apply_plot_style, cellfate_figsize

apply_plot_style()
FONT_SIZE = 20

# (class_name, test_n, test_accuracy_pct, test_auroc_0_1_or_None)
Row = Tuple[str, int, float, Optional[float]]


def load_per_class_rows_from_predictions_json(path: str) -> List[Row]:
    """Per-class test count, accuracy, and one-vs-rest AUROC from a saved test predictions JSON."""
    with open(path, "r") as f:
        data = json.load(f)
    y = np.asarray(data["test_y_indices"], dtype=int)
    pred = np.asarray(data["test_pred_indices"], dtype=int)
    proba = np.asarray(data["test_proba"], dtype=float)
    classes = list(data["classes"])
    n_classes = proba.shape[1]
    rows: List[Row] = []
    for k, name in enumerate(classes[:n_classes]):
        mask = y == k
        n_test = int(mask.sum())
        if n_test > 0:
            acc_pct = float((pred[mask] == y[mask]).mean() * 100.0)
        else:
            acc_pct = 0.0
        y_bin = (y == k).astype(int)
        pos = int(y_bin.sum())
        neg = int(len(y_bin) - pos)
        if pos == 0 or neg == 0:
            auc: Optional[float] = None
        else:
            auc = float(roc_auc_score(y_bin, proba[:, k]))
        rows.append((name, n_test, acc_pct, auc))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Plot per-class cellfate table for cellfate_image_allgenes_segmentation "
            "(counts, accuracy, AUROC from one test predictions JSON)."
        )
    )
    parser.add_argument(
        "--predictions-json",
        type=str,
        default=os.path.join(
            "baseline_results",
            "cellfate_image_allgenes_segmentation",
            "mlp_small_cellfate_image_allgenes_segmentation_seed42_test.json",
        ),
        help="Test predictions JSON (test_y_indices, test_pred_indices, test_proba, classes).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            "baseline_results",
            "cellfate_image_allgenes_segmentation",
            "cellfate_image_allgenes_segmentation_perclass_table.png",
        ),
        help="Output PNG path.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.predictions_json):
        raise SystemExit(f"Predictions file not found: {args.predictions_json}")

    rows = load_per_class_rows_from_predictions_json(args.predictions_json)
    rows = sorted(rows, key=lambda r: r[2], reverse=True)

    col_labels = [
        "Cell fate",
        "Test windows",
        "Recall (%)",
        "Test AUROC (%)",
    ]
    cell_text = []
    for name, n, acc_pct, auc in rows:
        auc_cell = f"{auc * 100:.2f}" if auc is not None else "N/A"
        cell_text.append([name, str(n), f"{acc_pct:.2f}", auc_cell])

    fig, ax = plt.subplots(figsize=cellfate_figsize(13))
    ax.axis("off")

    _col_widths = [0.18, 0.28, 0.32, 0.22]
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colColours=["#f0f0f0"] * 4,
        colWidths=_col_widths,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(FONT_SIZE)
    table.scale(1.3, 2.4)

    for j in range(4):
        table[(0, j)].set_text_props(weight="bold")

    for i, r in enumerate(rows, start=1):
        _, _, acc_pct, auc = r
        if acc_pct > 70:
            table[(i, 2)].set_text_props(color="red")
        if auc is not None and auc > 0.90:
            table[(i, 3)].set_text_props(color="red")

    plt.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=300, bbox_inches="tight")
    print(f"Saved {args.output}")

    plt.close()


if __name__ == "__main__":
    main()
