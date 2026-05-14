"""
Purpose:
    Quick standalone matplotlib script rendering a normalized confusion matrix for a fixed ``cellfate_image_*`` predictor JSON.

Input:
    - Hard-coded constants ``BASELINE_DIR``, ``TASK``, ``PREDICTOR_TYPE``, ``SEED`` selecting ``baseline_results/.../{predictor}_{task}_seed{SEED}_test.json``.

Output:
    - PNG at ``./baseline_results/cellfate_allgenes/cellfate_allgenes_confusion_matrix_{PREDICTOR_TYPE}_seed{SEED}.png``.
      Predictions are read from ``TASK`` / ``pred_file`` (defaults target ``cellfate_image_*`` JSON names).
"""

import os
import json
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from mpl_toolkits.axes_grid1 import make_axes_locatable

from plot_style import apply_plot_style, cellfate_figsize

apply_plot_style()
FONT_SIZE = 20

BASELINE_DIR = "baseline_results"
TASK = "cellfate_image_allgenes_segmentation"
PREDICTOR_TYPE = "mlp_small"
SEED = 42

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

pred_file = os.path.join(
    ROOT_DIR, BASELINE_DIR, TASK, f"{PREDICTOR_TYPE}_{TASK}_seed{SEED}_test.json"
)
with open(pred_file, "r") as f:
    data = json.load(f)

predictions = data.get("predictions", [])
gold = [p["gold_output"] for p in predictions]
pred = [p["pred_output"] for p in predictions]
classes = data.get("classes", sorted(list(set(gold + pred))))
cm = confusion_matrix(gold, pred, labels=classes)

fig, ax = plt.subplots(figsize=cellfate_figsize(10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(ax=ax, cmap="Blues", values_format="d")

# Make all cell values black for readability; match global plot font size.
for row in disp.text_:
    for txt in row:
        if txt is not None:
            txt.set_color("black")
            txt.set_fontsize(FONT_SIZE)

# Replace auto colorbar with one matched to heatmap height.
if len(fig.axes) > 1 and fig.axes[-1] is not ax:
    fig.axes[-1].remove()
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.08)
cb = fig.colorbar(disp.im_, cax=cax)
cb.ax.tick_params(labelsize=FONT_SIZE)
if cb.ax.yaxis.label is not None:
    cb.ax.yaxis.label.set_size(FONT_SIZE)

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
ax.set_title("Cell count", fontsize=FONT_SIZE)
ax.set_xlabel("Cell fate count in prediction", fontsize=FONT_SIZE)
ax.set_ylabel("Cell fate count in reality", fontsize=FONT_SIZE)
ax.tick_params(axis="both", labelsize=FONT_SIZE)
plt.tight_layout()

out_path = f"./baseline_results/cellfate_allgenes/cellfate_allgenes_confusion_matrix_{PREDICTOR_TYPE}_seed{SEED}.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print("Saved confusion matrix to:", out_path)

