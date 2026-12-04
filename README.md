# CellDev-LLM

Code for *CellDev-LLM: A Multimodal Large Language Model Framework for Predicting Cellular Dynamics during
Caenorhabditis elegans Embryogenesis*.

CellDev-LLM serializes a short window of a cell's history (volume, surface area, age and reporter-based gene
expression) as text, optionally adds a 2D image slice of the cell from the last input time point, extracts frozen
embeddings from Gemma 3 4B (`gemma-3-4b-it`, masked mean pooling over the final-layer hidden states) and trains
lightweight predictors on them: a linear model (logistic or ridge regression) or a one-hidden-layer MLP (64 units).
Conventional baselines train the same two predictors directly on the concatenated measurements of the same windows.

All experiments use one wild-type embryo from the CMOS database (sample `WT_Sample1`, 255 time points) and five
cell-level train–test splits (seeds 42–46). Unless stated otherwise, windows have L<sub>in</sub> = L<sub>out</sub> = 5
time points.

| Task | Input → target | Dataset prefix |
|------|----------------|----------------|
| **Cell fate prediction** | 5 time points → terminal fate (7 classes: germline, skin, muscle, intestine, pharynx, death, neuron) | `cellfate_*` |
| **Cell division prediction** | 5 time points → time points until the cell's next division | `division_time_*` |
| **Time-series prediction** | 5 time points → all 415 features (volume, surface area, age, 412 genes) of the next 5 time points | `timeseries_*` |

## Data

All inputs come from the [CMOS database](https://bcc.ee.cityu.edu.hk/cmos/index.html) (Cellular Morphology of
*C. elegans* Embryo, City University of Hong Kong): the per-embryo morphology and gene-expression tables
(`data/raw/`, `data/additional/`) and the raw-membrane and segmentation volumes (`images/RawMemb/`, `images/SegCell/`).
These files are not included in this repository; download them from CMOS and place them as listed under
[Folder layout](#folder-layout). The processed data used in the paper are available from the corresponding authors
upon reasonable request. Only the small parent → daughter table `data/lineage_tree_children.csv` is included.
The Gemma 3 4B weights are downloaded by `download_gemma3_4b.py`.

---

## Folder layout

Paths are relative to this folder (the repository root); every script is run from here.

| Path | Contents |
|------|----------|
| `data/raw/` | Raw CMOS expression tables and the per-cell alive JSON used by all experiments (`sample_1_alive.json`). |
| `data/additional/` | CMOS name dictionary, lineage tables and per-embryo morphology tables used to build the JSON. |
| `data/lineage_tree_children.csv` | Parent → daughter table used to define division times. |
| `data/datasets/` | Generated splits: `train/{task}_train_seed{N}.jsonl`, `test/{task}_test_seed{N}.jsonl`. |
| `images/` | CMOS `RawMemb/` and `SegCell/` NIfTI volumes, `name_dict.json`, extracted `cell_slices/`, and the image scripts. |
| `gemma3_4b/` | Local copy of `gemma-3-4b-it` (from `download_gemma3_4b.py`). |
| `baseline_results/` | Main results: per-task prediction JSON, embedding caches (`embeddings/mean/`) and `comparison_summary.txt`. |
| `cellfate_feature_ablation/`, `division_time_feature_ablation/`, `timeseries_feature_ablation/` | Embedding feature ablations (gene only; size + gene). |
| `ml_feature_ablation_no_embeddings/` | Conventional-baseline feature ablations. |
| `varying_genes/` | Cell fate vs number of genes. |
| `varying_input_lengths/` | Cell fate and division vs input length (1–10). |
| `plots/` | Figure panels written by the plotting scripts. |

---

## Reproducing the paper

### 1. Data preparation

```bash
python build_lineage_tree.py        # data/additional/lineage_tree_{children,parent}.csv
python create_json_alive.py         # json/sample_<N>_alive.json (N = 1..8)
python create_json_unborn.py        # optional: full lifecycle JSON of Supplementary Table 1
```

Then copy `json/sample_1_alive.json` to `data/raw/` and `data/additional/lineage_tree_children.csv` to `data/`.
`generate_dataset.py` reads every `*_alive.json` in `data/raw/`, so keep only sample 1 there.

```bash
python images/extract_cell_slices.py --label-mode unlabeled   # images/cell_slices/ (896 x 896 PNG + metadata.json)
python download_gemma3_4b.py                                  # gemma3_4b/
python generate_dataset.py --task all_allgenes                # text datasets, seeds 42-46
python generate_dataset.py --task all_image                   # image datasets (slice paths per time point)
```

The image scripts read `RawMemb/`, `SegCell/` and `name_dict.json` from their own folder (`images/`). If the
volumes are stored elsewhere, pass `--images-dir <folder>` (or set `CELLDEV_IMAGES_DIR`) to both image scripts, and
`--image_base_dir <folder>/cell_slices` to `generate_dataset.py`.

### 2. Main comparison (Fig. 2b, Figs. 3–5, Supplementary Table 2)

```bash
python baseline_embeddings.py --task all_allgenes                  # embedding + linear / MLP, text only
python baseline_embeddings.py --task all_image --image-type all    # + raw-membrane or segmented slice
python run_ml_baseline_no_embeddings.py                            # conventional baselines (age + size + gene)
python run_ml_feature_ablation_no_embeddings.py                    # conventional baselines (gene; size + gene)
python evaluate_embeddings_results.py                              # metrics, comparison_summary.txt, diagnostic plots
```

### 3. Ablations and sweeps

```bash
python test_cellfate_feature_ablation.py              # Fig. 3e, Fig. 2b
python test_division_time_feature_ablation.py         # Fig. 4c, Fig. 2b
python test_timeseries_feature_ablation.py            # Fig. 5b
python test_cellfate_varying_genes.py                 # Fig. 3f (seed 42, 5 random gene subsets per size)
python test_cellfate_division_varying_input.py --task both   # Figs. 3g and 4e
```

### 4. Figures

```bash
python generate_comparison_heatmaps_by_task.py        # Fig. 2b
python plot_cellfate_perclass_table.py                # Fig. 3b
python plot_cellfate_confusion_matrix.py              # Fig. 3d
python plot_cellfate_feature_ablation.py              # Fig. 3e
python plot_cellfate_varying_genes.py                 # Fig. 3f
python plot_varying_input_lengths.py                  # Figs. 3g and 4e
python plot_division_time_feature_ablation.py         # Figs. 4c and 4d
python plot_timeseries_feature_ablation.py            # Fig. 5b
python plot_timeseries_feature_trends.py --ranking_mode absolute --zero_mode include   # Fig. 5d
```

Embedding scripts take `--gpu` (index or UUID). Each script documents its inputs and outputs in its module
docstring and `--help`.

---

## Figure and table map

| Paper item | Produced by | Data from |
|------------|-------------|-----------|
| Fig. 1b (3D cell meshes, 2D slices) | `images/plot_3d_cell_meshes.py`, `images/extract_cell_slices.py` | CMOS volumes |
| Fig. 2b (model comparison heatmaps) | `generate_comparison_heatmaps_by_task.py` | `baseline_results/comparison_summary.txt`, feature-ablation `summary.json` files |
| Fig. 3b (per-class recall and AUROC) | `plot_cellfate_perclass_table.py` | embedding + MLP, segmented image, seed 42 |
| Fig. 3c (predicted vs true class counts) | `evaluate_embeddings_results.py` | same predictions as Fig. 3b |
| Fig. 3d (confusion matrix) | `plot_cellfate_confusion_matrix.py` | same predictions as Fig. 3b |
| Fig. 3e (fate feature ablation) | `plot_cellfate_feature_ablation.py` | `cellfate_feature_ablation/`, `baseline_results/` |
| Fig. 3f (number of genes) | `plot_cellfate_varying_genes.py` | `varying_genes/`, `baseline_results/` |
| Fig. 3g, Fig. 4e (input length) | `plot_varying_input_lengths.py` | `varying_input_lengths/` |
| Fig. 4b (predicted vs true division time) | `evaluate_embeddings_results.py` | `baseline_results/division_time_allgenes/` (MLP, seed 42) |
| Fig. 4c, 4d (division feature ablation, feature dependence) | `plot_division_time_feature_ablation.py` | `division_time_feature_ablation/`, `baseline_results/` |
| Fig. 5b (time-series feature ablation) | `plot_timeseries_feature_ablation.py` | `timeseries_feature_ablation/`, `baseline_results/` |
| Fig. 5c (time-series scatter by horizon) | `evaluate_embeddings_results.py` | `baseline_results/timeseries_allgenes/` |
| Fig. 5d (single-cell trajectories) | `plot_timeseries_feature_trends.py` | `baseline_results/timeseries_allgenes/` (MLP, seed 42) |
| Supplementary Table 1 (JSON fields) | `create_json_alive.py`, `create_json_unborn.py` | raw CMOS tables |
| Supplementary Table 2 (fate accuracy by stage) | `evaluate_embeddings_results.py`, `run_ml_baseline_no_embeddings.py` | "Phase Accuracy" blocks of `comparison_summary.txt` (seed 42) |

---

## Script reference

### Data preparation

| Script | Purpose |
|--------|---------|
| `build_lineage_tree.py` | Builds the parent → daughter and daughter → parent lineage tables from CMOS names. |
| `create_json_alive.py` | Converts the raw CMOS tables into per-cell, per-time-point alive records (`sample_<N>_alive.json`). |
| `create_json_unborn.py` | Builds the full intermediate representation with lifecycle states (unborn, alive, divided, dead); not read by the models. |
| `images/extract_cell_slices.py` | Extracts the central 2D raw-membrane and segmentation slice of each cell at each time point (896 × 896, fixed scale, target cell marked with a yellow "x"). |
| `images/plot_3d_cell_meshes.py` | Interactive 3D views of the volumes for Fig. 1b. |
| `download_gemma3_4b.py` | Downloads `gemma-3-4b-it` into `gemma3_4b/` and checks that it loads. |
| `generate_dataset.py` | Serializes valid time points as `Time_t: volume=..., surface_area=..., age=..., gene_g=...`, builds the sliding windows and targets of the three tasks, and writes the splits (fate-stratified for cell fate; one shared 80/20 cell-level split for division and time series). |

### Models and evaluation

| Script | Purpose |
|--------|---------|
| `baseline_embeddings.py` | Extracts frozen Gemma 3 embeddings (text, or image + text) and trains the linear and MLP heads for all three tasks; caches embeddings and writes predictions to `baseline_results/`. |
| `run_ml_baseline_no_embeddings.py` | Conventional baselines on the concatenated measurements of the same windows (2,075 features for 5 × [volume, surface area, age, 412 genes]). |
| `run_ml_feature_ablation_no_embeddings.py` | Conventional baselines with gene-only and size + gene inputs. |
| `evaluate_embeddings_results.py` | Computes metrics (accuracy, macro/weighted F1 and AUROC, per-class scores, stage-wise accuracy; MAE and RMSE; pooled time-series MAE), merges them across seeds into `comparison_summary.txt` and draws diagnostic plots. |

### Ablations and sweeps

| Script | Purpose |
|--------|---------|
| `test_cellfate_feature_ablation.py` | Cell fate with gene-only and size + gene inputs (embeddings). |
| `test_division_time_feature_ablation.py` | Cell division with gene-only and size + gene inputs (embeddings). |
| `test_timeseries_feature_ablation.py` | Time series with ablated inputs; targets always include all 415 features. |
| `test_cellfate_varying_genes.py` | Cell fate with random gene panels of 2–400 genes (5 subsets per size, seed 42). |
| `test_cellfate_division_varying_input.py` | Cell fate and division with 1–10 input time points on a matched dataset (same cells and window endpoints for every length). |

### Plotting

| Script | Purpose |
|--------|---------|
| `plot_style.py` | Shared matplotlib style imported by all plotting scripts. |
| `generate_comparison_heatmaps_by_task.py` | Model × input-feature heatmaps (Fig. 2b). |
| `plot_cellfate_perclass_table.py` | Per-class window counts, recall and AUROC table (Fig. 3b). |
| `plot_cellfate_confusion_matrix.py` | Confusion matrix (Fig. 3d). |
| `plot_cellfate_feature_ablation.py` | Accuracy and AUROC across input features (Fig. 3e). |
| `plot_cellfate_varying_genes.py` | Accuracy and AUROC vs number of genes (Fig. 3f). |
| `plot_varying_input_lengths.py` | Performance vs number of input time points (Figs. 3g, 4e). |
| `plot_division_time_feature_ablation.py` | Division feature ablation and dependence on age, volume and surface area (Figs. 4c, 4d). |
| `plot_timeseries_feature_ablation.py` | Pooled time-series MAE across input features (Fig. 5b). |
| `plot_timeseries_feature_trends.py` | Stitched whole-lifetime forecasts of single test cells, ranked by an absolute similarity score (Fig. 5d). |

---

## Requirements

Python 3 with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `torch`, `transformers` (4.54 was used),
`huggingface_hub`, `Pillow`, `nibabel`, `scipy`, `tqdm` and `plotly` (3D views only). Embedding extraction needs a GPU
that fits Gemma 3 4B in bfloat16; the conventional baselines and plotting scripts run on CPU.

---

## License

This code is released under the [MIT License](LICENSE).

## Citation

If you use this code, please cite:

> Jingfeng Pan, Manuel Schürch and Guoye Guan. CellDev-LLM: A Multimodal Large Language Model Framework for Predicting Cellular Dynamics
> during *Caenorhabditis elegans* Embryogenesis.
