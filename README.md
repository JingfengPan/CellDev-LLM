# virtual_cell

Computational pipeline for predicting **embryonic cell development** from lineage-aligned dynamics and imaging. The codebase trains and evaluates models on three supervised targets:

| Task | Goal |
|------|------|
| **Cell fate** | Classify terminally differentiated fate categories from gene expression and morphology cues (optionally with microscopy slices). |
| **Division time** | Predict remaining division-index steps until division stops (integer outcome). |
| **Timeseries** | Forecast future gene-expression–style state vectors over rolling windows from past observations. |

Models fall into three families: **frozen Gemma 3 multimodal embeddings + sklearn heads**, **tabular ML without embeddings** (linear / small MLP / optional XGBoost), and **instruction-tuned Gemma (LoRA)** for generative evaluation. Scripts share a common split convention (`train/` and `test/` JSONL files keyed by task and random seed).

---

## Top-level folders

| Path | Role |
|------|------|
| **`data/`** | All training and evaluation corpora (see [Data layout](#data-layout)). |
| **`gemma3_4b/`** | Local Hugging Face snapshot of Gemma 3 (4B) used for embeddings and fine-tuning; populated by `gemma3_4b/download_gemma3.py` or your own copy. |
| **`images/`** | NIfTI volumes, extracted 2D cell slices (`cell_slices/`), ID–name maps, and visualization utilities. |
| **`train/`** | Fine-tuned LoRA adapters and training artifacts per task and seed (`cellfate/`, `division_time/`, `timeseries/`, each with `seed*/model/`, metrics, predictions). |
| **`baseline_results/`** | Default output for embedding and non-embedding baseline runs: per-task prediction JSON, `comparison_summary.txt`, embedding `.npz` caches, etc. |
| **`plots/`** | Saved figures from plotting scripts (mirrors experiment names, e.g. `comparison_heatmaps/`, `varying_input_lengths/`). |
| **`benchmark_experiments/`** | Structured benchmark outputs (e.g. rolling timeseries correlation JSON/PNGs; division-time lineage comparison tables). |

### Experiment / ablation output directories

These folders are produced by sweep and ablation drivers; each may contain `datasets/`, `results/`, per-seed summaries, and `summary.json` where applicable.

| Path | Produced by |
|------|----------------|
| **`cellfate_feature_ablation/`** | `test_cellfate_feature_ablation.py` |
| **`cellfate_gene_ablation/`** | `test_cellfate_gene_ablation.py` |
| **`division_time_feature_ablation/`** | `test_division_time_feature_ablation.py` |
| **`division_time_gene_ablation/`** | `test_division_time_gene_ablation.py` |
| **`timeseries_feature_ablation/`** | `test_timeseries_feature_ablation.py` |
| **`ml_feature_ablation_no_embeddings/`** | `run_ml_feature_ablation_no_embeddings.py` |
| **`varying_genes/`** | `test_cellfate_varying_genes.py` |
| **`varying_input_lengths/`** | `test_cellfate_division_varying_input.py` |
| **`varying_window_sizes/`** | `test_timeseries_varying_window_sizes.py` (nested `input_*_output_*` sweeps) |
| **`cellfate_image_seg_results/`** | `run_cellfate_image_seg_experiments.py` |

---

## Data layout

Inside **`data/`**:

| Path | Contents |
|------|----------|
| **`raw/`** | Per-embryo **alive-cell** JSON dumps (e.g. `sample_*_alive.json`) used as the source for dataset generation and some benchmarks. |
| **`datasets/`** | **Generated JSONL splits**: `train/{task}_train_seed{N}.jsonl` and `test/{task}_test_seed{N}.jsonl` for tasks such as `cellfate_allgenes`, `division_time_allgenes`, `timeseries_allgenes`, and image-augmented variants (`*_image_allgenes`). Produced by **`generate_dataset.py`**. |
| **`instruct/`** | Instruction-formatted copies of those splits for Gemma fine-tuning/eval (**`prepare_instruct_texts.py`** → paths like `data/instruct/train/{task}_seed{N}_instruct.jsonl`). |
| **`datasets_sample_transfer/`** | Optional splits for **cross-sample** embedding evaluation (**`test_embeddings_on_new_samples.py`**). |
| **`lineage_tree_children.csv`** | Reference lineage relationships used in lineage-aware benchmarks where applicable. |

Image tensors feeding multimodal rows live under **`images/cell_slices/`** (PNG crops indexed by timepoint and cell), aligned with paths referenced inside JSONL examples.

---

## Python scripts (quick reference)

Scripts live at the repo root unless noted. Many expose **`python script.py --help`** for CLI details.

### Dataset preparation

| Script | Purpose |
|--------|---------|
| **`generate_dataset.py`** | Build JSONL train/test files from `data/raw` for chosen tasks, sliding-window lengths, and optional slice paths. |

### Embedding + classical heads (frozen Gemma backbone)

| Script | Purpose |
|--------|---------|
| **`baseline_embeddings.py`** | Extract Gemma embeddings and train sklearn heads (linear / MLP / optional XGBoost); writes predictions and embedding caches under `--output_dir` (default `baseline_results`). |
| **`evaluate_embeddings_results.py`** | Aggregate metrics, update comparison summaries, and regenerate diagnostic plots from saved prediction JSONs. |

### ML without embeddings

| Script | Purpose |
|--------|---------|
| **`run_ml_baseline_no_embeddings.py`** | Strong tabular baselines on engineered gene/size features for all-genes tasks. |
| **`run_ml_feature_ablation_no_embeddings.py`** | Gene-only vs volume+surface+genes bundles across tasks into `ml_feature_ablation_no_embeddings/`. |

### Instruction-tuned Gemma (LoRA)

| Script | Purpose |
|--------|---------|
| **`prepare_instruct_texts.py`** | Convert canonical JSONL splits to instruct JSONL under `data/instruct/`. |
| **`train_gemma_model.py`** | Fine-tune per-task LoRA weights; checkpoints under `train/<task>/seed*/`. |
| **`evaluate_gemma_model.py`** | Evaluate saved adapters on instruct test splits and report task metrics. |

### Segmentation-focused cell-fate experiments

| Script | Purpose |
|--------|---------|
| **`run_cellfate_image_seg_experiments.py`** | Four segmentation-image protocol variants + JSON summaries. |
| **`plot_cellfate_image_seg.py`** | Bar charts from those summary JSON files. |

### Benchmarks & paper-style comparisons

| Script | Purpose |
|--------|---------|
| **`timeseries_benchmark.py`** | Rolling-window correlation benchmark vs reference lineages; JSON + PNG outputs. |
| **`single_timepoint_lineage_benchmark.py`** | Lightweight single-timepoint lineage rollout comparison. |
| **`division_time_benchmark.py`** | Compare lineage formula baselines vs `division_time_allgenes` embedding predictions; writes JSON/CSV/PNGs under `benchmark_experiments/division_time_benchmark/`. |
| **`plot_timeseries_paper_comparison_table.py`** | Table figure from timeseries benchmark JSON (e.g. peak correlation vs references). |

### Ablations and sweeps (`test_*.py`)

| Script | Purpose |
|--------|---------|
| **`test_cellfate_feature_ablation.py`** | Feature subsets for cell fate. |
| **`test_cellfate_gene_ablation.py`** | Leave-one-gene-out for cell fate. |
| **`test_cellfate_varying_genes.py`** | Accuracy vs number of genes. |
| **`test_cellfate_division_varying_input.py`** | Fixed sweep of input lengths (1–10) for cell fate and/or division time. |
| **`test_division_time_feature_ablation.py`** | Feature subsets for division time. |
| **`test_division_time_gene_ablation.py`** | Leave-one-gene-out for division time. |
| **`test_timeseries_feature_ablation.py`** | Timeseries input-feature ablations. |
| **`test_timeseries_varying_window_sizes.py`** | Timeseries window/hyperparameter grid; `varying_window_sizes/summary.json`. |
| **`test_embeddings_on_new_samples.py`** | Sample-holdout generalization with frozen embeddings + heads. |

### Plotting utilities

| Script | Purpose |
|--------|---------|
| **`plot_style.py`** | Shared matplotlib styling; imported by other plot scripts. |
| **`generate_comparison_heatmaps_by_task.py`** | Model × feature heatmaps from merged summaries. |
| **`plot_cellfate_feature_ablation.py`**, **`plot_division_time_feature_ablation.py`**, **`plot_timeseries_feature_ablation.py`** | Ablation bar / comparison plots from each experiment’s `summary.json` + `baseline_results`. |
| **`plot_cellfate_varying_genes.py`**, **`plot_varying_input_lengths.py`**, **`plot_timeseries_varying_window_sizes.py`** | Sweep visualizations from each `summary.json`. |
| **`plot_cellfate_perclass_table.py`**, **`plot_cellfate_confusion_matrix.py`** | Per-class table and confusion matrix from prediction JSONs. |
| **`plot_timeseries_feature_trends.py`** | Gene / state “prediction vs truth” trajectories from timeseries prediction files. |

### Image pipeline (`images/`)

| Script | Purpose |
|--------|---------|
| **`images/extract_cell_slices.py`** | Raster 2D slices from RawMemb / SegCell NIfTI into `images/cell_slices/`. |
| **`images/plot_3d_cell_meshes.py`** | Export Plotly HTML 3D views of membrane isosurfaces or cell meshes over time. |

### Model bootstrap

| Script | Purpose |
|--------|---------|
| **`gemma3_4b/download_gemma3.py`** | Download `unsloth/gemma-3-4b-it` into `gemma3_4b/` and verify load (edit `LOCAL_DIR` if you relocate weights). |

---

## Suggested reading order

1. **`generate_dataset.py`** — how raw JSON becomes task JSONL.  
2. **`baseline_embeddings.py`** — main frozen-embedding evaluation loop.  
3. **`evaluate_embeddings_results.py`** — how metrics and `comparison_summary.txt` are produced.  
4. **`train_gemma_model.py`** / **`evaluate_gemma_model.py`** — if you use generative Gemma evaluation.  

For questions about a specific flag or default path, prefer the module docstring at the top of each script and `python <script.py> --help`.
