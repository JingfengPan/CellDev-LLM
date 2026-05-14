#!/usr/bin/env python3
"""
Purpose:
    Lightweight benchmark comparing lineage rollout dynamics against embedding-assisted predictions using JSON lineage snapshots.

Input:
    - CLI ``--raw-json`` default ``data/raw/sample_1_alive.json``, checkpoint ``--model-path``, optimization knobs ``--batch-size``, ``--mlp-epochs``, ``--learning-rate``,
      ``--gpu``, ``--seed``, outputs ``--output-json`` / ``--output-png``.

Output:
    - Serialized metrics JSON plus diagnostic PNG visualizations at configured paths (defaults embedded via constants near header).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from generate_dataset import DatasetProcessor  # noqa: E402
from plot_style import apply_plot_style, div_ts_figsize  # noqa: E402
from timeseries_benchmark import (  # noqa: E402
    REFERENCE_PATH1,
    REFERENCE_PATH2,
    _apply_gpu_selector,
    _collect_raw_data_single,
    _pearson_paired_features,
    build_trajectory,
)


BENCHMARK_DIR = os.path.join("benchmark_experiments", "timeseries_benchmark")
DEFAULT_OUTPUT_JSON = os.path.join(BENCHMARK_DIR, "single_timepoint_lineage_rollout_last_seed42.json")
DEFAULT_OUTPUT_PNG = os.path.join(BENCHMARK_DIR, "single_timepoint_lineage_rollout_last_seed42.png")
DEFAULT_MODEL_PATH = "/michorlab/jingfeng/virtual_cell/gemma3_4b"


class MinimalTextEmbeddingExtractor:
    """Small local text-only extractor to avoid importing sklearn-heavy baseline_embeddings."""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading text embedding model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.input_device = self.device
        self.model.eval()
        print(f"Model loaded. Input embeddings on {self.input_device}.")

    def extract_embeddings(
        self,
        texts: List[str],
        images: Optional[List[Any]] = None,
        pooling: str = "mean",
        batch_size: int = 1,
        max_length: Optional[int] = None,
    ) -> np.ndarray:
        del images
        import torch

        all_embeddings: List[np.ndarray] = []
        n_batches = (len(texts) + batch_size - 1) // batch_size
        print(f"Extracting embeddings for {len(texts)} text samples (pooling={pooling})...")
        with torch.no_grad():
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, len(texts))
                if batch_idx % 100 == 0 or batch_idx == n_batches - 1:
                    print(f"  Processing batch {batch_idx + 1}/{n_batches} ({end}/{len(texts)})")
                tok_kwargs: Dict[str, Any] = {
                    "return_tensors": "pt",
                    "padding": True,
                    "truncation": max_length is not None,
                }
                if max_length is not None:
                    tok_kwargs["max_length"] = max_length
                enc = self.tokenizer(texts[start:end], **tok_kwargs)
                enc = {
                    k: v.to(self.input_device) if isinstance(v, torch.Tensor) else v
                    for k, v in enc.items()
                }
                outputs = self.model(**enc, output_hidden_states=True, return_dict=True)
                hidden = outputs.hidden_states[-1]
                attention = enc["attention_mask"].unsqueeze(-1)
                if pooling == "mean":
                    emb = (hidden * attention).sum(dim=1) / attention.sum(dim=1)
                elif pooling == "last":
                    seq_lengths = enc["attention_mask"].sum(dim=1) - 1
                    batch_indices = torch.arange(hidden.size(0), device=hidden.device)
                    emb = hidden[batch_indices, seq_lengths]
                else:
                    raise ValueError(f"Unsupported pooling for lightweight extractor: {pooling}")
                all_embeddings.append(emb.float().cpu().numpy())
        out = np.vstack(all_embeddings)
        print(f"Extracted embeddings shape: {out.shape}")
        return out


@dataclass
class RepresentativeState:
    cell: str
    parent: Optional[str]
    time_key: str
    feature: np.ndarray


@dataclass
class EmbeddingMLPHead:
    name: str
    model: Any
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray


def _select_index(n: int, mode: str) -> int:
    if mode == "first":
        return 0
    if mode == "mid":
        return n // 2
    if mode == "last":
        return n - 1
    raise ValueError(f"Unknown representative mode: {mode}")


def _apply_single_state_constraints(vec: np.ndarray) -> np.ndarray:
    x = vec.reshape(-1).copy()
    x[0] = max(x[0], 10.0)
    x[1] = max(x[1], 10.0)
    x[2] = float(max(int(round(x[2])), 0))
    x[3:] = np.maximum(x[3:], 0.0)
    return x


def _format_state_text(
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    time_key: str,
    feature: np.ndarray,
) -> str:
    gene_names = list(gene_list)
    row = feature.reshape(-1)
    frow = [float(row[0]), float(row[1]), float(row[2])] + [
        float(row[3 + k]) for k in range(len(gene_names))
    ]
    return f"Time_{int(time_key)}: " + proc._format_features_allgenes(frow, gene_names)


def _collect_representative_states(
    sample: Dict[str, Any],
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    mode: str,
) -> Dict[str, RepresentativeState]:
    states: Dict[str, RepresentativeState] = {}
    for cell, cell_time_data in sample.items():
        if not isinstance(cell_time_data, dict):
            continue
        keys, feats = build_trajectory(proc, cell_time_data, gene_list)
        if not keys:
            continue
        idx = _select_index(len(keys), mode)
        tk = keys[idx]
        rec = cell_time_data.get(str(tk))
        parent = rec.get("parent") if isinstance(rec, dict) else None
        states[cell] = RepresentativeState(
            cell=cell,
            parent=str(parent) if parent else None,
            time_key=str(tk),
            feature=feats[idx].astype(np.float64),
        )
    return states


def _fit_embedding_mlp(
    train_emb: np.ndarray,
    y: np.ndarray,
    seed: int,
    epochs: int,
    learning_rate: float,
) -> EmbeddingMLPHead:
    import torch

    torch.manual_seed(seed)

    x_mean = train_emb.mean(axis=0)
    y_mean = y.mean(axis=0)
    x_scale = train_emb.std(axis=0)
    y_scale = y.std(axis=0)
    x_scale[x_scale < 1e-12] = 1.0
    y_scale[y_scale < 1e-12] = 1.0

    x_tr = (train_emb - x_mean) / x_scale
    y_tr = (y - y_mean) / y_scale

    x_tensor = torch.as_tensor(x_tr, dtype=torch.float32)
    y_tensor = torch.as_tensor(y_tr, dtype=torch.float32)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_tensor.shape[1], 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, y_tensor.shape[1]),
    )
    opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x_tensor), y_tensor)
        loss.backward()
        opt.step()
    model.eval()
    return EmbeddingMLPHead("embedding_mlp", model, x_mean, x_scale, y_mean, y_scale)


def _predict_from_embedding(pack: EmbeddingMLPHead, emb: np.ndarray) -> np.ndarray:
    import torch

    x_scaled = (emb.reshape(1, -1) - pack.x_mean) / pack.x_scale
    with torch.no_grad():
        pred_scaled = pack.model(torch.as_tensor(x_scaled, dtype=torch.float32)).cpu().numpy()
    pred = (pred_scaled * pack.y_scale + pack.y_mean).ravel()
    return _apply_single_state_constraints(pred)


def _collect_training_edges(
    states: Dict[str, RepresentativeState],
) -> Tuple[List[Tuple[str, str]], np.ndarray]:
    ys: List[np.ndarray] = []
    edges: List[Tuple[str, str]] = []
    for child, child_state in states.items():
        parent = child_state.parent
        if parent is None or parent not in states:
            continue
        ys.append(child_state.feature)
        edges.append((parent, child))
    if not edges:
        raise RuntimeError("No parent->child training edges found.")
    return edges, np.vstack(ys)


def _rollout_path(
    path_cells: Sequence[str],
    states: Dict[str, RepresentativeState],
    pack: EmbeddingMLPHead,
    extractor: Any,
    proc: DatasetProcessor,
    gene_list: Sequence[str],
    batch_size: int,
) -> Dict[str, Any]:
    available = [c for c in path_cells if c in states]
    if len(available) < 2:
        return {"error": "insufficient_cells", "available_cells": available}

    out: Dict[str, Any] = {
        "start_cell": available[0],
        "start_time_key": states[available[0]].time_key,
        "target_cells": available[1:],
    }
    current_feature = states[available[0]].feature.copy()
    current_time_key = states[available[0]].time_key
    rows: List[Dict[str, Any]] = []
    for target_cell in available[1:]:
        text = _format_state_text(proc, gene_list, current_time_key, current_feature)
        emb = extractor.extract_embeddings(
            [text],
            images=None,
            pooling="mean",
            batch_size=batch_size,
            max_length=None,
        )
        pred = _predict_from_embedding(pack, emb)
        target = states[target_cell].feature
        rows.append(
            {
                "cell": target_cell,
                "representative_time_key": states[target_cell].time_key,
                "correlation": _pearson_paired_features(target, pred),
            }
        )
        current_feature = pred
        current_time_key = states[target_cell].time_key
    out[pack.name] = rows
    return out


def run_experiment(
    raw_json: str,
    representative: str,
    seed: int,
    gpu: str,
    model_path: str,
    batch_size: int,
    mlp_epochs: int,
    learning_rate: float,
) -> Dict[str, Any]:
    proc = DatasetProcessor(
        json_folder_path=os.path.dirname(raw_json) or ".",
        task="timeseries_allgenes",
        input_length=1,
        output_length=1,
        datasets_path="/tmp",
    )
    raw_data = _collect_raw_data_single(raw_json)
    _, sample = raw_data[0]
    gene_list = proc._collect_all_available_genes(raw_data)
    states = _collect_representative_states(sample, proc, gene_list, representative)
    edges, y_train = _collect_training_edges(states)

    _apply_gpu_selector(gpu)
    extractor = MinimalTextEmbeddingExtractor(model_path)
    train_texts = [
        _format_state_text(proc, gene_list, states[parent].time_key, states[parent].feature)
        for parent, _child in edges
    ]
    train_emb = extractor.extract_embeddings(
        train_texts,
        images=None,
        pooling="mean",
        batch_size=batch_size,
        max_length=None,
    )
    pack = _fit_embedding_mlp(train_emb, y_train, seed, mlp_epochs, learning_rate)

    return {
        "raw_json": raw_json,
        "representative": representative,
        "seed": seed,
        "n_genes": len(gene_list),
        "vec_dim": 3 + len(gene_list),
        "n_representative_cells": len(states),
        "n_train_edges": len(edges),
        "model_path": model_path,
        "predictor": pack.name,
        "train_mode": "embedding_mlp_all_available_parent_child_edges",
        "eval_mode": "autoregressive_single_representative_state_text_embedding",
        "timepoint_selection": (
            f"{representative} valid timepoint per cell; each row records representative_time_key"
        ),
        "mlp_epochs": mlp_epochs,
        "learning_rate": learning_rate,
        "paths": {
            "path1": _rollout_path(
                REFERENCE_PATH1, states, pack, extractor, proc, gene_list, batch_size
            ),
            "path2": _rollout_path(
                REFERENCE_PATH2, states, pack, extractor, proc, gene_list, batch_size
            ),
        },
    }


def plot_results(results: Dict[str, Any], output_png: str) -> None:
    import matplotlib.pyplot as plt

    apply_plot_style()
    fig, axes = plt.subplots(2, 1, figsize=div_ts_figsize(9.0), sharey=True)
    colors = {"embedding_mlp": "#2ca02c"}
    labels = {"embedding_mlp": "Embedding + MLP"}
    representative = results.get("representative", "unknown")

    for ax, path_name, title in zip(
        axes,
        ("path1", "path2"),
        ("P0 -> ABplpaaaapa", "P0 -> Dapppa"),
    ):
        path_blob = results["paths"][path_name]
        if "error" in path_blob:
            ax.set_title(f"{title}: {path_blob['error']}")
            continue
        for pred_name in ("embedding_mlp",):
            rows = path_blob.get(pred_name, [])
            x = np.arange(len(rows))
            y = [r["correlation"] for r in rows]
            cell_labels = [r["cell"] for r in rows]
            ax.plot(
                x,
                y,
                marker="o",
                linewidth=2,
                color=colors[pred_name],
                label=labels[pred_name],
            )
            ax.set_xticks(x)
            ax.set_xticklabels(cell_labels, rotation=35, ha="right")
        ax.set_title(f"{title} ({representative} valid timepoint)")
        ax.set_ylabel("Correlation (r)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

    axes[-1].set_xlabel("Autoregressive target cell")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_png) or ".", exist_ok=True)
    fig.savefig(output_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-timepoint lineage rollout benchmark.")
    parser.add_argument("--raw-json", type=str, default="data/raw/sample_1_alive.json")
    parser.add_argument(
        "--representative",
        type=str,
        default="last",
        choices=["first", "mid", "last"],
        help="One valid timepoint to keep per cell. Default: last.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--model-path", type=str, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--mlp-epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-png", type=str, default=DEFAULT_OUTPUT_PNG)
    args = parser.parse_args()

    raw_json = args.raw_json
    if not os.path.isabs(raw_json):
        raw_json = os.path.join(_SCRIPT_DIR, raw_json)
    output_json = args.output_json
    if not os.path.isabs(output_json):
        output_json = os.path.join(_SCRIPT_DIR, output_json)
    output_png = args.output_png
    if not os.path.isabs(output_png):
        output_png = os.path.join(_SCRIPT_DIR, output_png)

    results = run_experiment(
        raw_json,
        args.representative,
        args.seed,
        args.gpu,
        args.model_path,
        args.batch_size,
        args.mlp_epochs,
        args.learning_rate,
    )
    os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    plot_results(results, output_png)

    print(f"Wrote {output_json}")
    print(f"Wrote {output_png}")


if __name__ == "__main__":
    main()
