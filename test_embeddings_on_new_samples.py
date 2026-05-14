#!/usr/bin/env python3
"""
Purpose:
    Evaluate frozen embeddings plus lightweight heads trained on source embryos against novel samples withheld during training for domain-shift diagnostics.

Input:
    - CLI referencing ``--datasets_path``, pooling knobs, embedding dirs ``--embeddings_dir`` / ``--heads_dir``, rolling-window lengths, ``--raw_data_folder``, optional ``--sample_datasets_path``,
      comma-separated ``--source_samples`` vs ``--target_samples``, consolidation ``--save_path``.

Output:
    - JSON metrics blob ``baseline_results/sample_transfer_metrics_seed42.json`` default capturing aggregate scores plus optional predictions depending on branches executed.
"""

import argparse
import csv
import json
import os
import pickle
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from baseline_embeddings import (
    BaseEmbeddingExtractor,
    get_gene_order_from_outputs,
    get_image_path_from_item,
    load_data_for_task,
    parse_timeseries_output,
)
from evaluate_embeddings_results import compute_classification_metrics, compute_regression_metrics
from generate_dataset import DatasetProcessor


def _parse_sample_list(text: str) -> List[int]:
    vals = [x.strip() for x in text.split(",") if x.strip()]
    return [int(v) for v in vals]


def _safe_sample_id(item: Dict[str, Any]) -> Optional[int]:
    val = item.get("sample")
    if val is None:
        return None
    try:
        return int(val)
    except Exception:
        return None


def _load_task_pool(task: str, seed: int, datasets_path: str) -> List[Dict[str, Any]]:
    train_data, test_data = load_data_for_task(task, seed=seed, base_dir=datasets_path)
    return list(train_data) + list(test_data)


def _load_task_pool_with_splits(task: str, seed: int, datasets_path: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train_data, test_data = load_data_for_task(task, seed=seed, base_dir=datasets_path)
    return list(train_data), list(test_data)


def _load_source_records_from_train_split(
    task: str,
    seed: int,
    datasets_path: str,
    source_samples: Sequence[int],
) -> List[Dict[str, Any]]:
    train_path = os.path.join(datasets_path, "train", f"{task}_train_seed{seed}.jsonl")
    rows = _read_jsonl(train_path)
    source_set = set(source_samples)
    return [r for r in rows if _safe_sample_id(r) in source_set]


def _extract_embeddings(
    extractor: BaseEmbeddingExtractor,
    records: Sequence[Dict[str, Any]],
    pooling: str,
    batch_size: int,
    max_length: Optional[int],
    image_type: Optional[str] = None,
) -> np.ndarray:
    inputs = [r["input"] for r in records]
    images = None
    if image_type is not None:
        images = [get_image_path_from_item(r, image_type=image_type) for r in records]
    return extractor.extract_embeddings(
        inputs,
        images=images,
        pooling=pooling,
        batch_size=batch_size,
        max_length=max_length,
    )


def _embedding_npz_path(embeddings_dir: str, pooling: str, embedding_task_name: str, seed: int) -> str:
    return os.path.join(embeddings_dir, pooling, f"{embedding_task_name}_seed{seed}_embeddings.npz")


def _record_cache_key(rec: Dict[str, Any], image_type: Optional[str]) -> str:
    img = get_image_path_from_item(rec, image_type=image_type) if image_type is not None else None
    return json.dumps(
        {
            "sample": rec.get("sample"),
            "cell": rec.get("cell"),
            "input": rec.get("input"),
            "output": rec.get("output"),
            "image": img,
        },
        sort_keys=True,
    )


def _load_cached_embedding_map_for_task(
    task: str,
    embedding_task_name: str,
    seed: int,
    datasets_path: str,
    embeddings_dir: str,
    pooling: str,
    image_type: Optional[str],
) -> Optional[Dict[str, np.ndarray]]:
    npz_path = _embedding_npz_path(embeddings_dir, pooling, embedding_task_name, seed)
    if not os.path.exists(npz_path):
        return None

    train_data, test_data = _load_task_pool_with_splits(task, seed=seed, datasets_path=datasets_path)
    with np.load(npz_path, allow_pickle=True) as data:
        train_emb = data["train_embeddings"]
        test_emb = data["test_embeddings"]

    if len(train_data) != train_emb.shape[0] or len(test_data) != test_emb.shape[0]:
        raise ValueError(
            f"Cached embeddings shape mismatch for {embedding_task_name}: "
            f"train_data={len(train_data)} vs train_emb={train_emb.shape[0]}, "
            f"test_data={len(test_data)} vs test_emb={test_emb.shape[0]}"
        )

    emb_map: Dict[str, np.ndarray] = {}
    for rec, emb in zip(train_data, train_emb):
        emb_map[_record_cache_key(rec, image_type=image_type)] = emb
    for rec, emb in zip(test_data, test_emb):
        emb_map[_record_cache_key(rec, image_type=image_type)] = emb
    print(f"Loaded cached embeddings from {npz_path}")
    return emb_map


def _load_or_compute_source_target_embeddings(
    extractor: Optional[BaseEmbeddingExtractor],
    task: str,
    embedding_task_name: str,
    seed: int,
    cache_datasets_path: str,
    embeddings_dir: str,
    pooling: str,
    source_records: Sequence[Dict[str, Any]],
    target_records: Sequence[Dict[str, Any]],
    batch_size: int,
    max_length: Optional[int],
    image_type: Optional[str],
) -> Tuple[np.ndarray, np.ndarray]:
    cache_map: Dict[str, np.ndarray] = {}
    loaded_map = _load_cached_embedding_map_for_task(
        task=task,
        embedding_task_name=embedding_task_name,
        seed=seed,
        datasets_path=cache_datasets_path,
        embeddings_dir=embeddings_dir,
        pooling=pooling,
        image_type=image_type,
    )
    if loaded_map is not None:
        cache_map = loaded_map

    def _resolve_embeddings(records: List[Dict[str, Any]]) -> np.ndarray:
        rows: List[np.ndarray] = []
        missing: List[Dict[str, Any]] = []
        for rec in records:
            key = _record_cache_key(rec, image_type=image_type)
            if key in cache_map:
                rows.append(np.asarray(cache_map[key], dtype=float))
            else:
                missing.append(rec)
                rows.append(None)  # type: ignore[arg-type]
        if missing:
            if extractor is None:
                raise ValueError("Extractor is required to compute missing embeddings.")
            print(f"Computing {len(missing)} missing embeddings for {task}...")
            missing_emb = _extract_embeddings(
                extractor, missing, pooling, batch_size, max_length, image_type=image_type
            )
            m_i = 0
            for i, v in enumerate(rows):
                if v is None:
                    rows[i] = missing_emb[m_i]
                    m_i += 1
        return np.vstack(rows) if rows else np.zeros((0, 1), dtype=float)

    source_x = _resolve_embeddings(list(source_records))
    target_x = _resolve_embeddings(list(target_records))
    return source_x, target_x


def _sample_task_dir(sample_datasets_path: str, task: str) -> str:
    return os.path.join(sample_datasets_path, "by_sample", task)


def _sample_task_path(sample_datasets_path: str, task: str, sample_id: int, seed: int) -> str:
    return os.path.join(_sample_task_dir(sample_datasets_path, task), f"sample_{sample_id}_seed{seed}.jsonl")


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_records_by_sample(
    task: str,
    seed: int,
    sample_datasets_path: str,
    records: Sequence[Dict[str, Any]],
) -> None:
    task_dir = _sample_task_dir(sample_datasets_path, task)
    os.makedirs(task_dir, exist_ok=True)
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for rec in records:
        sid = _safe_sample_id(rec)
        if sid is None:
            continue
        grouped.setdefault(sid, []).append(rec)
    for sid, sample_records in grouped.items():
        path = _sample_task_path(sample_datasets_path, task, sid, seed)
        with open(path, "w") as f:
            for rec in sample_records:
                f.write(json.dumps(rec) + "\n")


def _records_to_input_text(
    processor: DatasetProcessor,
    cell_time_data: Dict[str, Any],
    sequence_time_points: Sequence[int],
    all_available_genes: Sequence[str],
) -> str:
    input_text_parts: List[str] = []
    for t in sequence_time_points:
        rec = cell_time_data.get(str(t)) if isinstance(cell_time_data, dict) else None
        if not isinstance(rec, dict):
            continue
        feats = processor._extract_all_genes(rec)
        features_row = [feats["volume"], feats["surface_area"], feats["age"]] + [
            feats.get(f"gene_{gene}", 0.0) for gene in all_available_genes
        ]
        input_text_parts.append(
            f"Time_{int(t)}: " + processor._format_features_allgenes(features_row, list(all_available_genes))
        )
    return " | ".join(input_text_parts)


def _build_timeseries_sample_records(
    processor: DatasetProcessor,
    alive_data: List[Tuple[int, Dict[str, Any]]],
    samples: Sequence[int],
) -> List[Dict[str, Any]]:
    sample_set = set(samples)
    all_available_genes = processor._collect_all_available_genes(alive_data)
    records: List[Dict[str, Any]] = []
    for sample_idx, sample in alive_data:
        if sample_idx not in sample_set:
            continue
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            if len(time_points) < processor.input_length + processor.output_length:
                continue
            for i in range(len(time_points) - processor.input_length - processor.output_length + 1):
                input_times = time_points[i : i + processor.input_length]
                output_times = time_points[i + processor.input_length : i + processor.input_length + processor.output_length]
                if not all(processor.is_valid_timepoint(cell_time_data.get(t)) for t in input_times + output_times):
                    continue
                input_text = _records_to_input_text(
                    processor, cell_time_data, [int(t) for t in input_times], all_available_genes
                )
                output_text = _records_to_input_text(
                    processor, cell_time_data, [int(t) for t in output_times], all_available_genes
                )
                records.append(
                    {"sample": sample_idx, "cell": cell_name, "input": input_text, "output": output_text}
                )
    return records


def _build_cellfate_image_sample_records(
    processor: DatasetProcessor,
    alive_data: List[Tuple[int, Dict[str, Any]]],
    samples: Sequence[int],
) -> List[Dict[str, Any]]:
    sample_set = set(samples)
    all_available_genes = processor._collect_all_available_genes(alive_data)
    records: List[Dict[str, Any]] = []
    for sample_idx, sample in alive_data:
        if sample_idx not in sample_set:
            continue
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict):
                continue
            time_points = sorted(cell_time_data.keys(), key=int)
            if len(time_points) < processor.input_length:
                continue
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx : start_idx + processor.input_length]
                if not all(processor.is_valid_timepoint(cell_time_data.get(t)) for t in window_times):
                    continue
                image_paths_list = []
                all_images_exist = True
                for t_str in window_times:
                    t = int(t_str)
                    paths = processor._get_image_paths(cell_name, t, image_type="both")
                    if not paths or not all(os.path.exists(p) for p in paths.values()):
                        all_images_exist = False
                        break
                    image_paths_list.append(
                        {
                            "time": t,
                            "rawmemb": paths.get("rawmemb", ""),
                            "segmentation": paths.get("segmentation", ""),
                        }
                    )
                if not all_images_exist:
                    continue
                current_time = int(window_times[-1])
                current_snapshot = cell_time_data.get(str(current_time), {})
                cell_fate = current_snapshot.get("cell_fate") if isinstance(current_snapshot, dict) else "Unknown"
                if cell_fate in ("Unspecified", "Other", None, "Unknown"):
                    continue
                input_text = _records_to_input_text(
                    processor, cell_time_data, [int(t) for t in window_times], all_available_genes
                )
                records.append(
                    {
                        "sample": sample_idx,
                        "cell": cell_name,
                        "input": input_text,
                        "output": cell_fate,
                        "image_paths": image_paths_list,
                    }
                )
    return records


def _build_division_time_sample_records(
    processor: DatasetProcessor,
    alive_data: List[Tuple[int, Dict[str, Any]]],
    samples: Sequence[int],
    raw_data_folder: str,
) -> List[Dict[str, Any]]:
    sample_set = set(samples)
    all_available_genes = processor._collect_all_available_genes(alive_data)
    lineage_path = os.path.join(os.path.dirname(raw_data_folder), "lineage_tree_children.csv")
    parent_to_children: Dict[str, List[str]] = {}
    if os.path.exists(lineage_path):
        with open(lineage_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                parent = row["parent"]
                child1 = row["child1"]
                child2 = row["child2"]
                if child1 and child2:
                    parent_to_children[parent] = [child1, child2]

    cell_first_time: Dict[Tuple[int, str], int] = {}
    for sample_idx, sample in alive_data:
        if sample_idx not in sample_set:
            continue
        for cell_name, cell_time_data in sample.items():
            if isinstance(cell_time_data, dict):
                time_points = sorted(cell_time_data.keys(), key=int)
                if time_points:
                    cell_first_time[(sample_idx, cell_name)] = int(time_points[0])

    records: List[Dict[str, Any]] = []
    for sample_idx, sample in alive_data:
        if sample_idx not in sample_set:
            continue
        for cell_name, cell_time_data in sample.items():
            if not isinstance(cell_time_data, dict) or cell_name not in parent_to_children:
                continue
            child_first_times = [
                cell_first_time.get((sample_idx, child_name)) for child_name in parent_to_children[cell_name]
            ]
            if any(t is None for t in child_first_times):
                continue
            division_time = min(int(t) for t in child_first_times if t is not None)
            time_points = sorted(cell_time_data.keys(), key=int)
            if len(time_points) < processor.input_length:
                continue
            for start_idx in range(len(time_points) - processor.input_length + 1):
                window_times = time_points[start_idx : start_idx + processor.input_length]
                current_time = int(window_times[-1])
                if current_time >= division_time:
                    continue
                if not all(processor.is_valid_timepoint(cell_time_data.get(t)) for t in window_times):
                    continue
                input_text = _records_to_input_text(
                    processor, cell_time_data, [int(t) for t in window_times], all_available_genes
                )
                records.append(
                    {
                        "sample": sample_idx,
                        "cell": cell_name,
                        "input": input_text,
                        "output": division_time - current_time,
                    }
                )
    return records


def _build_sample_records_from_raw(
    task: str,
    samples: Sequence[int],
    input_length: int,
    output_length: int,
    raw_data_folder: str,
    sample_datasets_path: str,
    image_base_dir: Optional[str],
) -> List[Dict[str, Any]]:
    processor = DatasetProcessor(
        json_folder_path=raw_data_folder,
        task=task,
        input_length=input_length,
        output_length=output_length,
        datasets_path=sample_datasets_path,
        image_base_dir=image_base_dir,
    )
    alive_data = processor.load_json_files(state="alive")
    if task == "timeseries_allgenes":
        return _build_timeseries_sample_records(processor, alive_data, samples)
    if task == "cellfate_image_allgenes":
        return _build_cellfate_image_sample_records(processor, alive_data, samples)
    if task == "division_time_allgenes":
        return _build_division_time_sample_records(processor, alive_data, samples, raw_data_folder)
    raise ValueError(f"Unsupported task for sample dataset generation: {task}")


def _load_records_for_samples(
    task: str,
    seed: int,
    sample_datasets_path: str,
    samples: Sequence[int],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for sid in samples:
        rows.extend(_read_jsonl(_sample_task_path(sample_datasets_path, task, sid, seed)))
    return rows


def _ensure_sample_datasets(
    task: str,
    seed: int,
    samples: Sequence[int],
    input_length: int,
    output_length: int,
    raw_data_folder: str,
    sample_datasets_path: str,
    image_base_dir: Optional[str],
) -> str:
    missing_sample_files = [
        sid for sid in samples if not os.path.exists(_sample_task_path(sample_datasets_path, task, sid, seed))
    ]
    if not missing_sample_files:
        return sample_datasets_path

    print(f"Building sample JSONL files for task {task}; missing samples: {missing_sample_files}")
    records = _build_sample_records_from_raw(
        task=task,
        samples=samples,
        input_length=input_length,
        output_length=output_length,
        raw_data_folder=raw_data_folder,
        sample_datasets_path=sample_datasets_path,
        image_base_dir=image_base_dir,
    )
    _write_records_by_sample(task=task, seed=seed, sample_datasets_path=sample_datasets_path, records=records)
    return sample_datasets_path


def _task_head_path(heads_dir: str, task_name: str, seed: int, pooling: str) -> str:
    filename = f"{task_name}_mlp_seed{seed}_{pooling}.pkl"
    return os.path.join(heads_dir, filename)


def _save_head(heads_dir: str, task_name: str, seed: int, pooling: str, payload: Dict[str, Any]) -> str:
    os.makedirs(heads_dir, exist_ok=True)
    path = _task_head_path(heads_dir, task_name, seed, pooling)
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def _load_head(heads_dir: str, task_name: str, seed: int, pooling: str) -> Optional[Dict[str, Any]]:
    path = _task_head_path(heads_dir, task_name, seed, pooling)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _fit_scaler_and_transform(
    train_x: np.ndarray, test_x: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    train_x_s = scaler.fit_transform(train_x)
    test_x_s = scaler.transform(test_x)
    return train_x_s, test_x_s, scaler


def run_cellfate_image_seg_mlp(
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    train_x: np.ndarray,
    test_x: np.ndarray,
    pooling: str,
    seed: int,
    heads_dir: str,
) -> Dict[str, Any]:
    train_outputs = [r["output"] for r in train_records]
    test_outputs = [r["output"] for r in test_records]
    classes = sorted(list(set(train_outputs + test_outputs)))
    label_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_label = {i: c for c, i in label_to_idx.items()}
    train_y = np.array([label_to_idx[y] for y in train_outputs], dtype=int)
    test_y = np.array([label_to_idx[y] for y in test_outputs], dtype=int)

    head = _load_head(heads_dir, "cellfate_image_allgenes_segmentation", seed=seed, pooling=pooling)
    if head is not None:
        print("Loaded cached MLP head for cellfate_image_allgenes_segmentation")
        model = head["model"]
        x_scaler = head["x_scaler"]
        train_x = x_scaler.transform(np.asarray(train_x))
        test_x = x_scaler.transform(np.asarray(test_x))
        classes = head["classes"]
        label_to_idx = {c: i for i, c in enumerate(classes)}
        idx_to_label = {i: c for c, i in label_to_idx.items()}
        train_y = np.array([label_to_idx[y] for y in train_outputs], dtype=int)
        test_y = np.array([label_to_idx[y] for y in test_outputs], dtype=int)
    else:
        train_x, test_x, x_scaler = _fit_scaler_and_transform(train_x, test_x)
        model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
        model.fit(train_x, train_y)
        head_path = _save_head(
            heads_dir,
            "cellfate_image_allgenes_segmentation",
            seed=seed,
            pooling=pooling,
            payload={"model": model, "x_scaler": x_scaler, "classes": classes},
        )
        print(f"Saved MLP head: {head_path}")

    train_pred = model.predict(train_x)
    test_pred = model.predict(test_x)
    train_proba = model.predict_proba(train_x) if hasattr(model, "predict_proba") else None
    test_proba = model.predict_proba(test_x) if hasattr(model, "predict_proba") else None

    pred_data = {
        "task": "cellfate_image_allgenes_segmentation",
        "seed": seed,
        "classes": classes,
        "train_pred_indices": train_pred.tolist(),
        "train_pred_strings": [idx_to_label[int(i)] for i in train_pred],
        "train_y_indices": train_y.tolist(),
        "train_outputs": train_outputs,
        "train_proba": train_proba.tolist() if train_proba is not None else None,
        "test_pred_indices": test_pred.tolist(),
        "test_pred_strings": [idx_to_label[int(i)] for i in test_pred],
        "test_y_indices": test_y.tolist(),
        "test_outputs": test_outputs,
        "test_proba": test_proba.tolist() if test_proba is not None else None,
    }
    metrics = compute_classification_metrics(pred_data, task=pred_data["task"], seed=seed)
    return {"pred_data": pred_data, "metrics": metrics}


def _apply_regression_constraints(
    pred: np.ndarray, task: str, genes: Optional[List[str]] = None
) -> np.ndarray:
    genes = genes or []
    out = np.array(pred, copy=True)
    if task == "division_time_allgenes":
        return np.clip(np.round(np.maximum(out, 0.0)), 0.0, 100.0)
    if task == "timeseries_allgenes":
        vec_dim = 3 + len(genes)
        if out.ndim != 2 or vec_dim <= 0:
            return out
        for i in range(out.shape[0]):
            n_t = out.shape[1] // vec_dim
            for t in range(n_t):
                base = t * vec_dim
                out[i, base + 0] = max(out[i, base + 0], 10.0)
                out[i, base + 1] = max(out[i, base + 1], 10.0)
                out[i, base + 2] = float(max(int(round(out[i, base + 2])), 0))
                out[i, base + 3 : base + vec_dim] = np.maximum(out[i, base + 3 : base + vec_dim], 0.0)
    return out


def run_division_time_mlp(
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    train_x: np.ndarray,
    test_x: np.ndarray,
    pooling: str,
    seed: int,
    heads_dir: str,
) -> Dict[str, Any]:
    train_y = np.array([float(r["output"]) for r in train_records], dtype=float)
    test_y = np.array([float(r["output"]) for r in test_records], dtype=float)
    train_mask = train_y >= 0
    test_mask = test_y >= 0
    train_x, train_y = train_x[train_mask], train_y[train_mask]
    test_x, test_y = test_x[test_mask], test_y[test_mask]

    head = _load_head(heads_dir, "division_time_allgenes", seed=seed, pooling=pooling)
    if head is not None:
        print("Loaded cached MLP head for division_time_allgenes")
        model = head["model"]
        x_scaler = head["x_scaler"]
        y_scaler = head["y_scaler"]
        train_x = x_scaler.transform(np.asarray(train_x))
        test_x = x_scaler.transform(np.asarray(test_x))
    else:
        train_x, test_x, x_scaler = _fit_scaler_and_transform(train_x, test_x)
        y_scaler = StandardScaler()
        train_y_scaled = y_scaler.fit_transform(train_y.reshape(-1, 1)).ravel()
        model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
        model.fit(train_x, train_y_scaled)
        head_path = _save_head(
            heads_dir,
            "division_time_allgenes",
            seed=seed,
            pooling=pooling,
            payload={"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler},
        )
        print(f"Saved MLP head: {head_path}")

    train_pred_scaled = model.predict(train_x)
    test_pred_scaled = model.predict(test_x)
    train_pred = y_scaler.inverse_transform(train_pred_scaled.reshape(-1, 1)).ravel()
    test_pred = y_scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()
    train_pred = _apply_regression_constraints(train_pred, "division_time_allgenes")
    test_pred = _apply_regression_constraints(test_pred, "division_time_allgenes")

    pred_data = {
        "task": "division_time_allgenes",
        "seed": seed,
        "train_pred": train_pred.tolist(),
        "train_y": train_y.tolist(),
        "train_y_std": float(np.std(train_y)),
        "test_pred": test_pred.tolist(),
        "test_y": test_y.tolist(),
        "test_y_std": float(np.std(test_y)),
    }
    metrics = compute_regression_metrics(pred_data, task="division_time_allgenes")
    return {"pred_data": pred_data, "metrics": metrics}


def run_timeseries_mlp(
    train_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
    train_x: np.ndarray,
    test_x: np.ndarray,
    pooling: str,
    seed: int,
    heads_dir: str,
) -> Dict[str, Any]:
    all_outputs = [r["output"] for r in train_records] + [r["output"] for r in test_records]
    genes = get_gene_order_from_outputs(all_outputs)
    train_y = np.vstack([parse_timeseries_output(r["output"], genes=genes) for r in train_records])
    test_y = np.vstack([parse_timeseries_output(r["output"], genes=genes) for r in test_records])

    head = _load_head(heads_dir, "timeseries_allgenes", seed=seed, pooling=pooling)
    if head is not None:
        print("Loaded cached MLP head for timeseries_allgenes")
        model = head["model"]
        x_scaler = head["x_scaler"]
        y_scaler = head["y_scaler"]
        train_x = x_scaler.transform(np.asarray(train_x))
        test_x = x_scaler.transform(np.asarray(test_x))
    else:
        train_x, test_x, x_scaler = _fit_scaler_and_transform(train_x, test_x)
        y_scaler = StandardScaler()
        train_y_scaled = y_scaler.fit_transform(train_y)
        model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
        model.fit(train_x, train_y_scaled)
        head_path = _save_head(
            heads_dir,
            "timeseries_allgenes",
            seed=seed,
            pooling=pooling,
            payload={"model": model, "x_scaler": x_scaler, "y_scaler": y_scaler, "genes": genes},
        )
        print(f"Saved MLP head: {head_path}")

    train_pred = y_scaler.inverse_transform(model.predict(train_x))
    test_pred = y_scaler.inverse_transform(model.predict(test_x))
    train_pred = _apply_regression_constraints(train_pred, "timeseries_allgenes", genes=genes)
    test_pred = _apply_regression_constraints(test_pred, "timeseries_allgenes", genes=genes)

    pred_data = {
        "task": "timeseries_allgenes",
        "seed": seed,
        "train_pred": train_pred.tolist(),
        "train_y": train_y.tolist(),
        "test_pred": test_pred.tolist(),
        "test_y": test_y.tolist(),
        "train_y_std": float(np.mean(np.std(train_y, axis=0))),
        "test_y_std": float(np.mean(np.std(test_y, axis=0))),
    }
    metrics = compute_regression_metrics(pred_data, task="timeseries_allgenes")
    return {"pred_data": pred_data, "metrics": metrics}


def _print_key_metrics(results: Dict[str, Dict[str, Any]]) -> None:
    print("\n" + "=" * 80)
    print("Sample-transfer evaluation metrics (source=sample1, target=each requested sample)")
    print("=" * 80)
    for task_name, task_result in results.items():
        overall = task_result["overall"]
        metrics = overall["metrics"]
        print(f"\n[{task_name}] overall(all target samples)")
        if "test_accuracy" in metrics:
            print(f"  test_accuracy: {metrics.get('test_accuracy'):.6f}")
            print(f"  test_accuracy_macro: {metrics.get('test_accuracy_macro')}")
            print(f"  test_f1_macro: {metrics.get('test_f1_macro'):.6f}")
            print(f"  test_f1_weighted: {metrics.get('test_f1_weighted'):.6f}")
            print(f"  test_auroc_macro: {metrics.get('test_auroc_macro')}")
            print(f"  test_auroc_weighted: {metrics.get('test_auroc_weighted')}")
        else:
            if "test_rmse" in metrics:
                print(f"  test_rmse: {metrics.get('test_rmse')}")
            if "test_mae" in metrics:
                print(f"  test_mae: {metrics.get('test_mae')}")
            if "test_mse" in metrics:
                print(f"  test_mse: {metrics.get('test_mse')}")
            if "test_rmse_per_timepoint" in metrics:
                print(f"  test_rmse_per_timepoint: {metrics.get('test_rmse_per_timepoint')}")
            if "test_mae_per_timepoint" in metrics:
                print(f"  test_mae_per_timepoint: {metrics.get('test_mae_per_timepoint')}")
        per_sample = task_result.get("per_sample", {})
        for sample_id in sorted(per_sample.keys(), key=int):
            sm = per_sample[sample_id]["metrics"]
            print(f"  sample_{sample_id}:")
            if "test_accuracy" in sm:
                print(f"    test_accuracy: {sm.get('test_accuracy'):.6f}")
                print(f"    test_f1_macro: {sm.get('test_f1_macro'):.6f}")
                print(f"    test_auroc_macro: {sm.get('test_auroc_macro')}")
            else:
                if "test_rmse" in sm:
                    print(f"    test_rmse: {sm.get('test_rmse')}")
                if "test_mae" in sm:
                    print(f"    test_mae: {sm.get('test_mae')}")
                if "test_rmse_per_timepoint" in sm:
                    print(f"    test_rmse_per_timepoint: {sm.get('test_rmse_per_timepoint')}")


def _compute_per_sample_metrics(
    task_name: str,
    pred_data: Dict[str, Any],
    test_records: Sequence[Dict[str, Any]],
    target_samples: Sequence[int],
) -> Dict[str, Dict[str, Any]]:
    sample_to_indices: Dict[int, List[int]] = {}
    target_set = set(target_samples)
    for idx, rec in enumerate(test_records):
        sid = _safe_sample_id(rec)
        if sid is None or sid not in target_set:
            continue
        sample_to_indices.setdefault(sid, []).append(idx)

    out: Dict[str, Dict[str, Any]] = {}
    for sid, idxs in sample_to_indices.items():
        sub = dict(pred_data)
        if "test_pred_indices" in pred_data:
            sub["test_pred_indices"] = [pred_data["test_pred_indices"][i] for i in idxs]
            sub["test_pred_strings"] = [pred_data["test_pred_strings"][i] for i in idxs]
            sub["test_y_indices"] = [pred_data["test_y_indices"][i] for i in idxs]
            sub["test_outputs"] = [pred_data["test_outputs"][i] for i in idxs]
            if pred_data.get("test_proba") is not None:
                sub["test_proba"] = [pred_data["test_proba"][i] for i in idxs]
            metrics = compute_classification_metrics(sub, task=pred_data.get("task"), seed=pred_data.get("seed", 42))
        else:
            sub["test_pred"] = [pred_data["test_pred"][i] for i in idxs]
            sub["test_y"] = [pred_data["test_y"][i] for i in idxs]
            sub["test_y_std"] = None
            metrics = compute_regression_metrics(sub, task=task_name)
        out[str(sid)] = {"num_records": len(idxs), "metrics": metrics}
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test embedding+MLP models on new samples without training on those samples."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets_path", type=str, default="data/datasets")
    parser.add_argument("--pooling", type=str, default="mean", choices=["mean", "max", "last"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--embeddings_dir", type=str, default="baseline_results/embeddings")
    parser.add_argument("--heads_dir", type=str, default="baseline_results/sample_transfer_heads")
    parser.add_argument("--input_length", type=int, default=5)
    parser.add_argument("--output_length", type=int, default=5)
    parser.add_argument("--raw_data_folder", type=str, default="data/raw")
    parser.add_argument("--sample_datasets_path", type=str, default="data/datasets_sample_transfer")
    parser.add_argument("--image_base_dir", type=str, default=None)
    parser.add_argument("--source_samples", type=str, default="1")
    parser.add_argument("--target_samples", type=str, default="2,3,4,5,6,7,8")
    parser.add_argument("--save_path", type=str, default="baseline_results/sample_transfer_metrics_seed42.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_samples = _parse_sample_list(args.source_samples)
    target_samples = _parse_sample_list(args.target_samples)

    extractor: Optional[BaseEmbeddingExtractor] = None
    tasks = {
        "cellfate_image_allgenes": run_cellfate_image_seg_mlp,
        "division_time_allgenes": run_division_time_mlp,
        "timeseries_allgenes": run_timeseries_mlp,
    }

    all_results: Dict[str, Dict[str, Any]] = {}
    for task_name, runner in tasks.items():
        print("\n" + "-" * 80)
        print(f"Running task: {task_name}")
        print("-" * 80)
        embedding_task_name = task_name
        image_type = None
        if task_name == "cellfate_image_allgenes":
            embedding_task_name = "cellfate_image_allgenes_segmentation"
            image_type = "segmentation"

        sample_datasets_path = _ensure_sample_datasets(
            task=task_name,
            seed=args.seed,
            samples=target_samples,
            input_length=args.input_length,
            output_length=args.output_length,
            raw_data_folder=args.raw_data_folder,
            sample_datasets_path=args.sample_datasets_path,
            image_base_dir=args.image_base_dir,
        )

        try:
            train_records = _load_source_records_from_train_split(
                task=task_name,
                seed=args.seed,
                datasets_path=args.datasets_path,
                source_samples=source_samples,
            )
            test_records = _load_records_for_samples(
                task=task_name,
                seed=args.seed,
                sample_datasets_path=sample_datasets_path,
                samples=target_samples,
            )
            train_x, test_x = _load_or_compute_source_target_embeddings(
                extractor=extractor,
                task=task_name,
                embedding_task_name=embedding_task_name,
                seed=args.seed,
                cache_datasets_path=args.datasets_path,
                embeddings_dir=args.embeddings_dir,
                pooling=args.pooling,
                source_records=train_records,
                target_records=test_records,
                batch_size=args.batch_size,
                max_length=args.max_length,
                image_type=image_type,
            )
        except ValueError:
            if extractor is None:
                extractor = BaseEmbeddingExtractor()
            train_x, test_x = _load_or_compute_source_target_embeddings(
                extractor=extractor,
                task=task_name,
                embedding_task_name=embedding_task_name,
                seed=args.seed,
                cache_datasets_path=args.datasets_path,
                embeddings_dir=args.embeddings_dir,
                pooling=args.pooling,
                source_records=train_records,
                target_records=test_records,
                batch_size=args.batch_size,
                max_length=args.max_length,
                image_type=image_type,
            )

        if not train_records or not test_records:
            raise ValueError(
                f"Task {task_name}: empty sample dataset "
                f"(source_records={len(train_records)}, target_records={len(test_records)})."
            )
        print(f"Records loaded by sample -> source: {len(train_records)}, target: {len(test_records)}")
        overall_result = runner(
            train_records=train_records,
            test_records=test_records,
            train_x=train_x,
            test_x=test_x,
            pooling=args.pooling,
            seed=args.seed,
            heads_dir=args.heads_dir,
        )
        per_sample = _compute_per_sample_metrics(
            task_name=overall_result["pred_data"].get("task", task_name),
            pred_data=overall_result["pred_data"],
            test_records=test_records,
            target_samples=target_samples,
        )
        all_results[task_name] = {
            "overall": overall_result,
            "per_sample": per_sample,
        }

    _print_key_metrics(all_results)
    save_path = args.save_path
    if "{seed}" in save_path:
        save_path = save_path.format(seed=args.seed)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "source_samples": source_samples,
                "target_samples": target_samples,
                "pooling": args.pooling,
                "note": "Heads are fit on source samples only; target samples are evaluated without fitting on them. Metric payload keys use train/test names for compatibility with evaluate_embeddings_results.py.",
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved metrics and raw prediction payload to: {save_path}")


if __name__ == "__main__":
    main()
