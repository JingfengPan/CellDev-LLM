#!/usr/bin/env python3
"""
Purpose:
    Main CellDev-LLM pipeline. Extract frozen Gemma 3 4B (``gemma-3-4b-it``) embeddings from serialized cell
    histories (optionally with the 2D slice of the last input time point) by masked mean pooling over the
    final-layer hidden states, then train downstream sklearn heads on ``*_allgenes`` datasets: cell fate
    classification, division-time regression and time-series (multioutput) regression.

Paper configuration (the defaults):
    ``--pooling mean``, ``--predictors linear mlp_small`` (logistic/ridge regression and a 64-unit MLP),
    ``--class_weight none``, ``--timeseries_model single``, ``--batch_size 1`` and no truncation, over seeds 42-46.
    Text tasks: ``--task all_allgenes``; image tasks: ``--task all_image --image-type all`` (raw membrane and
    segmentation). Max/last pooling, XGBoost, balanced class weights and ``--timeseries_model separate`` are
    optional extras that are not used in the paper.

Used in the paper:
    Embedding rows of Fig. 2b and all full-feature (age + size + gene, with or without image) embedding
    results in Figs. 3-5 and Supplementary Table 2.

Input:
    - CLI (``main()``): ``--task`` (single task or ``all`` / ``all_allgenes`` / ``all_image``); ``--datasets_path``
      (default ``data/datasets``) pointing at JSONL splits ``train/{task}_train_seed{N}.jsonl`` and
      ``test/{task}_test_seed{N}.jsonl``; ``--pooling``; ``--image-type`` ``rawmemb`` | ``segmentation`` | ``all``
      for image tasks; ``--seed_start`` / ``--n_seeds``; ``--predictors`` ``linear`` ``mlp_small`` ``xgboost``;
      ``--class_weight`` ``none`` | ``balanced``; ``--recompute_embeddings``; ``--batch_size`` / ``--max_length``;
      ``--timeseries_model`` ``single`` | ``separate``; ``--output_dir`` (default ``baseline_results``); ``--gpu``
      (sets ``CUDA_VISIBLE_DEVICES`` early).
    - Model weights loaded by ``BaseEmbeddingExtractor`` (default ``DEFAULT_MODEL_PATH`` = ``gemma3_4b/`` next to
      this script; populate it with ``download_gemma3_4b.py``).

Output:
    - Prediction JSON files under task-specific folders beneath ``{output_dir}/``, typically named like
      ``{predictor}_{cache_key}_seed{N}_test.json`` (plus matching ``*_train.json`` when emitted).
    - Embedding caches under ``{output_dir}/embeddings/{pooling}/{task}_seed{N}_embeddings.npz``.
    - Image-task folders may append ``_rawmemb`` / ``_segmentation`` or similar per task conventions printed at exit.
"""

import os
import sys
import json
import numpy as np
import re
import time
from typing import List, Dict, Any, Tuple, Optional
import argparse
import warnings
warnings.filterwarnings('ignore')

# comparison_summary.txt is produced by evaluate_embeddings_results.save_summary_results (merges
# predictors across runs) or by run_ml_baseline_no_embeddings.build_and_save_summary; this script
# writes per-predictor JSON under baseline_results/<task>/ only.

# Image datasets: which image type to use from image_paths (last time point)
# Options: "rawmemb" or "segmentation"
IMAGE_DATASET_IMAGE_TYPE: str = "rawmemb"

# Set CUDA device
def _set_cuda_visible_devices_from_argv() -> str:
    """Parse GPU selector from sys.argv (index, GPU-UUID, or MIG-UUID)."""
    gpu_selector = "0"
    for i, arg in enumerate(sys.argv):
        if arg == '--gpu' and i + 1 < len(sys.argv):
            gpu_selector = str(sys.argv[i + 1]).strip()
            break
        if arg.startswith('--gpu='):
            gpu_selector = str(arg.split('=', 1)[1]).strip()
            break
    return gpu_selector or "0"

# Set CUDA_VISIBLE_DEVICES early (before importing torch/transformers)
_early_gpu_selector = _set_cuda_visible_devices_from_argv()
os.environ["CUDA_VISIBLE_DEVICES"] = _early_gpu_selector
# Only print when run as main
if __name__ == "__main__":
    print(f"Using GPU selector '{_early_gpu_selector}' (CUDA_VISIBLE_DEVICES={_early_gpu_selector})")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier, XGBRegressor  # type: ignore[reportMissingImports]
    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGBOOST = False

DEFAULT_TIMESERIES_OUTPUT_LENGTH = 5
# Local Hugging Face snapshot of gemma-3-4b-it (see download_gemma3_4b.py).
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemma3_4b")
_XGB_DEVICE_MODE_CACHE = None


def _resolve_predictor_types(predictors: List[str]) -> List[str]:
    """Resolve predictor list from --predictors."""
    resolved = predictors
    if 'xgboost' in resolved and not HAS_XGBOOST:
        raise ImportError("xgboost is not installed. Install with: pip install xgboost")
    return resolved


def _apply_xgb_device_params(kwargs: Dict[str, Any], mode: str) -> Dict[str, Any]:
    out = dict(kwargs)
    if mode == "cuda":
        out.update({"tree_method": "hist", "device": "cuda"})
    elif mode == "gpu_hist":
        out.update({"tree_method": "gpu_hist"})
    else:
        out.update({"tree_method": "hist", "device": "cpu"})
    return out


def _get_xgb_device_mode() -> str:
    """Pick a working XGBoost device mode once (cuda/gpu_hist/cpu)."""
    global _XGB_DEVICE_MODE_CACHE
    if _XGB_DEVICE_MODE_CACHE is not None:
        return _XGB_DEVICE_MODE_CACHE

    prefer_gpu = bool(torch.cuda.is_available())
    candidates = ["cuda", "gpu_hist", "cpu"] if prefer_gpu else ["cpu"]

    X_probe = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32)
    y_probe = np.array([0.0, 1.0, 1.5, 2.0], dtype=np.float32)
    base_probe = {
        "n_estimators": 1,
        "max_depth": 2,
        "learning_rate": 0.3,
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": 1,
    }
    for mode in candidates:
        try:
            probe = XGBRegressor(**_apply_xgb_device_params(base_probe, mode))
            probe.fit(X_probe, y_probe)
            _XGB_DEVICE_MODE_CACHE = mode
            print(f"Using XGBoost device mode: {mode}")
            return mode
        except Exception:
            continue

    _XGB_DEVICE_MODE_CACHE = "cpu"
    print("Using XGBoost device mode: cpu")
    return _XGB_DEVICE_MODE_CACHE


class BaseEmbeddingExtractor:
    """Extract embeddings from base pretrained Gemma model."""
    
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        text_only: bool = False,
    ):
        self.model_path = model_path
        self.text_only = text_only
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        print(f"Loading base pretrained model from {model_path}...")
        if text_only:
            # Text-only tasks: tokenizer only (no vision processor or image pipeline).
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        else:
            # Use AutoProcessor for vision-language support (handles both text and images)
            try:
                self.processor = AutoProcessor.from_pretrained(model_path, use_fast=True)
                # Processor wraps tokenizer, so we can access it for backward compatibility
                self.tokenizer = self.processor.tokenizer if hasattr(self.processor, 'tokenizer') else self.processor
                # Prefer full-frame image usage when supported by processor/image_processor.
                image_processor = getattr(self.processor, "image_processor", None)
                if image_processor is not None:
                    # Keep full-frame image content (no cropping/cutting) before resize to model size.
                    if hasattr(image_processor, "do_center_crop"):
                        image_processor.do_center_crop = False
                        print("Image setting: do_center_crop=False")
                    if hasattr(image_processor, "do_pan_and_scan"):
                        image_processor.do_pan_and_scan = False
                        print("Image setting: do_pan_and_scan=False")
            except Exception as e:
                print(f"Warning: Could not load AutoProcessor, falling back to AutoTokenizer: {e}")
                self.processor = None
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model.eval()
        print(f"Model loaded on {self.device}")
        
        # Get hidden size from model config
        self.hidden_size = self.model.config.text_config.hidden_size
        print(f"Model hidden size: {self.hidden_size}")
    
    
    def extract_embeddings(self, 
                          texts: List[str], 
                          images: List[Any] = None,
                          pooling: str = "mean",
                          batch_size: int = 1,
                          max_length: Optional[int] = None) -> np.ndarray:
        """Extract fixed-size embeddings from input texts and optionally images.
        
        Args:
            texts: List of input texts
            images: Optional list of images (PIL Images, paths, or None for text-only)
            pooling: Pooling strategy - "mean", "max", "last"
            batch_size: Batch size for processing
            max_length: Optional truncation length. None = no truncation.
            
        Returns:
            embeddings: Array of shape (num_texts, hidden_size)
        """
        if images is not None and len(images) != len(texts):
            raise ValueError(f"Number of images ({len(images) if images else 0}) must match number of texts ({len(texts)})")
        
        has_images = images is not None and any(img is not None for img in images)
        mode_str = "text+image" if has_images else "text-only"
        print(f"Extracting embeddings for {len(texts)} samples ({mode_str}, pooling={pooling})...")
        
        all_embeddings = []
        num_batches = (len(texts) + batch_size - 1) // batch_size
        
        with torch.no_grad():
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(texts))
                batch_texts = texts[start_idx:end_idx]
                batch_images = images[start_idx:end_idx] if images else None
                
                if batch_idx % 100 == 0 or batch_idx == num_batches - 1:
                    print(f"  Processing batch {batch_idx+1}/{num_batches} ({end_idx}/{len(texts)} samples)")
                
                # Process batch - handle text-only vs text+image
                if batch_images is not None and any(img is not None for img in batch_images):
                    # Process with images using processor
                    if self.processor is not None:
                        # Use processor for vision-language model
                        # Gemma3Processor expects images as a NESTED list: one list of images per text sample.
                        # Flat list [img1, img2, ...] is interpreted as one sample with N images → batch mismatch.
                        # Pass [[img1], [img2], ...] for N samples with 1 image each.
                        processed_images = []
                        for i, img in enumerate(batch_images):
                            if img is None:
                                raise ValueError(
                                    f"Batch sample {start_idx + i}: missing image path. "
                                    "Image datasets must have all paths set and existing (validate_image_paths)."
                                )
                            if isinstance(img, str):
                                if not os.path.exists(img):
                                    raise ValueError(
                                        f"Batch sample {start_idx + i}: image path does not exist: {img}"
                                    )
                                try:
                                    pil_img = Image.open(img).convert("RGB")
                                except Exception as e:
                                    raise RuntimeError(
                                        f"Batch sample {start_idx + i}: failed to load image {img}: {e}"
                                    ) from e
                                processed_images.append([pil_img])  # one image per sample → nested list
                            elif isinstance(img, Image.Image):
                                pil_img = img.convert("RGB") if img.mode != "RGB" else img
                                processed_images.append([pil_img])
                            else:
                                raise TypeError(
                                    f"Batch sample {start_idx + i}: image must be path string or PIL Image, got {type(img)}"
                                )
                        
                        # Gemma3Processor expects each text to contain one image placeholder (boi_token)
                        # per image so it can inject the image token sequence. One image per sample → one token.
                        boi = getattr(self.processor, "boi_token", None) or "<image>"
                        batch_texts_with_placeholder = [f"{boi} {t}" for t in batch_texts]
                        
                        processor_kwargs = {
                            "text": batch_texts_with_placeholder,
                            "images": processed_images,
                            "return_tensors": "pt",
                            "padding": True,
                            "truncation": max_length is not None,
                            "do_center_crop": False,
                            "do_pan_and_scan": False
                        }
                        if max_length is not None:
                            processor_kwargs["max_length"] = max_length
                        enc = self.processor(**processor_kwargs)
                    else:
                        # Never fall back to text-only here: image results would silently be text-only results.
                        raise RuntimeError(
                            "Images were provided but the AutoProcessor failed to load, so they cannot be encoded. "
                            "Fix the processor installation instead of running image tasks text-only."
                        )
                else:
                    # Text-only processing
                    if self.processor is not None:
                        # Processor can also handle text-only inputs
                        proc_kwargs = {
                            "text": batch_texts,
                            "return_tensors": "pt",
                            "padding": True,
                            "truncation": max_length is not None,
                        }
                        if max_length is not None:
                            proc_kwargs["max_length"] = max_length
                        enc = self.processor(**proc_kwargs)
                    else:
                        tok_kwargs = {
                            "return_tensors": "pt",
                            "padding": True,
                            "truncation": max_length is not None,
                        }
                        if max_length is not None:
                            tok_kwargs["max_length"] = max_length
                        enc = self.tokenizer(batch_texts, **tok_kwargs)
                
                # Move to device
                enc = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in enc.items()}
                
                # Get hidden states (last layer)
                outputs = self.model(**enc, output_hidden_states=True, return_dict=True)
                hidden_states = outputs.hidden_states[-1]  # (batch, seq_len, hidden_size)
                
                # Pool to fixed size
                if pooling == "mean":
                    # Mean pooling over sequence (excluding padding)
                    attention_mask = enc['attention_mask'].unsqueeze(-1)  # (batch, seq_len, 1)
                    masked_hidden = hidden_states * attention_mask
                    sum_hidden = masked_hidden.sum(dim=1)  # (batch, hidden_size)
                    seq_lengths = attention_mask.sum(dim=1)  # (batch, 1)
                    embeddings = sum_hidden / seq_lengths
                    
                elif pooling == "max":
                    # Max pooling over sequence
                    attention_mask = enc['attention_mask'].unsqueeze(-1)  # (batch, seq_len, 1)
                    masked_hidden = hidden_states.masked_fill(attention_mask == 0, float('-inf'))
                    embeddings = masked_hidden.max(dim=1)[0]  # (batch, hidden_size)
                    
                elif pooling == "last":
                    # Use last non-padding token
                    seq_lengths = enc['attention_mask'].sum(dim=1) - 1  # 0-indexed
                    batch_indices = torch.arange(hidden_states.size(0), device=self.device)
                    embeddings = hidden_states[batch_indices, seq_lengths]
                    
                else:
                    raise ValueError(f"Unknown pooling strategy: {pooling}")
                
                # Convert to float32 before numpy (bfloat16 not supported by numpy)
                all_embeddings.append(embeddings.float().cpu().numpy())
        
        embeddings_array = np.vstack(all_embeddings)
        print(f"Extracted embeddings shape: {embeddings_array.shape}")
        return embeddings_array


def get_image_path_from_item(item: Dict, image_type: str = None) -> str:
    """Resolve a single image path from a dataset item that has image_paths.
    
    For items with image_paths (list of {time, rawmemb, segmentation, ...}),
    returns the path for the last time point (current time). Used by cellfate_image_allgenes,
    division_time_image_allgenes, and timeseries_image_allgenes datasets.
    
    Args:
        item: Dataset record with optional "image" or "image_paths"
        image_type: "rawmemb" or "segmentation" (default: IMAGE_DATASET_IMAGE_TYPE)
    
    Returns:
        Single image path string, or None if not available.
    """
    if image_type is None:
        image_type = IMAGE_DATASET_IMAGE_TYPE
    if "image" in item and item["image"]:
        return item["image"]
    paths = item.get("image_paths")
    if not paths or not isinstance(paths, list):
        return None
    last = paths[-1]
    if not isinstance(last, dict):
        return None
    # Direct lookup
    path = last.get(image_type)
    if path:
        return path
    return last.get("rawmemb") or last.get("segmentation")


def validate_image_paths(data: List[Dict], split_name: str = "data", image_type: str = None) -> None:
    """Validate that every record has a valid, existing image path. Raise on first failure.
    
    For image datasets (cellfate_image_allgenes, division_time_image_allgenes, timeseries_image_allgenes) we expect all paths to exist.
    
    Args:
        data: List of dataset records (each with "image" or "image_paths")
        split_name: Label for error message (e.g. "train", "test")
        image_type: "rawmemb" or "segmentation"
    
    Raises:
        ValueError: If any record has no image path or the path does not exist.
    """
    for idx, item in enumerate(data):
        path = get_image_path_from_item(item, image_type=image_type)
        if not path:
            raise ValueError(
                f"{split_name} record {idx}: missing image path (no 'image' or valid 'image_paths'). "
                f"Keys present: {list(item.keys())}"
            )
        if not os.path.exists(path):
            raise ValueError(
                f"{split_name} record {idx}: image path does not exist: {path}"
            )


def load_data_for_task(task: str, seed: int = 42, base_dir: str = None) -> Tuple[List[Dict], List[Dict]]:
    """Load training and test data for a given task with a specific seed.
    
    Args:
        task: Task name (e.g. cellfate, cellfate_image_allgenes, division_time, division_time_image_allgenes)
        seed: Random seed for the split (used to load the correct files)
        base_dir: Base directory for datasets (default: data/datasets)
    
    Returns:
        Tuple of (train_data, test_data)
    """
    if base_dir is None:
        base_dir = "data/datasets"
    train_path = os.path.join(base_dir, "train", f"{task}_train_seed{seed}.jsonl")
    test_path = os.path.join(base_dir, "test", f"{task}_test_seed{seed}.jsonl")
    
    train_data = []
    test_data = []
    
    with open(train_path, 'r') as f:
        for line in f:
            train_data.append(json.loads(line))
    
    with open(test_path, 'r') as f:
        for line in f:
            test_data.append(json.loads(line))
    
    return train_data, test_data


def get_gene_order_from_outputs(output_texts: List[str]) -> List[str]:
    """Extract sorted unique gene names from timeseries output texts (gene_X=value pattern).
    Used for all timeseries tasks where gene set comes from data."""
    genes = set()
    for text in output_texts:
        for block in text.split('|'):
            for match in re.findall(r'gene_([\w.-]+)=', block):
                genes.add(match)
    return sorted(list(genes))


def parse_timeseries_output(output_text: str, genes: List[str]) -> np.ndarray:
    """Parse all timepoint blocks from a timeseries output into a concatenated vector.
    Output format: "Time_X: ... | Time_Y: ... | Time_Z: ..."
    Per-timepoint feature order: [volume, surface_area, age, gene_*...] (matches dataset format)
    Returns: [timepoint1_vec, timepoint2_vec, ..., timepointN_vec] concatenated
    """
    blocks = [b.strip() for b in re.split(r'\|', output_text) if 'Time_' in b]
    vec_dim = 3 + len(genes)  # volume + surface_area + age + genes
    all_vecs: List[np.ndarray] = []
    
    for block in blocks:
        state = {}
        age = re.search(r'age=([\d.]+)', block)
        if age:
            # Integer age, consistent with generate_dataset and LoRA evaluation parsing.
            state['age'] = float(int(round(float(age.group(1)))))
        vol = re.search(r'volume=([\d.]+)', block)
        if vol:
            state['volume'] = float(vol.group(1))
        sa = re.search(r'surface_area=([\d.]+)', block)
        if sa:
            state['surface_area'] = float(sa.group(1))
        for gene_name, gene_value in re.findall(r'gene_([\w.-]+)=([\d.]+)', block):
            state[f'gene_{gene_name}'] = float(gene_value)
        # Match dataset format: [volume, surface_area, age, genes...]
        vec: List[float] = [
            float(state.get('volume', 0.0)),
            float(state.get('surface_area', 0.0)),
            float(state.get('age', 0.0)),
        ]
        for g in genes:
            vec.append(float(state.get(f'gene_{g}', 0.0)))
        all_vecs.append(np.array(vec, dtype=float))
    
    if not all_vecs:
        # Return zeros if no blocks found
        return np.zeros((vec_dim,), dtype=float)
    
    # Concatenate all timepoint vectors
    return np.concatenate(all_vecs, axis=0)


class EmbeddingPredictor:
    """Extract embeddings from base model and train task-specific lightweight predictors."""
    
    def __init__(self, extractor: BaseEmbeddingExtractor, pooling: str = "mean", datasets_base_dir: str = None,
                 image_type: str = None, embeddings_load_dir: Optional[str] = None,
                 force_recompute_embeddings: bool = False,
                 batch_size: int = 8,
                 max_length: Optional[int] = None):
        self.extractor = extractor
        self.pooling = pooling
        self.datasets_base_dir = datasets_base_dir  # e.g. data/datasets
        self.image_type = image_type if image_type is not None else IMAGE_DATASET_IMAGE_TYPE  # rawmemb or segmentation
        self.embedding_cache = {}  # Cache embeddings by task
        self.predictors = {}  # Task-specific predictors
        self.scalers = {}  # Task-specific scalers
        self.embeddings_load_dir = embeddings_load_dir  # If set, try loading saved .npz before computing
        self.force_recompute_embeddings = force_recompute_embeddings
        self.batch_size = batch_size
        self.max_length = max_length
    
    
    def extract_embeddings(self, task: str, seed: int = 42) -> Dict[str, Any]:
        """Extract and cache fixed-size embeddings for a task.
        
        Uses in-memory cache first, then tries loading from disk (if embeddings_load_dir
        is set and force_recompute_embeddings is False), otherwise runs the extractor.
        Cache keys do not depend on ``--timeseries_model`` (single vs separate uses the same arrays).
        
        Args:
            task: Task name (e.g. cellfate, cellfate_image_allgenes, division_time, division_time_image_allgenes)
            seed: Random seed for train/test split (used to load correct files)
        
        Returns dict with train_embeddings, test_embeddings, train_outputs, test_outputs, etc.
        """
        # Include seed in cache key; for image tasks include image_type so rawmemb vs segmentation are separate
        if task in ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes"):
            cache_key = f"{task}_{self.image_type}_seed{seed}"
        else:
            cache_key = f"{task}_seed{seed}"
        
        if cache_key in self.embedding_cache:
            print(f"\nUsing cached embeddings for {cache_key}")
            return self.embedding_cache[cache_key]
        
        # Try loading from disk if we have a load dir and are not forcing recompute
        if not self.force_recompute_embeddings and self.embeddings_load_dir is not None:
            task_name = cache_key.replace(f'_seed{seed}', '')
            load_path = os.path.join(self.embeddings_load_dir, f"{task_name}_seed{seed}_embeddings.npz")
            if os.path.isfile(load_path):
                print(f"\nLoading embeddings from disk for {cache_key}: {load_path}")
                with np.load(load_path, allow_pickle=True) as data:
                    train_embeddings = data["train_embeddings"]
                    test_embeddings = data["test_embeddings"]
                    train_outputs = data["train_outputs"]
                    test_outputs = data["test_outputs"]
                # Convert object arrays back to lists if needed
                if hasattr(train_outputs, "tolist"):
                    train_outputs = train_outputs.tolist()
                if hasattr(test_outputs, "tolist"):
                    test_outputs = test_outputs.tolist()
                # Load data to get inputs and images for save_predictions
                train_data, test_data = load_data_for_task(task, seed=seed, base_dir=self.datasets_base_dir)
                train_inputs = []
                train_images = []
                for item in train_data:
                    train_inputs.append(item["input"])
                    img_path = get_image_path_from_item(item, image_type=self.image_type)
                    train_images.append(img_path if img_path else None)
                test_inputs = []
                test_images = []
                for item in test_data:
                    test_inputs.append(item["input"])
                    img_path = get_image_path_from_item(item, image_type=self.image_type)
                    test_images.append(img_path if img_path else None)
                train_has_images = any(img is not None for img in train_images)
                test_has_images = any(img is not None for img in test_images)
                cache_data = {
                    "task": task,
                    "cache_key": cache_key,
                    "train_embeddings": train_embeddings,
                    "test_embeddings": test_embeddings,
                    "train_outputs": train_outputs,
                    "test_outputs": test_outputs,
                    "train_inputs": train_inputs,
                    "test_inputs": test_inputs,
                    "train_images": train_images if train_has_images else None,
                    "test_images": test_images if test_has_images else None,
                }
                self.embedding_cache[cache_key] = cache_data
                print(f"  Train embeddings: {train_embeddings.shape}, Test embeddings: {test_embeddings.shape}")
                return cache_data
        
        print(f"\n{'='*60}")
        print(f"Extracting embeddings for {task} (seed={seed})")
        print(f"{'='*60}")
        
        # Load data with seed (and optional base dir)
        train_data, test_data = load_data_for_task(task, seed=seed, base_dir=self.datasets_base_dir)
        
        # Parse inputs, outputs, and optional images (single path or image_paths)
        train_inputs = []
        train_outputs = []
        train_images = []
        for item in train_data:
            # For original dataset format, item is already a dict with 'input' and 'output' keys
            input_text = item["input"]
            output_text = item["output"]
            
            train_inputs.append(input_text)
            train_outputs.append(output_text)
            # Resolve image: "image" (single path) or "image_paths" (use last time point); use self.image_type for image tasks
            img_path = get_image_path_from_item(item, image_type=self.image_type)
            train_images.append(img_path if img_path else None)
        
        test_inputs = []
        test_outputs = []
        test_images = []
        for item in test_data:
            # For original dataset format, item is already a dict with 'input' and 'output' keys
            input_text = item["input"]
            output_text = item["output"]
            
            test_inputs.append(input_text)
            test_outputs.append(output_text)
            # Resolve image: "image" or "image_paths"
            img_path = get_image_path_from_item(item, image_type=self.image_type)
            test_images.append(img_path if img_path else None)
            
        print(f"{len(train_inputs)} train, {len(test_inputs)} test samples")
        train_has_images = any(img is not None for img in train_images)
        test_has_images = any(img is not None for img in test_images)
        if train_has_images or test_has_images:
            print(f"Images detected: {sum(img is not None for img in train_images)} train, {sum(img is not None for img in test_images)} test (image_type={self.image_type})")
            # Image datasets must have all paths present and existing; raise on first failure
            validate_image_paths(train_data, split_name="train", image_type=self.image_type)
            validate_image_paths(test_data, split_name="test", image_type=self.image_type)
            print("All image paths validated.")
        
        # Extract embeddings (when train_has_images/test_has_images, embeddings are from text+image via the vision-language model)
        if self.max_length is None:
            print(f"Using truncation=False (full sequence) and batch_size={self.batch_size} for task={task}")
        else:
            print(f"Using max_length={self.max_length} and batch_size={self.batch_size} for task={task}")
        print(f"\nExtracting train embeddings (n={len(train_inputs)})...")
        train_embeddings = self.extractor.extract_embeddings(
            train_inputs, 
            images=train_images if train_has_images else None,
            pooling=self.pooling,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        
        print(f"\nExtracting test embeddings (n={len(test_inputs)})...")
        test_embeddings = self.extractor.extract_embeddings(
            test_inputs,
            images=test_images if test_has_images else None,
            pooling=self.pooling,
            batch_size=self.batch_size,
            max_length=self.max_length,
        )
        
        # Cache results
        cache_data = {
            "task": task,
            "cache_key": cache_key,
            "train_embeddings": train_embeddings,
            "test_embeddings": test_embeddings,
            "train_outputs": train_outputs,
            "test_outputs": test_outputs,
            "train_inputs": train_inputs,
            "test_inputs": test_inputs,
            "train_images": train_images if train_has_images else None,
            "test_images": test_images if test_has_images else None,
        }
        self.embedding_cache[cache_key] = cache_data
        
        print(f"\nEmbedding extraction complete for {cache_key}")
        print(f"  Train embeddings: {train_embeddings.shape}")
        print(f"  Test embeddings: {test_embeddings.shape}")
        
        return cache_data
    
    
    def train_predictor(self,
                        task: str,
                        predictor_type: str = "linear",
                        task_type: str = "classification",
                        cache_key: str = None,
                        custom_train_y: np.ndarray = None,
                        custom_test_y: np.ndarray = None,
                        seed: int = 42,
                        class_weight_mode: str = "none",
                        use_target_scaling: bool = True) -> Dict[str, Any]:
        """Train task-specific predictor from cached embeddings.
        
        Args:
            task: Task name
            predictor_type: "linear", "mlp_small", or "xgboost"
            task_type: "classification" or "regression"
            cache_key: Cache key to use (defaults to task name)
            custom_train_y/custom_test_y: optional explicit targets. If provided, task_type is assumed regression and internal parsing is skipped.
            seed: Random seed for model initialization and training
        """
        if cache_key is None:
            cache_key = task
        
        print(f"\n{'='*60}")
        print(f"Training {predictor_type} predictor for {cache_key}")
        print(f"{'='*60}")
        
        # Get cached embeddings. For image tasks, cache is under e.g. cellfate_image_allgenes_rawmemb_seed42 (cache_key includes image_type).
        embedding_cache_key = f"{cache_key}_seed{seed}"
        if embedding_cache_key not in self.embedding_cache:
            print(f"No cached embeddings for {embedding_cache_key}. Extracting embeddings first...")
            self.extract_embeddings(task, seed=seed)
        
        cache = self.embedding_cache[embedding_cache_key]
        train_X = cache["train_embeddings"]
        test_X = cache["test_embeddings"]
        
        # Standardize
        scaler = StandardScaler()
        train_X = scaler.fit_transform(train_X)
        test_X = scaler.transform(test_X)
        self.scalers[task] = scaler
        
        # If custom targets are provided, force regression path
        if custom_train_y is not None and custom_test_y is not None:
            task_type = "regression"
        
        if task_type == "classification":
            # Convert outputs to labels (no special tokens in original format)
            train_outputs = cache["train_outputs"]
            test_outputs = cache["test_outputs"]
            
            unique_labels = sorted(list(set(train_outputs + test_outputs)))
            label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            
            train_y = np.array([label_to_idx[label] for label in train_outputs])
            test_y = np.array([label_to_idx[label] for label in test_outputs])
            
            print(f"Classification task with {len(unique_labels)} classes")
            
            # Train classifier
            if predictor_type == "linear":
                class_weight = None
                if class_weight_mode == "balanced":
                    class_weight = "balanced"
                predictor = LogisticRegression(max_iter=1000, random_state=seed, class_weight=class_weight)
            elif predictor_type == "mlp_small":
                predictor = MLPClassifier(
                    hidden_layer_sizes=(64,),
                    max_iter=500,
                    random_state=seed,
                    early_stopping=True
                )
            elif predictor_type == "xgboost":
                if not HAS_XGBOOST:
                    raise ImportError("xgboost is not installed. Install with: pip install xgboost")
                if class_weight_mode == "balanced":
                    print("  Warning: class_weight=balanced is not directly supported for multiclass XGBoost; training without class weights.")
                n_classes = len(unique_labels)
                xgb_cls_kwargs = {
                    "n_estimators": 300,
                    "max_depth": 6,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": seed,
                    "n_jobs": -1,
                    "eval_metric": "mlogloss" if n_classes > 2 else "logloss",
                }
                if n_classes > 2:
                    xgb_cls_kwargs.update({"objective": "multi:softprob", "num_class": n_classes})
                else:
                    xgb_cls_kwargs.update({"objective": "binary:logistic"})
                xgb_mode = _get_xgb_device_mode()
                predictor = XGBClassifier(**_apply_xgb_device_params(xgb_cls_kwargs, xgb_mode))
            else:
                raise ValueError(f"Unknown predictor type: {predictor_type}")
            
            sample_weight = None
            if class_weight_mode == "balanced":
                classes = np.unique(train_y)
                class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_y)
                class_weight_map = {cls: w for cls, w in zip(classes, class_weights)}
                sample_weight = np.array([class_weight_map[y] for y in train_y])
            
            if sample_weight is not None:
                predictor.fit(train_X, train_y, sample_weight=sample_weight)
            else:
                predictor.fit(train_X, train_y)
            
            # Predict on both train and test
            train_pred_indices = predictor.predict(train_X)
            test_pred_indices = predictor.predict(test_X)
            
            # Get probability predictions if available
            train_proba = None
            test_proba = None
            if hasattr(predictor, 'predict_proba'):
                train_proba = predictor.predict_proba(train_X)
                test_proba = predictor.predict_proba(test_X)
                    
            # Convert indices back to string labels for saving
            idx_to_label = {idx: label for label, idx in label_to_idx.items()}
            train_pred_strings = [idx_to_label[idx] for idx in train_pred_indices]
            test_pred_strings = [idx_to_label[idx] for idx in test_pred_indices]
            
            print(f"\nPredictions generated:")
            print(f"  Train predictions: {len(train_pred_indices)} samples")
            print(f"  Test predictions: {len(test_pred_indices)} samples")
            
            results = {
                "task": task,
                "cache_key": cache_key,
                "data_task": task,
                "task_type": task_type,
                "predictor_type": predictor_type,
                "seed": seed,
                "num_classes": len(unique_labels),
                "classes": unique_labels,
                # Save train predictions and targets
                "train_pred_indices": train_pred_indices.tolist(),
                "train_pred_strings": train_pred_strings,
                "train_y_indices": train_y.tolist(),
                "train_outputs": train_outputs,
                "train_proba": train_proba.tolist() if train_proba is not None else None,
                # Save test predictions and targets
                "test_pred_indices": test_pred_indices.tolist(),
                "test_pred_strings": test_pred_strings,
                "test_y_indices": test_y.tolist(),
                "test_outputs": test_outputs,
                "test_proba": test_proba.tolist() if test_proba is not None else None,
            }
            
        elif task_type == "regression":
            # Regression targets: scalar or multi-target (timeseries)
            if custom_train_y is not None and custom_test_y is not None:
                train_y = custom_train_y
                test_y = custom_test_y
                cache_outputs = cache.get("train_outputs", []) + cache.get("test_outputs", [])
                task_genes = get_gene_order_from_outputs(cache_outputs) if cache_outputs else []
            else:
                train_outputs_clean = cache["train_outputs"]
                test_outputs_clean = cache["test_outputs"]
                if task == 'timeseries_allgenes':
                    gene_order = get_gene_order_from_outputs(train_outputs_clean + test_outputs_clean)
                    if not gene_order:
                        print("  Warning: No genes found in timeseries outputs; using vec_dim=3 (volume, surface_area, age only)")
                    train_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in train_outputs_clean])
                    test_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in test_outputs_clean])
                    task_genes = gene_order
                elif task == 'timeseries_image_allgenes' or (isinstance(task, str) and task.startswith('timeseries_image_allgenes_')):
                    gene_order = get_gene_order_from_outputs(train_outputs_clean + test_outputs_clean)
                    if not gene_order:
                        print("  Warning: No genes found in timeseries outputs; using vec_dim=3 (volume, surface_area, age only)")
                    train_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in train_outputs_clean])
                    test_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in test_outputs_clean])
                    task_genes = gene_order
                else:
                    train_y = np.array([float(y) for y in train_outputs_clean])
                    test_y = np.array([float(y) for y in test_outputs_clean])
                    # Division_time/cellfate outputs are scalar/classification; no gene parsing
                    task_genes = []

                # Filter invalid division_time samples (output < 0 means no division)
                valid_train_indices = None
                valid_test_indices = None
                if task in ('division_time_allgenes', 'division_time_image_allgenes'):
                    valid_train = train_y >= 0
                    valid_test = test_y >= 0
                    valid_train_indices = np.where(valid_train)[0]
                    valid_test_indices = np.where(valid_test)[0]
                    train_X = train_X[valid_train]
                    test_X = test_X[valid_test]
                    train_y = train_y[valid_train]
                    test_y = test_y[valid_test]
                    print(f"  Filtered division_time: {np.sum(~valid_train)} train, {np.sum(~valid_test)} test invalid (output < 0)")
            
            print(f"Regression task")
            
            # Scale regression targets (y) - critical for timeseries with mixed scales.
            if use_target_scaling:
                y_scaler = StandardScaler()
                if train_y.ndim == 1:
                    train_y_scaled = y_scaler.fit_transform(train_y.reshape(-1, 1)).ravel()
                else:
                    train_y_scaled = y_scaler.fit_transform(train_y)
            else:
                y_scaler = None
                train_y_scaled = train_y
            
            # Train regressor
            if predictor_type == "linear":
                predictor = Ridge(alpha=1.0, random_state=seed)
            elif predictor_type == "mlp_small":
                predictor = MLPRegressor(
                    hidden_layer_sizes=(64,),
                    max_iter=500,
                    random_state=seed,
                    early_stopping=True
                )
            elif predictor_type == "xgboost":
                if not HAS_XGBOOST:
                    raise ImportError("xgboost is not installed. Install with: pip install xgboost")
                xgb_reg_kwargs = {
                    "n_estimators": 300,
                    "max_depth": 6,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": seed,
                    "n_jobs": -1,
                    "objective": "reg:squarederror",
                }
                xgb_mode = _get_xgb_device_mode()
                xgb_reg_kwargs = _apply_xgb_device_params(xgb_reg_kwargs, xgb_mode)
                if train_y_scaled.ndim == 1:
                    predictor = XGBRegressor(**xgb_reg_kwargs)
                else:
                    predictor = MultiOutputRegressor(XGBRegressor(**xgb_reg_kwargs), n_jobs=-1)
            else:
                raise ValueError(f"Unknown predictor type: {predictor_type}")
            
            # Train on (optionally scaled) targets
            predictor.fit(train_X, train_y_scaled)
            
            # Predict
            train_pred_scaled = predictor.predict(train_X)
            test_pred_scaled = predictor.predict(test_X)
            
            # Inverse transform predictions back to original scale (if y was scaled)
            if y_scaler is not None:
                if train_pred_scaled.ndim == 1:
                    train_pred = y_scaler.inverse_transform(train_pred_scaled.reshape(-1, 1)).ravel()
                else:
                    train_pred = y_scaler.inverse_transform(train_pred_scaled)
                if test_pred_scaled.ndim == 1:
                    test_pred = y_scaler.inverse_transform(test_pred_scaled.reshape(-1, 1)).ravel()
                else:
                    test_pred = y_scaler.inverse_transform(test_pred_scaled)
            else:
                train_pred = train_pred_scaled
                test_pred = test_pred_scaled
            
            # Apply task-specific constraints to predictions
            def apply_constraints(pred, is_timeseries=False, is_division_time=False, genes_list=None):
                genes_list = genes_list or []
                if is_timeseries:
                    # For timeseries: volume > 0, surface_area > 0, age >= 0, genes >= 0
                    # Order: [volume, surface_area, age, genes...] (matches dataset format)
                    vec_dim = 3 + len(genes_list)
                    for i in range(len(pred)):
                        num_timepoints = len(pred[i]) // vec_dim
                        for t in range(num_timepoints):
                            start_idx = t * vec_dim
                            # Ensure volume > 10 (minimum realistic cell volume)
                            pred[i, start_idx + 0] = max(pred[i, start_idx + 0], 10.0)
                            # Ensure surface_area > 10 (minimum realistic surface area)
                            pred[i, start_idx + 1] = max(pred[i, start_idx + 1], 10.0)
                            # Age: non-negative integer (match generate_dataset / LoRA eval)
                            pred[i, start_idx + 2] = float(max(int(round(pred[i, start_idx + 2])), 0))
                            # Ensure genes >= 0
                            pred[i, start_idx + 3:start_idx + vec_dim] = np.maximum(
                                pred[i, start_idx + 3:start_idx + vec_dim], 0
                            )
                elif is_division_time:
                    # Non-negative integer; clip to [0, 100] to align with LoRA decode range (relative division time).
                    pred = np.clip(np.round(np.maximum(pred, 0.0)), 0.0, 100.0)
                return pred
            
            is_division = task in ('division_time_allgenes', 'division_time_image_allgenes')
            is_timeseries = (task == 'timeseries_allgenes' or
                            (isinstance(task, str) and task.startswith('timeseries_image_allgenes')))
            train_pred = apply_constraints(train_pred, is_timeseries, is_division, genes_list=task_genes)
            test_pred = apply_constraints(test_pred, is_timeseries, is_division, genes_list=task_genes)
            
            print(f"\nPredictions generated:")
            print(f"  Train predictions: {len(train_pred)} samples")
            print(f"  Test predictions: {len(test_pred)} samples")
            
            # Compute standard deviations
            train_y_std_per_feature = None
            test_y_std_per_feature = None
            if train_y.ndim == 1:
                train_y_std = float(np.std(train_y))
                test_y_std = float(np.std(test_y))
            else:
                # For multi-output (timeseries variants), compute per-feature SDs
                if task == 'timeseries_allgenes' or (isinstance(task, str) and task.startswith('timeseries_image_allgenes')):
                    vec_dim = 3 + len(task_genes)
                    train_y_std_per_feature = {}
                    test_y_std_per_feature = {}
                    
                    # Extract all values for each feature across all timepoints
                    # Order: [volume, surface_area, age, genes...] (matches dataset format)
                    feature_names = ['volume', 'surface_area', 'age'] + list(task_genes)
                    for feat_idx, feat_name in enumerate(feature_names):
                        # Extract feature values from all timepoints
                        train_feat_vals = []
                        test_feat_vals = []
                        
                        for sample in train_y:
                            num_timepoints = len(sample) // vec_dim
                            for t in range(num_timepoints):
                                feat_val = sample[t * vec_dim + feat_idx]
                                train_feat_vals.append(feat_val)
                        
                        for sample in test_y:
                            num_timepoints = len(sample) // vec_dim
                            for t in range(num_timepoints):
                                feat_val = sample[t * vec_dim + feat_idx]
                                test_feat_vals.append(feat_val)
                        
                        train_y_std_per_feature[feat_name] = float(np.std(train_feat_vals))
                        test_y_std_per_feature[feat_name] = float(np.std(test_feat_vals))
                    
                    # Also compute mean SD for summary table
                    train_y_std = float(np.mean(list(train_y_std_per_feature.values())))
                    test_y_std = float(np.mean(list(test_y_std_per_feature.values())))
                else:
                    # For other multi-output tasks, compute mean std across all outputs
                    train_y_std = float(np.mean(np.std(train_y, axis=0)))
                    test_y_std = float(np.mean(np.std(test_y, axis=0)))
            
            # Compute individual feature errors for timeseries variants (both train and test)
            individual_errors = None
            if task == 'timeseries_allgenes' or (isinstance(task, str) and task.startswith('timeseries_image_allgenes')):
                vec_dim = 3 + len(task_genes)
                
                # Initialize error accumulators for each feature (train and test)
                feature_errors = {
                    'age': {'train': [], 'test': []},
                    'volume': {'train': [], 'test': []},
                    'surface_area': {'train': [], 'test': []},
                }
                for gene in task_genes:
                    feature_errors[f'gene_{gene}'] = {'train': [], 'test': []}
                
                # Compute errors for train set
                num_train_samples = len(train_pred)
                num_timepoints = train_pred.shape[1] // vec_dim if train_pred.ndim == 2 else 1
                for sample_idx in range(num_train_samples):
                    pred_vec = train_pred[sample_idx]
                    gold_vec = train_y[sample_idx]
                    
                    for t in range(num_timepoints):
                        start_idx = t * vec_dim
                        end_idx = start_idx + vec_dim
                        
                        if end_idx <= len(pred_vec):
                            pred_features = pred_vec[start_idx:end_idx]
                            gold_features = gold_vec[start_idx:end_idx]
                            
                            # Order: [volume, surface_area, age, genes...] (matches dataset format)
                            feature_errors['volume']['train'].append(abs(gold_features[0] - pred_features[0]))
                            feature_errors['surface_area']['train'].append(abs(gold_features[1] - pred_features[1]))
                            feature_errors['age']['train'].append(abs(gold_features[2] - pred_features[2]))
                            for i, gene in enumerate(task_genes):
                                gene_idx = 3 + i
                                feature_errors[f'gene_{gene}']['train'].append(
                                    abs(gold_features[gene_idx] - pred_features[gene_idx])
                                )
                
                # Compute errors for test set
                num_test_samples = len(test_pred)
                for sample_idx in range(num_test_samples):
                    pred_vec = test_pred[sample_idx]
                    gold_vec = test_y[sample_idx]
                    
                    for t in range(num_timepoints):
                        start_idx = t * vec_dim
                        end_idx = start_idx + vec_dim
                        
                        if end_idx <= len(pred_vec):
                            pred_features = pred_vec[start_idx:end_idx]
                            gold_features = gold_vec[start_idx:end_idx]
                            
                            # Order: [volume, surface_area, age, genes...] (matches dataset format)
                            feature_errors['volume']['test'].append(abs(gold_features[0] - pred_features[0]))
                            feature_errors['surface_area']['test'].append(abs(gold_features[1] - pred_features[1]))
                            feature_errors['age']['test'].append(abs(gold_features[2] - pred_features[2]))
                            for i, gene in enumerate(task_genes):
                                gene_idx = 3 + i
                                feature_errors[f'gene_{gene}']['test'].append(
                                    abs(gold_features[gene_idx] - pred_features[gene_idx])
                                )
                
                individual_errors = feature_errors
                print(f"  Computed individual errors for {len(feature_errors)} features (train and test)")
            
            results = {
                "task": task,
                "cache_key": cache_key,
                "data_task": task,
                "task_type": task_type,
                "predictor_type": predictor_type,
                "seed": seed,
                "train_pred": train_pred.tolist() if not isinstance(train_pred, list) else train_pred,
                "train_y": train_y.tolist() if isinstance(train_y, np.ndarray) else train_y,
                "train_y_std": train_y_std,
                "test_pred": test_pred.tolist() if not isinstance(test_pred, list) else test_pred,
                "test_y": test_y.tolist() if isinstance(test_y, np.ndarray) else test_y,
                "test_y_std": test_y_std,
            }
            if valid_train_indices is not None and valid_test_indices is not None:
                results["valid_train_indices"] = valid_train_indices.tolist()
                results["valid_test_indices"] = valid_test_indices.tolist()
            
            # Add per-feature SDs for timeseries
            if train_y_std_per_feature is not None and test_y_std_per_feature is not None:
                results["train_y_std_per_feature"] = train_y_std_per_feature
                results["test_y_std_per_feature"] = test_y_std_per_feature
            
            # Add individual errors if computed
            if individual_errors is not None:
                results["individual_errors"] = individual_errors
            
            # Add task_genes for timeseries tasks (used by save_predictions for vec_to_output_str)
            if task in ('timeseries_allgenes',) or (isinstance(task, str) and task.startswith('timeseries_image_allgenes')):
                results["task_genes"] = task_genes
        
        else:
            raise ValueError(f"Unknown task type: {task_type}")
        
        self.predictors[task] = predictor
        
        return results
    
    
    def save_predictions(self, results: Dict[str, Any], output_dir: str = "baseline_results"):
        """Save predictions in the format: [{"input": ..., "gold_output": ..., "pred_output": ...}, ...]
        
        Saves both train and test predictions in separate files:
        - Test: {predictor_type}_{cache_key}_seed{seed}_test.json
        - Train: {predictor_type}_{cache_key}_seed{seed}_train.json
        
        Args:
            results: Dictionary of prediction results from train_predictor
            output_dir: Base output directory
        """
        task = results.get("task")
        cache_key = results.get("cache_key", task)
        data_task = results.get("data_task", task)
        task_type = results.get("task_type")
        predictor_type = results.get("predictor_type")
        seed = results.get("seed", 42)
        
        # Get inputs from cache. For image tasks, cache key is e.g. cellfate_image_allgenes_rawmemb_seed42 (includes image_type).
        base_cache_key = cache_key.replace("_balanced", "")
        image_task_has_type = (
            ("cellfate_image_allgenes" in base_cache_key or "division_time_image_allgenes" in base_cache_key or "timeseries_image_allgenes" in base_cache_key)
            and ("rawmemb" in base_cache_key or "segmentation" in base_cache_key)
        )
        if image_task_has_type:
            # Prediction filenames may append _single/_separate (timeseries_model); embeddings stay on canonical keys.
            embed_stem = base_cache_key
            for suf in ("_separate", "_single"):
                if embed_stem.endswith(suf):
                    embed_stem = embed_stem[: -len(suf)]
                    break
            embedding_cache_key = f"{embed_stem}_seed{seed}"
        else:
            embedding_cache_key = f"{data_task}_seed{seed}"
        if (
            embedding_cache_key not in self.embedding_cache
            and not image_task_has_type
            and data_task == "timeseries"
        ):
            legacy_key = f"timeseries_allgenes_seed{seed}"
            if legacy_key in self.embedding_cache:
                embedding_cache_key = legacy_key
        if embedding_cache_key not in self.embedding_cache:
            print(f"Warning: Cache key {embedding_cache_key} not found, cannot save input texts")
            return
        
        cache = self.embedding_cache[embedding_cache_key]
        train_inputs = cache.get("train_inputs", [])
        test_inputs = cache.get("test_inputs", [])
        train_images = cache.get("train_images", [])  # image paths when task uses images (e.g. cellfate_image_allgenes)
        test_images = cache.get("test_images", [])
        # For division_time tasks, use filtered indices (invalid samples with output < 0 were excluded)
        valid_train_idx = results.get("valid_train_indices")
        valid_test_idx = results.get("valid_test_indices")
        if valid_train_idx is not None and valid_test_idx is not None:
            train_inputs = [train_inputs[i] for i in valid_train_idx]
            test_inputs = [test_inputs[i] for i in valid_test_idx]
            train_outputs_for_save = [cache.get("train_outputs", [])[i] for i in valid_train_idx]
            test_outputs_for_save = [cache.get("test_outputs", [])[i] for i in valid_test_idx]
            if train_images:
                train_images = [train_images[i] for i in valid_train_idx]
            if test_images:
                test_images = [test_images[i] for i in valid_test_idx]
        else:
            train_outputs_for_save = cache.get("train_outputs", [])
            test_outputs_for_save = cache.get("test_outputs", [])
        
        # Task folder: use task as-is so image types get separate flat folders (cellfate_image_allgenes_rawmemb, cellfate_image_allgenes_segmentation, division_time_image_allgenes_rawmemb, etc.)
        task_folder = task
        
        # Create task-specific directory
        task_dir = os.path.join(output_dir, task_folder)
        os.makedirs(task_dir, exist_ok=True)
        
        def build_prediction_records(inputs, outputs, pred_strings, pred_arrays, image_paths=None):
            """Helper function to build prediction records for a dataset split.
            When image_paths is provided (for image tasks), each record includes image_path for verification.
            """
            prediction_records = []
            image_list = image_paths if image_paths is not None else []
            
            if task_type == "classification":
                for i, (inp, gold, pred) in enumerate(zip(inputs, outputs, pred_strings)):
                    rec = {
                        "input": inp,
                        "gold_output": gold,
                        "pred_output": pred
                    }
                    if i < len(image_list) and image_list[i]:
                        rec["image_path"] = image_list[i]
                    prediction_records.append(rec)
                    
            elif task_type == "regression":
                if not pred_arrays or len(pred_arrays) == 0:
                    return []
                
                pred_array = np.array(pred_arrays)
                
                # If timeseries (including separate/grouped) or timeseries_image_allgenes or timeseries_allgenes, convert predictions back to string format
                if task == 'timeseries_allgenes' or (isinstance(task, str) and task.startswith('timeseries_image_allgenes')):
                    # Multi-target timeseries: split combined prediction vector into individual timepoints
                    task_genes_save = results.get("task_genes", [])
                    vec_dim = 3 + len(task_genes_save)
                    
                    for idx, (inp, gold) in enumerate(zip(inputs, outputs)):
                        if idx >= len(pred_array):
                            break
                        matches = re.findall(r'Time_(\d+)', inp)
                        if matches:
                            last_time = max([int(m) for m in matches])
                        
                        # Split prediction vector into timepoints
                        pred_vec_full = pred_array[idx]
                        num_timepoints = len(pred_vec_full) // vec_dim
                        
                        # Count timepoints in gold output to validate
                        gold_time_blocks = re.split(r'\|', gold)
                        expected_timepoints = len([b for b in gold_time_blocks if 'Time_' in b])
                        
                        time_blocks = []
                        for t_offset in range(1, min(num_timepoints, expected_timepoints) + 1):
                            start_idx = (t_offset - 1) * vec_dim
                            end_idx = t_offset * vec_dim
                            if end_idx <= len(pred_vec_full):
                                time_vec = pred_vec_full[start_idx:end_idx]
                                time_idx = last_time + t_offset
                                # Match dataset format: [volume, surface_area, age, genes...]
                                volume = time_vec[0]
                                surface_area = time_vec[1]
                                age = time_vec[2]
                                gene_values = time_vec[3:]
                                parts = [f"volume={volume:.4f}", f"surface_area={surface_area:.4f}", f"age={int(age)}"]
                                for i, gene in enumerate(task_genes_save):
                                    if i < len(gene_values) and gene_values[i] != 0:  # Only include nonzero genes (matches dataset format)
                                        parts.append(f"gene_{gene}={gene_values[i]:.4f}")
                                time_blocks.append(f"Time_{time_idx}: " + ", ".join(parts))
                        pred_str = " | ".join(time_blocks)
                        
                        rec = {"input": inp, "gold_output": gold, "pred_output": pred_str}
                        if idx < len(image_list) and image_list[idx]:
                            rec["image_path"] = image_list[idx]
                        prediction_records.append(rec)
                else:
                    for idx, (inp, gold, pred) in enumerate(zip(inputs, outputs, pred_array)):
                        rec = {
                            "input": inp,
                            "gold_output": str(gold),
                            "pred_output": str(pred)
                        }
                        if idx < len(image_list) and image_list[idx]:
                            rec["image_path"] = image_list[idx]
                        prediction_records.append(rec)
            
            return prediction_records
        
        # Build test prediction records (include image_path when cache has test_images, e.g. image tasks)
        if task_type == "classification":
            test_outputs = results.get("test_outputs", [])
            test_pred_strings = results.get("test_pred_strings", [])
            test_pred_records = build_prediction_records(
                test_inputs, test_outputs, test_pred_strings, [], image_paths=test_images
            )
        elif task_type == "regression":
            test_pred = results.get("test_pred", [])
            test_pred_records = build_prediction_records(
                test_inputs, test_outputs_for_save, [], test_pred, image_paths=test_images
            )
        
        # Build train prediction records
        train_pred_records = []
        if task_type == "classification":
            train_outputs = results.get("train_outputs", [])
            train_pred_strings = results.get("train_pred_strings", [])
            if train_outputs and train_pred_strings and train_inputs:
                train_pred_records = build_prediction_records(
                    train_inputs, train_outputs, train_pred_strings, [], image_paths=train_images
                )
        elif task_type == "regression":
            train_pred = results.get("train_pred", [])
            if train_pred and train_outputs_for_save and train_inputs:
                train_pred_records = build_prediction_records(
                    train_inputs, train_outputs_for_save, [], train_pred, image_paths=train_images
                )
        
        # Save test predictions JSON file
        test_filename = f"{predictor_type}_{cache_key}_seed{seed}_test.json"
        test_filepath = os.path.join(task_dir, test_filename)
        
        test_output_data = {
            "task": task,
            "pooling": results.get("pooling", "mean"),
            "task_type": task_type,
            "predictor_type": predictor_type,
            "cache_key": cache_key,
            "split": "test",
            "seed": seed,
            "predictions": test_pred_records
        }
        # Indicate that embeddings were computed from text+image (each prediction has image_path when so)
        if test_images:
            test_output_data["embeddings_used_images"] = True
            img_typ = "rawmemb" if "rawmemb" in cache_key else ("segmentation" if "segmentation" in cache_key else None)
            if img_typ:
                test_output_data["image_type"] = img_typ
        
        # Add classification-specific metadata
        if task_type == "classification":
            test_output_data.update({
                "num_classes": results.get("num_classes", 0),
                "classes": results.get("classes", []),
                "test_pred_indices": results.get("test_pred_indices", []),
                "test_pred_strings": results.get("test_pred_strings", []),
                "test_y_indices": results.get("test_y_indices", []),
                "test_outputs": results.get("test_outputs", []),
                "test_proba": results.get("test_proba")
            })
        # Add regression-specific metadata
        elif task_type == "regression":
            test_output_data.update({
                "test_pred": results.get("test_pred", []).tolist() if hasattr(results.get("test_pred", []), 'tolist') else results.get("test_pred", []),
                "test_y": results.get("test_y", []).tolist() if hasattr(results.get("test_y", []), 'tolist') else results.get("test_y", []),
                "test_y_std": results.get("test_y_std")
            })
            # Add per-feature SDs for timeseries
            if "test_y_std_per_feature" in results:
                test_output_data["test_y_std_per_feature"] = results["test_y_std_per_feature"]
            # Add individual feature errors for timeseries
            if "individual_errors" in results:
                test_output_data["individual_errors"] = results["individual_errors"]
        
        with open(test_filepath, 'w') as f:
            json.dump(test_output_data, f, indent=2)
        
        print(f"Saved {len(test_pred_records)} test prediction records to {test_filepath}")
        
        # Save train predictions JSON file
        if train_pred_records:
            train_filename = f"{predictor_type}_{cache_key}_seed{seed}_train.json"
            train_filepath = os.path.join(task_dir, train_filename)
            
            train_output_data = {
                "task": task,
                "pooling": results.get("pooling", "mean"),
                "task_type": task_type,
                "predictor_type": predictor_type,
                "cache_key": cache_key,
                "split": "train",
                "seed": seed,
                "predictions": train_pred_records
            }
            if train_images:
                train_output_data["embeddings_used_images"] = True
                img_typ = "rawmemb" if "rawmemb" in cache_key else ("segmentation" if "segmentation" in cache_key else None)
                if img_typ:
                    train_output_data["image_type"] = img_typ
            
            # Add classification-specific metadata
            if task_type == "classification":
                train_output_data.update({
                    "num_classes": results.get("num_classes", 0),
                    "classes": results.get("classes", []),
                    "train_pred_indices": results.get("train_pred_indices", []),
                    "train_pred_strings": results.get("train_pred_strings", []),
                    "train_y_indices": results.get("train_y_indices", []),
                    "train_outputs": results.get("train_outputs", []),
                    "train_proba": results.get("train_proba")
                })
            # Add regression-specific metadata
            elif task_type == "regression":
                train_output_data.update({
                    "train_pred": results.get("train_pred", []).tolist() if hasattr(results.get("train_pred", []), 'tolist') else results.get("train_pred", []),
                    "train_y": results.get("train_y", []).tolist() if hasattr(results.get("train_y", []), 'tolist') else results.get("train_y", []),
                    "train_y_std": results.get("train_y_std")
                })
                # Add per-feature SDs for timeseries
                if "train_y_std_per_feature" in results:
                    train_output_data["train_y_std_per_feature"] = results["train_y_std_per_feature"]
            
            with open(train_filepath, 'w') as f:
                json.dump(train_output_data, f, indent=2)
            
            print(f"Saved {len(train_pred_records)} train prediction records to {train_filepath}")
        else:
            print(f"Warning: No train predictions available, skipping train file save")
    
    
    def save_embeddings(self, output_dir: str = "baseline_results/embeddings", seed: int = 42):
        """Save cached embeddings to disk for a specific seed.
        
        Args:
            output_dir: Directory to save embeddings
            seed: Seed for which to save embeddings (used to filter cache and filename)
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save embeddings for the specified seed
        saved_tasks = []
        for cache_key, cache in self.embedding_cache.items():
            if cache_key.endswith(f'_seed{seed}'):
                task_name = cache_key.replace(f'_seed{seed}', '')
                output_path = os.path.join(output_dir, f"{task_name}_seed{seed}_embeddings.npz")
                np.savez(
                    output_path,
                    train_embeddings=cache["train_embeddings"],
                    test_embeddings=cache["test_embeddings"],
                    train_outputs=cache["train_outputs"],
                    test_outputs=cache["test_outputs"]
                )
                print(f"Saved embeddings for {task_name} (seed={seed}) to {output_path}")
                saved_tasks.append(task_name)


def _compute_timeseries_feature_stats(
    train_pred: np.ndarray,
    test_pred: np.ndarray,
    train_y: np.ndarray,
    test_y: np.ndarray,
    genes: List[str],
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Dict[str, List[float]]], float, float]:
    """Compute per-feature SDs and absolute-error lists across all output timepoints."""
    vec_dim = 3 + len(genes)
    feature_names = ['volume', 'surface_area', 'age'] + list(genes)

    train_y_std_per_feature: Dict[str, float] = {}
    test_y_std_per_feature: Dict[str, float] = {}
    individual_errors: Dict[str, Dict[str, List[float]]] = {}

    for feat_name in feature_names:
        key = feat_name if feat_name in ('volume', 'surface_area', 'age') else f'gene_{feat_name}'
        individual_errors[key] = {'train': [], 'test': []}

    for feat_idx, feat_name in enumerate(feature_names):
        train_vals = []
        test_vals = []
        for sample in train_y:
            n_tp = len(sample) // vec_dim
            for t in range(n_tp):
                train_vals.append(sample[t * vec_dim + feat_idx])
        for sample in test_y:
            n_tp = len(sample) // vec_dim
            for t in range(n_tp):
                test_vals.append(sample[t * vec_dim + feat_idx])
        train_y_std_per_feature[feat_name] = float(np.std(train_vals)) if train_vals else 0.0
        test_y_std_per_feature[feat_name] = float(np.std(test_vals)) if test_vals else 0.0

    n_train_tp = train_pred.shape[1] // vec_dim if train_pred.ndim == 2 else 1
    for sample_idx in range(len(train_pred)):
        pred_vec = train_pred[sample_idx]
        gold_vec = train_y[sample_idx]
        for t in range(n_train_tp):
            start = t * vec_dim
            end = start + vec_dim
            if end > len(pred_vec):
                continue
            pred_feats = pred_vec[start:end]
            gold_feats = gold_vec[start:end]
            individual_errors['volume']['train'].append(abs(gold_feats[0] - pred_feats[0]))
            individual_errors['surface_area']['train'].append(abs(gold_feats[1] - pred_feats[1]))
            individual_errors['age']['train'].append(abs(gold_feats[2] - pred_feats[2]))
            for i, gene in enumerate(genes):
                gidx = 3 + i
                individual_errors[f'gene_{gene}']['train'].append(abs(gold_feats[gidx] - pred_feats[gidx]))

    n_test_tp = test_pred.shape[1] // vec_dim if test_pred.ndim == 2 else 1
    for sample_idx in range(len(test_pred)):
        pred_vec = test_pred[sample_idx]
        gold_vec = test_y[sample_idx]
        for t in range(n_test_tp):
            start = t * vec_dim
            end = start + vec_dim
            if end > len(pred_vec):
                continue
            pred_feats = pred_vec[start:end]
            gold_feats = gold_vec[start:end]
            individual_errors['volume']['test'].append(abs(gold_feats[0] - pred_feats[0]))
            individual_errors['surface_area']['test'].append(abs(gold_feats[1] - pred_feats[1]))
            individual_errors['age']['test'].append(abs(gold_feats[2] - pred_feats[2]))
            for i, gene in enumerate(genes):
                gidx = 3 + i
                individual_errors[f'gene_{gene}']['test'].append(abs(gold_feats[gidx] - pred_feats[gidx]))

    train_y_std = float(np.mean(list(train_y_std_per_feature.values()))) if train_y_std_per_feature else 0.0
    test_y_std = float(np.mean(list(test_y_std_per_feature.values()))) if test_y_std_per_feature else 0.0
    return train_y_std_per_feature, test_y_std_per_feature, individual_errors, train_y_std, test_y_std


def train_timeseries_separate_models(predictor: EmbeddingPredictor,
                                     predictor_type: str,
                                     seed: int,
                                     train_X: np.ndarray,
                                     test_X: np.ndarray,
                                     train_y: np.ndarray,
                                     test_y: np.ndarray,
                                     genes: List[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train independent models for each (feature, output timepoint) combination.
    
    One model per (feature, timepoint) pair. E.g. 20 features x 3 output timepoints = 60 models total.
    Each model predicts a single scalar (one feature at one timepoint).
    
    Args:
        predictor: EmbeddingPredictor instance
        predictor_type: "linear" or "mlp_small"
        seed: Random seed
        train_X, test_X: Input embeddings
        train_y, test_y: Full target vectors (n_samples, n_timepoints * vec_dim)
        genes: Gene order (from get_gene_order_from_outputs). Required for correct vec_dim.
    
    Returns:
        Tuple of (linear_results, mlp_results) dictionaries
    """
    genes = genes or []
    vec_dim = 3 + len(genes)  # volume, surface_area, age, + genes
    n_timepoints = train_y.shape[1] // vec_dim if train_y.ndim == 2 else 1
    feature_names = ['volume', 'surface_area', 'age'] + genes
    
    def extract_single_target(y_full, timepoint_idx, feature_idx):
        """Extract a single scalar: feature at timepoint for each sample."""
        start_idx = timepoint_idx * vec_dim + feature_idx
        if y_full.ndim == 1:
            return np.array([[y_full[start_idx]]])
        return y_full[:, start_idx].reshape(-1, 1)
    
    def combine_all_predictions(all_preds):
        """Combine predictions from all (timepoint, feature) models into full vector format.
        all_preds: dict keyed by (t, feat_idx) -> (n_samples,) array
        """
        n_samples = len(next(iter(all_preds.values())))
        combined = []
        for i in range(n_samples):
            sample_combined = []
            for t in range(n_timepoints):
                for feat_idx in range(vec_dim):
                    sample_combined.append(all_preds[(t, feat_idx)][i])
            combined.append(sample_combined)
        return np.array(combined)
    
    results_linear = {}
    results_mlp = {}
    n_models = n_timepoints * vec_dim
    print(f"Training {n_models} independent models ({n_timepoints} timepoints x {vec_dim} features)")
    
    # Train models for selected predictor type(s)
    for pred_type in ["linear", "mlp_small"]:
        if predictor_type != "all" and pred_type != predictor_type:
            continue
        pred_start = time.time()
        all_train_preds = {}  # (t, feat_idx) -> (n_samples,)
        all_test_preds = {}
        
        # Train one model per (timepoint, feature) pair
        for t in range(n_timepoints):
            for feat_idx, feat_name in enumerate(feature_names):
                # Extract single scalar target for this (timepoint, feature)
                train_y_single = extract_single_target(train_y, t, feat_idx)
                test_y_single = extract_single_target(test_y, t, feat_idx)
                
                # Scale
                y_scaler = StandardScaler()
                train_y_scaled = y_scaler.fit_transform(train_y_single).ravel()
                test_y_scaled = y_scaler.transform(test_y_single).ravel()
                
                # Train model
                if pred_type == "linear":
                    model = Ridge(alpha=1.0, random_state=seed)
                else:
                    model = MLPRegressor(hidden_layer_sizes=(64,), max_iter=500, random_state=seed, early_stopping=True)
                
                model.fit(train_X, train_y_scaled)
                train_pred_single = y_scaler.inverse_transform(
                    model.predict(train_X).reshape(-1, 1)
                ).ravel()
                test_pred_single = y_scaler.inverse_transform(
                    model.predict(test_X).reshape(-1, 1)
                ).ravel()
                
                all_train_preds[(t, feat_idx)] = train_pred_single
                all_test_preds[(t, feat_idx)] = test_pred_single
        
        # Combine predictions
        train_pred_combined = combine_all_predictions(all_train_preds)
        test_pred_combined = combine_all_predictions(all_test_preds)
        
        # Apply constraints
        def apply_constraints(pred):
            for i in range(len(pred)):
                for t in range(n_timepoints):
                    start_idx = t * vec_dim
                    pred[i, start_idx] = max(pred[i, start_idx], 10.0)  # volume
                    pred[i, start_idx + 1] = max(pred[i, start_idx + 1], 10.0)  # surface_area
                    pred[i, start_idx + 2] = max(pred[i, start_idx + 2], 0.0)  # age
                    pred[i, start_idx + 3:start_idx + vec_dim] = np.maximum(
                        pred[i, start_idx + 3:start_idx + vec_dim], 0  # genes
                    )
            return pred
        
        train_pred_combined = apply_constraints(train_pred_combined)
        test_pred_combined = apply_constraints(test_pred_combined)
        train_std_pf, test_std_pf, indiv_errors, train_y_std, test_y_std = _compute_timeseries_feature_stats(
            train_pred=train_pred_combined,
            test_pred=test_pred_combined,
            train_y=train_y,
            test_y=test_y,
            genes=genes,
        )
        
        if pred_type == "linear":
            results_linear = {
                "task": "timeseries_separate",
                "cache_key": "timeseries_separate",
                "data_task": "timeseries_allgenes",
                "task_type": "regression",
                "predictor_type": "linear",
                "seed": seed,
                "task_genes": genes,
                "train_pred": train_pred_combined.tolist(),
                "train_y": train_y.tolist(),
                "train_y_std": train_y_std,
                "train_y_std_per_feature": train_std_pf,
                "test_pred": test_pred_combined.tolist(),
                "test_y": test_y.tolist(),
                "test_y_std": test_y_std,
                "test_y_std_per_feature": test_std_pf,
                "individual_errors": indiv_errors,
            }
        else:
            results_mlp = {
                "task": "timeseries_separate",
                "cache_key": "timeseries_separate",
                "data_task": "timeseries_allgenes",
                "task_type": "regression",
                "predictor_type": "mlp_small",
                "seed": seed,
                "task_genes": genes,
                "train_pred": train_pred_combined.tolist(),
                "train_y": train_y.tolist(),
                "train_y_std": train_y_std,
                "train_y_std_per_feature": train_std_pf,
                "test_pred": test_pred_combined.tolist(),
                "test_y": test_y.tolist(),
                "test_y_std": test_y_std,
                "test_y_std_per_feature": test_std_pf,
                "individual_errors": indiv_errors,
            }
        elapsed = time.time() - pred_start
        avg_per_model = elapsed / n_models if n_models > 0 else float("nan")
        print(
            f"  [{pred_type}] trained {n_models} models in {elapsed:.1f}s "
            f"(avg {avg_per_model:.3f}s/model)"
        )
    
    return results_linear, results_mlp


def train_timeseries_single_model(predictor: EmbeddingPredictor,
                                  predictor_type: str,
                                  seed: int,
                                  train_X: np.ndarray,
                                  test_X: np.ndarray,
                                  train_y: np.ndarray,
                                  test_y: np.ndarray,
                                  genes: List[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train one multi-output model for all (feature, output timepoint) targets.
    
    Single Ridge and single MLPRegressor predict the full output vector at once.
    Much faster than train_timeseries_separate_models when vec_dim * n_timepoints is large.
    
    Args:
        predictor: EmbeddingPredictor instance (unused, for API compatibility)
        predictor_type: "linear" or "mlp_small" or "all"
        seed: Random seed
        train_X, test_X: Input embeddings (n_samples, embed_dim)
        train_y, test_y: Full target vectors (n_samples, n_timepoints * vec_dim)
        genes: Gene order. Required for vec_dim and constraints.
    
    Returns:
        Tuple of (linear_results, mlp_results) dictionaries (same format as train_timeseries_separate_models)
    """
    genes = genes or []
    vec_dim = 3 + len(genes)
    n_timepoints = train_y.shape[1] // vec_dim if train_y.ndim == 2 else 1
    n_outputs = train_y.shape[1]

    def apply_constraints(pred):
        for i in range(len(pred)):
            for t in range(n_timepoints):
                start_idx = t * vec_dim
                pred[i, start_idx] = max(pred[i, start_idx], 10.0)
                pred[i, start_idx + 1] = max(pred[i, start_idx + 1], 10.0)
                pred[i, start_idx + 2] = max(pred[i, start_idx + 2], 0.0)
                pred[i, start_idx + 3:start_idx + vec_dim] = np.maximum(
                    pred[i, start_idx + 3:start_idx + vec_dim], 0
                )
        return pred

    # Scale targets per-output (StandardScaler on 2D y: per-column)
    y_scaler = StandardScaler()
    train_y_scaled = y_scaler.fit_transform(train_y)
    test_y_scaled = y_scaler.transform(test_y)

    results_linear = {}
    results_mlp = {}
    print(f"Training 1 multi-output model for {n_outputs} outputs ({n_timepoints} timepoints x {vec_dim} features)")

    for pred_type in ["linear", "mlp_small"]:
        if predictor_type != "all" and pred_type != predictor_type:
            continue
        if pred_type == "linear":
            model = Ridge(alpha=1.0, random_state=seed)
        else:
            model = MLPRegressor(
                hidden_layer_sizes=(64,),
                max_iter=500,
                random_state=seed,
                early_stopping=True,
            )
        model.fit(train_X, train_y_scaled)
        train_pred_scaled = model.predict(train_X)
        test_pred_scaled = model.predict(test_X)
        train_pred = y_scaler.inverse_transform(train_pred_scaled)
        test_pred = y_scaler.inverse_transform(test_pred_scaled)
        train_pred = apply_constraints(train_pred)
        test_pred = apply_constraints(test_pred)
        train_std_pf, test_std_pf, indiv_errors, train_y_std, test_y_std = _compute_timeseries_feature_stats(
            train_pred=train_pred,
            test_pred=test_pred,
            train_y=train_y,
            test_y=test_y,
            genes=genes,
        )
        res = {
            "task": "timeseries_single",
            "cache_key": "timeseries_single",
            "data_task": "timeseries_allgenes",
            "task_type": "regression",
            "predictor_type": pred_type,
            "seed": seed,
            "task_genes": genes,
            "train_pred": train_pred.tolist(),
            "train_y": train_y.tolist(),
            "train_y_std": train_y_std,
            "train_y_std_per_feature": train_std_pf,
            "test_pred": test_pred.tolist(),
            "test_y": test_y.tolist(),
            "test_y_std": test_y_std,
            "test_y_std_per_feature": test_std_pf,
            "individual_errors": indiv_errors,
        }
        if pred_type == "linear":
            results_linear = res
        else:
            results_mlp = res

    return results_linear, results_mlp


def run_evaluation_for_pooling(extractor: BaseEmbeddingExtractor,
                               pooling: str,
                               selected_tasks: List[str],
                               seed: int = 42,
                               output_dir: str = "baseline_results",
                               class_weight_mode: str = "none",
                               datasets_base_dir: str = None,
                               image_type: str = "rawmemb",
                               force_recompute_embeddings: bool = False,
                               batch_size: int = 8,
                               max_length: Optional[int] = None,
                               use_target_scaling: bool = True,
                               timeseries_model: str = "single",
                               predictor_types: Optional[List[str]] = None) -> Dict[str, Any]:
    """Run full evaluation for a specific pooling strategy with a given seed.
    
    Args:
        extractor: Base embedding extractor
        pooling: Pooling strategy
        selected_tasks: List of tasks to evaluate (may include cellfate_image_allgenes, division_time_image_allgenes)
        seed: Random seed for train/test split (used to load correct dataset files and for model training)
        output_dir: Base output directory (embeddings loaded/saved under output_dir/embeddings/{pooling})
        datasets_base_dir: Base directory for datasets (default: data/datasets)
        image_type: For image tasks, which image to use: "rawmemb" or "segmentation"
        force_recompute_embeddings: If True, skip loading from disk and always recompute embeddings
        batch_size: Batch size for embedding extraction (reduce to avoid OOM)
        max_length: Optional truncation length. None uses full sequence.
        timeseries_model: "single" = one multi-output model (fast) or "separate" = one model per (feature, timepoint).
            Both modes use the same embedding tensors and the same on-disk ``{task}_seed{seed}_embeddings.npz`` files
            under ``output_dir/embeddings/{pooling}/``; only the sklearn heads differ.
    """
    _image_tasks = ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes")
    _has_image_tasks = any(t in _image_tasks for t in selected_tasks)
    if _has_image_tasks:
        print(f"Evaluating with pooling strategy: {pooling}, seed: {seed}, image_type: {image_type}")
    else:
        print(f"Evaluating with pooling strategy: {pooling}, seed: {seed}")
    active_predictors = predictor_types or ['linear', 'mlp_small']
    ts_supported_predictors = [p for p in active_predictors if p in ('linear', 'mlp_small')]
    if any(t in ('timeseries_allgenes', 'timeseries_image_allgenes') for t in selected_tasks) and not ts_supported_predictors:
        ts_tasks = [t for t in selected_tasks if t in ('timeseries_allgenes', 'timeseries_image_allgenes')]
        print(f"  Skipping {ts_tasks}: embedding-timeseries supports linear/mlp_small only.")
        selected_tasks = [t for t in selected_tasks if t not in ('timeseries_allgenes', 'timeseries_image_allgenes')]
    embeddings_load_dir = os.path.join(output_dir, "embeddings", pooling)
    # Prediction JSON names do not encode pooling, so non-mean pooling writes to its own folder; otherwise a
    # --pooling all run would overwrite the mean-pooling predictions (mean paths are unchanged).
    predictions_dir = output_dir if pooling == "mean" else os.path.join(output_dir, f"pooling_{pooling}")
    
    predictor = EmbeddingPredictor(
        extractor,
        pooling=pooling,
        datasets_base_dir=datasets_base_dir,
        image_type=image_type,
        embeddings_load_dir=embeddings_load_dir,
        force_recompute_embeddings=force_recompute_embeddings,
        batch_size=batch_size,
        max_length=max_length,
    )
    
    # Timeseries_allgenes (multioutput regression): one multioutput head by default (--timeseries_model single),
    # or one scalar head per (feature, output timepoint) with --timeseries_model separate.
    if 'timeseries_allgenes' in selected_tasks:
        predictor.extract_embeddings('timeseries_allgenes', seed=seed)
        embedding_cache_key = f"timeseries_allgenes_seed{seed}"
        cache = predictor.embedding_cache[embedding_cache_key]
        print(
            f"  timeseries_allgenes: train_emb {cache['train_embeddings'].shape}, test_emb {cache['test_embeddings'].shape} "
            f"(shared for --timeseries_model single|separate; same .npz as other runs with this pooling/seed)"
        )
        train_X = cache["train_embeddings"]
        test_X = cache["test_embeddings"]
        scaler = StandardScaler()
        train_X_scaled = scaler.fit_transform(train_X)
        test_X_scaled = scaler.transform(test_X)
        train_outputs = cache["train_outputs"]
        test_outputs = cache["test_outputs"]
        gene_order = get_gene_order_from_outputs(train_outputs + test_outputs)
        if not gene_order:
            print("  Warning: No genes found in timeseries outputs; using vec_dim=3 (volume, surface_area, age only)")
        train_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in train_outputs])
        test_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in test_outputs])
        ts_vec_dim = 3 + len(gene_order)
        ts_output_timepoints = train_y.shape[1] // ts_vec_dim if ts_vec_dim > 0 else 0
        if ts_output_timepoints != DEFAULT_TIMESERIES_OUTPUT_LENGTH:
            print(
                f"  Warning: detected {ts_output_timepoints} output timepoints for timeseries_allgenes, "
                f"expected {DEFAULT_TIMESERIES_OUTPUT_LENGTH}. "
                "Regenerate datasets with generate_dataset.py --output_length 5 if needed."
            )
        for pred_type in ts_supported_predictors:
            if timeseries_model == "single":
                ts_allgenes_linear, ts_allgenes_mlp = train_timeseries_single_model(
                    predictor, predictor_type=pred_type, seed=seed,
                    train_X=train_X_scaled, test_X=test_X_scaled,
                    train_y=train_y, test_y=test_y, genes=gene_order
                )
            else:
                ts_allgenes_linear, ts_allgenes_mlp = train_timeseries_separate_models(
                    predictor, predictor_type=pred_type, seed=seed,
                    train_X=train_X_scaled, test_X=test_X_scaled,
                    train_y=train_y, test_y=test_y, genes=gene_order
                )
            ts_res = ts_allgenes_linear if pred_type == "linear" else ts_allgenes_mlp
            if ts_res:
                ts_res['pooling'] = pooling
                ts_res["task"] = "timeseries_allgenes"
                ts_res["cache_key"] = f"timeseries_allgenes_{timeseries_model}"
                ts_res["data_task"] = "timeseries_allgenes"
                predictor.save_predictions(ts_res, output_dir=predictions_dir)

    # Timeseries_image (regression with images): same heads as timeseries_allgenes (not reported in the paper)
    if 'timeseries_image_allgenes' in selected_tasks:
        ts_img_cache_key = f"timeseries_image_allgenes_{image_type}"
        predictor.extract_embeddings('timeseries_image_allgenes', seed=seed)
        embedding_cache_key = f"timeseries_image_allgenes_{image_type}_seed{seed}"
        cache = predictor.embedding_cache[embedding_cache_key]
        print(
            f"  timeseries_image_allgenes ({image_type}): train_emb {cache['train_embeddings'].shape}, "
            f"test_emb {cache['test_embeddings'].shape} "
            f"(shared for --timeseries_model single|separate; same .npz as other runs with this pooling/seed/type)"
        )
        train_X = cache["train_embeddings"]
        test_X = cache["test_embeddings"]
        scaler = StandardScaler()
        train_X_scaled = scaler.fit_transform(train_X)
        test_X_scaled = scaler.transform(test_X)
        train_outputs = cache["train_outputs"]
        test_outputs = cache["test_outputs"]
        gene_order = get_gene_order_from_outputs(train_outputs + test_outputs)
        if not gene_order:
            print("  Warning: No genes found in timeseries outputs; using vec_dim=3 (volume, surface_area, age only)")
        train_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in train_outputs])
        test_y = np.vstack([parse_timeseries_output(y, genes=gene_order) for y in test_outputs])
        ts_img_vec_dim = 3 + len(gene_order)
        ts_img_output_timepoints = train_y.shape[1] // ts_img_vec_dim if ts_img_vec_dim > 0 else 0
        if ts_img_output_timepoints != DEFAULT_TIMESERIES_OUTPUT_LENGTH:
            print(
                f"  Warning: detected {ts_img_output_timepoints} output timepoints for timeseries_image_allgenes, "
                f"expected {DEFAULT_TIMESERIES_OUTPUT_LENGTH}. "
                "Regenerate datasets with generate_dataset.py --output_length 5 if needed."
            )
        for pred_type in ts_supported_predictors:
            if timeseries_model == "single":
                ts_img_linear, ts_img_mlp = train_timeseries_single_model(
                    predictor, predictor_type=pred_type, seed=seed,
                    train_X=train_X_scaled, test_X=test_X_scaled,
                    train_y=train_y, test_y=test_y, genes=gene_order
                )
            else:
                ts_img_linear, ts_img_mlp = train_timeseries_separate_models(
                    predictor, predictor_type=pred_type, seed=seed,
                    train_X=train_X_scaled, test_X=test_X_scaled,
                    train_y=train_y, test_y=test_y, genes=gene_order
                )
            ts_res = ts_img_linear if pred_type == "linear" else ts_img_mlp
            if ts_res:
                ts_res['pooling'] = pooling
                ts_res["task"] = f"timeseries_image_allgenes_{image_type}"
                ts_res["cache_key"] = f"{ts_res['task']}_{timeseries_model}"
                ts_res["data_task"] = "timeseries_image_allgenes"
                predictor.save_predictions(ts_res, output_dir=predictions_dir)
    
    # Cellfate_allgenes (classification with all available genes)
    if 'cellfate_allgenes' in selected_tasks:
        predictor.extract_embeddings('cellfate_allgenes', seed=seed)
        for pred_type in active_predictors:
            cf_res = predictor.train_predictor('cellfate_allgenes', pred_type, 'classification', cache_key='cellfate_allgenes', seed=seed, class_weight_mode=class_weight_mode)
            cf_res['pooling'] = pooling
            if class_weight_mode == "balanced":
                cf_res["task"] = "cellfate_allgenes_balanced"
                cf_res["cache_key"] = "cellfate_allgenes_balanced"
            predictor.save_predictions(cf_res, output_dir=predictions_dir)
    
    # Division_time_allgenes (regression) - same dataset as run_ml_baseline_no_embeddings for comparability
    if 'division_time_allgenes' in selected_tasks:
        predictor.extract_embeddings('division_time_allgenes', seed=seed)
        for pred_type in active_predictors:
            dt_res = predictor.train_predictor('division_time_allgenes', pred_type, 'regression', cache_key='division_time_allgenes', seed=seed, use_target_scaling=use_target_scaling)
            dt_res['pooling'] = pooling
            predictor.save_predictions(dt_res, output_dir=predictions_dir)
    
    # Cellfate_image (classification with images) - cache_key and task include image_type for separate outputs
    if 'cellfate_image_allgenes' in selected_tasks:
        cf_img_cache_key = f"cellfate_image_allgenes_{image_type}"
        predictor.extract_embeddings('cellfate_image_allgenes', seed=seed)
        for pred_type in active_predictors:
            cf_img_res = predictor.train_predictor('cellfate_image_allgenes', pred_type, 'classification', cache_key=cf_img_cache_key, seed=seed, class_weight_mode=class_weight_mode)
            cf_img_res['pooling'] = pooling
            cf_img_res["task"] = cf_img_cache_key + ("_balanced" if class_weight_mode == "balanced" else "")
            cf_img_res["cache_key"] = cf_img_res["task"]
            predictor.save_predictions(cf_img_res, output_dir=predictions_dir)
    
    # Division_time_image (regression with images) - cache_key and task include image_type
    if 'division_time_image_allgenes' in selected_tasks:
        dt_img_cache_key = f"division_time_image_allgenes_{image_type}"
        predictor.extract_embeddings('division_time_image_allgenes', seed=seed)
        for pred_type in active_predictors:
            dt_img_res = predictor.train_predictor('division_time_image_allgenes', pred_type, 'regression', cache_key=dt_img_cache_key, seed=seed, use_target_scaling=use_target_scaling)
            dt_img_res['pooling'] = pooling
            dt_img_res["task"] = dt_img_cache_key
            dt_img_res["cache_key"] = dt_img_cache_key
            predictor.save_predictions(dt_img_res, output_dir=predictions_dir)
    
    # Save embeddings for this pooling strategy and seed
    predictor.save_embeddings(output_dir=f"{output_dir}/embeddings/{pooling}", seed=seed)
    
    return {}


def main():
    parser = argparse.ArgumentParser(description='Embedding-based baseline evaluation')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use: index, GPU-UUID, or MIG-UUID')
    parser.add_argument('--pooling', type=str, default='mean',
                       choices=['mean', 'max', 'last', 'all'],
                       help='Embedding pooling strategy (non-mean predictions go to <output_dir>/pooling_<name>/)')
    parser.add_argument('--task', type=str, default='all',
                       choices=['timeseries_image_allgenes', 'timeseries_allgenes', 'cellfate_allgenes',
                                'division_time_allgenes', 'cellfate_image_allgenes', 'division_time_image_allgenes',
                                'all', 'all_image', 'all_allgenes'],
                       help='Task to run. all = all tasks (all_allgenes + all_image). '
                            'all_allgenes = cellfate_allgenes+division_time_allgenes+timeseries_allgenes. '
                            'all_image = cellfate_image_allgenes + division_time_image_allgenes + timeseries_image_allgenes')
    parser.add_argument('--datasets_path', type=str, default='data/datasets',
                       help='Base directory for datasets (train/test jsonl files)')
    parser.add_argument('--image-type', type=str, default='rawmemb',
                       choices=['rawmemb', 'segmentation', 'all'],
                       help='For image tasks: rawmemb, segmentation, or both via all (default: rawmemb)')
    parser.add_argument('--seed_start', type=int, default=42,
                       help='Starting seed for processing multiple seeds')
    parser.add_argument('--n_seeds', type=int, default=5,
                       help='Number of seeds to process')
    parser.add_argument('--class_weight', type=str, default='none',
                       choices=['none', 'balanced'],
                       help='Class balancing for classification tasks')
    parser.add_argument('--recompute_embeddings', action='store_true',
                       help='Force recompute embeddings instead of loading from disk when available')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Embedding extraction batch size (reduce to avoid OOM).')
    parser.add_argument('--max_length', type=int, default=None,
                       help='Optional sequence truncation length. Default None = no truncation.')
    parser.add_argument('--timeseries_model', type=str, default='single',
                        choices=['single', 'separate'],
                        help='Timeseries sklearn head only: "single" = one multi-output Ridge/MLP (fast), '
                             '"separate" = one scalar model per (feature, timepoint). '
                             'Embeddings are identical and reuse the same '
                             '{output_dir}/embeddings/{pooling}/{task}_seed{N}_embeddings.npz '
                             '(omit --recompute_embeddings to load from disk).')
    parser.add_argument('--predictors', type=str, nargs='+', default=['linear', 'mlp_small'],
                       choices=['linear', 'mlp_small', 'xgboost'],
                       help='Predictor(s) to run (default: linear mlp_small). Add xgboost explicitly if needed.')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: baseline_results).')
    args = parser.parse_args()
    predictor_types = _resolve_predictor_types(args.predictors)
    
    # Ensure CUDA_VISIBLE_DEVICES matches the parsed GPU argument
    # (in case early parsing missed it or was incorrect)
    gpu_selector = str(args.gpu).strip() or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_selector
    print(f"Using GPU selector '{gpu_selector}' (CUDA_VISIBLE_DEVICES={gpu_selector})")
    
    # Initialize extractor
    extractor = BaseEmbeddingExtractor()
    
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = "baseline_results"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    print("\n" + "="*60)
    print("EMBEDDING-BASED BASELINE EVALUATION")
    print("="*60)
    
    # Determine which pooling strategies to test
    if args.pooling == 'all':
        pooling_strategies = ['mean', 'max', 'last']
        print(f"\nTesting all pooling strategies: {pooling_strategies}")
    else:
        pooling_strategies = [args.pooling]
        print(f"\nUsing pooling strategy: {args.pooling}")
    
    if args.task == 'all':
        selected_tasks = ['cellfate_allgenes', 'division_time_allgenes', 'timeseries_allgenes',
                         'cellfate_image_allgenes', 'division_time_image_allgenes', 'timeseries_image_allgenes']
    elif args.task == 'all_allgenes':
        selected_tasks = ['cellfate_allgenes', 'division_time_allgenes', 'timeseries_allgenes']
    elif args.task == 'all_image':
        selected_tasks = ['cellfate_image_allgenes', 'division_time_image_allgenes', 'timeseries_image_allgenes']
    else:
        selected_tasks = [args.task]
    
    datasets_base_dir = args.datasets_path
    
    has_image_tasks = any(t in selected_tasks for t in ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes"))
    if args.image_type == 'all' and has_image_tasks:
        image_types = ['rawmemb', 'segmentation']
        print(f"Image tasks will use all image types: {image_types}")
    else:
        image_types = [args.image_type if args.image_type != 'all' else 'rawmemb']
        if has_image_tasks:
            print(f"Image tasks will use --image-type: {image_types[0]}")
    
    seeds = [args.seed_start + i for i in range(args.n_seeds)]
    
    print(f"\nProcessing {len(seeds)} seed(s): {seeds}")
    
    # Process each seed separately (each gets a fresh EmbeddingPredictor to avoid cache issues)
    for seed in seeds:
        print(f"\n{'='*80}")
        print(f"PROCESSING SEED {seed}")
        print(f"{'='*80}")
        
        # Run evaluation for each pooling strategy with the current seed
        # When image_type='all', run non-image tasks once then image tasks per type (avoids 2x redundant work)
        for pooling in pooling_strategies:
            if len(image_types) > 1:
                non_image_tasks = [t for t in selected_tasks if t not in ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes")]
                image_tasks = [t for t in selected_tasks if t in ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes")]
                if non_image_tasks:
                    print(f"\n{'='*60}")
                    print(f"Pooling: {pooling}, Seed: {seed} (non-image tasks)")
                    print(f"{'='*60}")
                    run_evaluation_for_pooling(
                        extractor, pooling, non_image_tasks, seed=seed, output_dir=output_dir,
                        class_weight_mode=args.class_weight, datasets_base_dir=datasets_base_dir,
                        image_type=image_types[0], force_recompute_embeddings=args.recompute_embeddings,
                        batch_size=args.batch_size,
                        max_length=args.max_length,
                        use_target_scaling=True, timeseries_model=args.timeseries_model,
                        predictor_types=predictor_types,
                    )
                for image_type in image_types:
                    if image_tasks:
                        print(f"\n{'='*60}")
                        print(f"Pooling: {pooling}, Seed: {seed}, Image-type: {image_type}")
                        print(f"{'='*60}")
                        run_evaluation_for_pooling(
                            extractor, pooling, image_tasks, seed=seed, output_dir=output_dir,
                            class_weight_mode=args.class_weight, datasets_base_dir=datasets_base_dir,
                            image_type=image_type, force_recompute_embeddings=args.recompute_embeddings,
                            batch_size=args.batch_size,
                            max_length=args.max_length,
                            use_target_scaling=True, timeseries_model=args.timeseries_model,
                            predictor_types=predictor_types,
                        )
            else:
                has_image_tasks = any(t in ("cellfate_image_allgenes", "division_time_image_allgenes", "timeseries_image_allgenes") for t in selected_tasks)
                for image_type in image_types:
                    print(f"\n{'='*60}")
                    if has_image_tasks:
                        print(f"Pooling: {pooling}, Seed: {seed}, Image-type: {image_type}")
                    else:
                        print(f"Pooling: {pooling}, Seed: {seed}")
                    print(f"{'='*60}")
                    run_evaluation_for_pooling(
                        extractor, pooling, selected_tasks, seed=seed, output_dir=output_dir,
                        class_weight_mode=args.class_weight, datasets_base_dir=datasets_base_dir,
                        image_type=image_type, force_recompute_embeddings=args.recompute_embeddings,
                        batch_size=args.batch_size,
                        max_length=args.max_length,
                        use_target_scaling=True, timeseries_model=args.timeseries_model,
                        predictor_types=predictor_types,
                    )
    
    print("\n" + "="*60)
    print("BASELINE EVALUATION COMPLETE")
    print("="*60)
    print(f"Tested pooling strategies: {pooling_strategies}")
    print(f"Tested tasks: {selected_tasks}")
    print(f"\nOutput files (class_weight={args.class_weight}):")
    print(f"  - Predictions organized by task folders:")
    for task in selected_tasks:
        if task == "cellfate_image_allgenes":
            for img_typ in image_types:
                folder = f"cellfate_image_allgenes_{img_typ}"
                if args.class_weight == "balanced":
                    folder += "_balanced"
                print(f"      {output_dir}/{folder}/")
        elif task == "division_time_image_allgenes":
            for img_typ in image_types:
                print(f"      {output_dir}/{task}_{img_typ}/")
        elif task == "timeseries_image_allgenes":
            for img_typ in image_types:
                print(f"      {output_dir}/timeseries_image_allgenes_{img_typ}/")
        elif task in ["division_time_allgenes", "timeseries_allgenes"]:
            print(f"      {output_dir}/{task}/")
        elif args.class_weight == "balanced" and task == "cellfate_allgenes":
            print(f"      {output_dir}/{task}_balanced/")
        else:
            print(f"      {output_dir}/{task}/")
    print(f"  - Embeddings:")
    for pooling in pooling_strategies:
        print(f"      {output_dir}/embeddings/{pooling}/")


if __name__ == "__main__":
    main()
