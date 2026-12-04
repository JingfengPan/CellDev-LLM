#!/usr/bin/env python3
"""
Purpose:
    Download the instruction-tuned vision-language Gemma 3 4B model (``gemma-3-4b-it``) used by CellDev-LLM
    and check that it loads with ``AutoProcessor`` + ``AutoModelForCausalLM``.

Input:
    - Optional environment variable ``GEMMA3_LOCAL_DIR`` to override the destination folder.
    - Network access to the Hugging Face Hub (``unsloth/gemma-3-4b-it``, a safetensors copy of
      ``google/gemma-3-4b-it``).

Output:
    - Model snapshot in ``gemma3_4b/`` next to this script, which is the default ``model_path`` of
      ``baseline_embeddings.BaseEmbeddingExtractor``.
"""

import os

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoProcessor

REPO_ID = "unsloth/gemma-3-4b-it"
LOCAL_DIR = os.environ.get(
    "GEMMA3_LOCAL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "gemma3_4b"),
)

# Faster transfers when hf_transfer is installed (ignored otherwise).
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def main() -> None:
    os.makedirs(LOCAL_DIR, exist_ok=True)

    # Full copy (no symlinks into the HF cache) so the folder is portable.
    snapshot_download(repo_id=REPO_ID, local_dir=LOCAL_DIR)
    print(f"Download complete: {REPO_ID} -> {LOCAL_DIR}")

    # Load exactly as baseline_embeddings.py does, to verify the snapshot.
    AutoProcessor.from_pretrained(LOCAL_DIR, use_fast=True)
    AutoModelForCausalLM.from_pretrained(
        LOCAL_DIR,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    )
    print(f"Processor and model loaded successfully from {LOCAL_DIR}")


if __name__ == "__main__":
    main()
