#!/usr/bin/env python3
"""
Purpose:
    Fine-tune Gemma via LoRA adapters for instruct-formatted tasks (timeseries token regression, categorical cell-fate, division-time integers) cycling across sequential seeds.

Input:
    - CLI ``--gpu``, ``--task`` ``timeseries`` | ``cellfate`` | ``division_time`` | ``all``, ``--force-retrain``, ``--seed_start`` / ``--n_seeds``;
      consumes instruct corpora prepared under ``data/instruct`` relative paths resolved internally.

Output:
    - Checkpoints/adapters stored beside ``gemma3_4b`` experiment directories plus logs emitted during ``train_*`` helpers when weights absent or forced.
"""

import os
import sys

# Set CUDA_VISIBLE_DEVICES before importing torch
def _set_cuda_visible_devices_from_argv() -> str:
    gpu_selector = "0"
    for i, arg in enumerate(sys.argv):
        if arg == '--gpu' and i + 1 < len(sys.argv):
            gpu_selector = str(sys.argv[i + 1]).strip()
            break
        if arg.startswith('--gpu='):
            gpu_selector = str(arg.split('=', 1)[1]).strip()
            break
    gpu_selector = gpu_selector or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_selector
    print(f"Using GPU selector '{gpu_selector}' (CUDA_VISIBLE_DEVICES={gpu_selector})")
    return gpu_selector

real_gpu_index = _set_cuda_visible_devices_from_argv()

import argparse
import json
import re
import torch
import time
import gc
import random
import shutil
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from typing import List, Dict, Any, Optional
from datasets import Dataset
from cellfate_labels import parse_cellfate_label
import warnings
warnings.filterwarnings('ignore')

# Configure torch._dynamo to prevent recompilation limit errors
torch._dynamo.config.cache_size_limit = 64  # Increase from default 8 to 64
torch._dynamo.config.suppress_errors = True  # Suppress dynamo errors and fall back to eager mode
print("Configured torch._dynamo: cache_size_limit=64, suppress_errors=True")


def _combined_text_to_pair(combined_text: str) -> Dict[str, str]:
    marker = "<start_of_turn>model\n"
    marker_idx = combined_text.find(marker)
    assert marker_idx >= 0, "combined_text must contain '<start_of_turn>model\\n'"
    input_part = combined_text[: marker_idx + len(marker)]
    output_part = combined_text[marker_idx + len(marker):]
    return {"input": input_part, "output": output_part}


def _generate_predictions(
    model: "GemmaModel",
    task: str,
    generation_pairs: List[Dict[str, Any]],
    max_length: int,
    batch_size: int = None
) -> List[str]:
    """Generate predictions in batches for faster processing."""
    
    results: List[str] = []
    
    if task == "timeseries":
        max_new_tokens = 4096
        default_batch_size = 1
    elif task == "cellfate":
        max_new_tokens = 8
        default_batch_size = 8
    else:
        max_new_tokens = 8
        default_batch_size = 8

    if batch_size is None:
        batch_size = default_batch_size
    
    total = len(generation_pairs)
    num_batches = (total + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, total)
        batch_pairs = generation_pairs[start_idx:end_idx]
        
        if batch_idx % 10 == 0 or batch_idx == num_batches - 1:
            print(f"  Generation progress: {end_idx}/{total} samples ({100*end_idx/total:.1f}%)")
        
        # Prepare batch inputs
        input_texts = [pair["input"] for pair in batch_pairs]
        enc = model.tokenizer(
            input_texts, 
            return_tensors="pt", 
            truncation=True, 
            max_length=max_length,
            padding=True,
            add_special_tokens=True  # Explicitly add special tokens
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        # Calculate actual input lengths (number of non-padding tokens)
        # This gives us the length of each input sequence before padding
        input_lengths = enc['attention_mask'].sum(dim=1)
        
        # Disable torch compile/dynamo for generation to avoid requires_grad_ errors
        # Use torch.inference_mode() which is stricter than no_grad()
        # Disable dynamo entirely for this call to prevent compilation issues
        with torch.inference_mode():
            # Temporarily disable dynamo compilation entirely
            original_dynamo_state = torch._dynamo.config.disable
            original_suppress_errors = torch._dynamo.config.suppress_errors
            torch._dynamo.config.disable = True
            torch._dynamo.config.suppress_errors = True
            try:
                outputs = model.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    top_p=None,
                    top_k=None,
                    pad_token_id=model.tokenizer.eos_token_id,
                    eos_token_id=model.tokenizer.eos_token_id,
                )
            finally:
                torch._dynamo.config.disable = original_dynamo_state
                torch._dynamo.config.suppress_errors = original_suppress_errors
        
        # Decode each sample in the batch
        for i, output in enumerate(outputs):
            input_len = input_lengths[i].item()
            
            # Safety check: ensure we don't go beyond output length
            if input_len >= len(output):
                generated_text = ""
            else:
                # Extract only the newly generated tokens
                generated_tokens = output[input_len:]
                
                # Decode the generated tokens
                generated_text = model.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
            # Clean up common artifacts: remove marker if model regenerates it
            # The model might regenerate "<start_of_turn>model\n" or just "model\n"
            generated_text = generated_text.strip()
            
            # Remove any leading marker text (model might regenerate the turn marker)
            markers_to_remove = [
                "<start_of_turn>model\n",
                "<start_of_turn>model",
                "model\n",
                "model",
            ]
            for marker in markers_to_remove:
                if generated_text.startswith(marker):
                    generated_text = generated_text[len(marker):].lstrip()
                    break
            
            # Remove any trailing marker text
            if generated_text.endswith("<end_of_turn>"):
                generated_text = generated_text[:-len("<end_of_turn>")].rstrip()
            
            # If the output still contains parts that look like input continuation
            # (e.g., gene values, numbers from input), extract only the actual prediction
            # This happens when the model continues from context instead of generating fresh tokens
            if task == "cellfate":
                # Strict whole-word parse; empty string if no known label (honest, no guessed class).
                found = parse_cellfate_label(generated_text)
                generated_text = found if found is not None else ""
                        
            elif task == "division_time":
                div_val = parse_division_time_int(generated_text)
                generated_text = str(div_val) if div_val is not None else ""
            
            # Final cleanup: remove any remaining whitespace
            results.append(generated_text.strip())
    
    print(f"  Generation complete: {total} samples processed")
    return results


def _set_random_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_instruct_path(split: str, task: str, seed: int) -> str:
    seed_path = f"data/instruct/{split}/{task}_seed{seed}_instruct.jsonl"
    if os.path.exists(seed_path):
        return seed_path
    legacy_path = f"data/instruct/{split}/{task}_instruct.jsonl"
    return legacy_path


# Fixed LoRA training max_length per task (quality vs speed / memory). Lower if you hit OOM.
TASK_MAX_LENGTH: Dict[str, int] = {
    "cellfate": 2048,
    "division_time": 4096,
    "timeseries": 6144,
}


def _fixed_max_length(task: str) -> int:
    return TASK_MAX_LENGTH.get(task, 4096)


def parse_division_time_int(text: str) -> Optional[int]:
    """First integer in [1, 100] in text (skips decimal fragments); else None."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    for match in re.finditer(r"\d+", s):
        num_str = match.group()
        start_idx = match.start()
        if start_idx > 0 and s[start_idx - 1] == ".":
            continue
        if start_idx + len(num_str) < len(s) and s[start_idx + len(num_str)] == ".":
            continue
        num_val = int(num_str)
        if 1 <= num_val <= 100:
            return num_val
    return None


def load_instruct_training_texts(task: str, seed: int) -> List[str]:
    path = _resolve_instruct_path("train", task, seed)
    combined_texts: List[str] = []
    with open(path, 'r') as f:
        for line in f:
            combined_texts.append(json.loads(line))               
    return combined_texts


def load_instruct_generation_pairs(task: str, seed: int)-> List[Dict[str, Any]]:
    path = _resolve_instruct_path("test", task, seed)
    pairs: List[Dict[str, Any]] = []
    with open(path, 'r') as f:
        for line in f:
            pair = json.loads(line)
            # Train texts include "<end_of_turn>" in the output, but prepared test pairs typically do not.
            # Append it here so the supervised loss targets match between train and val.
            out = str(pair.get("output", ""))
            if out and not out.endswith("<end_of_turn>"):
                pair["output"] = out + "<end_of_turn>"
            pairs.append(pair)
    return pairs


class GemmaModel:
    def __init__(self, model_path: str = None, task: str = "", adapter_path: str = None, seed: int = 42):
        """Initialize the LoRA-based Gemma model.
        
        Args:
            model_path: Path to base Gemma model
            task: Task name (timeseries, cellfate, division_time)
            adapter_path: Path to trained LoRA adapter (for evaluation/resume). If None, creates new adapter.
        """
        if model_path is None:
            _script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(_script_dir, "gemma3_4b")
        self.task = task
        self.seed = seed
        self.model_path = model_path
        
        # Set device for our model using the visible GPU (always 0 after CUDA_VISIBLE_DEVICES)
        self.device = torch.device("cuda:0")
        
        # After CUDA_VISIBLE_DEVICES is set, we always use GPU 0 (the visible GPU)
        try:
            torch.cuda.set_device(0)
        except Exception as e:
            print(f"WARNING: Could not set CUDA device to 0: {e}")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Using GPU {real_gpu_index}: {gpu_name}")
        print(f"GPU Memory: {gpu_memory:.1f} GB")
        print(f"CUDA version: {torch.version.cuda}")
        
        # Load model and tokenizer (local_files_only=True for local paths to avoid HFValidationError)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        # Keep the latest context + target when sequences exceed max_length.
        # With right truncation, the answer segment at the end can be dropped.
        self.tokenizer.truncation_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",  # Auto-detect available GPU
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
            local_files_only=True,  # For local paths to avoid HFValidationError
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Disable cache on all config levels BEFORE applying LoRA
        self.model.config.use_cache = False
        if hasattr(self.model.config, 'text_config') and hasattr(self.model.config.text_config, 'use_cache'):
            self.model.config.text_config.use_cache = False
        
        if adapter_path:
            # Load existing trained adapter (for evaluation or resume training)
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print(f"Loaded trained LoRA adapter from {adapter_path} for {task} task")
        else:
            # Create new LoRA adapter for fresh training
            if self.task == "timeseries":
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0.1,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
                )
            else:
                # Same configuration for cellfate and division_time
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=4,
                    lora_alpha=8,
                    lora_dropout=0.1,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
                )
            self.model = get_peft_model(self.model, lora_config)
            print(f"Created new LoRA adapter for {task} task")
        
        # Enable gradient checkpointing for memory efficiency
        if hasattr(self.model, 'enable_input_require_grads'):
            self.model.enable_input_require_grads()
        if hasattr(self.model, 'gradient_checkpointing_enable'):
            self.model.gradient_checkpointing_enable()

    @property
    def run_dir(self) -> str:
        return f"train/{self.task}/seed{self.seed}"


    def analyze_token_statistics(self, combined_texts):
        """Log token length stats; max_length is a fixed per-task constant (see TASK_MAX_LENGTH)."""
        print(f"\n=== Token Statistics for {self.task} (combined texts) ===")
        lengths = []
        for txt in combined_texts:
            tokens = self.tokenizer.encode(txt, add_special_tokens=False)
            lengths.append(len(tokens))
        max_length = _fixed_max_length(self.task)
        if lengths:
            min_len = min(lengths)
            max_len = max(lengths)
            mean_len = round(sum(lengths) / len(lengths), 1)
            truncated = sum(1 for ell in lengths if ell > max_length)
            trunc_pct = 100.0 * truncated / len(lengths)
            print(
                f"Sequence tokens - Min: {min_len}, Max: {max_len}, Mean: {mean_len}, Count: {len(lengths)}"
            )
            print(
                f"Using fixed max_length={max_length} (~{trunc_pct:.1f}% of train rows longer than this)"
            )
        else:
            min_len = max_len = mean_len = 0
            print("No training texts; using fixed max_length anyway.")
        token_stats = {
            "sequence_tokens": {
                "min": min_len,
                "max": max_len,
                "mean": mean_len,
                "count": len(lengths),
            },
            "recommended_max_length": max_length,
        }
        return max_length, token_stats


    def write_training_summary(self, log_history: List[Dict[str, Any]]):
        """Parse trainer log history and write training summary JSON after training completes."""
        print(f"\n{'='*60}")
        print(f"Writing training summary from logs...")
        print(f"{'='*60}")
        
        # Parse logs to extract epoch-level metrics
        epoch_summaries = []
        total_train_time = None
        
        # Group logs by epoch
        for log_entry in log_history:
            # Eval logs have eval_loss and eval_runtime
            if 'eval_loss' in log_entry:
                epoch_record = {
                    'epoch': log_entry.get('epoch'),
                    'eval_loss': log_entry.get('eval_loss'),
                    'eval_time': log_entry.get('eval_runtime')
                }
                
                # Find corresponding train_loss from previous logs (most recent before eval)
                for prev_log in reversed(log_history[:log_history.index(log_entry)]):
                    if 'loss' in prev_log:
                        epoch_record['train_loss'] = prev_log.get('loss')
                        break
                
                epoch_summaries.append(epoch_record)
            
            # Final training summary has train_runtime
            if 'train_runtime' in log_entry:
                total_train_time = log_entry.get('train_runtime')
        
        # Write summary JSON
        os.makedirs(self.run_dir, exist_ok=True)
        output = {
            'task': self.task,
            'seed': self.seed,
            'token_statistics': getattr(self, '_token_statistics', None),
            'total_train_time': total_train_time,
            'epochs': epoch_summaries,
        }
        
        summary_path = os.path.join(self.run_dir, "training_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"Training summary written to {summary_path}")
        print(f"{'='*60}\n")


    def save_predictions(
        self,
        train_texts: List[str],
        val_pairs: List[Dict],
        max_length: int,
        train_sample_size: int = 0
    ):
        """Generate and save predictions for train (optional) and test (all) sets.
        
        Args:
            train_texts: List of combined training texts
            val_pairs: List of test input/output pairs
            max_length: Maximum sequence length for tokenization
            train_sample_size: Number of training samples for predictions (default: 0, skipped)
        """
        print(f"\n{'='*60}")
        print(f"Generating predictions on best model...")
        print(f"{'='*60}")
        
        # Set model to eval mode and disable input_require_grads for inference
        # This fixes the torch.dynamo error with requires_grad_ during generation
        self.model.eval()
        if hasattr(self.model, 'disable_input_require_grads'):
            self.model.disable_input_require_grads()
        # Also try to remove the hook if it exists on the base model
        # The hook is registered on the embedding layer and tries to require gradients
        base_model = self.model.base_model if hasattr(self.model, 'base_model') else self.model
        if hasattr(base_model, 'get_input_embeddings'):
            embedding_layer = base_model.get_input_embeddings()
            # Remove hooks that require gradients - check both _forward_hooks and _forward_pre_hooks
            for hook_dict_name in ['_forward_hooks', '_forward_pre_hooks', '_backward_hooks']:
                if hasattr(embedding_layer, hook_dict_name):
                    hooks_dict = getattr(embedding_layer, hook_dict_name)
                    if hooks_dict:
                        hooks_to_remove = []
                        for hook_key, hook_fn in hooks_dict.items():
                            hook_str = str(hook_fn)
                            if 'make_inputs_require_grads' in hook_str or 'require_grad' in hook_str.lower():
                                hooks_to_remove.append(hook_key)
                        for hook_key in hooks_to_remove:
                            hooks_dict.pop(hook_key, None)
        
        # Clear GPU cache before generating
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        os.makedirs(self.run_dir, exist_ok=True)
        
        train_file = None
        if train_sample_size > 0:
            # Generate train predictions (sample of train_sample_size)
            train_pairs = [_combined_text_to_pair(ct) for ct in train_texts]
            sample_size = min(train_sample_size, len(train_pairs))
            random.seed(self.seed)
            train_sample = random.sample(train_pairs, sample_size)
            
            print(f"Generating train predictions ({sample_size} sampled from {len(train_pairs)} total)...")
            train_preds = _generate_predictions(
                self,
                self.task,
                train_sample,
                max_length
            )
            train_predictions = [
                {
                    "input": p["input"], 
                    "gold_output": p["output"].replace("<end_of_turn>", "").strip(), 
                    "pred_output": train_preds[i]
                } 
                for i, p in enumerate(train_sample)
            ]
            train_file = os.path.join(self.run_dir, "train_predictions_best.json")
            with open(train_file, 'w') as f:
                json.dump(train_predictions, f, indent=2)
            print(f"Saved train predictions to {train_file}")
            
            del train_preds
            del train_predictions
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        else:
            print("Skipping train predictions (train_sample_size=0).")
        
        # Generate test predictions (full test set)
        test_pairs = val_pairs
        print(f"Generating test predictions ({len(test_pairs)} samples, full test set)...")

        test_preds = _generate_predictions(
            self,
            self.task,
            test_pairs,
            max_length
        )
        test_predictions = [
            {
                "input": p["input"], 
                "gold_output": p["output"].replace("<end_of_turn>", "").strip(), 
                "pred_output": test_preds[i]
            } 
            for i, p in enumerate(test_pairs)
        ]
        test_file = os.path.join(self.run_dir, "test_predictions.json")
        with open(test_file, 'w') as f:
            json.dump(test_predictions, f, indent=2)
        print(f"Saved test predictions to {test_file}")
        print(f"{'='*60}\n")
        
        del test_preds
        del test_predictions
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        return train_file, test_file


    def build_dataset(self, max_length: int, combined_texts: List[str] = None, generation_pairs: List[Dict[str, Any]] = None):
        """Unified dataset builder for combined texts or prompt/target pairs.

        - combined_texts: list of already-concatenated examples with a prompt/output marker.
        - generation_pairs: list of dicts with keys 'input' and 'output'.
        """
        dataset = []

        if combined_texts is not None:
            for i, combined_text in enumerate(combined_texts):
                pair = _combined_text_to_pair(combined_text)
                prompt = str(pair.get("input", ""))
                target = str(pair.get("output", ""))

                # Tokenize without adding any extra special tokens to keep masking aligned.
                prompt_ids = self.tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
                label_ids = self.tokenizer(target, add_special_tokens=False, truncation=False)["input_ids"]

                if not isinstance(prompt_ids, list):
                    prompt_ids = list(prompt_ids)
                if not isinstance(label_ids, list):
                    label_ids = list(label_ids)

                all_ids = prompt_ids + label_ids
                if len(all_ids) > max_length:
                    # Left-drop so the end of the target is kept (matches truncation_side="left").
                    drop = len(all_ids) - max_length
                    kept_ids = all_ids[drop:]
                    new_prompt_len = max(0, len(prompt_ids) - drop)
                    kept_label_count = len(kept_ids) - new_prompt_len
                    labels = ([-100] * new_prompt_len) + label_ids[-kept_label_count:]
                else:
                    kept_ids = all_ids
                    labels = ([-100] * len(prompt_ids)) + label_ids

                pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                if len(kept_ids) < max_length:
                    pad_len = max_length - len(kept_ids)
                    kept_ids = kept_ids + ([pad_id] * pad_len)
                    labels = labels + ([-100] * pad_len)

                input_ids = torch.tensor(kept_ids)
                attention_mask = torch.tensor(
                    [1] * min(len(all_ids), max_length) + [0] * max(0, max_length - min(len(all_ids), max_length))
                )
                labels_tensor = torch.tensor(labels)

                dataset.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels_tensor
                })

        else:
            for i, pair in enumerate(generation_pairs):
                prompt = str(pair.get("input", ""))
                target = str(pair.get("output", ""))
                prompt_ids = self.tokenizer(prompt, add_special_tokens=False, truncation=False)["input_ids"]
                label_ids = self.tokenizer(target, add_special_tokens=False, truncation=False)["input_ids"]
                if not isinstance(prompt_ids, list):
                    prompt_ids = list(prompt_ids)
                if not isinstance(label_ids, list):
                    label_ids = list(label_ids)

                all_ids = prompt_ids + label_ids
                if len(all_ids) > max_length:
                    drop = len(all_ids) - max_length
                    kept_ids = all_ids[drop:]
                    new_prompt_len = max(0, len(prompt_ids) - drop)
                    kept_label_count = len(kept_ids) - new_prompt_len
                    labels = ([-100] * new_prompt_len) + label_ids[-kept_label_count:]
                else:
                    kept_ids = all_ids
                    labels = ([-100] * len(prompt_ids)) + label_ids

                # Right-pad to max_length for batching
                pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
                if len(kept_ids) < max_length:
                    pad_len = max_length - len(kept_ids)
                    kept_ids = kept_ids + ([pad_id] * pad_len)
                    labels = labels + ([-100] * pad_len)

                input_ids = torch.tensor(kept_ids)
                attention_mask = torch.tensor([1] * min(len(all_ids), max_length) + [0] * max(0, max_length - min(len(all_ids), max_length)))
                labels_tensor = torch.tensor(labels)

                dataset.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                    'labels': labels_tensor
                })

        return dataset


    def train_model_(self, 
                        train_texts: List[str],
                        val_pairs: List[Dict],
                        save_path: str = None):

        if save_path is None:
            save_path = os.path.join(self.run_dir, "model")

        _set_random_seed(self.seed)

        print(f"Starting LoRA training for {self.task} task (seed={self.seed})...")
        print(f"Training samples: {len(train_texts)}, Test pairs: {len(val_pairs)}")

        # Analyze token statistics first to determine optimal max_length
        print("Analyzing token statistics...")
        recommended_max_length, token_stats = self.analyze_token_statistics(train_texts)
        max_length = recommended_max_length
        token_lengths = [len(self.tokenizer.encode(txt, add_special_tokens=False)) for txt in train_texts]
        truncated_count = sum(1 for l in token_lengths if l > max_length)
        truncation_rate = (100.0 * truncated_count / len(token_lengths)) if token_lengths else 0.0
        
        # Store token stats for summary
        self._token_statistics = token_stats
        
        print(
            f"Using max_length: {max_length} for tokenization "
            f"(will truncate {truncated_count}/{len(token_lengths)} samples, {truncation_rate:.2f}%)"
        )
        
        # Create properly padded datasets with fixed lengths
        print("Creating padded datasets...")
        train_padded = self.build_dataset(max_length=max_length, combined_texts=train_texts)
        val_padded = self.build_dataset(max_length=max_length, generation_pairs=val_pairs)
        
        # Convert to HuggingFace datasets
        train_dataset = Dataset.from_list(train_padded)
        val_dataset = Dataset.from_list(val_padded)

        num_train_epochs = 3

        if self.task == "timeseries":
            per_device_train_batch_size = 2
            per_device_eval_batch_size = 2
            gradient_accumulation_steps = 1
        elif self.task == "division_time":
            per_device_train_batch_size = 2
            per_device_eval_batch_size = 1
            gradient_accumulation_steps = 1
        else:
            per_device_train_batch_size = 4
            per_device_eval_batch_size = 4
            gradient_accumulation_steps = 1
        
        print("Padded datasets created successfully!")
        
        training_args = TrainingArguments(
            output_dir=save_path,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            gradient_checkpointing=True,  # Enable gradient checkpointing to save memory
            learning_rate=5e-5,
            warmup_ratio=0,
            weight_decay=0,
            bf16=True,
            metric_for_best_model="eval_loss",
            eval_strategy="epoch",
            save_strategy="epoch",  # Save every epoch
            load_best_model_at_end=True,
            num_train_epochs=num_train_epochs,
            logging_strategy="steps",
            logging_steps=20,
            save_total_limit=num_train_epochs,
            dataloader_pin_memory=False,  # Reduce memory usage
            remove_unused_columns=False,   # Keep all columns
            dataloader_num_workers=0,     # Reduce memory usage
            seed=self.seed,
            data_seed=self.seed,
        )
        
        # Initialize trainer without compute_metrics to save memory
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )
        
        print(f"\n=== Training for {num_train_epochs} epochs ===")
        
        trainer.train()
        
        # Best model is already loaded due to load_best_model_at_end=True
        print(f"\n{'='*60}")
        print(f"Training complete! Best model automatically loaded by Trainer.")
        print(f"{'='*60}")
        
        # Write training summary from logs after training completes
        self.write_training_summary(trainer.state.log_history)
        
        # Save the best model (LoRA adapter directory)
        trainer.save_model()
        print(f"Best model (LoRA adapter) saved to {save_path}")
        
        # Generate predictions on best model
        train_file, test_file = self.save_predictions(
            train_texts,
            val_pairs,
            max_length
        )
        
        # Training complete - all results saved to JSON
        print("\nAll results saved to:")
        print(f"  - Summary: {os.path.join(self.run_dir, 'training_summary.json')}")
        print(f"  - Model: {save_path}")
        if train_file is not None:
            print(f"  - Train predictions (sample): {train_file}")
        else:
            print("  - Train predictions: skipped")
        print(f"  - Test predictions (all): {test_file}")
        

def load_timeseries_data(seed: int):
    """Load prebuilt timeseries instruct training texts."""
    return (
        load_instruct_training_texts("timeseries", seed),
        load_instruct_generation_pairs("timeseries", seed),
    )


def load_cellfate_data(seed: int):
    """Load prebuilt cellfate instruct training texts."""
    return (
        load_instruct_training_texts("cellfate", seed),
        load_instruct_generation_pairs("cellfate", seed),
    )


def load_division_time_data(seed: int):
    """Load prebuilt division_time instruct training texts."""
    return (
        load_instruct_training_texts("division_time", seed),
        load_instruct_generation_pairs("division_time", seed),
    )


def get_max_length_from_summary_or_recalculate(task: str, seed: int, train_texts: List[str]) -> int:
    """Get max_length from training summary, or recalculate if not available."""
    summary_path = f"train/{task}/seed{seed}/training_summary.json"
    if os.path.exists(summary_path):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            token_stats = summary.get("token_statistics", {})
            if token_stats and "recommended_max_length" in token_stats:
                max_length = token_stats["recommended_max_length"]
                print(f"Using max_length={max_length} from training summary")
                return max_length
        except Exception as e:
            print(f"Warning: Could not read training summary: {e}")
    
    ml = _fixed_max_length(task)
    print(f"Using fixed max_length={ml} for task={task} (no training summary or no recommended_max_length in it)")
    return ml


def generate_predictions_from_saved_model(
    task: str,
    seed: int
):
    """Load saved model and generate predictions without retraining."""
    print(f"=== Generating Predictions for {task} Task (seed={seed}, using saved model) ===")
    
    # Load data
    if task == "timeseries":
        train_texts, val_pairs = load_timeseries_data(seed)
    elif task == "cellfate":
        train_texts, val_pairs = load_cellfate_data(seed)
    elif task == "division_time":
        train_texts, val_pairs = load_division_time_data(seed)
    else:
        print(f"Error: Unknown task {task}")
        return
    
    if not train_texts or not val_pairs:
        print(f"Error: Could not load {task} data")
        return
    
    # Check if model exists
    adapter_path = f"train/{task}/seed{seed}/model"
    if not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        print(f"Error: Saved model not found at {adapter_path}")
        print("Please train the model first or check the path.")
        return
    
    # Load saved model
    print(f"Loading saved model from {adapter_path}...")
    model = GemmaModel(task=task, adapter_path=adapter_path, seed=seed)
    
    # Get max_length
    max_length = get_max_length_from_summary_or_recalculate(task, seed, train_texts)
    
    # Generate predictions
    print(f"Generating predictions with max_length={max_length}...")
    train_file, test_file = model.save_predictions(
        train_texts,
        val_pairs,
        max_length
    )
    
    print("\nPredictions generated successfully!")
    if train_file is not None:
        print(f"  - Train predictions (sample): {train_file}")
    else:
        print("  - Train predictions: skipped")
    print(f"  - Test predictions (all): {test_file}")
    
    # Clean up
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def train_timeseries_model(
    seed: int,
    force_retrain: bool = False
):
    """Train timeseries model with LoRA, or use saved model if exists.
    
    Args:
        force_retrain: If True, remove existing model and retrain from scratch.
    """
    task = "timeseries"
    adapter_path = f"train/{task}/seed{seed}/model"
    
    # Check if model already exists
    if os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        if force_retrain:
            print(f"=== Force retrain: Removing existing model for {task} ===")
            if os.path.exists(adapter_path):
                shutil.rmtree(adapter_path)
                print(f"Removed existing model directory: {adapter_path}")
        else:
            print(f"=== Found saved model for {task} seed {seed}, generating predictions ===")
            generate_predictions_from_saved_model(task, seed)
            return
    
    # Train new model
    print("=== Training Timeseries Model ===")
    
    train_texts, val_pairs = load_timeseries_data(seed)
    if not train_texts or not val_pairs:
        print("Error: Could not load timeseries data")
        return
    
    model = GemmaModel(task=task, seed=seed)
    model.train_model_(train_texts=train_texts, val_pairs=val_pairs)


def train_cellfate_model(
    seed: int,
    force_retrain: bool = False
):
    """Train cellfate model with LoRA, or use saved model if exists.
    
    Args:
        force_retrain: If True, remove existing model and retrain from scratch.
    """
    task = "cellfate"
    adapter_path = f"train/{task}/seed{seed}/model"
    
    # Check if model already exists
    if os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        if force_retrain:
            print(f"=== Force retrain: Removing existing model for {task} ===")
            if os.path.exists(adapter_path):
                shutil.rmtree(adapter_path)
                print(f"Removed existing model directory: {adapter_path}")
        else:
            print(f"=== Found saved model for {task} seed {seed}, generating predictions ===")
            generate_predictions_from_saved_model(task, seed)
            return
    
    # Train new model
    print("=== Training Cell Fate Model ===")
    
    train_texts, val_pairs = load_cellfate_data(seed)
    if not train_texts or not val_pairs:
        print("Error: Could not load cellfate data")
        return
    
    model = GemmaModel(task=task, seed=seed)
    model.train_model_(train_texts=train_texts, val_pairs=val_pairs)


def train_division_time_model(
    seed: int,
    force_retrain: bool = False
):
    """Train division_time model with LoRA, or use saved model if exists.
    
    Args:
        force_retrain: If True, remove existing model and retrain from scratch.
    """
    task = "division_time"
    adapter_path = f"train/{task}/seed{seed}/model"
    
    # Check if model already exists
    if os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        if force_retrain:
            print(f"=== Force retrain: Removing existing model for {task} ===")
            if os.path.exists(adapter_path):
                shutil.rmtree(adapter_path)
                print(f"Removed existing model directory: {adapter_path}")
        else:
            print(f"=== Found saved model for {task} seed {seed}, generating predictions ===")
            generate_predictions_from_saved_model(task, seed)
            return
    
    # Train new model
    print("=== Training Division Time Model ===")
    
    train_texts, val_pairs = load_division_time_data(seed)
    if not train_texts or not val_pairs:
        print("Error: Could not load division_time data")
        return
    
    model = GemmaModel(task=task, seed=seed)
    model.train_model_(train_texts=train_texts, val_pairs=val_pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Gemma model for cell development prediction')
    parser.add_argument('--gpu', type=str, default='0', help='GPU selector to use (index, GPU-UUID, or MIG-UUID)')
    parser.add_argument('--task', type=str, choices=['timeseries', 'cellfate', 'division_time', 'all'], default='all', help='Task to train (default: all). If model exists, will use saved model instead of training.')
    parser.add_argument('--force-retrain', action='store_true', help='Force retraining even if saved model exists')
    parser.add_argument('--seed_start', type=int, default=42, help='Starting seed for runs (default: 42)')
    parser.add_argument('--n_seeds', type=int, default=5, help='Number of sequential seeds to run (default: 5)')
    args = parser.parse_args()
    
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    print("Memory optimization enabled")
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    if args.task == "all":
        print("=== Processing All Models Across Seeds ===")
        print(f"Seeds: {seeds}")
        print("(Will use saved models if available, otherwise will train new ones)")

        for seed in seeds:
            print("\n" + "#"*60)
            print(f"Processing seed {seed}")
            print("#"*60)

            print("\n1. Processing Timeseries Model...")
            train_timeseries_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
            print("\n" + "="*50)

            print("\n2. Processing Cell Fate Model...")
            train_cellfate_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
            print("\n" + "="*50)

            print("\n3. Processing Division Time Model...")
            train_division_time_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
            print("\n" + "="*50)
        print("All models processing completed across all seeds!")
    elif args.task == "timeseries":
        for seed in seeds:
            train_timeseries_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
    elif args.task == "cellfate":
        for seed in seeds:
            train_cellfate_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
    elif args.task == "division_time":
        for seed in seeds:
            train_division_time_model(
                seed=seed,
                force_retrain=args.force_retrain
            )
    else:
        print("Invalid task. Use 'timeseries', 'cellfate', 'division_time', or 'all'") 
