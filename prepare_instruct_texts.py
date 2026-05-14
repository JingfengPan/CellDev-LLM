#!/usr/bin/env python3
"""
Purpose:
    Transform canonical JSONL splits under ``data/datasets`` into instruction/chat formatted counterparts consumed by Gemma fine-tuning scripts.

Input:
    - CLI ``--task`` ``timeseries`` | ``cellfate`` | ``division_time`` | ``all``; ``--splits`` subset of ``train`` ``test``;
      ``--src-root`` default ``data/datasets``; ``--dst-root`` default ``data/instruct``; ``--dataset-suffix`` default ``allgenes``;
      ``--seed_start`` / ``--n_seeds``.

Output:
    - Mirrored instruct JSONL files under ``dst-root`` preserving naming conventions ``{task}_*_seed{N}.jsonl``.
"""

import os
import json
import argparse
from typing import Dict, List

def _timeseries_task_text(input_window_size: int = 5, output_window_size: int = 5) -> str:
    return (
        f"Given the previous {input_window_size} timepoints, predict the next {output_window_size} timepoints. "
        "Format: Time_<t+1>: volume=X, surface_area=X, age=X, gene_...=X, ... | "
        "Time_<t+2>: ... | Time_<t+3>: ... | Time_<t+4>: ... | Time_<t+5>: ... "
        "Order: volume, surface_area, age, then nonzero genes only. "
        "Use all available gene_* features present in the input context. "
        "Output only the timepoints, no extra text."
    )


def _cellfate_task_text() -> str:
    return (
        "Given the previous 5 timepoints, predict cell fate. "
        "Output one label: Death, Germline, Intestine, Muscle, Neuron, Pharynx, Skin. "
        "Output only the label."
    )


def _division_time_task_text() -> str:
    return (
        "Given the previous 5 timepoints, predict the next relative division time. "
        "The value should be a positive integer between 1 and 100. "
        "Output a single integer only."
    )


def build_prompt_input(task: str, input_text: str) -> str:
    if task == "timeseries":
        task_text = _timeseries_task_text(input_window_size=5, output_window_size=5)
        return (
            f"<start_of_turn>user\n{task_text}\n{input_text}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    if task == "cellfate":
        task_text = _cellfate_task_text()
        return (
            f"<start_of_turn>user\n{task_text}\n{input_text}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    if task == "division_time":
        task_text = _division_time_task_text()
        return (
            f"<start_of_turn>user\n{task_text}\n{input_text}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    raise ValueError(f"Unsupported task for prompt building: {task}")


def build_training_text(task: str, input_text: str, output_text: str) -> str:
    prompt_input = build_prompt_input(task, input_text)
    return f"{prompt_input}{output_text}<end_of_turn>"


def _read_jsonl(path: str) -> List[Dict]:
    data: List[Dict] = []
    if not os.path.exists(path):
        return data
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def _out_path(root: str, split: str, task: str, seed: int) -> str:
    out_path = os.path.join(root, split, f"{task}_seed{seed}_instruct.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    return out_path


def convert_split(task: str, split: str, src_root: str, dst_root: str, seed: int, dataset_suffix: str) -> None:
    src_file = os.path.join(src_root, split, f"{task}_{dataset_suffix}_{split}_seed{seed}.jsonl")
    data = _read_jsonl(src_file)
    if not data:
        print(f"No data for {task}/{split} at {src_file}")
        return

    out_path = _out_path(dst_root, split, task, seed)

    if split == "test":
        with open(out_path, "w") as f:
            for ex in data:
                input_text = str(ex.get("input", ""))
                output_text = str(ex.get("output", ""))
                prompt = build_prompt_input(task, input_text)
                json.dump({"input": prompt, "output": output_text}, f)
                f.write("\n")
        print(f"Wrote test generation pairs (jsonl) to {out_path}")
    elif split == "train":
        with open(out_path, "w") as f:
            for ex in data:
                input_text = str(ex.get("input", ""))
                output_text = str(ex.get("output", ""))
                train_text = build_training_text(task, input_text, output_text)
                f.write(json.dumps(train_text) + "\n")
        print(f"Wrote training texts (jsonl strings) to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare instruction-formatted texts for generation and training")
    parser.add_argument("--task", choices=["timeseries", "cellfate", "division_time", "all"], default="all")
    parser.add_argument("--splits", nargs="*", default=["train", "test"], help="Which splits to convert")
    parser.add_argument("--src-root", default="data/datasets", help="Source root directory of original jsonl datasets")
    parser.add_argument("--dst-root", default="data/instruct", help="Destination root directory to write instruct jsonl")
    parser.add_argument("--dataset-suffix", default="allgenes", help="Dataset filename suffix between task and split")
    parser.add_argument("--seed_start", type=int, default=42, help="First seed to convert")
    parser.add_argument("--n_seeds", type=int, default=5, help="Number of sequential seeds to convert")
    args = parser.parse_args()

    tasks = [args.task] if args.task != "all" else ["timeseries", "cellfate", "division_time"]
    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    for t in tasks:
        for seed in seeds:
            for split in args.splits:
                convert_split(t, split, args.src_root, args.dst_root, seed, args.dataset_suffix)


if __name__ == "__main__":
    main()
