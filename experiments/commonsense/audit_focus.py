"""Audit the earlier 320-example run with the pinned LLaMA-7B tokenizer."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import LlamaTokenizer

from .cases import INPUTS
from .data import CommonsenseData, instruction_prompt
from .kaggle_bundle import FOCUSED_TASKS
from .paired_report import read_lines
from .prepare_data import REPO_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "runs/commonsense/data")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spec = INPUTS["models"]["llama-7b"]
    options = {} if args.tokenizer_path else {"revision": spec["revision"], "token": False}
    tokenizer = LlamaTokenizer.from_pretrained(args.tokenizer_path or spec["repo_id"], **options)
    dataset = CommonsenseData(args.data_dir)
    train, _ = dataset.training(320)
    total = labels = over = absent = 0
    for row in train:
        tokens = tokenizer(instruction_prompt(row, training=True))["input_ids"]
        prefix = tokenizer(instruction_prompt({**row, "output": ""}, training=True))["input_ids"]
        matching = 0
        for given, actual in zip(prefix, tokens):
            if given != actual:
                break
            matching += 1
        ids = tokens[:256]
        eos = len(ids) < 256 and ids[-1] != tokenizer.eos_token_id
        total += len(ids) - 1 + eos
        labels += max(0, len(ids) - max(matching, 1)) + (eos and matching < len(ids))
        over += len(tokens) > 256
        absent += matching >= len(ids)

    previous = REPO_ROOT / "experiments/commonsense/results/paired/predictions.jsonl"
    arc_e = [row for row in read_lines(previous)
             if row["case"] == "table15-llama-7b-dora-r16" and row["task"] == "arc_e"]
    counts = {task: sum(bool(row["input"]) for _, row in rows)
              for task, rows in dataset.evaluation("test", FOCUSED_TASKS, None, 42)}
    focus_train, focus_dev = dataset.training(896, 120)

    def prompt_key(row):
        return " ".join(f"{row['instruction']} {row['input']}".lower().split())

    keys = {prompt_key(row) for row in focus_train + focus_dev}
    overlaps = {task: sum(prompt_key(row) in keys for _, row in rows)
                for task, rows in dataset.evaluation("test", FOCUSED_TASKS, 40, 42)}
    audit = {
        "previous_train_rows": len(train), "previous_supervised_tokens": total,
        "previous_answer_tokens": labels, "previous_over_cutoff": over, "previous_without_answer": absent,
        "test_rows_with_input": counts,
        "focus_test_overlaps_with_train_or_dev": overlaps,
        "old_rank16_arc_e_predicted": dict(Counter(row["prediction"] for row in arc_e)),
        "old_rank16_arc_e_gold": dict(Counter(row["gold"] for row in arc_e)),
    }
    args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
