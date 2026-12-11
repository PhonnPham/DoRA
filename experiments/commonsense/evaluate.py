"""Evaluate a trained adapter and retain generated responses and accuracy."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from .adapters import attach_adapters, load_adapter, merge_adapters
from .cases import TASKS
from .data import CommonsenseData, answer_from_response, instruction_prompt
from .prepare_data import sha256
from .runtime import (
    DEFAULT_DATA, add_device_options, append_json, environment, load_model, positive_int,
    resolve_device, write_json,
)
from .train import batches


@torch.inference_mode()
def generate(model, tokenizer, prompts, device, beams, max_new_tokens):
    encoded = tokenizer(prompts, padding=True, return_tensors="pt", return_token_type_ids=False)
    encoded = encoded.to(device)
    width = encoded["input_ids"].shape[1]
    result = model.generate(**encoded, max_new_tokens=max_new_tokens, num_beams=beams,
                            do_sample=False, pad_token_id=tokenizer.pad_token_id)
    responses = tokenizer.batch_decode(result[:, width:], skip_special_tokens=True)
    return [response.split("### Response:")[-1].strip() for response in responses]


def evaluate(args):
    record = json.loads((args.run_dir / "run.json").read_bytes())
    if record["status"] != "trained":
        raise ValueError("The run has not finished training")
    if sha256(args.data_dir / "splits.json") != record["split_sha256"]:
        raise ValueError("Evaluation input split differs from the training run")
    if args.split == "dev" and args.tasks:
        raise ValueError("The dev split uses the mixed parser and does not take --tasks")

    config = record["config"]
    device = resolve_device(args.device)
    if device.type == "cpu" and config["dtype"] != "float32":
        raise ValueError("Evaluate this checkpoint on CUDA or create a float32 run")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model_path:
        local = args.model_path
    else:
        source = Path(record["base_source"])
        local = source if source.is_absolute() and source.is_dir() else None
    if local and record.get("local_weight_sha256"):
        if sha256(local / config["model_spec"]["weight_file"]) != record["local_weight_sha256"]:
            raise ValueError("Local base checkpoint does not match the training run")

    model, tokenizer = load_model(config, device, local)
    adapters = attach_adapters(model, config)
    checkpoint = args.run_dir / record["best_adapter"]
    load_adapter(model, checkpoint)
    model.eval()
    deltas = merge_adapters(model, adapters, measure=args.measure_weights)
    output = args.output or args.run_dir / args.split
    output.mkdir(parents=True, exist_ok=False)
    if args.measure_weights:
        write_json(output / "weight_deltas.json", deltas)

    evaluation = {
        "status": "evaluating", "case": config["id"], "scope": config["scope"],
        "config": config, "environment": environment(device), "split": args.split,
        "dataset_revision": record["dataset_revision"], "split_sha256": record["split_sha256"],
        "checkpoint": record["best_adapter"], "checkpoint_sha256": sha256(checkpoint),
        "trainable_parameters": record["trainable_parameters"],
        "total_parameters": record["total_parameters"],
        "best_dev_loss": record["best_dev_loss"],
        "training_seconds": record["training_seconds"],
        "peak_cuda_allocated_bytes": record["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": record["peak_cuda_reserved_bytes"],
        "protocol": {"beams": args.beams, "max_new_tokens": args.max_new_tokens,
                     "batch_size": args.batch_size, "limit_per_task": args.limit, "subset_seed": args.seed},
        "tasks": {},
    }
    write_json(output / "evaluation.json", evaluation)
    started = perf_counter()
    data = CommonsenseData(args.data_dir)
    for task, rows in data.evaluation(args.split, args.tasks, args.limit, args.seed):
        correct = invalid = 0
        began = perf_counter()
        predictions = output / f"{task}.jsonl"
        for part in batches(rows, args.batch_size):
            prompts = [instruction_prompt(row) for _, row in part]
            responses = generate(model, tokenizer, prompts, device, args.beams, args.max_new_tokens)
            for (example_id, row), response in zip(part, responses, strict=True):
                prediction = answer_from_response(task, response)
                match = prediction == row["answer"]
                invalid += prediction is None
                correct += match
                append_json(predictions, {"id": example_id, "gold": row["answer"], "response": response,
                                          "prediction": prediction, "correct": match})

        summary = {"correct": correct, "invalid": invalid, "count": len(rows),
                   "accuracy": correct / len(rows), "seconds": perf_counter() - began}
        evaluation["tasks"][task] = summary
        write_json(output / "evaluation.json", evaluation)
        print(f"{task}: {correct}/{len(rows)}, invalid={invalid}", flush=True)

    task_reports = evaluation["tasks"]
    elapsed = perf_counter() - started
    evaluation.update(
        status="complete", macro_accuracy=mean(task["accuracy"] for task in task_reports.values()),
        evaluation_seconds=elapsed,
        seconds_per_example=elapsed / sum(task["count"] for task in task_reports.values()),
    )
    write_json(output / "evaluation.json", evaluation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--limit", type=positive_int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beams", type=positive_int, default=4)
    parser.add_argument("--max-new-tokens", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--measure-weights", action="store_true")
    add_device_options(parser)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
