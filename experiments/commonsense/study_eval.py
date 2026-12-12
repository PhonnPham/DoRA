"""Evaluate the four pinned benchmarks with chunk-level checkpoints."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from peft import PeftConfig, PeftModel
from transformers import GenerationConfig

from .cases import INPUTS
from .data import CommonsenseData, answer_from_response, instruction_prompt
from .prepare_data import sha256
from .runtime import positive_int, write_json
from .study import CONFIG, DEFAULT_DATA, DEFAULT_STUDY, EXPERIMENTS, MODELS, OFFICIAL_RANKS, TASKS, locked_run, model_spec
from .study_model import load_base, load_official_adapter, logical_parameter_counts, memory_peaks, official_files, record_environment, reset_memory_tracking
from .study_verified_base import base_distribution


@torch.inference_mode()
def predict_batch(model, tokenizer, instructions, protocol):
    prompts = [instruction_prompt({"instruction": instruction, "input": ""}) for instruction in instructions]
    device = model.get_input_embeddings().weight.device
    inputs = tokenizer(prompts, padding=True, return_tensors="pt", return_token_type_ids=False).to(device)
    defaults = model.generation_config
    decoding = GenerationConfig(num_beams=protocol["beams"], do_sample=False,
                                bos_token_id=defaults.bos_token_id, eos_token_id=defaults.eos_token_id,
                                pad_token_id=tokenizer.pad_token_id)
    generated = model.generate(**inputs, generation_config=decoding, max_new_tokens=protocol["max_new_tokens"])
    decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return [response.split("### Response:")[-1].strip() for response in decoded]


def adapter_source(args):
    if args.experiment == "reproduction":
        return official_files(args.model, args.official_dir, rank=args.rank or 16)
    training = args.training_run
    result = json.loads((training / "training.json").read_bytes())
    if (result["experiment"], result["model"], result["status"], result["scope"]) != (
        "self_training", args.model, "complete", "full"
    ):
        raise ValueError("Evaluation requires a completed, independent QDoRA 5K run")
    adapter = training / "adapter"
    weights = sha256(adapter / "adapter_model.safetensors")
    config_hash = sha256(adapter / "adapter_config.json")
    if weights != result["adapter_sha256"] or config_hash != result["adapter_config_sha256"]:
        raise ValueError("The QDoRA adapter differs from the validated training output")
    config = PeftConfig.from_pretrained(adapter)
    if not config.use_dora or config.r != CONFIG["training"]["rank"]:
        raise ValueError("The self-trained adapter must use DoRA at the study rank")
    return adapter, {"weights_sha256": weights, "config_sha256": config_hash, "config": json.loads(
                     (adapter / "adapter_config.json").read_bytes()), "training": result}


def read_chunks(directory, items, chunk_size, task):
    past = []
    for number, file in enumerate(sorted(directory.glob("*.json"))):
        chunk = json.loads(file.read_bytes())
        rows = chunk["rows"]
        expected = items[len(past) * chunk_size:(len(past) + 1) * chunk_size]
        if (file.name != f"{number:06}.json" or not expected or not isfinite(chunk["seconds"]) or chunk["seconds"] < 0
                or [(row["id"], row["gold"]) for row in rows] != [(key, row["answer"]) for key, row in expected]):
            raise ValueError(f"Saved evaluation chunks differ from the selected samples: {file}")
        for row in rows:
            prediction = answer_from_response(task, row["response"])
            if prediction != row["prediction"] or row["correct"] != (prediction == row["gold"]):
                raise ValueError(f"Saved prediction differs from the evaluator: {row['id']}")
        past.append(chunk)
    return past


def summarize_task(chunks, expected):
    rows = [row for chunk in chunks for row in chunk["rows"]]
    times = [chunk["seconds"] / len(chunk["rows"]) for chunk in chunks]
    correct = sum(row["correct"] for row in rows)
    count = len(rows)
    return {"count": count, "expected": expected, "correct": correct,
            "invalid": sum(row["prediction"] is None for row in rows),
            "accuracy_pct": 100 * correct / count if count else None,
            "seconds": sum(chunk["seconds"] for chunk in chunks),
            "eta_seconds": (expected - count) * median(times) if times else None}


def export_predictions(output, task, chunks):
    directory = output / "predictions"
    directory.mkdir(exist_ok=True)
    temporary = directory / f"{task}.partial"
    with temporary.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            for row in chunk["rows"]:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(directory / f"{task}.jsonl")


def execute(args, output):
    started = perf_counter()
    path, source = adapter_source(args)
    protocol = {**CONFIG["evaluation"], "batch_size": args.batch_size, "limit_per_task": args.smoke,
                "seed": 42, "decode": "generation"}
    spec = model_spec(args.model)
    dataset = CommonsenseData(args.data_dir)
    identity = {"experiment": args.experiment, "model": args.model, "base": spec, "base_distribution": base_distribution(args.model),
                "adapter_sha256": source["weights_sha256"], "adapter_config_sha256": source["config_sha256"],
                "dataset_revision": dataset.spec["revision"], "split_sha256": sha256(args.data_dir / "splits.json"),
                "protocol": protocol, "precision": args.precision, "placement": args.placement, "chunk_size": args.chunk_size,
                "upstream_evaluator_revision": INPUTS["reference_code_revision"]}
    if args.training_run and (source["training"]["split_sha256"], source["training"]["base"]) != (identity["split_sha256"], spec):
        raise ValueError("Evaluation must use the base revision and split recorded by QDoRA training")
    config_path = output / "run_config.json"
    previous = json.loads(config_path.read_bytes()) if config_path.exists() else None
    if previous is not None and previous != identity:
        raise ValueError("Evaluation resume requires the same model, adapter, split, and protocol")
    write_json(config_path, identity)

    record = {**identity, "scope": "smoke" if args.smoke else "full", "adapter": source,
              "status": "partial", "tasks": {}, "avg4": None}
    items = dict(dataset.evaluation("test", TASKS, args.smoke, 42))
    saved = {task: read_chunks(output / "chunks" / task, items[task], args.chunk_size, task) for task in TASKS}
    remaining = [task for task in args.tasks if sum(len(c["rows"]) for c in saved[task]) < len(items[task])]
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        old = json.loads(metrics_path.read_bytes())
        for field in ("environment", "peak_vram", "adapter_params", "total_params", "rank", "merged", "adapter_bytes"):
            if field in old:
                record[field] = old[field]

    def save_metrics():
        record["tasks"] = {task: summarize_task(saved[task], len(items[task])) for task in TASKS}
        if all(metrics["count"] == metrics["expected"] for metrics in record["tasks"].values()):
            record["status"] = "complete"
            record["avg4"] = mean(metrics["accuracy_pct"] for metrics in record["tasks"].values())
        record["evaluation_seconds"] = sum(metric["seconds"] for metric in record["tasks"].values())
        write_json(metrics_path, record)

    save_metrics()
    for task, chunks in saved.items():
        if record["tasks"][task]["count"] == len(items[task]):
            export_predictions(output, task, chunks)
    if remaining:
        env = record_environment(output)
        previous_environment = record.get("environment")
        if previous_environment and any(env[field] != previous_environment[field] for field in ("commit", "packages", "gpus")):
            raise ValueError("Evaluation resume requires the same source, dependencies and GPU placement")
        base, tokenizer = load_base(args.model, args.precision, args.placement)
        if args.experiment == "reproduction":
            model = load_official_adapter(base, path, source)
        else:
            model = PeftModel.from_pretrained(base, path, is_trainable=False)
        adapter_count, total_count = logical_parameter_counts(model)
        record.update(environment=env, adapter_params=adapter_count, total_params=total_count,
                      rank=model.peft_config["default"].r, merged=args.precision == "fp16",
                      adapter_bytes=(path if path.is_file() else path / "adapter_model.safetensors").stat().st_size)
        save_metrics()
        reset_memory_tracking()
        model.eval()
        if record["merged"]:
            model = model.merge_and_unload(safe_merge=True).eval()
        for task in remaining:
            directory = output / "chunks" / task
            directory.mkdir(parents=True, exist_ok=True)
            for offset in range(len(saved[task]) * args.chunk_size, len(items[task]), args.chunk_size):
                chunk = items[task][offset:offset + args.chunk_size]
                past = saved[task]
                estimated = past[-1]["seconds"] if past else 0
                if args.budget_seconds and perf_counter() - started + estimated >= args.budget_seconds:
                    print(f"Time budget reached before {task} offset {offset}. Progress saved.", flush=True)
                    return
                beginning = perf_counter()
                rows = []
                for index in range(0, len(chunk), args.batch_size):
                    batch = chunk[index:index + args.batch_size]
                    responses = predict_batch(model, tokenizer, [item["instruction"] for _, item in batch], protocol)
                    for (sample_id, item), response in zip(batch, responses, strict=True):
                        answer = answer_from_response(task, response)
                        rows.append({"id": sample_id, "gold": item["answer"], "response": response,
                                     "prediction": answer, "correct": answer == item["answer"]})
                payload = {"seconds": perf_counter() - beginning, "rows": rows}
                write_json(directory / f"{len(past):06}.json", payload)
                past.append(payload)
                peaks = memory_peaks()
                for device, values in record.get("peak_vram", {}).items():
                    key = int(device)
                    if key in peaks:
                        peaks[key] = {field: max(values[field], value) for field, value in peaks[key].items()}
                record["peak_vram"] = peaks
                save_metrics()
                count = record["tasks"][task]["count"]
                if count % (8 * args.chunk_size) == 0:
                    print(f"{task}: {count}/{len(items[task])}, "
                          f"ETA {record['tasks'][task]['eta_seconds'] / 60:.1f} min", flush=True)
            export_predictions(output, task, saved[task])
            print(task, record["tasks"][task], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--official-dir", type=Path)
    parser.add_argument("--rank", type=int, choices=OFFICIAL_RANKS, help="Rank of the released DoRA adapter")
    parser.add_argument("--training-run", type=Path)
    parser.add_argument("--precision", choices=("fp16", "nf4"))
    parser.add_argument("--placement", choices=("single", "balanced"), default="single")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--chunk-size", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=CONFIG["evaluation"]["batch_size"])
    parser.add_argument("--smoke", type=int, choices=range(20, 51), metavar="20..50")
    parser.add_argument("--budget-seconds", type=positive_int)
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Provide each evaluation task once")
    if (args.experiment == "self_training") != bool(args.training_run) or (args.training_run and args.official_dir):
        parser.error("Provide --training-run only for self_training and --official-dir only for reproduction")
    if args.rank is not None and args.experiment != "reproduction":
        parser.error("--rank selects a released adapter for reproduction")
    args.precision = args.precision or ("nf4" if args.training_run else "fp16")
    suffix = "smoke" if args.smoke else "test"
    experiment_folder = "reproduction_r32" if args.rank == 32 else args.experiment
    output = args.output or DEFAULT_STUDY / experiment_folder / args.model / suffix
    with locked_run(output):
        execute(args, output)


if __name__ == "__main__":
    main()
