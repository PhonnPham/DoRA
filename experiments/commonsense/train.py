"""Train a single DoRA or LoRA commonsense case, saving adapter-only weights."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from transformers import get_linear_schedule_with_warmup

from .adapters import attach_adapters, save_adapter
from .cases import CASES, INPUTS
from .data import CommonsenseData, training_batch
from .prepare_data import sha256
from .runtime import (
    DEFAULT_DATA, DEFAULT_RUNS, add_device_options, append_json, environment, load_model,
    positive_int, resolve_device, write_json,
)


def batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def model_batch(tokenizer, rows, config, device):
    batch = training_batch(tokenizer, rows, config["max_length"], train_on_inputs=config["train_on_inputs"],
                           preserve_answer=config.get("preserve_answer", False))
    tokens = sum(sum(label != -100 for label in seq[1:]) for seq in batch["labels"])
    return {key: torch.tensor(value, device=device) for key, value in batch.items()}, tokens


def autocast(config, device):
    if device.type == "cuda" and config["dtype"] in ("float16", "bfloat16"):
        return torch.autocast("cuda", dtype=getattr(torch, config["dtype"]))
    return nullcontext()


@torch.no_grad()
def dev_loss(model, tokenizer, dev, config, device):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    for chunk in batches(dev, config["micro_batch_size"]):
        batch, tokens = model_batch(tokenizer, chunk, config, device)
        with autocast(config, device):
            loss = model(**batch, use_cache=False).loss
        loss_sum += loss.item() * tokens
        token_count += tokens
    return loss_sum / token_count


def resolved_config(args):
    config = CASES[args.case].copy()
    changes = ("dtype", "micro_batch_size", "effective_batch_size", "train_limit", "dev_limit",
               "max_steps", "max_length", "warmup_steps", "learning_rate", "fp16_init_scale")
    for key in (*changes, "seed"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if config["effective_batch_size"] % config["micro_batch_size"]:
        raise ValueError("Effective batch size must be divisible by the micro-batch size")
    if config["max_length"] < 2:
        raise ValueError("max_length must be at least two tokens")
    if config["scope"] != "pilot" and any(
        config.get(key) != CASES[args.case].get(key) for key in changes
    ):
        config["scope"] = "adjusted"
    return config


def train(args):
    config = resolved_config(args)
    device = resolve_device(args.device)
    if device.type == "cpu" and config["dtype"] != "float32":
        raise ValueError("Use --dtype float32 for CPU runs")
    if args.device == "auto" and device.type == "cpu" and config["scope"] != "pilot":
        raise ValueError("Select --device cpu explicitly for a full-size CPU run or use CUDA")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.model_path and config["scope"] != "pilot":
        config["scope"] = "adjusted"
    train_rows, dev_rows = CommonsenseData(args.data_dir).training(
        config.get("train_limit"), config.get("dev_limit")
    )
    run_dir = args.run_dir or DEFAULT_RUNS / config["id"]
    run_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(config["seed"])

    metadata = {
        "config": config, "environment": environment(device), "status": "loading",
        "dataset_revision": INPUTS["dataset"]["revision"],
        "split_sha256": sha256(args.data_dir / "splits.json"),
        "train_rows": len(train_rows), "dev_rows": len(dev_rows),
        "base_source": str(args.model_path.resolve()) if args.model_path else config["model_spec"]["repo_id"],
    }
    if args.model_path:
        checkpoint = args.model_path / config["model_spec"]["weight_file"]
        if checkpoint.is_file():
            local_hash = sha256(checkpoint)
            expected = config["model_spec"].get("weight_sha256")
            if expected and local_hash != expected:
                raise ValueError("Local weight does not match the pinned checkpoint")
            metadata["local_weight_sha256"] = local_hash
    write_json(run_dir / "run.json", metadata)
    model, tokenizer = load_model(config, device, args.model_path)
    adapters = attach_adapters(model, config)
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    metadata.update(
        status="training",
        trainable_parameters=sum(p.numel() for p in parameters),
        trainable_by_module={name: sum(p.numel() for p in layer.parameters() if p.requires_grad)
                             for name, layer in adapters.items()},
        total_parameters=sum(p.numel() for p in model.parameters()),
    )
    write_json(run_dir / "run.json", metadata)

    effective = config["effective_batch_size"]
    total_steps = config["epochs"] * math.ceil(len(train_rows) / effective)
    total_steps = min(total_steps, config.get("max_steps", total_steps))
    warmup = min(config["warmup_steps"], max(0, total_steps - 1))
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_steps)
    fp16 = device.type == "cuda" and config["dtype"] == "float16"
    scaler = torch.cuda.amp.GradScaler(init_scale=config.get("fp16_init_scale", 65536)) if fp16 else None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    checkpoint_dir = run_dir / "checkpoints"
    best_loss, best_step = math.inf, None
    step = 0
    for epoch in range(config["epochs"]):
        order = list(range(len(train_rows)))
        random.Random(config["seed"] + epoch).shuffle(order)
        for indices in batches(order, effective):
            if step >= total_steps:
                break
            model.train()
            batch_rows = [train_rows[index] for index in indices]
            micro_batches = [model_batch(tokenizer, part, config, device)
                             for part in batches(batch_rows, config["micro_batch_size"])]
            tokens = sum(count for _, count in micro_batches)
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for batch, count in micro_batches:
                with autocast(config, device):
                    loss = model(**batch, use_cache=False).loss
                value = loss.detach().item()
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite loss at step {step + 1}")
                weighted = loss * (count / tokens)
                (scaler.scale(weighted) if scaler else weighted).backward()
                step_loss += value * count / tokens

            lr = optimizer.param_groups[0]["lr"]
            if scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=not fp16)
            if scaler:
                previous = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                applied = scaler.get_scale() >= previous
            else:
                optimizer.step()
                applied = True
            if applied:
                scheduler.step()
            step += 1
            metrics = {"step": step, "epoch": epoch + 1, "train_loss": step_loss,
                       "examples": len(indices), "lr": lr, "optimizer_applied": applied}
            if step % config["eval_steps"] == 0 or (step == total_steps and best_step is None):
                value = dev_loss(model, tokenizer, dev_rows, config, device)
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite dev loss at step {step}")
                metrics["dev_loss"] = value
                if value < best_loss:
                    best_loss, best_step = value, step
                    save_adapter(model, checkpoint_dir / "best.safetensors")
            if step % config["save_steps"] == 0 or step == total_steps:
                save_adapter(model, checkpoint_dir / "last.safetensors")
            append_json(run_dir / "train.jsonl", metrics)
            if step == 1 or step % 10 == 0 or "dev_loss" in metrics or step == total_steps:
                print(json.dumps(metrics), flush=True)
        if step >= total_steps:
            break

    elapsed = perf_counter() - started
    metadata.update(
        status="trained", optimizer_step_attempts=step, warmup_steps_used=warmup,
        best_dev_loss=best_loss, best_step=best_step, training_seconds=elapsed,
        seconds_per_step=elapsed / step,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        best_adapter="checkpoints/best.safetensors", last_adapter="checkpoints/last.safetensors",
    )
    write_json(run_dir / "run.json", metadata)
    print(f"Best adapter at step {best_step}: {run_dir / metadata['best_adapter']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    for key in ("micro-batch-size", "effective-batch-size", "train-limit", "dev-limit",
                "max-steps", "max-length"):
        parser.add_argument("--" + key, type=positive_int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--fp16-init-scale", type=positive_int)
    parser.add_argument("--seed", type=int)
    add_device_options(parser)
    args = parser.parse_args()
    if args.warmup_steps is not None and args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if args.learning_rate is not None and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be finite and positive")
    train(args)


if __name__ == "__main__":
    main()
