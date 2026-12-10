"""Train LoRA, DoRA, VeRA, or DVoRA on cleaned Alpaca with Drive checkpoint resume."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import (  # noqa: E402
    RunTimer,
    atomic_write_json,
    collect_gpu_stats,
    find_latest_checkpoint,
    prune_old_checkpoints,
    resolve_run_dir,
)
from dvora_mtbench.dvora_adapter import (  # noqa: E402
    SUPPORTED_METHODS,
    extract_adapter_state_dict,
    inject_adapters,
    load_adapter_state_dict,
)

PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def format_alpaca_example(example: dict, tokenizer, max_length: int) -> dict[str, list[int]]:
    if example.get("input", "").strip():
        prompt = PROMPT_WITH_INPUT.format(instruction=example["instruction"], input=example["input"])
    else:
        prompt = PROMPT_NO_INPUT.format(instruction=example["instruction"])
    answer = example["output"] + (tokenizer.eos_token or "")
    prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    full_ids = tokenizer(prompt + answer, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "labels": labels}


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append([1] * len(item["input_ids"]) + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def save_training_checkpoint(
    ckpt_root: Path,
    step: int,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    running_loss: float,
    keep_last: int,
) -> Path:
    ckpt_dir = ckpt_root / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = ckpt_dir / "training_state.pt.tmp"
    final_file = ckpt_dir / "training_state.pt"
    payload = {
        "step": step,
        "epoch": epoch,
        "running_loss": running_loss,
        "adapter_state": extract_adapter_state_dict(model),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(payload, tmp_file)
    os.replace(tmp_file, final_file)
    prune_old_checkpoints(ckpt_root, keep_last=keep_last)
    return ckpt_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LoRA/DoRA/VeRA/DVoRA on cleaned Alpaca.")
    parser.add_argument("--method", choices=SUPPORTED_METHODS, required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--dataset_name", default="yahma/alpaca-cleaned")
    parser.add_argument("--num_samples", type=int, default=4000)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--rank", type=int, default=None, help="Defaults to 64 (LoRA/DoRA) or 1024 (VeRA/DVoRA).")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Defaults to 4e-4 (LoRA/DoRA) or 4e-3 (VeRA/DVoRA).")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--keep_last", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--drive_root", default=None)
    parser.add_argument("--run_name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rank is None:
        args.rank = 1024 if args.method in ("vera", "dvora") else 64
    if args.lr is None:
        args.lr = 4e-3 if args.method in ("vera", "dvora") else 4e-4

    torch.manual_seed(args.seed)
    timer = RunTimer()
    model_slug = args.model_name.split("/")[-1]
    run_name = args.run_name or f"{model_slug}_{args.method}_n{args.num_samples}_r{args.rank}_s{args.seed}"
    run_dir = resolve_run_dir("dvora_mtbench", run_name, args.drive_root)
    ckpt_root = run_dir / "checkpoints"
    final_dir = run_dir / "final_adapter"

    if (final_dir / "adapter_state.pt").exists():
        print(f"[skip] Completed adapter already exists at {final_dir}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset(args.dataset_name, split="train").shuffle(seed=args.seed)
    if args.num_samples > 0:
        raw_ds = raw_ds.select(range(min(args.num_samples, len(raw_ds))))
    tokenized = [format_alpaca_example(ex, tokenizer, args.max_length) for ex in raw_ds]

    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    adapter_stats = inject_adapters(
        model,
        args.method,
        rank=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        vera_seed=args.seed,
    )
    model.to(device)

    config_payload = {**vars(args), **adapter_stats, "dtype": str(dtype), "run_dir": str(run_dir)}
    atomic_write_json(run_dir / "config.json", config_payload)

    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        tokenized,
        batch_size=args.micro_batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    start_step = 0
    running_loss = 0.0
    latest_ckpt = find_latest_checkpoint(ckpt_root)
    if latest_ckpt is not None and (latest_ckpt / "training_state.pt").exists():
        state = torch.load(latest_ckpt / "training_state.pt", map_location="cpu", weights_only=False)
        load_adapter_state_dict(model, state["adapter_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_step = int(state["step"])
        running_loss = float(state.get("running_loss", 0.0))
        if "cpu_rng_state" in state:
            torch.set_rng_state(state["cpu_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(f"[resume] Restored {latest_ckpt} at optimizer step {start_step}/{total_steps}")

    model.train()
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        for batch_idx, batch in enumerate(loader):
            # Advance deterministically past already-completed optimizer steps on resume.
            target_step = epoch * steps_per_epoch + (batch_idx // args.grad_accum) + 1
            is_accum_boundary = ((batch_idx + 1) % args.grad_accum == 0) or (batch_idx + 1 == len(loader))
            if target_step <= start_step:
                if is_accum_boundary:
                    global_step += 1
                continue

            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum

            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0 or global_step == total_steps:
                    avg_loss = running_loss / max(1, global_step - start_step)
                    print(f"step {global_step}/{total_steps} | loss={avg_loss:.4f}")

                if global_step % args.save_steps == 0 and global_step < total_steps:
                    saved_dir = save_training_checkpoint(
                        ckpt_root, global_step, epoch, model, optimizer, scheduler, running_loss, args.keep_last
                    )
                    print(f"[checkpoint] Saved {saved_dir}")

    final_dir.mkdir(parents=True, exist_ok=True)
    tmp_final = final_dir / "adapter_state.pt.tmp"
    torch.save(extract_adapter_state_dict(model), tmp_final)
    os.replace(tmp_final, final_dir / "adapter_state.pt")

    metrics = {
        "method": args.method,
        "model_name": args.model_name,
        "num_samples": len(tokenized),
        "rank": args.rank,
        "total_steps": total_steps,
        "trainable_params": adapter_stats["trainable_params"],
        "total_params": adapter_stats["total_params"],
        "trainable_pct": round(100.0 * adapter_stats["trainable_params"] / adapter_stats["total_params"], 4),
        "elapsed_sec": timer.elapsed_sec(),
        **collect_gpu_stats(),
    }
    atomic_write_json(run_dir / "metrics.json", metrics)
    print(f"[done] Saved final adapter and metrics to {run_dir}")


if __name__ == "__main__":
    main()
