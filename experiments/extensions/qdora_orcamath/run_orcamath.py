"""Run Zero-shot, QLoRA, QDoRA, or FT on Orca-Math with Drive checkpoint resume."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

EXT_ROOT = Path(__file__).resolve().parents[1]
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from common import (  # noqa: E402
    RunTimer,
    append_jsonl_durable,
    atomic_write_json,
    collect_gpu_stats,
    find_latest_checkpoint,
    load_done_ids,
    resolve_run_dir,
)

PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "Put your final numerical answer after #### at the end.\n\n"
    "Problem: {question}\n\nSolution:"
)


def extract_number(text: str) -> str | None:
    """Extract the final numerical answer from Orca-Math reference or model output."""
    if not text:
        return None
    for pattern in (r"####\s*([-+]?[\d,]+(?:\.\d+)?)", r"\\boxed\{([-+]?[\d,]+(?:\.\d+)?)\}"):
        matches = re.findall(pattern, text)
        if matches:
            return normalize_number(matches[-1])
    fallback = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return normalize_number(fallback[-1]) if fallback else None


def normalize_number(raw: str) -> str | None:
    cleaned = raw.replace(",", "").strip().rstrip(".")
    try:
        dec = Decimal(cleaned)
        if dec == dec.to_integral_value():
            return str(int(dec))
        return format(dec.normalize(), "f")
    except (InvalidOperation, ValueError):
        return cleaned or None


def tokenize_math_example(example: dict, tokenizer, max_length: int) -> dict[str, list[int]]:
    prompt = PROMPT_TEMPLATE.format(question=example["question"].strip())
    gold_num = extract_number(example["answer"])
    target = example["answer"].strip()
    if gold_num is not None and "####" not in target:
        target = f"{target}\n#### {gold_num}"
    target = f" {target}{tokenizer.eos_token or ''}"

    prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    full_ids = tokenizer(prompt + target, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def build_five_shot_prefix(raw_ds, num_shots: int = 5) -> str:
    blocks = []
    for idx in range(min(num_shots, len(raw_ds))):
        ex = raw_ds[idx]
        gold_num = extract_number(ex["answer"])
        ans = ex["answer"].strip()
        if gold_num is not None and "####" not in ans:
            ans = f"{ans}\n#### {gold_num}"
        blocks.append(f"{PROMPT_TEMPLATE.format(question=ex['question'].strip())} {ans}")
    return "\n\n".join(blocks) + "\n\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Orca-Math Zero-shot / Five-shot / QLoRA / QDoRA / FT.")
    parser.add_argument("--mode", choices=("zero_shot", "five_shot", "qlora", "qdora", "ft"), required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-3B")
    parser.add_argument("--dataset_name", default="microsoft/orca-math-word-problems-200k")
    parser.add_argument("--train_size", type=int, default=10000)
    parser.add_argument("--eval_size", type=int, default=500)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument(
        "--optim",
        default=None,
        help="Override Trainer optimizer (defaults to paged_adamw_8bit for 4-bit modes, adamw_torch for ft).",
    )
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drive_root", default=None)
    parser.add_argument("--run_name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    timer = RunTimer()
    model_slug = args.model_name.split("/")[-1]
    run_name = args.run_name or f"{model_slug}_{args.mode}_n{args.train_size}_s{args.seed}"
    run_dir = resolve_run_dir("qdora_orcamath", run_name, args.drive_root)
    ckpt_root = run_dir / "checkpoints"
    final_dir = run_dir / "final_model"
    preds_path = run_dir / "eval_predictions.jsonl"
    if (run_dir / "metrics.json").exists() and len(load_done_ids(preds_path, id_key="id")) >= args.eval_size:
        print(f"[skip] Completed run already exists at {run_dir}")
        return
    atomic_write_json(run_dir / "config.json", {**vars(args), "run_dir": str(run_dir)})

    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (
        torch.float16 if torch.cuda.is_available() else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw = load_dataset(args.dataset_name, split="train").shuffle(seed=args.seed)
    eval_ds = raw.select(range(len(raw) - args.eval_size, len(raw)))
    train_raw = raw.select(range(min(args.train_size, len(raw) - args.eval_size)))

    bnb_cfg = None
    if args.mode in ("qlora", "qdora"):
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    if args.mode in ("zero_shot", "five_shot"):
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=compute_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
    elif final_dir.exists() and any(final_dir.iterdir()):
        print(f"[skip-train] Loading completed model from {final_dir}")
        base = AutoModelForCausalLM.from_pretrained(
            str(final_dir) if args.mode == "ft" else args.model_name,
            quantization_config=bnb_cfg,
            torch_dtype=compute_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model = base if args.mode == "ft" else PeftModel.from_pretrained(base, str(final_dir))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_cfg,
            torch_dtype=compute_dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model.config.use_cache = False
        if args.mode in ("qlora", "qdora"):
            model = prepare_model_for_kbit_training(model)
            peft_cfg = LoraConfig(
                r=args.rank,
                lora_alpha=args.alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                use_dora=(args.mode == "qdora"),
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
            )
            model = get_peft_model(model, peft_cfg)
        else:
            model.gradient_checkpointing_enable()

        train_tok = train_raw.map(
            lambda ex: tokenize_math_example(ex, tokenizer, args.max_length),
            remove_columns=train_raw.column_names,
        )
        steps_per_epoch = max(1, math.ceil(len(train_tok) / (args.batch_size * args.grad_accum)))
        total_steps = steps_per_epoch * args.epochs
        train_args = TrainingArguments(
            output_dir=str(ckpt_root),
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            num_train_epochs=args.epochs,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(0.05 * total_steps)),
            bf16=(compute_dtype == torch.bfloat16),
            fp16=(compute_dtype == torch.float16),
            logging_steps=10,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=2,
            optim=args.optim or ("paged_adamw_8bit" if args.mode in ("qlora", "qdora") else "adamw_torch"),
            report_to="none",
            seed=args.seed,
        )
        trainer = Trainer(
            model=model,
            args=train_args,
            train_dataset=train_tok,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8),
        )
        latest = find_latest_checkpoint(ckpt_root)
        if latest is not None:
            print(f"[resume] Resuming Trainer from {latest}")
        trainer.train(resume_from_checkpoint=str(latest) if latest else None)
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

    # Crash-safe batched exact match evaluation saved line-by-line to Drive.
    done_ids = load_done_ids(preds_path, id_key="id")
    tokenizer.padding_side = "left"
    model.config.use_cache = True
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    device = next(model.parameters()).device

    few_shot_prefix = build_five_shot_prefix(train_raw, num_shots=5) if args.mode == "five_shot" else ""
    pending = [(idx, ex) for idx, ex in enumerate(eval_ds) if str(idx) not in done_ids]
    completed = len(done_ids)
    for start in range(0, len(pending), args.eval_batch_size):
        chunk = pending[start : start + args.eval_batch_size]
        prompts = [few_shot_prefix + PROMPT_TEMPLATE.format(question=ex["question"].strip()) for _, ex in chunk]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for row_i, (idx, ex) in enumerate(chunk):
            reply = tokenizer.decode(out[row_i, prompt_len:], skip_special_tokens=True)
            gold = extract_number(ex["answer"])
            pred = extract_number(reply)
            append_jsonl_durable(
                preds_path,
                {
                    "id": idx,
                    "gold": gold,
                    "pred": pred,
                    "correct": (gold is not None) and (pred == gold),
                    "response": reply,
                },
            )
        completed += len(chunk)
        if completed % 40 < args.eval_batch_size or completed == len(eval_ds):
            print(f"[eval] {completed}/{len(eval_ds)} saved")

    records = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    correct = sum(1 for r in records if r.get("correct"))
    total = len(records)
    metrics = {
        "mode": args.mode,
        "model_name": args.model_name,
        "train_size": len(train_raw),
        "eval_size": total,
        "correct": correct,
        "exact_match": round(correct / total, 4) if total else 0.0,
        "elapsed_sec": timer.elapsed_sec(),
        **collect_gpu_stats(),
    }
    atomic_write_json(run_dir / "metrics.json", metrics)
    print(f"[done] Orca-Math metrics: {metrics}")


if __name__ == "__main__":
    main()
