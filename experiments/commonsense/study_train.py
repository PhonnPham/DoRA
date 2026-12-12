"""Train a fresh NF4 QDoRA adapter on the shared 5K dataset."""

import argparse
from collections import deque
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers.trainer_callback import TrainerState

from .data import instruction_prompt, training_batch
from .prepare_data import sha256
from .runtime import positive_int, write_json
from .study import CONFIG, DEFAULT_DATA, DEFAULT_STUDY, MODELS, locked_run, model_spec
from .study_data import read_sample
from .study_model import initialize_qdora, load_base, logical_parameter_counts, memory_peaks, record_environment, reset_memory_tracking
from .study_verified_base import base_distribution


CHECKPOINT_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json", "optimizer.pt",
                    "scheduler.pt", "rng_state.pth", "scaler.pt")


def prepare_tokens(tokenizer, rows, config):
    length = config["max_length"]
    features = []
    overflow = 0
    for row in rows:
        tokens = tokenizer(instruction_prompt(row, training=True), truncation=False)["input_ids"]
        overflow += len(tokens) > length
        batch = training_batch(tokenizer, [row], length, train_on_inputs=config["train_on_inputs"],
                               preserve_answer=True)
        features.append({key: value[0] for key, value in batch.items()})
    return features, overflow


def collate(features, pad_token_id):
    width = max(len(row["input_ids"]) for row in features)
    return {key: torch.tensor([[padding] * (width - len(row[key])) + row[key] for row in features])
            for key, padding in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100))}


def usable_checkpoint(directory):
    usable = []
    for path in directory.glob("checkpoint-*"):
        step = path.name.removeprefix("checkpoint-")
        if not step.isdecimal() or not all((path / filename).is_file() for filename in CHECKPOINT_FILES):
            continue
        try:
            state = json.loads((path / "trainer_state.json").read_bytes())
        except json.JSONDecodeError:
            continue
        if state["global_step"] == int(step):
            usable.append((int(step), path))
    return max(usable, default=(0, None))


def save_log(output, history):
    temporary = output / "train_log.partial"
    with temporary.open("w", encoding="utf-8") as file:
        for row in history:
            invalid = [name for name, value in row.items() if isinstance(value, float) and not isfinite(value)]
            logged = dict(row)
            if invalid:
                logged.update(dict.fromkeys(invalid))
                logged["nonfinite_fields"] = invalid
            file.write(json.dumps(logged, allow_nan=False) + "\n")
    temporary.replace(output / "train_log.jsonl")


class TrainingProgress(TrainerCallback):
    def __init__(self, output, deadline, previous_seconds):
        self.output = output
        self.deadline = deadline
        self.previous_seconds = previous_seconds
        self.recent = deque(maxlen=10)
        self.started = perf_counter()
        self.step_started = self.started

    def on_step_begin(self, args, state, control, **kwargs):
        self.step_started = perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        now = perf_counter()
        self.recent.append(now - self.step_started)
        if state.global_step == state.max_steps:
            control.should_log = True
        if self.deadline is not None and now + max(60, 2 * median(self.recent)) >= self.deadline:
            control.should_save = True
            control.should_training_stop = True
            control.should_log = True

    def on_save(self, args, state, control, **kwargs):
        save_log(self.output, state.log_history)
        write_json(self.output / "checkpoint_progress.json", {"step": state.global_step,
                   "training_seconds": self.seconds(), "median_seconds_per_step": median(self.recent),
                   "eta_seconds": (state.max_steps - state.global_step) * median(self.recent)})

    def seconds(self):
        return self.previous_seconds + perf_counter() - self.started


def execute(args, output):
    started = perf_counter()
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Expose exactly one CUDA device with CUDA_VISIBLE_DEVICES for this trainer")
    config = CONFIG["training"]
    rows, manifest = read_sample(args.sample_dir, args.data_dir)
    if args.smoke_steps:
        rows = rows[:args.smoke_steps * config["effective_batch"]]
    total_steps = ceil(len(rows) / config["effective_batch"]) * config["epochs"]
    env = record_environment(output)
    identity = {"experiment": "self_training", "scope": "smoke" if args.smoke_steps else "full",
                "model": args.model, "base": model_spec(args.model), "base_distribution": base_distribution(args.model),
                "initialization": "fresh_dora",
                "dataset_sha256": manifest["sha256"], "manifest_sha256": sha256(args.sample_dir / "sampling_manifest.json"),
                "dataset_revision": manifest["dataset_revision"], "split_sha256": manifest["split_sha256"],
                "training": config, "train_rows": len(rows), "expected_steps": total_steps,
                "code_revision": env["commit"], "software": env["packages"], "device_name": env["device_name"]}
    settings = output / "run_config.json"
    record_path = output / "training.json"
    if settings.exists():
        if not args.resume or identity != json.loads(settings.read_bytes()):
            raise ValueError("Resume requires --resume and the original code, device, dependencies, data and settings")
        if record_path.is_file():
            completed = json.loads(record_path.read_bytes())
            if completed["status"] == "complete":
                if (completed["adapter_sha256"] != sha256(output / "adapter/adapter_model.safetensors")
                        or completed["adapter_config_sha256"] != sha256(output / "adapter/adapter_config.json")):
                    raise ValueError("The saved adapter differs from the completed training run")
                print(f"Training already complete at step {completed['global_step']}")
                return
    elif args.resume:
        raise ValueError(f"No previous training configuration in {output}")
    else:
        write_json(settings, identity)

    checkpoint_dir = output / "checkpoints"
    resumed_step, checkpoint = usable_checkpoint(checkpoint_dir)
    if not args.resume and checkpoint is not None:
        raise ValueError("Existing checkpoint requires --resume")
    if resumed_step > total_steps:
        raise ValueError("Checkpoint exceeds the expected optimizer steps")
    previous_seconds = 0.0
    progress_file = output / "checkpoint_progress.json"
    if checkpoint and progress_file.is_file():
        progress = json.loads(progress_file.read_bytes())
        if progress["step"] <= resumed_step:
            previous_seconds = progress["training_seconds"]

    result = {**identity, "environment": env, "global_step": resumed_step, "status": "loading"}
    write_json(record_path, result)
    set_seed(config["seed"])
    reset_memory_tracking()
    base, tokenizer = load_base(args.model, "nf4")
    model = initialize_qdora(base)
    adapter_params, total_params = logical_parameter_counts(model)
    examples, overflow = prepare_tokens(tokenizer, rows, config)
    sample = {key: value.to("cuda:0") for key, value in collate(examples[:1], tokenizer.pad_token_id).items()}
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        initial_loss = model(**sample).loss.item()
    if not isfinite(initial_loss):
        raise RuntimeError("The fresh QDoRA model produced non-finite loss on its first batch")
    model.train()
    result.update(status="training", adapter_params=adapter_params, total_params=total_params,
                  tokenization={"over_cutoff": overflow, "missing_answer": 0, "max_length": config["max_length"],
                                "truncation": "keep_response_tail", "initial_batch_loss": initial_loss})
    write_json(record_path, result)
    deadline = started + args.budget_seconds if args.budget_seconds else None
    arguments = TrainingArguments(
        output_dir=str(checkpoint_dir), per_device_train_batch_size=config["micro_batch"],
        gradient_accumulation_steps=config["effective_batch"] // config["micro_batch"],
        num_train_epochs=config["epochs"], learning_rate=config["learning_rate"], weight_decay=0.0,
        lr_scheduler_type="linear", warmup_steps=min(config["warmup_steps"], max(0, total_steps - 1)),
        optim=config["optimizer"], fp16=True, gradient_checkpointing=config["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="steps", save_steps=config["save_steps"],
        save_total_limit=2, logging_steps=10, logging_first_step=True, logging_nan_inf_filter=False,
        seed=config["seed"], data_seed=config["seed"], report_to=[], label_names=["labels"],
        include_num_input_tokens_seen="non_padding", dataloader_drop_last=False,
    )
    progress = TrainingProgress(output, deadline, previous_seconds)
    if resumed_step == total_steps:
        set_peft_model_state_dict(model, load_file(checkpoint / "adapter_model.safetensors"))
        state = TrainerState.load_from_json(str(checkpoint / "trainer_state.json"))
    elif deadline is not None and perf_counter() + 60 >= deadline:
        result["status"] = "partial"
        write_json(record_path, result)
        print("Time budget reached during setup. Training can resume in a later session.", flush=True)
        return
    else:
        trainer = Trainer(model=model, args=arguments, train_dataset=examples, processing_class=tokenizer,
                          data_collator=lambda batch: collate(batch, tokenizer.pad_token_id), callbacks=[progress])
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        state = trainer.state
    save_log(output, state.log_history)
    losses = [entry["loss"] for entry in state.log_history if "loss" in entry]
    if not losses or not all(isfinite(loss) for loss in losses):
        raise RuntimeError("Training must produce a finite loss history")
    elapsed = progress.seconds()
    result.update(status="partial", global_step=state.global_step, training_seconds=elapsed,
                  last_loss=losses[-1], peak_vram=memory_peaks(), tokens_seen=state.num_input_tokens_seen,
                  tokens_per_second=state.num_input_tokens_seen / elapsed)
    if state.global_step == total_steps:
        adapter = output / "adapter"
        model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        model.load_adapter(adapter, adapter_name="reload_check", is_trainable=False)
        model.delete_adapter("reload_check")
        result.update(status="complete", adapter_sha256=sha256(adapter / "adapter_model.safetensors"),
                      adapter_config_sha256=sha256(adapter / "adapter_config.json"),
                      adapter_bytes=(adapter / "adapter_model.safetensors").stat().st_size)
    elif usable_checkpoint(checkpoint_dir)[0] != state.global_step:
        raise RuntimeError("Training paused without a valid checkpoint at the current step")
    write_json(record_path, result)
    print(f"Training {result['status']} at {state.global_step}/{total_steps} steps", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_STUDY / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke-steps", type=int, choices=range(20, 51), metavar="20..50")
    parser.add_argument("--budget-seconds", type=positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output or DEFAULT_STUDY / "self_training" / args.model / ("pilot" if args.smoke_steps else "train")
    with locked_run(output):
        execute(args, output)


if __name__ == "__main__":
    main()
