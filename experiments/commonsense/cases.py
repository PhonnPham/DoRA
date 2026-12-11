"""Resolve executable cases from the pinned DoRA commonsense setup."""

import json
from pathlib import Path


INPUTS = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
TASKS = tuple(INPUTS["dataset"]["tests"])
KEY_MODULES = ("q_proj", "k_proj", "v_proj")
MAGNITUDE_MODULES = ("o_proj", "gate_proj", "up_proj", "down_proj")
PILOT_MODEL = {
    "repo_id": "HuggingFaceTB/SmolLM2-135M",
    "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
    "tokenizer_file": "tokenizer.json",
    "weight_file": "model.safetensors",
    "weight_bytes": 269060552,
    "weight_sha256": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def case_config(case_id, model, method, rank, *, learning_rate=None, **overrides):
    table8 = INPUTS["table8"]
    model_spec = INPUTS["models"].get(model, PILOT_MODEL)
    if learning_rate is None:
        learning_rate = model_spec["learning_rate_by_rank"][str(rank)]
    return {
        **INPUTS["first_run"],
        **{key: value for key, value in table8.items() if key != "alpha_by_rank"},
        "id": case_id,
        "scope": "candidate-checkpoint" if model == "llama-13b" else "paper",
        "model": model,
        "model_spec": model_spec,
        "method": method,
        "rank": rank,
        "alpha": table8["alpha_by_rank"].get(str(rank), 2 * rank),
        "learning_rate": learning_rate,
        "magnitude_only_modules": [],
        **overrides,
    }


def build_cases():
    cases = {}

    def add(case_id, model, method, rank, **kwargs):
        cases[case_id] = case_config(case_id, model, method, rank, **kwargs)

    for model in INPUTS["models"]:
        for rank in (16, 32):
            add(f"table1-{model}-dora-r{rank}", model, "dora", rank)
        add(f"table1-{model}-lora-r32", model, "lora", 32, learning_rate=3e-4,
            scope="baseline-comparison" if model in ("llama-7b", "llama-13b") else "paper")

    for rank in (4, 8, 16, 32, 64):
        add(f"table15-llama-7b-dora-r{rank}", "llama-7b", "dora", rank,
            learning_rate=1e-4 if rank == 32 else 2e-4)
        add(f"table15-llama-7b-lora-r{rank}", "llama-7b", "lora", rank, learning_rate=3e-4)

    for model in ("llama-7b", "llama-13b"):
        add(f"table6-{model}-full", model, "dora", 32)
        add(f"table6-{model}-qkv", model, "dora", 32,
            learning_rate=2e-4,
            target_modules=list(KEY_MODULES), magnitude_only_modules=list(MAGNITUDE_MODULES))

    for name, detach in (("detach", True), ("full", False)):
        add(f"table7-llama-7b-{name}", "llama-7b", "dora", 32,
            detach_norm=detach, effective_batch_size=16, micro_batch_size=4)

    focused = {"scope": "adjusted", "learning_rate": 2e-4, "train_limit": 896, "dev_limit": 120,
               "max_steps": 56, "micro_batch_size": 1, "warmup_steps": 4, "fp16_init_scale": 1024,
               "preserve_answer": True}
    add("focus-dora-r32-inputs", "llama-7b", "dora", 32, **focused)
    for rank in (32, 4, 8):
        add(f"focus-dora-r{rank}-answer", "llama-7b", "dora", rank, train_on_inputs=False, **focused)
    for rank in (4, 8):
        add(f"focus-dora-r{rank}-inputs", "llama-7b", "dora", rank, **focused)
    longer = {**focused, "train_limit": 1536, "max_steps": 96, "eval_steps": 48, "save_steps": 48}
    add("focus-dora-r32-inputs-longer", "llama-7b", "dora", 32, **longer)

    pilot = {
        "scope": "pilot",
        "dtype": "float32",
        "learning_rate": 2e-4,
        "train_limit": 16,
        "dev_limit": 8,
        "max_steps": 4,
        "max_length": 192,
        "effective_batch_size": 4,
        "micro_batch_size": 2,
        "warmup_steps": 0,
        "epochs": 1,
        "eval_steps": 4,
        "save_steps": 4,
        "gradient_checkpointing": False,
    }
    for method in ("dora", "lora"):
        add(f"pilot-{method}", "smollm2-135m", method, 8, **pilot)
    add("pilot-dora-full", "smollm2-135m", "dora", 8, detach_norm=False, **pilot)
    add("pilot-dora-qkv", "smollm2-135m", "dora", 8, target_modules=list(KEY_MODULES),
        magnitude_only_modules=list(MAGNITUDE_MODULES), **pilot)
    return cases


CASES = build_cases()
