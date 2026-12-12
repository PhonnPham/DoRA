"""Model loading and serialization helpers for the commonsense commands."""

import json
import os
from pathlib import Path
import platform
import subprocess

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prepare_data import REPO_ROOT


DEFAULT_DATA = REPO_ROOT / "runs/commonsense/data"
DEFAULT_RUNS = REPO_ROOT / "runs/commonsense"


def resolve_device(requested):
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available()
                          else "cpu" if requested == "auto" else requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable on this host")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable on this host")
    return device


def load_model(config, device, model_path=None):
    spec = config["model_spec"]
    dtype = getattr(torch, config["dtype"])
    location = str(model_path or spec["repo_id"])
    options = {} if model_path else {"revision": spec["revision"]}
    use_safetensors = not spec["weight_file"].endswith(".bin")
    if not use_safetensors and tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise ValueError("The pinned PyTorch .bin checkpoint requires PyTorch 2.6 or newer")
    tokenizer = AutoTokenizer.from_pretrained(
        location, use_fast=spec["tokenizer_file"] != "tokenizer.model", **options
    )
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        location, dtype=dtype, use_safetensors=use_safetensors, device_map={"": str(device)}, **options
    )
    return model, tokenizer


def write_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_json(path, value):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(value, allow_nan=False) + "\n")


def environment(device):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=False)
    diff = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--",
                           "src", "experiments/commonsense"], cwd=REPO_ROOT,
                          capture_output=True, text=True, check=False)
    return {
        "commit": commit.stdout.strip() or os.environ.get("DORA_SOURCE_COMMIT"),
        "source_archive_sha256": os.environ.get("DORA_SOURCE_ARCHIVE_SHA256"),
        "code_dirty": bool(diff.stdout.strip()),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
    }


def add_device_options(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--threads", type=positive_int)
    parser.add_argument("--model-path", type=Path, help="Use a local copy of the base checkpoint")


def positive_int(raw):
    number = int(raw)
    if number <= 0:
        raise ValueError("Expected a positive integer")
    return number
