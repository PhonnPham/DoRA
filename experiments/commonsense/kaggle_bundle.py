"""Package one committed commonsense case as a private Kaggle notebook script."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .cases import CASES
from .prepare_data import REPO_ROOT


MODULE = "experiments.commonsense"
SOURCE_FILES = (
    "src/dora.py",
    *(f"experiments/commonsense/{name}" for name in (
        "adapters.py", "cases.py", "data.py", "evaluate.py", "inputs.json", "prepare_data.py",
        "requirements.txt", "runtime.py", "train.py",
    )),
)
HEADER = """import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

"""


RUNNER = """
workspace = Path("/kaggle/temp/dora-commonsense")
repository = workspace / "source"
repository.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(base64.b64decode(SOURCE_ARCHIVE))) as archive:
    archive.extractall(repository)
os.environ["DORA_SOURCE_COMMIT"] = JOB["commit"]
os.environ["DORA_SOURCE_ARCHIVE_SHA256"] = JOB["archive_sha256"]
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

if JOB["needs_hf_token"] and not os.environ.get("HF_TOKEN"):
    from kaggle_secrets import UserSecretsClient
    try:
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        raise RuntimeError("Enable the HF_TOKEN Kaggle secret for this notebook.") from None

def run(*command):
    subprocess.run([sys.executable, *command], cwd=repository, check=True)

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select a CUDA GPU accelerator for this Kaggle notebook.")
print("CUDA device:", torch.cuda.get_device_name(0), flush=True)

run("-m", "pip", "install", "-r", "experiments/commonsense/requirements.txt")
data_dir = str(workspace / "data")
run("-m", "experiments.commonsense.prepare_data", "--data-dir", data_dir)
output = Path("/kaggle/working") / JOB["case"]
output.parent.mkdir(parents=True, exist_ok=True)
(output.parent / "dora-job.json").write_text(json.dumps(JOB, indent=2))
common = ["--run-dir", str(output), "--data-dir", data_dir, "--device", "cuda"]
run("-m", "experiments.commonsense.train", "--case", JOB["case"], *common, *JOB["train_args"])
run("-m", "experiments.commonsense.evaluate", *common, "--measure-weights", *JOB["eval_args"])
"""


def bundle(args):
    config = CASES[args.case]
    pilot = config["scope"] == "pilot"
    if pilot and (args.full or args.extended):
        raise ValueError("Choose a paper case for --full or --extended")
    if not re.fullmatch(r"[a-z0-9_-]+", args.owner):
        raise ValueError("Use the Kaggle account slug as --owner")

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, *SOURCE_FILES], cwd=REPO_ROOT
    )
    train_args, eval_args = [], []
    if pilot:
        train_args = ["--dtype", "float16"]
        eval_args = ["--limit", "4", "--beams", "1", "--max-new-tokens", "16", "--batch-size", "2"]
    elif args.extended:
        train_args = ["--train-limit", "192", "--dev-limit", "16", "--max-steps", "12",
                      "--micro-batch-size", "1", "--warmup-steps", "1"]
        eval_args = ["--limit", "12"]
    elif not args.full:
        train_args = ["--train-limit", "32", "--dev-limit", "8", "--max-steps", "2",
                      "--micro-batch-size", "1", "--warmup-steps", "0"]
        eval_args = ["--limit", "4"]

    job = {
        "case": args.case,
        "commit": commit,
        "archive_sha256": sha256(archive).hexdigest(),
        "needs_hf_token": config["model_spec"]["repo_id"].startswith("meta-llama/"),
        "train_args": train_args, "eval_args": eval_args,
    }
    suffix = "full" if args.full else "extended" if args.extended else "pilot" if pilot else "preflight"
    title = f"DoRA {args.case} {suffix}"
    slug = title.lower().replace(" ", "-")
    source = HEADER + f"JOB = {job!r}\nSOURCE_ARCHIVE = {b64encode(archive).decode('ascii')!r}\n" + RUNNER
    metadata = {
        "id": f"{args.owner}/{slug}", "title": title, "code_file": "dora-commonsense.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": [],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "dora-commonsense.py").write_text(source, encoding="utf-8")
    (args.output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["id"], args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="pilot-dora")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run the complete paper configuration")
    mode.add_argument("--extended", action="store_true", help="Run the 12-step GPU check")
    bundle(parser.parse_args())


if __name__ == "__main__":
    main()
