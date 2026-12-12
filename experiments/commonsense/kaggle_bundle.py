"""Package committed commonsense experiments as a private Kaggle notebook script."""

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
COMPARISON_CASES = ("table15-llama-7b-dora-r32", "table15-llama-7b-lora-r32", "table15-llama-7b-dora-r16")
COMPARISON_TRAIN_ARGS = ["--train-limit", "320", "--dev-limit", "24", "--max-steps", "20",
                         "--micro-batch-size", "1", "--warmup-steps", "1", "--learning-rate", "0.0001",
                         "--fp16-init-scale", "1024"]
COMPARISON_EVAL_ARGS = ["--limit", "20"]
FOCUSED_CASES = ("focus-dora-r32-inputs", "focus-dora-r32-answer", "focus-dora-r4-answer", "focus-dora-r8-answer")
FOCUSED_FOLLOW_UP = ("focus-dora-r4-inputs", "focus-dora-r32-inputs-longer", "focus-dora-r8-inputs")
FOCUSED_TASKS = ("boolq", "piqa", "arc_e")
FOCUSED_EVAL_ARGS = ["--limit", "40", "--tasks", *FOCUSED_TASKS]
SOURCE_FILES = (
    "src/dora.py",
    *(f"experiments/commonsense/{name}" for name in (
        "adapters.py", "cases.py", "data.py", "evaluate.py", "inputs.json", "prepare_data.py",
        "requirements.txt", "runtime.py", "train.py",
    )),
)
HEADER = """import base64
from concurrent.futures import ThreadPoolExecutor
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

def run(*command, env=None):
    subprocess.run([sys.executable, *command], cwd=repository, check=True, env=env)

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Select a CUDA GPU accelerator for this Kaggle notebook.")
devices = torch.cuda.device_count()
print("CUDA device:", torch.cuda.get_device_name(0), "count:", devices, flush=True)

run("-m", "pip", "install", "-r", "experiments/commonsense/requirements.txt")
data_dir = str(workspace / "data")
run("-m", "experiments.commonsense.prepare_data", "--data-dir", data_dir)
output = Path("/kaggle/working")
output.mkdir(parents=True, exist_ok=True)
(output / "dora-job.json").write_text(json.dumps(JOB, indent=2))
def run_case(case, env=None):
    print(f"Starting {case}", flush=True)
    common = ["--run-dir", str(output / case), "--data-dir", data_dir, "--device", "cuda"]
    run("-m", "experiments.commonsense.train", "--case", case, *common, *JOB["train_args"], env=env)
    run("-m", "experiments.commonsense.evaluate", *common, "--measure-weights", *JOB["eval_args"], env=env)
    print(f"Finished {case}", flush=True)

if JOB["parallel"] and devices >= 2:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")

    def run_on_gpu(index):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible[index], "OMP_NUM_THREADS": "2"}
        for case in JOB["cases"][index::2]:
            run_case(case, env)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run_on_gpu, range(2)))
else:
    for case in JOB["cases"]:
        run_case(case)
"""


def bundle(args):
    single_case = args.case or "pilot-dora"
    if args.follow_up:
        cases = FOCUSED_FOLLOW_UP
    elif args.focused:
        cases = FOCUSED_CASES
    elif args.comparison:
        cases = COMPARISON_CASES
    else:
        cases = (single_case,)
    config = CASES[single_case]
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
    if args.focused or args.follow_up:
        eval_args = FOCUSED_EVAL_ARGS
    elif args.comparison:
        train_args, eval_args = COMPARISON_TRAIN_ARGS, COMPARISON_EVAL_ARGS
    elif pilot:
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
        "cases": cases,
        "commit": commit,
        "archive_sha256": sha256(archive).hexdigest(),
        "needs_hf_token": any(CASES[case]["model_spec"]["repo_id"].startswith("meta-llama/") for case in cases),
        "parallel": len(cases) > 1,
        "train_args": train_args, "eval_args": eval_args,
    }
    suffix = "full" if args.full else "extended" if args.extended else "pilot" if pilot else "preflight"
    title = ("DoRA LLaMA 7B follow up" if args.follow_up else "DoRA LLaMA 7B focused ranks" if args.focused
             else "DoRA LLaMA 7B paired comparison" if args.comparison else f"DoRA {single_case} {suffix}")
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
    parser.add_argument("--case", choices=CASES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run the complete paper configuration")
    mode.add_argument("--extended", action="store_true", help="Run the 12-step GPU check")
    mode.add_argument("--comparison", action="store_true", help="Run three matched 20-step LLaMA-7B configurations")
    mode.add_argument("--focused", action="store_true", help="Run four focused 56-step DoRA configurations")
    mode.add_argument("--follow-up", action="store_true", help="Run paper-style lower ranks and a longer rank 32 case")
    args = parser.parse_args()
    if args.case and (args.comparison or args.focused or args.follow_up):
        parser.error("Comparison modes select their own cases")
    bundle(args)


if __name__ == "__main__":
    main()
