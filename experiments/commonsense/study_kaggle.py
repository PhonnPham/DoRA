"""Build private Kaggle notebooks for the study without submitting a GPU run."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from pprint import pformat
import re
import subprocess
from textwrap import indent, wrap

from .prepare_data import REPO_ROOT
from .study import MODELS, OFFICIAL_RANKS, TASKS


SOURCE_FILES = tuple(f"experiments/commonsense/{name}" for name in (
    "cases.py", "data.py", "inputs.json", "matrix.py", "paper_reference.json", "prepare_data.py",
    "report_html.py", "requirements.txt", "requirements-study.txt", "runtime.py", "study.py",
    "study_config.json", "study_data.py", "study_eval.py", "study_model.py", "study_report.py", "study_train.py",
    "study_verified_base.py", "verified_base/sources.json", "verified_base/llama2-7b/config.json",
    "verified_base/llama2-7b/generation_config.json", "verified_base/llama2-7b/tokenizer_config.json",
    "verified_base/llama2-7b/special_tokens_map.json", "verified_base/llama2-7b/LICENSE.txt",
    "verified_base/llama2-7b/USE_POLICY.md",
))

RUNNER = '''import base64
import filecmp
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic
from zipfile import ZipFile


# 1. Open the exact source revision packaged with this notebook.
started = monotonic()
working = Path("/kaggle/working/study")
working.mkdir(parents=True, exist_ok=True)
workspace = Path("/kaggle/temp/dora-study")
repository = workspace / "repository"
repository.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(base64.b64decode(SOURCE_ARCHIVE))) as archive:
    archive.extractall(repository)
os.environ.update(DORA_SOURCE_COMMIT=JOB["commit"], DORA_SOURCE_ARCHIVE_SHA256=JOB["archive_sha256"],
                  USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")


def run(module, *options):
    command = [sys.executable, "-m", module, *map(str, options)]
    subprocess.run(command, cwd=repository, check=True)


def restore_input(handle):
    owner, slug = handle.split("/")
    root = Path("/kaggle/input")
    candidates = [root / "notebooks" / owner / slug / "study", root / owner / slug / "study", root / slug / "study"]
    mounted = [path for path in candidates if path.is_dir()]
    if len(mounted) != 1:
        raise RuntimeError(f"Expected one input study directory for {handle}")
    for file in mounted[0].rglob("*"):
        if not file.is_file() or file.name == ".lock" or file.name.endswith(".partial"):
            continue
        target = working / file.relative_to(mounted[0])
        if target.exists():
            if not filecmp.cmp(file, target, shallow=False):
                raise RuntimeError(f"Conflicting input artifacts at {target.relative_to(working)}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)


# 2. Restore completed work and configure the GPU and dependencies.
for handle in JOB["inputs"]:
    restore_input(handle)
(Path("/kaggle/working") / "dora-study-job.json").write_text(json.dumps(JOB, indent=2))
action = JOB["action"]
if action != "report":
    if JOB["verified_mirror"]:
        os.environ["DORA_STUDY_BASE_SOURCE"] = "verified-mirror"
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    elif not os.environ.get("HF_TOKEN"):
        from kaggle_secrets import UserSecretsClient
        try:
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            raise RuntimeError("Attach the HF_TOKEN Kaggle Secret to this notebook") from None
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
    if action == "train" or JOB["placement"] == "single":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[0]
requirements = "requirements.txt" if action == "report" else "requirements-study.txt"
run("pip", "install", "-r", f"experiments/commonsense/{requirements}")
if action == "report":
    run("experiments.commonsense.study_report", "--runs-dir", working, "--output", Path("/kaggle/working/report"))
else:
    # 3. Prepare the pinned splits, then run the selected tasks.
    data = workspace / "data"
    sample = working / "data"
    if action == "train":
        run("experiments.commonsense.study_data", "--data-dir", data, "--output", sample)
    else:
        run("experiments.commonsense.prepare_data", "--data-dir", data)
    remaining = int(JOB["budget_seconds"] - (monotonic() - started))
    if remaining < 120:
        raise RuntimeError("Setup consumed the study budget")
    model = JOB["model"]
    common = ["--model", model, "--data-dir", data, "--budget-seconds", remaining]
    if action == "train":
        output = working / "self_training" / model / ("pilot" if JOB["smoke"] else "train")
        extra = ["--smoke-steps", JOB["smoke"]] if JOB["smoke"] else []
        if JOB["resume"]:
            extra.append("--resume")
        run("experiments.commonsense.study_train", *common, "--sample-dir", sample, "--output", output, *extra)
    else:
        experiment = "self_training" if action == "self-eval" else "reproduction"
        experiment_folder = "reproduction_r32" if JOB["rank"] == 32 else experiment
        output = working / experiment_folder / model / ("smoke" if JOB["smoke"] else "test")
        extra = ["--training-run", working / "self_training" / model / "train"] if action == "self-eval" else []
        if JOB["rank"] == 32:
            extra.extend(["--rank", 32])
        if JOB["smoke"]:
            extra.extend(["--smoke", JOB["smoke"]])
        if JOB["tasks"]:
            extra.extend(["--tasks", *JOB["tasks"]])
        run("experiments.commonsense.study_eval", *common, "--experiment", experiment, "--output", output,
            "--precision", JOB["precision"], "--placement", JOB["placement"], "--batch-size", JOB["batch_size"], *extra)
'''


def bundle(args):
    commit = subprocess.check_output(["git", "rev-parse", "--verify", f"{args.revision}^{{commit}}"],
                                     cwd=REPO_ROOT, text=True).strip()
    archive = subprocess.check_output(["git", "archive", "--format=zip", commit, *SOURCE_FILES], cwd=REPO_ROOT)
    name = f"dora-study-{args.action}"
    if args.model:
        name += f"-{args.model}"
    if args.rank == 32:
        name += "-r32"
    if args.smoke:
        name += "-smoke"
    if args.name_suffix:
        name += f"-{args.name_suffix}"
    if len(name) > 50:
        name = f"{name[:41].rstrip('-')}-{sha256(name.encode()).hexdigest()[:8]}"
    settings = {"id": f"{args.owner}/{name}", "title": name.replace("-", " "), "code_file": "dora-study.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": args.action != "report", "enable_internet": True, "dataset_sources": [],
                "competition_sources": [], "kernel_sources": args.input_kernel, "model_sources": []}
    job = {"commit": commit, "archive_sha256": sha256(archive).hexdigest(), "action": args.action,
           "inputs": args.input_kernel, "model": args.model, "smoke": args.smoke, "tasks": args.tasks,
           "rank": (args.rank or 16) if args.action == "reproduction" else None,
           "resume": args.resume, "placement": args.placement, "budget_seconds": args.budget_seconds,
           "verified_mirror": args.verified_mirror,
           "batch_size": args.batch_size,
           "precision": args.precision or {"train": "nf4", "self-eval": "nf4", "reproduction": "fp16"}.get(args.action)}
    archive_lines = "\n".join(f"    {line!r}" for line in wrap(b64encode(archive).decode("ascii"), width=96))
    script = (
        '"""Evaluate or train DoRA on Kaggle. Read the job settings and main() first."""\n\n'
        f"# %% Job settings\nJOB = {pformat(job, sort_dicts=False)}\n\n"
        f"# %% Run this job\ndef main():\n{indent(RUNNER.strip(), '    ')}\n\n"
        "# %% Embedded Git snapshot for the Kaggle worker\n"
        f"SOURCE_ARCHIVE = (\n{archive_lines}\n)\n\n"
        'if __name__ == "__main__":\n    main()\n'
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / settings["code_file"]).write_text(script, encoding="utf-8")
    (args.output / "kernel-metadata.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(settings["id"], args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--action", choices=("reproduction", "train", "self-eval", "report"), required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--rank", type=int, choices=OFFICIAL_RANKS, help="Rank of the released DoRA adapter")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--name-suffix")
    parser.add_argument("--input-kernel", action="append", default=[])
    parser.add_argument("--smoke", type=int, choices=range(20, 51), metavar="20..50")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--precision", choices=("fp16", "nf4"))
    parser.add_argument("--placement", choices=("single", "balanced"), default="single")
    parser.add_argument("--budget-seconds", type=int, default=36000)
    parser.add_argument("--verified-mirror", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 4, 8), default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.owner) or (args.name_suffix and not re.fullmatch(r"[a-z0-9-]+", args.name_suffix)):
        parser.error("Use lowercase Kaggle slugs for --owner and --name-suffix")
    if any(not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+", name) for name in args.input_kernel):
        parser.error("An input notebook must use owner/slug format")
    if (args.action == "report") == bool(args.model):
        parser.error("Provide a model for GPU actions only")
    if args.rank is not None and args.action != "reproduction":
        parser.error("--rank selects a released adapter for reproduction")
    if args.resume and (not args.input_kernel or args.action != "train"):
        parser.error("Training resume needs a restored input notebook")
    if args.action == "self-eval" and not args.input_kernel:
        parser.error("Self-training evaluation requires a training output notebook")
    if args.tasks and args.action not in {"reproduction", "self-eval"}:
        parser.error("Task selection is for evaluation only")
    if args.action in {"train", "report"} and (args.precision or args.placement != "single" or args.batch_size != 1):
        parser.error("Precision and placement overrides are for evaluation only")
    if (args.smoke and args.action == "report") or args.budget_seconds <= 0:
        parser.error("Provide a positive budget and use smoke mode for GPU actions only")
    bundle(args)


if __name__ == "__main__":
    main()
