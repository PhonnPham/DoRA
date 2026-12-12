"""Colab-ready launcher for NVlabs/DoRA VL-BART (image & video multitask).

Handles:
  1. Checking out NVlabs/DoRA at pinned commit 7e2f10abbe8efe212c8fca1d983ae1d04ef13a18
  2. Applying minimal, idempotent compatibility patches for Google Colab / PyTorch 2.x:
       - Single-GPU launch without deprecated ``torch.distributed.launch``
       - ``--no_detach_norm`` toggle for Table 7 ablation
       - Peak VRAM logging (``torch.cuda.max_memory_allocated``)
  3. Validating dataset directory structure before launching training
  4. Recording standardized run logs under ``experiments/multimodal/results/vl_bart/``
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from scripts.run_logger import make_run_id, save_run_record
from vl_bart.patch_vlt5 import patch_vlt5_repo

PINNED_NVLABS_COMMIT = "7e2f10abbe8efe212c8fca1d983ae1d04ef13a18"


def ensure_nvlabs_repo(vendor_dir: Path) -> Path:
    repo_dir = vendor_dir / "NVlabs_DoRA"
    if not (repo_dir / ".git").exists():
        vendor_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/NVlabs/DoRA.git", str(repo_dir)],
            check=True,
        )
    subprocess.run(["git", "checkout", PINNED_NVLABS_COMMIT], cwd=str(repo_dir), check=True)
    return repo_dir


def verify_dataset_layout(datasets_dir: Path, modality: str, tasks: List[str] | None = None) -> List[str]:
    if modality == "image":
        task_to_dirs = {
            "vqa": ["COCO", "vqa"],
            "caption": ["COCO"],
            "gqa": ["GQA"],
            "nlvr": ["nlvr"],
        }
        if tasks:
            required = sorted({d for t in tasks for d in task_to_dirs.get(t, [])})
        else:
            required = ["COCO", "GQA", "nlvr", "vqa"]
    else:
        required = ["video/ann", "video/vis_features"]
    missing = [rel for rel in required if not (datasets_dir / rel).exists()]
    return missing


def build_vl_bart_command(
    vlt5_dir: Path,
    cfg: Dict,
    profile_name: str,
    method: str,
    output_dir: Path,
    epochs_override: int | None = None,
    detach_norm: bool = True,
    tasks_override: List[str] | None = None,
    train_topk: int = -1,
    valid_topk: int = -1,
    num_workers_override: int | None = None,
) -> List[str]:
    paper = cfg["paper_config"]
    prof = cfg["colab_profiles"][profile_name]
    is_video = cfg["experiment_name"] == "vl_bart_video"
    script = "src/multitask_video.py" if is_video else "src/multitask.py"
    epochs = epochs_override if epochs_override is not None else paper["epochs"]
    tasks = tasks_override if tasks_override else cfg["tasks"]
    num_workers = num_workers_override if num_workers_override is not None else prof["num_workers"]

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=1",
        f"--master_port={26465 if is_video else 26464}",
        str(vlt5_dir / script),
        "--distributed",
        "--multiGPU",
        "--local-rank",
        "0",
        "--optim",
        "adamw",
        "--warmup_ratio",
        str(paper["warmup_ratio"]),
        "--clip_grad_norm",
        str(paper["clip_grad_norm"]),
        "--gradient_accumulation_steps",
        str(prof["gradient_accumulation_steps"]),
        "--lr",
        str(paper["learning_rate"]),
        "--epochs",
        str(epochs),
        "--num_workers",
        str(num_workers),
        "--train_topk",
        str(train_topk),
        "--valid_topk",
        str(valid_topk),
        "--backbone",
        cfg["backbone"],
        "--output",
        str(output_dir),
        "--num_beams",
        str(paper["num_beams"]),
        "--use_tasks_prompts",
        "--batch_size",
        str(prof["micro_batch_size"]),
        "--valid_batch_size",
        str(prof["micro_batch_size"]),
        "--tasks",
        ",".join(tasks),
        "--feature",
        cfg["vision_feature"],
        "--n_boxes",
        str(cfg["n_boxes"]),
        "--downsample",
        "--image_size",
        f"({cfg['image_size'][0]},{cfg['image_size'][1]})",
        "--seed",
        str(paper["seed"]),
    ]

    if prof.get("fp16", False):
        cmd.append("--fp16")

    if method == "dora":
        cmd.extend(["--use_dora", "--lora_settings", "--lora_dim", str(paper["rank"]), "--lora_alpha", str(paper["alpha"])])
    elif method == "lora":
        cmd.extend(["--use_lora", "--lora_settings", "--lora_dim", str(paper["rank"]), "--lora_alpha", str(paper["alpha"])])

    if paper.get("unfreeze_bias", False) and method != "ft":
        cmd.append("--unfreeze_bias")
    if paper.get("unfreeze_layer_norms", False) and method != "ft":
        cmd.append("--unfreeze_layer_norms")
    if not detach_norm and method == "dora":
        cmd.append("--no_detach_norm")

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab launcher for VL-BART image/video multitask.")
    parser.add_argument("--modality", choices=["image", "video"], required=True)
    parser.add_argument("--method", choices=["dora", "lora", "ft"], default="dora")
    parser.add_argument("--profile", choices=["t4_15gb", "l4_24gb", "a100_40gb"], default="t4_15gb")
    parser.add_argument("--vendor_dir", type=Path, default=Path("/content/vendor"))
    parser.add_argument("--datasets_dir", type=Path, default=Path("/content/datasets"))
    parser.add_argument("--out_dir", type=Path, default=MULTIMODAL_ROOT / "results" / "vl_bart")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (e.g. 1 for pilot)")
    parser.add_argument("--tasks", type=str, default=None, help="Comma-separated subset of tasks (e.g. vqa,caption or gqa,nlvr)")
    parser.add_argument("--train_topk", type=int, default=-1, help="Cap training examples per task (e.g. 10000 for 12GB RAM Colab)")
    parser.add_argument("--valid_topk", type=int, default=-1, help="Cap validation examples per task (e.g. 1000)")
    parser.add_argument("--num_workers", type=int, default=None, help="Override dataloader workers (use 0 to minimize RAM)")
    parser.add_argument("--no_detach_norm", action="store_true", help="Disable detach norm (Table 7 ablation)")
    parser.add_argument("--dry_run", action="store_true", help="Print command & log planned run without executing")
    args = parser.parse_args()

    cfg_file = MULTIMODAL_ROOT / "configs" / f"vl_bart_{args.modality}.yaml"
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    run_id = make_run_id(f"vlbart_{args.modality}_{args.method}_{args.profile}")
    run_out = args.out_dir / run_id

    tasks_override = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None

    if args.dry_run:
        vlt5_dir = args.vendor_dir / "NVlabs_DoRA" / "image_video_text_understanding" / "VL-T5"
    else:
        repo_dir = ensure_nvlabs_repo(args.vendor_dir)
        vlt5_dir = repo_dir / "image_video_text_understanding" / "VL-T5"
        patches = patch_vlt5_repo(vlt5_dir)
        if patches:
            print("Patched VL-T5 for Colab:", patches)
        missing = verify_dataset_layout(args.datasets_dir, args.modality, tasks=tasks_override)
        if missing:
            raise FileNotFoundError(
                f"Missing required VL-BART {args.modality} dataset paths under {args.datasets_dir}: {missing}"
            )
        # VL-T5 expects ../datasets relative to VL-T5/ (i.e. image_video_text_understanding/datasets)
        expected_link = vlt5_dir.parent / "datasets"
        if expected_link.is_symlink():
            expected_link.unlink()
        if not expected_link.exists():
            os.symlink(args.datasets_dir.resolve(), expected_link)

    cmd = build_vl_bart_command(
        vlt5_dir=vlt5_dir,
        cfg=cfg,
        profile_name=args.profile,
        method=args.method,
        output_dir=run_out,
        epochs_override=args.epochs,
        detach_norm=not args.no_detach_norm,
        tasks_override=tasks_override,
        train_topk=args.train_topk,
        valid_topk=args.valid_topk,
        num_workers_override=args.num_workers,
    )
    cmd_str = " ".join(cmd)

    prof = cfg["colab_profiles"][args.profile]
    paper = cfg["paper_config"]
    effective = {
        **paper,
        **prof,
        "method": args.method,
        "detach_norm": not args.no_detach_norm,
        "epochs": args.epochs if args.epochs is not None else paper["epochs"],
        "train_topk": args.train_topk,
        "valid_topk": args.valid_topk,
        "num_workers": args.num_workers if args.num_workers is not None else prof["num_workers"],
    }
    is_exact = (
        prof["micro_batch_size"] == paper["effective_batch_size"]
        and (args.epochs is None or args.epochs == paper["epochs"])
        and args.train_topk == -1
        and args.valid_topk == -1
        and not prof.get("fp16", False)
    )
    dev_parts = []
    if prof["micro_batch_size"] != paper["effective_batch_size"] or prof.get("fp16", False):
        dev_parts.append(prof["notes"])
    if args.epochs is not None and args.epochs != paper["epochs"]:
        dev_parts.append(f"epochs={args.epochs} (paper={paper['epochs']})")
    if args.train_topk > 0:
        dev_parts.append(f"train_topk={args.train_topk}, valid_topk={args.valid_topk} (CPU RAM budget)")
    deviations_str = "; ".join(dev_parts) if dev_parts else "none"

    if args.dry_run:
        print("DRY RUN COMMAND:\n", cmd_str)
        log_path = save_run_record(
            args.out_dir / "runs",
            run_id=run_id,
            experiment=f"vl_bart_{args.modality}",
            method=args.method.upper(),
            status="planned_dry_run",
            provenance="self-run" if is_exact else "adjusted",
            seed=paper["seed"],
            paper_config=paper,
            effective_config=effective,
            metrics={},
            deviations=deviations_str,
            command=cmd_str,
        )
        print("Saved dry-run record:", log_path)
        return

    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = "true"
    env.setdefault("WANDB_MODE", "disabled")
    env["PYTHONPATH"] = f"{vlt5_dir / 'src'}:{env.get('PYTHONPATH', '')}"
    run_out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(vlt5_dir), env=env)
    elapsed = time.perf_counter() - t0

    save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment=f"vl_bart_{args.modality}",
        method=args.method.upper(),
        status="completed" if proc.returncode == 0 else "failed",
        provenance="self-run" if is_exact else "adjusted",
        seed=paper["seed"],
        paper_config=paper,
        effective_config=effective,
        metrics={"exit_code": proc.returncode},
        runtime_sec=elapsed,
        deviations=prof["notes"] if not is_exact else "none",
        artifacts={"output_dir": str(run_out)},
        command=cmd_str,
    )
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
