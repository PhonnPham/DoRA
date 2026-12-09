"""Colab-ready training launcher for NVlabs/DoRA LLaVA-1.5-7B (DoRA / LoRA).

Adapts NVlabs/DoRA's multi-GPU ``Dora_7b.sh`` to single-GPU Google Colab profiles
(A100 80GB, A100 40GB, L4 24GB 4-bit QDoRA fallback) while preserving effective
batch size = 16 and recording all config deviations in standardized run logs.
"""

from __future__ import annotations

import argparse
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
from vl_bart.run_vl_bart import ensure_nvlabs_repo


def build_llava_train_command(
    vit_dir: Path,
    cfg: Dict,
    *,
    method: str,
    profile_name: str,
    data_path: Path,
    image_folder: Path,
    projector_path: Path,
    output_dir: Path,
    max_steps: int | None = None,
) -> List[str]:
    paper = cfg["paper_config"]
    prof = cfg["colab_profiles"][profile_name]
    train_script = (
        "llava/train/train_mem_dora.py"
        if method == "dora"
        else "llava/train/train_mem.py"
    )

    cmd = [
        sys.executable,
        str(vit_dir / train_script),
        "--lora_enable",
        "True",
        "--lora_r",
        str(paper["rank"]),
        "--lora_alpha",
        str(paper["alpha"]),
        "--mm_projector_lr",
        str(paper["mm_projector_lr"]),
        "--model_name_or_path",
        cfg["model_name_or_path"],
        "--version",
        "v1",
        "--data_path",
        str(data_path),
        "--image_folder",
        str(image_folder),
        "--vision_tower",
        cfg["vision_tower"],
        "--pretrain_mm_mlp_adapter",
        str(projector_path),
        "--mm_projector_type",
        paper["mm_projector_type"],
        "--mm_vision_select_layer",
        "-2",
        "--mm_use_im_start_end",
        "False",
        "--mm_use_im_patch_token",
        "False",
        "--image_aspect_ratio",
        "pad",
        "--group_by_modality_length",
        "True",
        "--output_dir",
        str(output_dir),
        "--num_train_epochs",
        str(paper["epochs"]),
        "--per_device_train_batch_size",
        str(prof["per_device_batch_size"]),
        "--per_device_eval_batch_size",
        "4",
        "--gradient_accumulation_steps",
        str(prof["gradient_accumulation_steps"]),
        "--evaluation_strategy",
        "no",
        "--save_strategy",
        "steps",
        "--save_steps",
        "2000",
        "--save_total_limit",
        "2",
        "--learning_rate",
        str(paper["learning_rate"]),
        "--weight_decay",
        str(paper["weight_decay"]),
        "--warmup_ratio",
        str(paper["warmup_ratio"]),
        "--lr_scheduler_type",
        paper["lr_scheduler"],
        "--logging_steps",
        "10",
        "--model_max_length",
        str(paper["model_max_length"]),
        "--gradient_checkpointing",
        "True",
        "--dataloader_num_workers",
        "4",
        "--lazy_preprocess",
        "True",
        "--seed",
        str(paper["seed"]),
    ]

    if prof.get("bf16", False):
        cmd.extend(["--bf16", "True", "--tf32", "True"])
    else:
        cmd.extend(["--fp16", "True"])

    if prof.get("bits", 16) in (4, 8):
        cmd.extend(["--bits", str(prof["bits"])])

    if max_steps is not None:
        cmd.extend(["--max_steps", str(max_steps)])

    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab launcher for LLaVA-1.5-7B DoRA/LoRA fine-tuning.")
    parser.add_argument("--method", choices=["dora", "lora"], default="dora")
    parser.add_argument("--profile", choices=["a100_80gb", "a100_40gb", "l4_24gb"], default="a100_40gb")
    parser.add_argument("--vendor_dir", type=Path, default=Path("/content/vendor"))
    parser.add_argument("--data_path", type=Path, default=Path("/content/data/llava_v1_5_mix665k.json"))
    parser.add_argument("--image_folder", type=Path, default=Path("/content/data"))
    parser.add_argument(
        "--projector_path",
        type=Path,
        default=Path("/content/checkpoints/llava-v1.5-7b-pretrain/mm_projector.bin"),
    )
    parser.add_argument("--out_dir", type=Path, default=MULTIMODAL_ROOT / "results" / "llava")
    parser.add_argument("--max_steps", type=int, default=None, help="Set e.g. 50 for quick Colab pilot")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load((MULTIMODAL_ROOT / "configs" / "llava_1_5_7b.yaml").read_text(encoding="utf-8"))
    run_id = make_run_id(f"llava15_7b_{args.method}_{args.profile}")
    ckpt_out = args.out_dir / "checkpoints" / run_id

    if args.dry_run:
        vit_dir = args.vendor_dir / "NVlabs_DoRA" / "visual_instruction_tuning"
    else:
        repo_dir = ensure_nvlabs_repo(args.vendor_dir)
        vit_dir = repo_dir / "visual_instruction_tuning"
        for label, p in [("data_path", args.data_path), ("projector_path", args.projector_path)]:
            if not p.exists():
                raise FileNotFoundError(f"Missing {label}: {p}")

    cmd = build_llava_train_command(
        vit_dir=vit_dir,
        cfg=cfg,
        method=args.method,
        profile_name=args.profile,
        data_path=args.data_path,
        image_folder=args.image_folder,
        projector_path=args.projector_path,
        output_dir=ckpt_out,
        max_steps=args.max_steps,
    )
    cmd_str = " ".join(cmd)
    prof = cfg["colab_profiles"][args.profile]
    paper = cfg["paper_config"]
    is_exact = args.profile == "a100_80gb" and args.max_steps is None

    if args.dry_run:
        print("DRY RUN COMMAND:\n", cmd_str)
        log_path = save_run_record(
            args.out_dir / "runs",
            run_id=run_id,
            experiment="llava_1_5_7b",
            method=args.method.upper(),
            status="planned_dry_run",
            provenance="self-run" if is_exact else "adjusted",
            seed=paper["seed"],
            paper_config=paper,
            effective_config={**paper, **prof, "max_steps": args.max_steps},
            metrics={},
            deviations=prof["notes"] + (f" (max_steps={args.max_steps})" if args.max_steps else ""),
            command=cmd_str,
        )
        print("Saved dry-run record:", log_path)
        return

    ckpt_out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(vit_dir))
    elapsed = time.perf_counter() - t0

    save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment="llava_1_5_7b",
        method=args.method.upper(),
        status="completed" if proc.returncode == 0 else "failed",
        provenance="self-run" if is_exact else "adjusted",
        seed=paper["seed"],
        paper_config=paper,
        effective_config={**paper, **prof, "max_steps": args.max_steps},
        metrics={"exit_code": proc.returncode},
        runtime_sec=elapsed,
        deviations=prof["notes"] + (f" (max_steps={args.max_steps})" if args.max_steps else ""),
        artifacts={"checkpoint_dir": str(ckpt_out)},
        command=cmd_str,
    )
    if proc.returncode != 0:
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
