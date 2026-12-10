"""SDXL DreamBooth LoRA vs DoRA training and paired-seed image grid with Drive resume."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageDraw
from torchvision import transforms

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

DATASET_PRESETS = {
    "3d_icon": {
        "hf_id": "linoyts/3d_icon",
        "instance_prompt": "a TOK icon",
        "eval_prompt": "a TOK icon of an astronaut riding a horse, in the style of TOK",
    },
    "lego": {
        "hf_id": "merve/lego_sets_latest",
        "instance_prompt": "a lego set in the style of TOK",
        "eval_prompt": "a lego set in the style of TOK, an orange horse eating ramen",
    },
}


def make_image_tensors(dataset_id: str, resolution: int) -> list[torch.Tensor]:
    ds = load_dataset(dataset_id, split="train")
    tfm = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    tensors = []
    for row in ds:
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        tensors.append(tfm(img.convert("RGB")))
    return tensors


def _load_sdxl_pipe(model_id: str, weight_dtype: torch.dtype) -> StableDiffusionXLPipeline:
    if weight_dtype == torch.float16:
        try:
            return StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=weight_dtype, variant="fp16")
        except (ValueError, OSError):
            pass
    return StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=weight_dtype)


def encode_sdxl_prompt(pipe: StableDiffusionXLPipeline, prompt: str, device: torch.device):
    with torch.no_grad():
        prompt_embeds, _, pooled_prompt_embeds, _ = pipe.encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=False,
        )
    return prompt_embeds, pooled_prompt_embeds


def train_one_method(method: str, args: argparse.Namespace) -> Path:
    timer = RunTimer()
    preset = DATASET_PRESETS[args.preset]
    run_name = f"{args.preset}_{method}_res{args.resolution}_r{args.rank}_s{args.seed}"
    run_dir = resolve_run_dir("sdxl_dreambooth", run_name, args.drive_root)
    ckpt_root = run_dir / "checkpoints"
    final_dir = run_dir / "final_lora"
    atomic_write_json(run_dir / "config.json", {**vars(args), "method": method, **preset})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    if not (final_dir / "adapter_config.json").exists():
        pipe = _load_sdxl_pipe(args.model_id, weight_dtype)
        pipe.to(device)
        prompt_embeds, pooled_embeds = encode_sdxl_prompt(pipe, preset["instance_prompt"], device)
        vae: AutoencoderKL = pipe.vae
        unet: UNet2DConditionModel = pipe.unet
        noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

        vae.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
        pipe.text_encoder_2.requires_grad_(False)
        unet.requires_grad_(False)
        if args.gradient_checkpointing:
            unet.enable_gradient_checkpointing()

        # Precompute latents once and drop text encoders/VAE during UNet training to save VRAM.
        images = make_image_tensors(preset["hf_id"], args.resolution)
        latents_cache: list[torch.Tensor] = []
        vae.to(dtype=torch.float32)
        with torch.no_grad():
            for img in images:
                lat = vae.encode(img.unsqueeze(0).to(device=device, dtype=torch.float32)).latent_dist.sample()
                latents_cache.append((lat * vae.config.scaling_factor).to(dtype=weight_dtype).cpu())

        del pipe.text_encoder, pipe.text_encoder_2, pipe.vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            use_dora=(method == "dora"),
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        start_step = 0
        resume_state = None
        latest = find_latest_checkpoint(ckpt_root)
        if latest is not None and (latest / "trainer_state.pt").exists():
            unet = PeftModel.from_pretrained(unet, str(latest), is_trainable=True)
            resume_state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=False)
            start_step = int(resume_state["step"])
            print(f"[resume] Resumed {method} at step {start_step}/{args.max_train_steps}")
        else:
            unet = get_peft_model(unet, lora_cfg)

        trainable = [p for p in unet.parameters() if p.requires_grad]
        try:
            import bitsandbytes as bnb  # type: ignore

            optimizer = bnb.optim.AdamW8bit(trainable, lr=args.lr) if args.use_8bit_adam else torch.optim.AdamW(
                trainable, lr=args.lr
            )
        except Exception:
            optimizer = torch.optim.AdamW(trainable, lr=args.lr)

        gen = torch.Generator().manual_seed(args.seed)
        if resume_state is not None:
            optimizer.load_state_dict(resume_state["optimizer_state"])
            if "gen_state" in resume_state:
                gen.set_state(resume_state["gen_state"])

        add_time_ids = torch.tensor(
            [[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]],
            device=device,
            dtype=weight_dtype,
        )
        added_cond = {"text_embeds": pooled_embeds.to(weight_dtype), "time_ids": add_time_ids}

        unet.train()
        for step in range(start_step + 1, args.max_train_steps + 1):
            idx = int(torch.randint(0, len(latents_cache), (1,), generator=gen).item())
            latents = latents_cache[idx].to(device=device, dtype=weight_dtype)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            model_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds.to(weight_dtype),
                added_cond_kwargs=added_cond,
            ).sample
            loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % 25 == 0 or step == args.max_train_steps:
                print(f"[{method}] step {step}/{args.max_train_steps} | loss={loss.item():.4f}")

            if step % args.save_steps == 0 and step < args.max_train_steps:
                ckpt_dir = ckpt_root / f"checkpoint-{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(str(ckpt_dir))
                tmp_state = ckpt_dir / "trainer_state.pt.tmp"
                torch.save(
                    {"step": step, "optimizer_state": optimizer.state_dict(), "gen_state": gen.get_state()},
                    tmp_state,
                )
                os.replace(tmp_state, ckpt_dir / "trainer_state.pt")
                prune_old_checkpoints(ckpt_root, keep_last=2)
                print(f"[checkpoint] Saved {ckpt_dir}")

        final_dir.mkdir(parents=True, exist_ok=True)
        unet.save_pretrained(str(final_dir))
        del unet
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Generate evaluation images using identical seeds (resuming any missing seeds).
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    missing_seeds = [s for s in args.eval_seeds if not (samples_dir / f"seed_{s}.png").exists()]
    if missing_seeds:
        eval_pipe = _load_sdxl_pipe(args.model_id, weight_dtype)
        eval_pipe.unet = PeftModel.from_pretrained(eval_pipe.unet, str(final_dir))
        eval_pipe.to(device)
        if hasattr(eval_pipe, "upcast_vae") and weight_dtype == torch.float16:
            eval_pipe.upcast_vae()
        for seed in missing_seeds:
            g = torch.Generator(device=device).manual_seed(seed)
            image = eval_pipe(
                prompt=args.eval_prompt or preset["eval_prompt"],
                num_inference_steps=args.num_inference_steps,
                height=args.resolution,
                width=args.resolution,
                generator=g,
            ).images[0]
            tmp_img = samples_dir / f"seed_{seed}.png.tmp"
            image.save(tmp_img, format="PNG")
            os.replace(tmp_img, samples_dir / f"seed_{seed}.png")
            print(f"[sample] Saved {method} seed={seed}")
        del eval_pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = {
        "preset": args.preset,
        "method": method,
        "resolution": args.resolution,
        "max_train_steps": args.max_train_steps,
        "rank": args.rank,
        "elapsed_sec": timer.elapsed_sec(),
        **collect_gpu_stats(),
    }
    atomic_write_json(run_dir / "metrics.json", metrics)
    return run_dir


def build_comparison_grid(lora_dir: Path, dora_dir: Path, seeds: list[int], out_path: Path) -> None:
    cols = len(seeds)
    sample_img = Image.open(lora_dir / "samples" / f"seed_{seeds[0]}.png")
    w, h = sample_img.size
    header_h = 36
    canvas = Image.new("RGB", (cols * w, 2 * h + 2 * header_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for row_idx, (label, rdir) in enumerate([("LoRA", lora_dir), ("DoRA", dora_dir)]):
        y_top = row_idx * (h + header_h)
        draw.text((12, y_top + 8), f"{label} (same prompt & seeds)", fill=(0, 0, 0))
        for col_idx, seed in enumerate(seeds):
            img = Image.open(rdir / "samples" / f"seed_{seed}.png")
            canvas.paste(img, (col_idx * w, y_top + header_h))
    tmp = out_path.with_suffix(".png.tmp")
    canvas.save(tmp, format="PNG")
    os.replace(tmp, out_path)
    print(f"[grid] Saved side-by-side comparison to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SDXL DreamBooth LoRA vs DoRA with Drive resume.")
    parser.add_argument("--preset", choices=tuple(DATASET_PRESETS.keys()), default="3d_icon")
    parser.add_argument("--method", choices=("lora", "dora", "both"), default="both")
    parser.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--resolution", type=int, default=768)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_train_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--eval_seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--eval_prompt", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--drive_root", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = ("lora", "dora") if args.method == "both" else (args.method,)
    dirs = {m: train_one_method(m, args) for m in methods}
    if "lora" in dirs and "dora" in dirs:
        grid_path = dirs["dora"].parent / f"{args.preset}_lora_vs_dora_grid.png"
        build_comparison_grid(dirs["lora"], dirs["dora"], args.eval_seeds, grid_path)


if __name__ == "__main__":
    main()
