"""SDXL DreamBooth LoRA vs DoRA training and paired-seed image grid with Drive resume."""

from __future__ import annotations

import argparse
import contextlib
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
        "instance_prompt": "3d icon in the style of TOK",
        "eval_prompt": "a TOK icon of an astronaut riding a horse, in the style of TOK",
    },
    "lego": {
        "hf_id": "merve/lego_sets_latest",
        "instance_prompt": "a lego set in the style of TOK",
        "eval_prompt": "a lego set in the style of TOK, an orange horse eating ramen",
    },
}

CAPTION_COLUMNS = ("prompt", "text", "caption")
TEXT_ENCODER_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]
UNET_TARGETS = ["to_k", "to_q", "to_v", "to_out.0"]


def resolve_sample_prompt(row: dict, fallback_prompt: str, use_captions: bool) -> str:
    """Use dataset caption when available while ensuring the TOK trigger stays present."""
    if not use_captions:
        return fallback_prompt
    for col in CAPTION_COLUMNS:
        raw = row.get(col)
        if isinstance(raw, str) and raw.strip():
            caption = raw.strip()
            return caption if "TOK" in caption else f"{fallback_prompt}, {caption}"
    return fallback_prompt


def load_image_prompt_pairs(
    dataset_id: str,
    resolution: int,
    fallback_prompt: str,
    use_captions: bool = True,
) -> list[tuple[torch.Tensor, str]]:
    ds = load_dataset(dataset_id, split="train")
    tfm = transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )
    pairs: list[tuple[torch.Tensor, str]] = []
    for row in ds:
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(img)
        prompt = resolve_sample_prompt(row, fallback_prompt, use_captions=use_captions)
        pairs.append((tfm(img.convert("RGB")), prompt))
    return pairs


def _load_sdxl_pipe(model_id: str, weight_dtype: torch.dtype) -> StableDiffusionXLPipeline:
    if weight_dtype in (torch.float16, torch.bfloat16):
        try:
            return StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=weight_dtype, variant="fp16")
        except (ValueError, OSError):
            pass
    return StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=weight_dtype)


def encode_sdxl_prompt_trainable(
    tokenizers: tuple,
    text_encoders: tuple,
    prompt: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode prompt through both SDXL CLIP encoders while preserving gradients when training them."""
    prompt_embeds_list: list[torch.Tensor] = []
    pooled_prompt_embeds: torch.Tensor | None = None
    for tok, enc in zip(tokenizers, text_encoders):
        ids = tok(
            prompt,
            padding="max_length",
            max_length=tok.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        outputs = enc(ids, output_hidden_states=True)
        pooled_prompt_embeds = outputs[0]
        prompt_embeds_list.append(outputs.hidden_states[-2])
    assert pooled_prompt_embeds is not None
    return torch.concat(prompt_embeds_list, dim=-1), pooled_prompt_embeds


def train_one_method(method: str, args: argparse.Namespace) -> Path:
    timer = RunTimer()
    preset = DATASET_PRESETS[args.preset]
    te_tag = "_te" if args.train_text_encoder else ""
    run_name = f"{args.preset}_{method}_res{args.resolution}_r{args.rank}{te_tag}_s{args.seed}"
    run_dir = resolve_run_dir("sdxl_dreambooth", run_name, args.drive_root)
    ckpt_root = run_dir / "checkpoints"
    final_dir = run_dir / "final_lora"
    atomic_write_json(run_dir / "config.json", {**vars(args), "method": method, **preset})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        weight_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        weight_dtype = torch.float32

    if not (final_dir / "adapter_config.json").exists():
        pipe = _load_sdxl_pipe(args.model_id, weight_dtype)
        pipe.to(device)
        vae: AutoencoderKL = pipe.vae
        unet: UNet2DConditionModel = pipe.unet
        text_encoder = pipe.text_encoder
        text_encoder_2 = pipe.text_encoder_2
        tokenizers = (pipe.tokenizer, pipe.tokenizer_2)
        noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        unet.requires_grad_(False)
        if args.gradient_checkpointing:
            unet.enable_gradient_checkpointing()

        # Precompute image latents once and drop VAE to save VRAM.
        pairs = load_image_prompt_pairs(
            preset["hf_id"],
            args.resolution,
            args.instance_prompt or preset["instance_prompt"],
            use_captions=not args.no_captions,
        )
        print(f"[{method}] Loaded {len(pairs)} images. Sample prompts: {[p for _, p in pairs[:2]]}")

        latents_cache: list[torch.Tensor] = []
        prompts_cache: list[str] = []
        vae.to(dtype=torch.float32)
        with torch.no_grad():
            for img, prompt in pairs:
                lat = vae.encode(img.unsqueeze(0).to(device=device, dtype=torch.float32)).latent_dist.sample()
                latents_cache.append((lat * vae.config.scaling_factor).to(dtype=weight_dtype).cpu())
                prompts_cache.append(prompt)

        del pipe.vae
        embed_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if not args.train_text_encoder:
            with torch.no_grad():
                for prompt in set(prompts_cache):
                    pe, pool = encode_sdxl_prompt_trainable(tokenizers, (text_encoder, text_encoder_2), prompt, device)
                    embed_cache[prompt] = (pe.to(dtype=weight_dtype).cpu(), pool.to(dtype=weight_dtype).cpu())
            del pipe.text_encoder, pipe.text_encoder_2, text_encoder, text_encoder_2
            text_encoder = None
            text_encoder_2 = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        unet_lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            use_dora=(method == "dora"),
            target_modules=UNET_TARGETS,
        )
        te_lora_cfg = LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            use_dora=False,
            target_modules=TEXT_ENCODER_TARGETS,
        )

        if args.train_text_encoder:
            text_encoder.to(dtype=torch.float32)
            text_encoder_2.to(dtype=torch.float32)

        start_step = 0
        resume_state = None
        latest = find_latest_checkpoint(ckpt_root)
        if latest is not None and (latest / "trainer_state.pt").exists():
            unet = PeftModel.from_pretrained(unet, str(latest), is_trainable=True)
            if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
                text_encoder = PeftModel.from_pretrained(text_encoder, str(latest / "text_encoder"), is_trainable=True)
                text_encoder_2 = PeftModel.from_pretrained(
                    text_encoder_2, str(latest / "text_encoder_2"), is_trainable=True
                )
            resume_state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=False)
            start_step = int(resume_state["step"])
            print(f"[resume] Resumed {method} at step {start_step}/{args.max_train_steps}")
        else:
            unet = get_peft_model(unet, unet_lora_cfg)
            if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
                text_encoder = get_peft_model(text_encoder, te_lora_cfg)
                text_encoder_2 = get_peft_model(text_encoder_2, te_lora_cfg)

        unet_trainable = [p for p in unet.parameters() if p.requires_grad]
        param_groups = [{"params": unet_trainable, "lr": args.lr}]
        all_trainable = list(unet_trainable)
        if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
            te_trainable = [p for p in text_encoder.parameters() if p.requires_grad] + [
                p for p in text_encoder_2.parameters() if p.requires_grad
            ]
            param_groups.append({"params": te_trainable, "lr": args.text_encoder_lr})
            all_trainable.extend(te_trainable)

        for param in all_trainable:
            param.data = param.data.to(dtype=torch.float32)

        try:
            import bitsandbytes as bnb  # type: ignore

            optimizer = (
                bnb.optim.AdamW8bit(param_groups) if args.use_8bit_adam else torch.optim.AdamW(param_groups)
            )
        except Exception:
            optimizer = torch.optim.AdamW(param_groups)

        scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and weight_dtype == torch.float16))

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

        unet.train()
        if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
            text_encoder.train()
            text_encoder_2.train()

        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=weight_dtype)
            if torch.cuda.is_available()
            else contextlib.nullcontext()
        )

        for step in range(start_step + 1, args.max_train_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(args.grad_accum):
                idx = int(torch.randint(0, len(latents_cache), (1,), generator=gen).item())
                latents = latents_cache[idx].to(device=device, dtype=weight_dtype)
                prompt = prompts_cache[idx]
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
                    prompt_embeds, pooled_embeds = encode_sdxl_prompt_trainable(
                        tokenizers, (text_encoder, text_encoder_2), prompt, device
                    )
                else:
                    pe_cpu, pool_cpu = embed_cache[prompt]
                    prompt_embeds = pe_cpu.to(device=device, dtype=weight_dtype)
                    pooled_embeds = pool_cpu.to(device=device, dtype=weight_dtype)

                with autocast_ctx:
                    added_cond = {"text_embeds": pooled_embeds.to(weight_dtype), "time_ids": add_time_ids}
                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds.to(weight_dtype),
                        added_cond_kwargs=added_cond,
                    ).sample
                    loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean") / args.grad_accum

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss ({loss.item()}) detected at step {step}")

                scaler.scale(loss).backward()
                accum_loss += float(loss.item())

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()

            if step % 25 == 0 or step == args.max_train_steps:
                print(f"[{method}] step {step}/{args.max_train_steps} | loss={accum_loss:.4f}")

            if step % args.save_steps == 0 and step < args.max_train_steps:
                ckpt_dir = ckpt_root / f"checkpoint-{step}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(str(ckpt_dir))
                if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
                    text_encoder.save_pretrained(str(ckpt_dir / "text_encoder"))
                    text_encoder_2.save_pretrained(str(ckpt_dir / "text_encoder_2"))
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
        if args.train_text_encoder and text_encoder is not None and text_encoder_2 is not None:
            text_encoder.save_pretrained(str(final_dir / "text_encoder"))
            text_encoder_2.save_pretrained(str(final_dir / "text_encoder_2"))
        del unet, text_encoder, text_encoder_2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Generate evaluation images using identical seeds (resuming any missing seeds).
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    missing_seeds = [s for s in args.eval_seeds if not (samples_dir / f"seed_{s}.png").exists()]
    if missing_seeds:
        eval_pipe = _load_sdxl_pipe(args.model_id, weight_dtype)
        eval_pipe.unet = PeftModel.from_pretrained(eval_pipe.unet, str(final_dir))
        if (final_dir / "text_encoder").exists():
            eval_pipe.text_encoder = PeftModel.from_pretrained(eval_pipe.text_encoder, str(final_dir / "text_encoder"))
        if (final_dir / "text_encoder_2").exists():
            eval_pipe.text_encoder_2 = PeftModel.from_pretrained(
                eval_pipe.text_encoder_2, str(final_dir / "text_encoder_2")
            )
        eval_pipe.to(device=device, dtype=weight_dtype)
        # Keep VAE in native pipeline dtype so diffusers handles any fp16 force_upcast cleanly.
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
        "grad_accum": args.grad_accum,
        "train_text_encoder": args.train_text_encoder,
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
    parser.add_argument("--text_encoder_lr", type=float, default=1e-5)
    parser.add_argument("--train_text_encoder", action="store_true")
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=500)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--eval_seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--instance_prompt", default=None)
    parser.add_argument("--eval_prompt", default=None)
    parser.add_argument("--no_captions", action="store_true")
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
        te_tag = "_te" if args.train_text_encoder else ""
        grid_path = dirs["dora"].parent / f"{args.preset}{te_tag}_lora_vs_dora_grid.png"
        build_comparison_grid(dirs["lora"], dirs["dora"], args.eval_seeds, grid_path)


if __name__ == "__main__":
    main()
