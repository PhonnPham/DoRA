"""Table 7 Controlled Memory Benchmark: DoRA with vs without detach norm on VL-BART.

Measures peak GPU VRAM (torch.cuda.max_memory_allocated) and step latency under
identical model, device, batch size, sequence length, and seed, comparing:
  - detach_norm=False  ("DoRA w/o modification", paper: 23.4 GB, avg 77.3)
  - detach_norm=True   ("DoRA", paper: 20.5 GB [-12.4%], avg 77.4)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from dora import AdapterConfig, count_parameters, inject_adapters
from scripts.run_logger import make_run_id, save_run_record


class TinyBartStandin(nn.Module):
    """Lightweight BART-shaped stand-in for offline/CPU tests when transformers is absent."""

    def __init__(self, d_model: int = 256, n_layers: int = 4, vocab_size: int = 1024) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q_proj": nn.Linear(d_model, d_model),
                        "k_proj": nn.Linear(d_model, d_model),
                        "v_proj": nn.Linear(d_model, d_model),
                        "out_proj": nn.Linear(d_model, d_model),
                        "fc1": nn.Linear(d_model, d_model * 4),
                        "fc2": nn.Linear(d_model * 4, d_model),
                        "norm1": nn.LayerNorm(d_model),
                        "norm2": nn.LayerNorm(d_model),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for blk in self.layers:
            h = blk["q_proj"](x) + blk["k_proj"](x) + blk["v_proj"](x)
            x = blk["norm1"](x + blk["out_proj"](h))
            x = blk["norm2"](x + blk["fc2"](torch.nn.functional.gelu(blk["fc1"](x))))
        logits = self.lm_head(x)
        return nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))


def build_vl_bart_backbone(use_pretrained: bool, tiny_fixture: bool) -> Tuple[nn.Module, int]:
    if tiny_fixture:
        return TinyBartStandin(d_model=256, n_layers=4, vocab_size=1024), 1024

    from transformers import BartConfig, BartForConditionalGeneration

    if use_pretrained:
        model = BartForConditionalGeneration.from_pretrained("facebook/bart-base")
    else:
        # Exact facebook/bart-base architecture (6 enc + 6 dec layers, d_model=768) without download.
        cfg = BartConfig(
            vocab_size=50265,
            d_model=768,
            encoder_layers=6,
            decoder_layers=6,
            encoder_attention_heads=12,
            decoder_attention_heads=12,
            encoder_ffn_dim=3072,
            decoder_ffn_dim=3072,
        )
        model = BartForConditionalGeneration(cfg)
    return model, model.config.vocab_size


def benchmark_variant(
    *,
    detach_norm: bool,
    batch_size: int,
    seq_len: int,
    steps: int,
    rank: int,
    alpha: float,
    use_pretrained: bool,
    tiny_fixture: bool,
    fp16: bool,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model, vocab_size = build_vl_bart_backbone(use_pretrained=use_pretrained, tiny_fixture=tiny_fixture)
    adapter_cfg = AdapterConfig(
        method="dora",
        r=rank,
        alpha=alpha,
        dropout=0.0,
        detach_norm=detach_norm,
        target_modules=("q_proj", "k_proj"),
        unfreeze_bias=True,
        unfreeze_layer_norms=True,
    )
    replaced = inject_adapters(model, adapter_cfg)
    param_stats = count_parameters(model)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    use_amp = fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if device.type == "cuda" else None

    t0 = time.perf_counter()
    losses = []
    for _ in range(steps):
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda" and use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss if hasattr(out, "loss") else out
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss if hasattr(out, "loss") else out
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach().cpu()))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    else:
        peak_vram_gb = 0.0

    elapsed = time.perf_counter() - t0
    del model, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "detach_norm": detach_norm,
        "replaced_layers": len(replaced),
        "params": param_stats,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "peak_vram_gb": round(peak_vram_gb, 4),
        "avg_step_ms": round(1000.0 * elapsed / max(steps, 1), 2),
        "final_loss": round(losses[-1], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Table 7 VL-BART detach_norm VRAM benchmark.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=128.0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--use_pretrained", action="store_true")
    parser.add_argument("--tiny_fixture", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=MULTIMODAL_ROOT / "results" / "table7",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_no_detach = benchmark_variant(
        detach_norm=False,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        rank=args.rank,
        alpha=args.alpha,
        use_pretrained=args.use_pretrained,
        tiny_fixture=args.tiny_fixture,
        fp16=args.fp16,
        device=device,
        seed=args.seed,
    )
    res_detach = benchmark_variant(
        detach_norm=True,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        steps=args.steps,
        rank=args.rank,
        alpha=args.alpha,
        use_pretrained=args.use_pretrained,
        tiny_fixture=args.tiny_fixture,
        fp16=args.fp16,
        device=device,
        seed=args.seed,
    )

    v0 = res_no_detach["peak_vram_gb"]
    v1 = res_detach["peak_vram_gb"]
    delta_pct = round(100.0 * (v1 - v0) / v0, 2) if v0 > 0 else None

    summary = {
        "device": str(device),
        "dora_no_detach": res_no_detach,
        "dora_detach": res_detach,
        "vram_delta_pct": delta_pct,
        "paper_reference": {
            "dora_no_detach_vram_gb": 23.4,
            "dora_detach_vram_gb": 20.5,
            "paper_vram_delta_pct": -12.4,
            "paper_avg_no_detach": 77.3,
            "paper_avg_detach": 77.4,
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "table7_vram_comparison.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    run_id = make_run_id("table7_vlbart_vram")
    save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment="table7_vl_bart_detach_norm",
        method="DoRA_detach_ablation",
        status="pilot" if args.tiny_fixture else "completed",
        provenance="pilot" if args.tiny_fixture else ("self-run" if args.batch_size == 300 else "adjusted"),
        seed=args.seed,
        paper_config={"batch_size": 300, "rank": 128, "alpha": 128, "target_modules": ["q_proj", "k_proj"]},
        effective_config=vars(args) | {"out_dir": str(args.out_dir)},
        metrics=summary,
        peak_vram_gb=v1,
        deviations=(
            "none"
            if (args.batch_size == 300 and not args.tiny_fixture)
            else f"batch_size={args.batch_size}, tiny_fixture={args.tiny_fixture}, fp16={args.fp16}"
        ),
        artifacts={"summary_json": str(out_json)},
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
