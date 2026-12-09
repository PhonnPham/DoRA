"""Self-contained LLaVA-1.5-7B DoRA injection & multimodal forward/backward pilot.

Verifies all LLaVA-specific DoRA mechanics without requiring a 7B download locally:
  - Frozen CLIP vision tower + trainable mlp2x_gelu projector (lr=2e-5)
  - DoRA injected into all 7 LLaMA linear modules:
      q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj
  - Separate optimizer param groups (mm_projector_lr=2e-5 vs adapter_lr=2e-4)
  - Exact merge/unmerge numerical equivalence & peak VRAM measurement
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from dora import (
    AdapterConfig,
    count_parameters,
    inject_adapters,
    merge_adapters,
    unmerge_adapters,
)
from scripts.run_logger import make_run_id, save_run_record

LLAVA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "up_proj",
    "down_proj",
    "gate_proj",
)


class TinyLlamaBlock(nn.Module):
    def __init__(self, hidden_size: int = 256, intermediate_size: int = 688) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (x.size(-1) ** 0.5), dim=-1)
        x = x + self.o_proj(attn @ v)
        h2 = self.norm2(x)
        mlp = self.down_proj(torch.nn.functional.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class TinyLLaVA(nn.Module):
    """Mirrors LLaVA-1.5-7B structure: frozen CLIP tower + mlp2x_gelu projector + LLaMA layers."""

    def __init__(
        self,
        hidden_size: int = 256,
        intermediate_size: int = 688,
        n_layers: int = 4,
        vision_dim: int = 1024,
        vocab_size: int = 1024,
    ) -> None:
        super().__init__()
        self.vision_tower = nn.Sequential(nn.Linear(vision_dim, vision_dim), nn.GELU())
        self.mm_projector = nn.Sequential(
            nn.Linear(vision_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [TinyLlamaBlock(hidden_size, intermediate_size) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.vocab_size = vocab_size
        self.vision_dim = vision_dim

    def forward(
        self,
        image_tokens: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            vis_feat = self.vision_tower(image_tokens)
        vis_emb = self.mm_projector(vis_feat)
        txt_emb = self.embed_tokens(input_ids)
        x = torch.cat([vis_emb, txt_emb], dim=1)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(x[:, vis_emb.size(1) :, :])
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone LLaVA-1.5 DoRA pilot.")
    parser.add_argument("--method", choices=["dora", "lora"], default="dora")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=MULTIMODAL_ROOT / "results" / "pilot_llava",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TinyLLaVA()
    cfg = AdapterConfig(
        method=args.method,
        r=args.rank,
        alpha=args.alpha,
        dropout=args.dropout,
        detach_norm=True,
        target_modules=LLAVA_TARGET_MODULES,
        unfreeze_bias=False,
        unfreeze_layer_norms=False,
        extra_trainable_patterns=("mm_projector",),
    )
    replaced = inject_adapters(model, cfg)
    assert len(replaced) == 4 * len(LLAVA_TARGET_MODULES), f"Expected 28 layers, got {len(replaced)}"
    stats = count_parameters(model)

    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    mm_params = [p for n, p in model.named_parameters() if p.requires_grad and "mm_projector" in n]
    adapter_params = [p for n, p in model.named_parameters() if p.requires_grad and "mm_projector" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": adapter_params, "lr": 2e-4},
            {"params": mm_params, "lr": 2e-5},
        ],
        weight_decay=0.0,
    )

    image_tokens = torch.randn(args.batch_size, 16, model.vision_dim, device=device)
    input_ids = torch.randint(0, model.vocab_size, (args.batch_size, 24), device=device)
    labels = input_ids.clone()

    t0 = time.perf_counter()
    losses = []
    model.train()
    for _ in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(image_tokens, input_ids, labels=labels)["loss"]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    # Verify merge/unmerge numerical equivalence
    model.eval()
    with torch.no_grad():
        pre_merge = model(image_tokens, input_ids)["logits"].cpu()
    merge_adapters(model)
    with torch.no_grad():
        post_merge = model(image_tokens, input_ids)["logits"].cpu()
    merge_diff = float((pre_merge - post_merge).abs().max().item())
    unmerge_adapters(model)

    summary = {
        "method": args.method.upper(),
        "replaced_layers": len(replaced),
        "target_modules": list(LLAVA_TARGET_MODULES),
        "params": stats,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "merge_max_abs_diff": merge_diff,
        "runtime_sec": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram_gb, 4),
    }

    run_id = make_run_id(f"llava_pilot_{args.method}")
    log_path = save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment="llava_1_5_7b_pilot",
        method=args.method.upper(),
        status="pilot",
        provenance="pilot",
        seed=args.seed,
        paper_config={
            "rank": 128,
            "alpha": 256,
            "dropout": 0.05,
            "lr": 2e-4,
            "mm_projector_lr": 2e-5,
            "target_modules": list(LLAVA_TARGET_MODULES),
        },
        effective_config=vars(args) | {"out_dir": str(args.out_dir)},
        metrics=summary,
        peak_vram_gb=peak_vram_gb,
        runtime_sec=elapsed,
        deviations="TinyLLaVA structural pilot (4 layers, 28 target projections + mm_projector).",
    )
    print(json.dumps({"run_log": str(log_path), **summary}, indent=2))


if __name__ == "__main__":
    main()
