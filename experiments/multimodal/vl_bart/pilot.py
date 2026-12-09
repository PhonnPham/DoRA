"""Self-contained VL-BART pilot + §3 weight decomposition runner (FT vs LoRA vs DoRA).

Supports two modes:
  1. ``--tiny_fixture`` (default offline smoke test): fast multi-layer BART-shaped
     Vision-Language model on synthetic multimodal VQA/GQA/NLVR2/Caption fixtures.
     Verifies data -> forward -> backward -> checkpoint -> merge -> metric -> Fig 2/7.
  2. ``--use_pretrained`` (Colab GPU mode): loads ``facebook/bart-base`` with a
     CLIP-ResNet101 visual feature projector (2048 -> 768, 36 boxes) and runs full
     step-by-step FT, LoRA, and DoRA trajectories for §3 Q/V ΔM/ΔD analysis.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from analysis.delta_md import (
    LayerDeltaPoint,
    analyze_method_trajectory,
    save_delta_analysis,
    summarize_correlations,
)
from analysis.plot_fig2_fig7 import load_delta_csv, plot_module_figure
from dora import (
    AdapterConfig,
    count_parameters,
    inject_adapters,
    merge_adapters,
    unmerge_adapters,
)
from dora.inject import extract_effective_weights
from scripts.run_logger import make_run_id, save_run_record


class TinyVLBartBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn = torch.softmax((q @ k.transpose(-1, -2)) / (x.size(-1) ** 0.5), dim=-1)
        x = self.norm1(x + self.out_proj(attn @ v))
        x = self.norm2(x + self.fc2(torch.nn.functional.gelu(self.fc1(x))))
        return x


class TinyVLBart(nn.Module):
    """Compact VL-BART mirror: visual projector (2048->d) + stacked Q/K/V/O blocks + LM head."""

    def __init__(self, d_model: int = 128, n_layers: int = 6, vocab_size: int = 512, vis_dim: int = 2048) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.visual_embedding = nn.Sequential(
            nn.Linear(vis_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.layers = nn.ModuleList([TinyVLBartBlock(d_model) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        vis_feats: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        txt = self.embed(input_ids)
        vis = self.visual_embedding(vis_feats)
        x = torch.cat([vis, txt], dim=1)
        for layer in self.layers:
            x = layer(x)
        txt_h = x[:, vis.size(1) :, :]
        logits = self.lm_head(txt_h)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            out["loss"] = nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return out


class PretrainedVLBartWrapper(nn.Module):
    """Wraps HuggingFace ``facebook/bart-base`` with a CLIP-ResNet101 2048-d visual projector."""

    def __init__(self, model_name: str = "facebook/bart-base", vis_dim: int = 2048) -> None:
        super().__init__()
        from transformers import BartForConditionalGeneration  # type: ignore[import-not-found]

        self.bart = BartForConditionalGeneration.from_pretrained(model_name)
        d_model = self.bart.config.d_model
        self.vocab_size: int = int(self.bart.config.vocab_size)
        self.visual_embedding = nn.Sequential(
            nn.Linear(vis_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        vis_feats: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        txt_emb = self.bart.model.shared(input_ids)
        vis_emb = self.visual_embedding(vis_feats)
        inputs_embeds = torch.cat([vis_emb, txt_emb], dim=1)
        if labels is not None:
            out = self.bart(inputs_embeds=inputs_embeds, labels=labels)
        else:
            out = self.bart(inputs_embeds=inputs_embeds, decoder_input_ids=input_ids)
        return {"logits": out.logits, "loss": out.loss}


def make_synthetic_multitask_batches(
    vocab_size: int,
    n_boxes: int = 36,
    vis_dim: int = 2048,
    batch_size: int = 8,
    seq_len: int = 16,
    n_batches: int = 16,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministic multi-task fixture batches spanning VQA, GQA, NLVR2, Caption."""
    g = torch.Generator().manual_seed(seed)
    tasks = ["vqa", "gqa", "nlvr", "caption"]
    batches: List[Dict[str, Any]] = []
    for i in range(n_batches):
        task = tasks[i % len(tasks)]
        # Make visual features softly correlated with target tokens so training genuinely improves accuracy.
        class_ids = torch.randint(1, min(32, vocab_size - 1), (batch_size,), generator=g)
        vis_feats = torch.randn(batch_size, n_boxes, vis_dim, generator=g) * 0.2
        for b in range(batch_size):
            c = int(class_ids[b])
            vis_feats[b, :, c % vis_dim] += 2.0
        input_ids = torch.randint(1, vocab_size, (batch_size, seq_len), generator=g)
        input_ids[:, 0] = (i % len(tasks)) + 1  # task prompt token
        labels = input_ids.clone()
        labels[:, -1] = class_ids
        batches.append(
            {
                "task": task,
                "input_ids": input_ids,
                "vis_feats": vis_feats,
                "labels": labels,
            }
        )
    return batches


@torch.no_grad()
def evaluate_pilot(model: nn.Module, batches: List[Dict[str, Any]], device: torch.device) -> Dict[str, float]:
    model.eval()
    per_task_correct: Dict[str, int] = {}
    per_task_total: Dict[str, int] = {}
    for batch in batches:
        task = batch["task"]
        out = model(
            batch["input_ids"].to(device),
            batch["vis_feats"].to(device),
            labels=None,
        )
        preds = out["logits"][:, -1, :].argmax(dim=-1).cpu()
        gold = batch["labels"][:, -1]
        per_task_correct[task] = per_task_correct.get(task, 0) + int((preds == gold).sum().item())
        per_task_total[task] = per_task_total.get(task, 0) + int(gold.numel())

    metrics = {
        task: round(100.0 * per_task_correct[task] / max(per_task_total[task], 1), 2)
        for task in sorted(per_task_total.keys())
    }
    metrics["avg"] = round(sum(metrics.values()) / max(len(metrics), 1), 2)
    return metrics


def run_single_method_pilot(
    base_model: nn.Module,
    method: str,
    batches: List[Dict[str, Any]],
    *,
    rank: int,
    alpha: float,
    target_modules: Tuple[str, ...],
    total_steps: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> Tuple[Dict[str, Any], List[LayerDeltaPoint]]:
    torch.manual_seed(seed)
    model = copy.deepcopy(base_model)

    # Capture W_0 before injection for Q and V projections (§3 Eq. 2-4).
    w0_qv = extract_effective_weights(model, target_suffixes=("q_proj", "v_proj"))

    cfg = AdapterConfig(
        method=method.lower(),
        r=rank,
        alpha=alpha,
        dropout=0.0,
        detach_norm=True,
        target_modules=target_modules,
        unfreeze_bias=(method.lower() != "ft"),
        unfreeze_layer_norms=(method.lower() != "ft"),
        extra_trainable_patterns=("visual_embedding",),
    )
    replaced = inject_adapters(model, cfg)
    param_stats = count_parameters(model)
    model.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    # 3 intermediate checkpoints + final checkpoint (matching DoRA v6 §3).
    ckpt_steps = sorted(
        {
            max(1, total_steps // 4),
            max(2, total_steps // 2),
            max(3, (3 * total_steps) // 4),
            total_steps,
        }
    )
    step_snapshots: List[Tuple[str, Dict[str, torch.Tensor]]] = []
    t0 = time.perf_counter()
    losses: List[float] = []

    model.train()
    for step in range(1, total_steps + 1):
        batch = batches[(step - 1) % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        out = model(
            batch["input_ids"].to(device),
            batch["vis_feats"].to(device),
            labels=batch["labels"].to(device),
        )
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

        if step in ckpt_steps:
            label = "final" if step == total_steps else f"step_{step}"
            snap = extract_effective_weights(model, target_suffixes=("q_proj", "v_proj"))
            step_snapshots.append((label, snap))

    runtime_sec = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )

    # Verify pre-merge vs post-merge numerical equivalence on real batch.
    model.eval()
    sample = batches[0]
    with torch.no_grad():
        pre_merge = model(sample["input_ids"].to(device), sample["vis_feats"].to(device))["logits"].cpu()
    if method.lower() in {"lora", "dora"}:
        merge_adapters(model)
        with torch.no_grad():
            post_merge = model(sample["input_ids"].to(device), sample["vis_feats"].to(device))["logits"].cpu()
        merge_max_diff = float((pre_merge - post_merge).abs().max().item())
        unmerge_adapters(model)
    else:
        merge_max_diff = 0.0

    eval_metrics = evaluate_pilot(model, batches[:4], device)
    delta_points = analyze_method_trajectory(w0_qv, step_snapshots, method=method, target_types=("Q", "V"))

    report = {
        "method": method,
        "replaced_layers": len(replaced),
        "params": param_stats,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "merge_max_abs_diff": merge_max_diff,
        "pilot_eval": eval_metrics,
        "runtime_sec": round(runtime_sec, 2),
        "peak_vram_gb": round(peak_vram_gb, 4),
    }
    return report, delta_points


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone VL-BART pilot & §3 weight analysis.")
    parser.add_argument("--use_pretrained", action="store_true", help="Use facebook/bart-base instead of tiny fixture")
    parser.add_argument("--steps", type=int, default=16, help="Training steps per method (FT, LoRA, DoRA)")
    parser.add_argument("--rank", type=int, default=16, help="Adapter rank for pilot (use 128 for full Table 9)")
    parser.add_argument("--alpha", type=float, default=16.0, help="Adapter alpha")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=MULTIMODAL_ROOT / "results" / "pilot_vl_bart",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    if args.use_pretrained:
        pretrained_model = PretrainedVLBartWrapper("facebook/bart-base")
        base_model: nn.Module = pretrained_model
        vocab_size = pretrained_model.vocab_size
        tag = "vl_bart_base_pilot"
    else:
        tiny_model = TinyVLBart(d_model=128, n_layers=6, vocab_size=512, vis_dim=2048)
        base_model = tiny_model
        vocab_size = tiny_model.vocab_size
        tag = "vl_bart_tiny_pilot"

    batches = make_synthetic_multitask_batches(
        vocab_size=vocab_size,
        batch_size=args.batch_size,
        n_batches=max(8, args.steps),
        seed=args.seed,
    )

    # Note: §3 weight decomposition analysis targets Q and V self-attention projections.
    all_points: List[LayerDeltaPoint] = []
    reports: Dict[str, Any] = {}
    for method, lr in [("FT", 5e-4), ("LoRA", 1e-3), ("DoRA", 1e-3)]:
        rep, pts = run_single_method_pilot(
            base_model,
            method=method,
            batches=batches,
            rank=args.rank,
            alpha=args.alpha,
            target_modules=("q_proj", "v_proj"),
            total_steps=args.steps,
            lr=lr,
            device=device,
            seed=args.seed,
        )
        reports[method] = rep
        all_points.extend(pts)

    csv_path, summary_path = save_delta_analysis(all_points, args.out_dir / "analysis", prefix=tag)
    rows = load_delta_csv(csv_path)
    fig2_path = plot_module_figure(
        rows,
        module_type="Q",
        output_path=args.out_dir / "figures" / f"figure2_query_{tag}.png",
        title=f"Figure 2 · Query Weight Updates (ΔM vs ΔD) — {tag}",
    )
    fig7_path = plot_module_figure(
        rows,
        module_type="V",
        output_path=args.out_dir / "figures" / f"figure7_value_{tag}.png",
        title=f"Figure 7 · Value Weight Updates (ΔM vs ΔD) — {tag}",
    )

    correlations = summarize_correlations(all_points)
    run_id = make_run_id(tag)
    log_path = save_run_record(
        args.out_dir / "runs",
        run_id=run_id,
        experiment="vl_bart_pilot_and_weight_analysis",
        method="FT_LoRA_DoRA",
        status="pilot",
        provenance="pilot",
        seed=args.seed,
        paper_config={"rank": 128, "alpha": 128, "target_modules_table9": ["q_proj", "k_proj"], "analysis_modules_s3": ["q_proj", "v_proj"]},
        effective_config=vars(args) | {"out_dir": str(args.out_dir), "target_modules": ["q_proj", "v_proj"]},
        metrics={"methods": reports, "correlations": correlations},
        peak_vram_gb=max(r["peak_vram_gb"] for r in reports.values()),
        runtime_sec=sum(r["runtime_sec"] for r in reports.values()),
        deviations="Synthetic multimodal fixture pilot for end-to-end verification and §3 plotting.",
        artifacts={
            "delta_csv": str(csv_path),
            "delta_summary": str(summary_path),
            "figure2_png": str(fig2_path),
            "figure7_png": str(fig7_path),
        },
    )

    print(json.dumps({"run_log": str(log_path), "methods": reports, "correlations": correlations}, indent=2))


if __name__ == "__main__":
    main()
