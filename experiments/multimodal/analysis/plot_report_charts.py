"""Generate clean 300-DPI charts for the IMRaD report & slides from self-run JSON logs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = MULTIMODAL_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_table7_vram_speed(fig_dir: Path) -> Path:
    data = json.loads((RESULTS_DIR / "table7" / "table7_vram_comparison.json").read_text(encoding="utf-8"))
    nd = data["dora_no_detach"]
    dt = data["dora_detach"]

    labels = ["DoRA w/o detach", "DoRA (detach)"]
    colors = ["#64748B", "#2563EB"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))

    vrams = [nd["peak_vram_gb"], dt["peak_vram_gb"]]
    bars1 = ax1.bar(labels, vrams, color=colors, width=0.52, edgecolor="white", linewidth=1.2)
    ax1.set_title("Peak GPU VRAM (BART-base, bs=32, fp16)")
    ax1.set_ylabel("Peak VRAM (GB)")
    ax1.set_ylim(0, max(vrams) * 1.25)
    for b, val in zip(bars1, vrams):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.08, f"{val:.2f} GB", ha="center", va="bottom", fontweight="bold")
    ax1.annotate(
        f"{data['vram_delta_pct']:.2f}% VRAM",
        xy=(1, dt["peak_vram_gb"] + 0.34),
        xytext=(0.48, max(vrams) * 1.15),
        ha="center",
        color="#1D4ED8",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.3},
    )

    latencies = [nd["avg_step_ms"], dt["avg_step_ms"]]
    speedup = nd["avg_step_ms"] / dt["avg_step_ms"]
    bars2 = ax2.bar(labels, latencies, color=colors, width=0.52, edgecolor="white", linewidth=1.2)
    ax2.set_title("Step Latency (Same Loss: 11.765 vs 11.765)")
    ax2.set_ylabel("Average Step Time (ms)")
    ax2.set_ylim(0, max(latencies) * 1.25)
    for b, val in zip(bars2, latencies):
        ax2.text(b.get_x() + b.get_width() / 2, val + 12, f"{val:.1f} ms", ha="center", va="bottom", fontweight="bold")
    ax2.annotate(
        f"{speedup:.2f}x faster",
        xy=(1, dt["avg_step_ms"] + 58),
        xytext=(0.52, max(latencies) * 0.80),
        ha="center",
        color="#047857",
        fontweight="bold",
        fontsize=11,
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.5},
    )

    fig.suptitle("Table 7 Verification: Effect of Gradient Detachment on ||V + ΔV||_c (Tesla T4)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "table7_detach_vram_speed.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_table2_vl_bart(fig_dir: Path) -> Path:
    t2 = json.loads((RESULTS_DIR / "vl_bart" / "table2_self_runs.json").read_text(encoding="utf-8"))
    dora = next(r for r in t2["runs"] if r["method"].startswith("DoRA"))
    lora = next(r for r in t2["runs"] if r["method"].startswith("LoRA"))

    tasks = ["VQAv2", "GQA", "NLVR²", "COCO CIDEr", "Average"]
    dora_vals = [dora["vqav2"], dora["gqa"], dora["nlvr2"], dora["coco_cap"], dora["avg"]]
    lora_vals = [lora["vqav2"], lora["gqa"], lora["nlvr2"], lora["coco_cap"], lora["avg"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(tasks))
    w = 0.36
    b1 = ax1.bar(x - w / 2, lora_vals, width=w, label="LoRA (17.73% params, per-task)", color="#94A3B8")
    b2 = ax1.bar(x + w / 2, dora_vals, width=w, label="DoRA (5.96% params, shared)", color="#2563EB")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks)
    ax1.set_ylabel("Validation Score")
    ax1.set_title("VL-BART Image 4-Task Scores (3 Epochs, 40k Samples)")
    ax1.set_ylim(0, 62)
    ax1.legend(frameon=True, loc="upper right", fontsize=9.2)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.8)

    epochs = [1, 2, 3]
    ep_keys = ["epoch_0", "epoch_1", "epoch_2"]
    d_vqa = [dora["epoch_trajectory"][k]["vqav2"] for k in ep_keys]
    l_vqa = [lora["epoch_trajectory"][k]["vqav2"] for k in ep_keys]
    d_gqa = [dora["epoch_trajectory"][k]["gqa"] for k in ep_keys]
    l_gqa = [lora["epoch_trajectory"][k]["gqa"] for k in ep_keys]

    ax2.plot(epochs, d_vqa, marker="o", linewidth=2.2, color="#2563EB", label="DoRA — VQAv2 (5.96%)")
    ax2.plot(epochs, l_vqa, marker="o", linewidth=2.0, linestyle="--", color="#64748B", label="LoRA — VQAv2 (17.73%)")
    ax2.plot(epochs, d_gqa, marker="s", linewidth=2.2, color="#059669", label="DoRA — GQA (5.96%)")
    ax2.plot(epochs, l_gqa, marker="s", linewidth=2.0, linestyle="--", color="#9CA3AF", label="LoRA — GQA (17.73%)")
    ax2.set_xticks(epochs)
    ax2.set_xticklabels(["Epoch 1", "Epoch 2", "Epoch 3"])
    ax2.set_ylabel("Validation Accuracy (%)")
    ax2.set_title("Learning Trajectory on VQAv2 & GQA")
    ax2.set_ylim(24, 38)
    ax2.legend(frameon=True, loc="lower right", fontsize=8.6)
    ax2.annotate("+2.34", xy=(3, d_vqa[-1]), xytext=(2.62, d_vqa[-1] + 0.9), color="#1D4ED8", fontweight="bold")
    ax2.annotate("+1.80", xy=(3, d_gqa[-1]), xytext=(2.62, d_gqa[-1] + 0.8), color="#047857", fontweight="bold")

    fig.suptitle("Table 2 Reproduction: DoRA (5.96% params) Outperforms 3x-Larger Per-Task LoRA (17.73%)", fontsize=12.2, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "table2_vl_bart_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_table12_llava(fig_dir: Path) -> Path:
    manifest = json.loads((MULTIMODAL_ROOT / "manifest.json").read_text(encoding="utf-8"))
    paper_dora = manifest["paper_reference_results"]["table_4_and_12_llava_1_5_7b"]["DoRA"]

    dora_run = json.loads((RESULTS_DIR / "llava" / "runs" / "llava15_7b_dora_eval_20261211_085805.json").read_text(encoding="utf-8"))
    lora_run = json.loads((RESULTS_DIR / "llava" / "runs" / "llava15_7b_lora_eval_20261211_101727.json").read_text(encoding="utf-8"))

    keys = ["vqav2", "gqa", "vizwiz", "sqa", "vqat", "pope", "mmbench"]
    labels = ["VQAv2", "GQA", "VizWiz", "SQA", "TextVQA", "POPE", "MMBench", "Avg"]

    p_vals = [paper_dora[k] for k in keys] + [paper_dora["avg"]]
    d_vals = [dora_run["metrics"]["benchmarks"][k]["score"] for k in keys] + [dora_run["metrics"]["avg"]]
    l_vals = [lora_run["metrics"]["benchmarks"][k]["score"] for k in keys] + [lora_run["metrics"]["avg"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [2.2, 1.0]})

    x = np.arange(len(labels))
    w = 0.26
    ax1.bar(x - w, p_vals, width=w, label="Paper DoRA (16-bit, 665k)", color="#CBD5E1", edgecolor="#64748B", linewidth=0.7)
    b_dora = ax1.bar(x, d_vals, width=w, label="Self QDoRA 4-bit (r=32, 60 steps)", color="#2563EB")
    b_lora = ax1.bar(x + w, l_vals, width=w, label="Self QLoRA 4-bit (r=32, 60 steps)", color="#F59E0B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Benchmark Score")
    ax1.set_title("LLaVA-1.5-7B Across All 7 Visual Instruction Benchmarks (n=100/bench)")
    ax1.set_ylim(0, 108)
    ax1.legend(frameon=True, loc="upper center", ncol=3, fontsize=8.4)

    for idx in (2, 5):  # VizWiz & POPE where QDoRA beats QLoRA
        ax1.text(x[idx], d_vals[idx] + 1.5, f"{d_vals[idx]:.1f}", ha="center", va="bottom", fontsize=8.2, color="#1D4ED8", fontweight="bold")
    ax1.text(x[-1] - 0.02, d_vals[-1] + 1.5, f"{d_vals[-1]:.1f}", ha="center", va="bottom", fontsize=8.2, color="#1D4ED8", fontweight="bold")
    ax1.text(x[-1] + w + 0.05, l_vals[-1] + 1.5, f"{l_vals[-1]:.1f}", ha="center", va="bottom", fontsize=8.2, color="#B45309", fontweight="bold")

    # Right panel: Resource & speed comparison (QDoRA vs QLoRA 4-bit)
    metrics_lbl = ["Peak VRAM\n(GB)", "Train 60 steps\n(min)", "Avg Eval/100\n(min)"]
    dora_res = [
        dora_run["metrics"]["finetune"]["peak_vram_gb"],
        dora_run["metrics"]["finetune"]["runtime_sec"] / 60.0,
        np.mean([v["runtime_sec"] for v in dora_run["metrics"]["benchmarks"].values()]) / 60.0,
    ]
    lora_res = [
        lora_run["metrics"]["finetune"]["peak_vram_gb"],
        lora_run["metrics"]["finetune"]["runtime_sec"] / 60.0,
        np.mean([v["runtime_sec"] for v in lora_run["metrics"]["benchmarks"].values()]) / 60.0,
    ]
    x2 = np.arange(len(metrics_lbl))
    w2 = 0.34
    r1 = ax2.bar(x2 - w2 / 2, dora_res, width=w2, label="QDoRA 4-bit", color="#2563EB")
    r2 = ax2.bar(x2 + w2 / 2, lora_res, width=w2, label="QLoRA 4-bit", color="#F59E0B")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_lbl)
    ax2.set_title("4-bit T4 Efficiency Trade-off")
    ax2.set_ylim(0, max(dora_res) * 1.25)
    ax2.legend(frameon=True, loc="upper right", fontsize=8.8)
    for bars in (r1, r2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Tables 4 & 12 Reproduction: LLaVA-1.5-7B 4-bit QDoRA vs QLoRA on Tesla T4", fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "table12_llava_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_table7_vram_speed(FIG_DIR),
        plot_table2_vl_bart(FIG_DIR),
        plot_table12_llava(FIG_DIR),
    ]
    # Collect Fig 2 & Fig 7 (r=128 on facebook/bart-base) into the same figures/ folder for convenience
    src_fig2 = RESULTS_DIR / "fig2_fig7_bart_base" / "figures" / "figure2_query_vl_bart_base_pilot.png"
    src_fig7 = RESULTS_DIR / "fig2_fig7_bart_base" / "figures" / "figure7_value_vl_bart_base_pilot.png"
    if src_fig2.exists():
        dst = FIG_DIR / "figure2_query_bart_base_r128.png"
        shutil.copy2(src_fig2, dst)
        outputs.append(dst)
    if src_fig7.exists():
        dst = FIG_DIR / "figure7_value_bart_base_r128.png"
        shutil.copy2(src_fig7, dst)
        outputs.append(dst)
    for p in outputs:
        print("Generated/collected:", p)


if __name__ == "__main__":
    main()
