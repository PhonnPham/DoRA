"""Plot publication-ready Figure 2 (Query) and Figure 7 (Value) from Delta M / Delta D CSV.

Matches DoRA v6 Section 3 visual grammar:
  - 3 side-by-side panels: (a) FT, (b) LoRA, (c) DoRA
  - X-axis: Delta D (directional change), Y-axis: Delta M (magnitude change)
  - Distinct marker shapes per training step (3 intermediate + final)
  - Distinct colors per transformer layer
  - Dashed linear regression trend line + Pearson correlation r annotation
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MARKERS = ["o", "^", "s", "D", "P", "X"]
METHOD_ORDER = ["FT", "LoRA", "DoRA"]


def load_delta_csv(csv_path: Path) -> List[Dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_module_figure(
    rows: List[Dict[str, str]],
    module_type: str,
    output_path: Path,
    title: str,
) -> Path:
    filtered = [r for r in rows if r["module_type"] == module_type]
    if not filtered:
        raise ValueError(f"No rows found for module_type={module_type}")

    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in filtered)]
    if not methods:
        methods = sorted({r["method"] for r in filtered})

    layers = sorted({r["layer_name"] for r in filtered})
    steps = sorted(
        {(int(r["step_idx"]), r["step_label"]) for r in filtered},
        key=lambda x: x[0],
    )

    cmap = plt.get_cmap("tab20" if len(layers) > 10 else "tab10")
    layer_colors = {layer: cmap(i % cmap.N) for i, layer in enumerate(layers)}

    fig, raw_axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.6), dpi=180)
    axes = [raw_axes] if len(methods) == 1 else list(raw_axes)

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, method, plabel in zip(axes, methods, panel_labels):
        sub = [r for r in filtered if r["method"] == method]
        xs = np.array([float(r["delta_d"]) for r in sub], dtype=np.float64)
        ys = np.array([float(r["delta_m"]) for r in sub], dtype=np.float64)

        for r in sub:
            s_idx = int(r["step_idx"])
            marker = MARKERS[s_idx % len(MARKERS)]
            color = layer_colors[r["layer_name"]]
            ax.scatter(
                float(r["delta_d"]),
                float(r["delta_m"]),
                c=[color],
                marker=marker,
                s=36,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
            )

        # Linear trend line & Pearson r
        if len(xs) >= 2 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
            corr = float(np.corrcoef(xs, ys)[0, 1])
            slope, intercept = np.polyfit(xs, ys, 1)
            x_line = np.linspace(xs.min(), xs.max(), 50)
            ax.plot(x_line, slope * x_line + intercept, "--", color="#222222", linewidth=1.3, alpha=0.85)
            ax.text(
                0.04,
                0.93,
                f"r = {corr:+.3f}",
                transform=ax.transAxes,
                fontsize=10,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
            )

        ax.set_title(f"{plabel} {method}", fontsize=12, fontweight="bold")
        ax.set_xlabel(r"Directional Change ($\Delta D$)", fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel(r"Magnitude Change ($\Delta M$)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Legend for training steps at bottom
    step_handles = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[s_idx % len(MARKERS)],
            color="w",
            label=s_label,
            markerfacecolor="#444444",
            markersize=7,
        )
        for s_idx, s_label in steps
    ]
    fig.legend(
        handles=step_handles,
        loc="lower center",
        ncol=min(len(step_handles), 4),
        frameon=True,
        fontsize=9,
        title="Training Checkpoints (colors = layers)",
        title_fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Figure 2 (Q) and Figure 7 (V) from Delta M/D CSV.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to *_delta_md.csv")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory for output figures")
    parser.add_argument("--tag", type=str, default="vl_bart", help="Title/filename prefix tag")
    args = parser.parse_args()

    rows = load_delta_csv(args.csv)
    available_types = {r["module_type"] for r in rows}

    if "Q" in available_types:
        p2 = plot_module_figure(
            rows,
            module_type="Q",
            output_path=args.out_dir / f"figure2_query_{args.tag}.png",
            title=f"Figure 2 · Query Weight Updates (ΔM vs ΔD) — {args.tag}",
        )
        print(f"Saved Figure 2 (Q): {p2}")

    if "V" in available_types:
        p7 = plot_module_figure(
            rows,
            module_type="V",
            output_path=args.out_dir / f"figure7_value_{args.tag}.png",
            title=f"Figure 7 · Value Weight Updates (ΔM vs ΔD) — {args.tag}",
        )
        print(f"Saved Figure 7 (V): {p7}")


if __name__ == "__main__":
    main()
