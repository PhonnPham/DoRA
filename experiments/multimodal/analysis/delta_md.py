"""Weight Decomposition Analysis (DoRA v6 Section 3, Equations 2-4, Figures 2 & 7).

For a pre-trained weight matrix W_0 and fine-tuned/merged weight matrix W_t
(PyTorch nn.Linear shape: (out_features, in_features) = (k, d)):
  - Magnitude vector: m = ||W||_2 along dim=1 (one scalar per output channel, len = k)
  - Magnitude change (Eq. 3):
        Delta M^t = (1 / k) * sum_{n=1..k} |m_t[n] - m_0[n]|
  - Directional change (Eq. 4):
        Delta D^t = (1 / k) * sum_{n=1..k} (1 - cos(W_t[n, :], W_0[n, :]))

Supports checkpoints from:
  1. Standalone ``extract_effective_weights`` dicts ({layer_name: tensor})
  2. Full PyTorch state_dicts (FT, standalone DoRA/LoRA, or NVlabs/DoRA VL-BART)
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class LayerDeltaPoint:
    method: str        # "FT" | "LoRA" | "DoRA"
    step_label: str    # e.g., "step_1", "step_2", "step_3", "final"
    step_idx: int      # 0, 1, 2, 3
    layer_name: str
    layer_idx: int
    module_type: str   # "Q" | "V" | "K" | "other"
    delta_m: float
    delta_d: float


def compute_delta_m_and_d(
    w0: torch.Tensor,
    wt: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[float, float]:
    """Compute (Delta M, Delta D) according to DoRA v6 Eq. (3) and Eq. (4).

    Args:
        w0: Pre-trained 2D weight tensor of shape (k, d) (PyTorch Linear weight).
        wt: Fine-tuned / merged 2D weight tensor of shape (k, d).
    Returns:
        Tuple ``(delta_m, delta_d)`` as Python floats.
    """
    if w0.ndim != 2 or wt.ndim != 2:
        raise ValueError(f"Expected 2D weight tensors, got {w0.shape} and {wt.shape}")
    if w0.shape != wt.shape:
        raise ValueError(f"Weight shape mismatch: w0={w0.shape}, wt={wt.shape}")

    w0_f = w0.detach().cpu().float()
    wt_f = wt.detach().cpu().float()

    m0 = torch.linalg.norm(w0_f, dim=1)
    mt = torch.linalg.norm(wt_f, dim=1)
    delta_m = torch.abs(mt - m0).mean().item()

    cos_sim = F.cosine_similarity(wt_f, w0_f, dim=1, eps=eps).clamp(-1.0, 1.0)
    delta_d = (1.0 - cos_sim).mean().item()
    return float(delta_m), float(delta_d)


def classify_module_type(layer_name: str) -> str:
    low = layer_name.lower()
    if any(tok in low for tok in ("q_proj", ".q.", ".q", "self_attn.q")):
        if "v_proj" not in low and "k_proj" not in low:
            return "Q"
    if any(tok in low for tok in ("v_proj", ".v.", ".v", "self_attn.v")):
        return "V"
    if any(tok in low for tok in ("k_proj", ".k.", ".k", "self_attn.k")):
        return "K"
    return "other"


def extract_layer_index(layer_name: str) -> int:
    m = re.search(r"(?:layers|block|blocks)\.(\d+)", layer_name)
    if m:
        return int(m.group(1))
    m2 = re.search(r"(\d+)", layer_name)
    return int(m2.group(1)) if m2 else 0


def reconstruct_effective_weights_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    base_weights: Optional[Mapping[str, torch.Tensor]] = None,
    alpha: float = 128.0,
    rank: Optional[int] = None,
    target_types: Sequence[str] = ("Q", "V"),
) -> Dict[str, torch.Tensor]:
    """Reconstruct effective 2D weights W' for target Q/V layers from a raw checkpoint.

    Handles:
      - Already-extracted dicts ``{layer_name: 2D tensor}``
      - FT checkpoints (``<prefix>.weight``)
      - Standalone DoRA/LoRA checkpoints (``<prefix>.base_layer.weight``, ``lora_A``, ``lora_B``, ``magnitude``)
      - NVlabs/DoRA / PEFT checkpoints (``lora_A.weight``, ``lora_B.weight``, ``weight_m_wdecomp`` / ``lora_magnitude_vector``)
    """
    # Case 1: Already a flat {layer_name: 2D weight} snapshot (no ".weight" suffix).
    if state_dict and all(not k.endswith(".weight") and v.ndim == 2 for k, v in state_dict.items()):
        return {
            k: v.detach().cpu().float().clone()
            for k, v in state_dict.items()
            if classify_module_type(k) in target_types
        }

    # Group keys by logical layer prefix.
    prefixes = set()
    for key in state_dict.keys():
        for suffix in (
            ".base_layer.weight",
            ".lora_A.weight",
            ".lora_A.default.weight",
            ".lora_B.weight",
            ".lora_B.default.weight",
            ".magnitude",
            ".weight_m_wdecomp.default.weight",
            ".lora_magnitude_vector.default.weight",
            ".weight",
        ):
            if key.endswith(suffix):
                prefix = key[: -len(suffix)]
                if not any(tok in prefix.split(".") for tok in ("lora_A", "lora_B", "base_layer", "weight_m_wdecomp")):
                    prefixes.add(prefix)
                break

    effective: Dict[str, torch.Tensor] = {}
    for prefix in sorted(prefixes):
        if classify_module_type(prefix) not in target_types:
            continue

        # Locate W_0
        w0 = None
        for cand in (f"{prefix}.base_layer.weight", f"{prefix}.weight"):
            if cand in state_dict and state_dict[cand].ndim == 2:
                w0 = state_dict[cand].detach().cpu().float()
                break
        if w0 is None and base_weights is not None and prefix in base_weights:
            w0 = base_weights[prefix].detach().cpu().float()
        if w0 is None:
            continue

        # Locate LoRA A/B if present
        a_key = next((k for k in (f"{prefix}.lora_A.weight", f"{prefix}.lora_A.default.weight") if k in state_dict), None)
        b_key = next((k for k in (f"{prefix}.lora_B.weight", f"{prefix}.lora_B.default.weight") if k in state_dict), None)

        if a_key is not None and b_key is not None:
            a = state_dict[a_key].detach().cpu().float()
            b = state_dict[b_key].detach().cpu().float()
            r = rank if rank is not None else a.shape[0]
            scaling = alpha / float(r)
            v = w0 + (b @ a) * scaling

            # Check for DoRA magnitude vector
            m_key = next(
                (
                    k
                    for k in (
                        f"{prefix}.magnitude",
                        f"{prefix}.weight_m_wdecomp.default.weight",
                        f"{prefix}.lora_magnitude_vector.default.weight",
                    )
                    if k in state_dict
                ),
                None,
            )
            if m_key is not None:
                m = state_dict[m_key].detach().cpu().float().view(-1, 1)
                norm_v = torch.linalg.norm(v, dim=1, keepdim=True).clamp_min(1e-8)
                effective[prefix] = (m / norm_v) * v
            else:
                effective[prefix] = v
        else:
            effective[prefix] = w0

    return effective


def analyze_method_trajectory(
    w0_weights: Mapping[str, torch.Tensor],
    step_snapshots: Sequence[Tuple[str, Mapping[str, torch.Tensor]]],
    method: str,
    target_types: Sequence[str] = ("Q", "V"),
) -> List[LayerDeltaPoint]:
    """Compute LayerDeltaPoint trajectory across intermediate + final checkpoints."""
    points: List[LayerDeltaPoint] = []
    for step_idx, (step_label, wt_weights) in enumerate(step_snapshots):
        shared_layers = sorted(set(w0_weights.keys()) & set(wt_weights.keys()))
        for layer_name in shared_layers:
            mtype = classify_module_type(layer_name)
            if mtype not in target_types:
                continue
            dm, dd = compute_delta_m_and_d(w0_weights[layer_name], wt_weights[layer_name])
            points.append(
                LayerDeltaPoint(
                    method=method,
                    step_label=step_label,
                    step_idx=step_idx,
                    layer_name=layer_name,
                    layer_idx=extract_layer_index(layer_name),
                    module_type=mtype,
                    delta_m=dm,
                    delta_d=dd,
                )
            )
    return points


def summarize_correlations(points: Sequence[LayerDeltaPoint]) -> Dict[str, Dict[str, float]]:
    """Compute Pearson correlation r(Delta D, Delta M) and linear slope per (method, module_type)."""
    grouped: Dict[Tuple[str, str], List[LayerDeltaPoint]] = {}
    for p in points:
        grouped.setdefault((p.method, p.module_type), []).append(p)

    summary: Dict[str, Dict[str, float]] = {}
    for (method, mtype), pts in sorted(grouped.items()):
        xs = np.array([p.delta_d for p in pts], dtype=np.float64)
        ys = np.array([p.delta_m for p in pts], dtype=np.float64)
        if len(pts) >= 2 and np.std(xs) > 1e-12 and np.std(ys) > 1e-12:
            r = float(np.corrcoef(xs, ys)[0, 1])
            slope, intercept = np.polyfit(xs, ys, 1)
        else:
            r, slope, intercept = 0.0, 0.0, 0.0
        summary[f"{method}_{mtype}"] = {
            "n_points": len(pts),
            "pearson_r": round(r, 4),
            "slope": round(float(slope), 4),
            "intercept": round(float(intercept), 6),
            "mean_delta_d": round(float(xs.mean()), 6),
            "mean_delta_m": round(float(ys.mean()), 6),
        }
    return summary


def save_delta_analysis(
    points: Sequence[LayerDeltaPoint],
    output_dir: Path,
    prefix: str = "vl_bart_qv",
) -> Tuple[Path, Path]:
    """Save raw points CSV and summary JSON for plotting & reporting."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"{prefix}_delta_md.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method",
                "step_label",
                "step_idx",
                "layer_name",
                "layer_idx",
                "module_type",
                "delta_m",
                "delta_d",
            ],
        )
        writer.writeheader()
        for pt in points:
            writer.writerow(asdict(pt))

    summary = {
        "correlations": summarize_correlations(points),
        "n_total_points": len(points),
        "methods": sorted({p.method for p in points}),
        "module_types": sorted({p.module_type for p in points}),
        "note": (
            "Weight decomposition analysis (§3, Eq. 2-4) probes Q and V self-attention "
            "projections across 3 intermediate checkpoints and the final checkpoint. "
            "Note that Table 9 VL-BART training uses Q/K projections while §3 follows "
            "VL-Adapter (Sung et al.) on Q/V."
        ),
    }
    json_path = output_dir / f"{prefix}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path
