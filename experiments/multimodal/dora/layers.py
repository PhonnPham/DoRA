"""Core LoRA and DoRA linear layers faithfully matching DoRA v6 (arXiv:2402.09353v6).

Key equations (PyTorch nn.Linear convention: weight shape is (out_features, in_features)):
  - Weight decomposition (Eq. 2):
        W' = m * (V / ||V||_row)
    where V = W_0 + (alpha / r) * (B @ A), m in R^(out_features, 1),
    and ||V||_row = ||V||_2 taken along dim=1 (one norm per output channel,
    matching NVlabs/DoRA and HF PEFT).
  - Training memory optimization (§4.3, Table 7):
    When ``detach_norm=True`` (default DoRA), ``||V||_row`` is treated as a
    constant in backpropagation (``norm_v.detach()``), reducing GPU VRAM by
    ~12.4% on VL-BART (23.4 -> 20.5 GB) with unchanged accuracy.
    Setting ``detach_norm=False`` reproduces "DoRA w/o modification" in Table 7.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Standard LoRA wrapper around an existing ``nn.Linear`` layer."""

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base_layer)}")
        if r <= 0:
            raise ValueError(f"Rank r must be > 0, got {r}")

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout_p = float(dropout)
        self.merged = False

        # Keep reference to frozen base layer (preserves original weight & bias).
        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        dtype = base_layer.weight.dtype
        device = base_layer.weight.device

        self.lora_A = nn.Linear(self.in_features, r, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(r, self.out_features, bias=False, device=device, dtype=dtype)
        self.lora_dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        """Kaiming uniform for A, zeros for B so Delta W = 0 at init."""
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_layer.bias

    def compute_delta_weight(self) -> torch.Tensor:
        return (self.lora_B.weight @ self.lora_A.weight) * self.scaling

    def get_effective_weight(self) -> torch.Tensor:
        """Return effective merged weight W' = W_0 + (alpha/r) B A."""
        if self.merged:
            return self.base_layer.weight.detach().clone()
        return self.base_layer.weight + self.compute_delta_weight().to(self.base_layer.weight.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        delta = self.compute_delta_weight().to(self.base_layer.weight.dtype)
        self.base_layer.weight.add_(delta)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        delta = self.compute_delta_weight().to(self.base_layer.weight.dtype)
        self.base_layer.weight.sub_(delta)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base_layer(x)
        base_out = self.base_layer(x)
        lora_x = self.lora_dropout(x).to(self.lora_A.weight.dtype)
        lora_out = self.lora_B(self.lora_A(lora_x)) * self.scaling
        return base_out + lora_out.to(base_out.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, dropout={self.dropout_p}, merged={self.merged}"
        )


class DoRALinear(nn.Module):
    """Weight-Decomposed Low-Rank Adaptation (DoRA) linear layer.

    Implements:
        V = W_0 + (alpha / r) * (B @ A)
        W' = m * (V / ||V||_row)

    Supports ``detach_norm=True`` (paper §4.3 memory optimization) and
    ``detach_norm=False`` (full gradient through norm, Table 7 baseline).
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
        detach_norm: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"DoRALinear expects nn.Linear, got {type(base_layer)}")
        if r <= 0:
            raise ValueError(f"Rank r must be > 0, got {r}")

        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        self.dropout_p = float(dropout)
        self.detach_norm = bool(detach_norm)
        self.eps = float(eps)
        self.merged = False
        self._pre_merge_weight: Optional[torch.Tensor] = None

        self.base_layer = base_layer
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        dtype = base_layer.weight.dtype
        device = base_layer.weight.device

        self.lora_A = nn.Linear(self.in_features, r, bias=False, device=device, dtype=dtype)
        self.lora_B = nn.Linear(r, self.out_features, bias=False, device=device, dtype=dtype)
        self.lora_dropout = nn.Dropout(p=self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

        # Magnitude vector m in R^(out_features,) initialized to ||W_0||_row.
        self.magnitude = nn.Parameter(torch.empty(self.out_features, device=device, dtype=dtype))

        self.reset_adapter_parameters()

    def reset_adapter_parameters(self) -> None:
        """Initialize A ~ Kaiming, B = 0, m = ||W_0||_2 along dim=1 so W' == W_0 at step 0."""
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        with torch.no_grad():
            init_m = torch.linalg.norm(self.base_layer.weight.float(), dim=1)
            self.magnitude.copy_(init_m.to(self.magnitude.dtype))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_layer.bias

    def compute_directional_weight(self) -> torch.Tensor:
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        return self.base_layer.weight + delta.to(self.base_layer.weight.dtype)

    def get_effective_weight(self) -> torch.Tensor:
        """Return effective merged weight W' = m * (V / ||V||_row)."""
        if self.merged:
            return self.base_layer.weight.detach().clone()
        v = self.compute_directional_weight()
        norm_v = torch.linalg.norm(v.float(), dim=1, keepdim=True).clamp_min(self.eps).to(v.dtype)
        scale = self.magnitude.unsqueeze(1).to(v.dtype) / norm_v
        return scale * v

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        self._pre_merge_weight = self.base_layer.weight.detach().clone()
        eff_w = self.get_effective_weight().detach()
        self.base_layer.weight.copy_(eff_w)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        if self._pre_merge_weight is None:
            raise RuntimeError("Cannot unmerge DoRALinear without stored pre-merge W_0.")
        self.base_layer.weight.copy_(self._pre_merge_weight)
        self._pre_merge_weight = None
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base_layer(x)

        # Compute directional matrix V = W_0 + scaling * (B @ A) and its row-wise L2 norm.
        delta_w = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        v = self.base_layer.weight + delta_w.to(self.base_layer.weight.dtype)
        # Compute norm in float32 for numerical stability under fp16/bf16.
        norm_v = torch.linalg.norm(v.float(), dim=1).clamp_min(self.eps)
        if self.detach_norm:
            norm_v = norm_v.detach()
        norm_scale = (self.magnitude.float() / norm_v).to(x.dtype)

        if self.dropout_p == 0.0 or not self.training:
            # Fast single-matmul path when dropout is inactive:
            # y = norm_scale * (x @ W_0^T + scaling * B(A(x))) + bias
            base_no_bias = F.linear(x, self.base_layer.weight, None)
            lora_out = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype))) * self.scaling
            result = norm_scale * (base_no_bias + lora_out.to(base_no_bias.dtype))
            if self.base_layer.bias is not None:
                result = result + self.base_layer.bias
            return result

        # Dropout-active path matching NVlabs/DoRA reference implementation:
        # y = (x @ W_0^T + b) + (norm_scale - 1) * (drop(x) @ W_0^T) + norm_scale * scaling * B(A(drop(x)))
        org_result = self.base_layer(x)
        dropout_x = self.lora_dropout(x)
        base_drop = F.linear(dropout_x, self.base_layer.weight, None)
        lora_out = self.lora_B(self.lora_A(dropout_x.to(self.lora_A.weight.dtype))) * self.scaling
        result = org_result + (norm_scale - 1.0) * base_drop + norm_scale * lora_out.to(org_result.dtype)
        return result

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"r={self.r}, alpha={self.alpha}, dropout={self.dropout_p}, "
            f"detach_norm={self.detach_norm}, merged={self.merged}"
        )
