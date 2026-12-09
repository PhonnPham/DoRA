"""Weight-decomposed low-rank adaptation for standard PyTorch linear layers."""

import math
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DoRALinear(nn.Module):
    """Wrap a frozen linear layer. Rank zero learns only output magnitudes."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        *,
        alpha: float | None = None,
        dropout: float = 0.0,
        detach_norm: bool = True,
    ) -> None:
        super().__init__()
        if rank < 0:
            raise ValueError("DoRA rank must be nonnegative")

        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        self.detach_norm = detach_norm
        self.magnitude = nn.Parameter(self._row_norm(base.weight.detach()))

        if rank == 0:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
            self.scaling = 0.0
        else:
            # Keep trainable parameters in FP32 when the frozen layer is low precision.
            self.lora_a = nn.Parameter(self.magnitude.new_empty(rank, base.in_features))
            self.lora_b = nn.Parameter(self.magnitude.new_zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.scaling = (rank if alpha is None else alpha) / rank

    @staticmethod
    def _row_norm(weight: Tensor) -> Tensor:
        dtype = torch.float32 if weight.dtype in (torch.float16, torch.bfloat16) else weight.dtype
        return torch.linalg.vector_norm(weight, dim=1, dtype=dtype)

    def _direction_weight(self) -> Tensor:
        if self.lora_a is None:
            return self.base.weight
        return self.base.weight + (self.lora_b @ self.lora_a) * self.scaling

    def _magnitude_scale(self, norm: Tensor) -> Tensor:
        return self.magnitude / norm.clamp_min(torch.finfo(norm.dtype).tiny)

    def forward(self, inputs: Tensor) -> Tensor:
        if self.detach_norm:
            with torch.no_grad():
                norm = self._row_norm(self._direction_weight())
        else:
            norm = self._row_norm(self._direction_weight())

        # Each row of nn.Linear.weight maps to one output feature.
        base_output = F.linear(inputs, self.base.weight)
        scale = self._magnitude_scale(norm).to(base_output.dtype)
        adapted_inputs = self.dropout(inputs)
        if self.training and self.dropout.p:
            dropped_base = F.linear(adapted_inputs, self.base.weight)
            output = base_output + (scale - 1) * dropped_base
        else:
            output = scale * base_output

        if self.lora_a is not None:
            rank_input = F.linear(adapted_inputs.to(self.lora_a.dtype), self.lora_a)
            direction_update = F.linear(rank_input, self.lora_b)
            output = output + (scale * direction_update * self.scaling).to(output.dtype)
        if self.base.bias is not None:
            output = output + self.base.bias.to(output.dtype)
        return output

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Return an inference layer with the effective weight and original bias."""
        weight = self._direction_weight()
        scale = self._magnitude_scale(self._row_norm(weight))
        merged = deepcopy(self.base)
        merged.weight.copy_(scale.unsqueeze(1) * weight)
        return merged.eval()
