"""Adapters for LoRA, DoRA (from src.dora), VeRA, and DVoRA on nn.Linear layers."""

from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dora import DoRALinear  # noqa: E402

SUPPORTED_METHODS = ("lora", "dora", "vera", "dvora")


class LoRALinear(nn.Module):
    """Minimal frozen-base LoRA wrapper matching DoRALinear init and scaling."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        *,
        alpha: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base.requires_grad_(False)
        self.dropout = nn.Dropout(dropout)
        dtype = torch.float32 if base.weight.dtype in (torch.float16, torch.bfloat16) else base.weight.dtype
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features, dtype=dtype))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scaling = (rank if alpha is None else alpha) / rank

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = F.linear(inputs, self.base.weight, self.base.bias)
        rank_input = F.linear(self.dropout(inputs).to(self.lora_a.dtype), self.lora_a)
        delta = F.linear(rank_input, self.lora_b) * self.scaling
        return base_output + delta.to(base_output.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        merged = deepcopy(self.base)
        delta = (self.lora_b @ self.lora_a) * self.scaling
        merged.weight.copy_(self.base.weight + delta.to(self.base.weight.dtype))
        return merged.eval()


class SharedVeRABank(nn.Module):
    """Single frozen random matrix pair shared across all VeRA / DVoRA layers."""

    def __init__(
        self,
        max_out_features: int,
        max_in_features: int,
        rank: int,
        *,
        seed: int = 42,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        shared_a = torch.empty(rank, max_in_features, dtype=dtype)
        shared_b = torch.empty(max_out_features, rank, dtype=dtype)
        nn.init.kaiming_uniform_(shared_a, a=math.sqrt(5), generator=gen)
        nn.init.kaiming_uniform_(shared_b, a=math.sqrt(5), generator=gen)
        self.register_buffer("shared_a", shared_a)
        self.register_buffer("shared_b", shared_b)


class DVoRALinear(nn.Module):
    """VeRA directional adaptation optionally wrapped with DoRA weight decomposition."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        bank: SharedVeRABank,
        *,
        use_dora: bool = True,
        d_init: float = 0.1,
        dropout: float = 0.0,
        detach_norm: bool = True,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("VeRA/DVoRA rank must be positive")
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.use_dora = use_dora
        self.detach_norm = detach_norm
        self.dropout = nn.Dropout(dropout)
        # Keep bank in a plain list so model.to(device) moves model.vera_bank once without duplicating parameters.
        self._bank_ref = [bank]

        param_dtype = torch.float32 if base.weight.dtype in (torch.float16, torch.bfloat16) else base.weight.dtype
        self.vera_d = nn.Parameter(torch.full((rank,), d_init, dtype=param_dtype, device=base.weight.device))
        self.vera_b = nn.Parameter(torch.zeros(base.out_features, dtype=param_dtype, device=base.weight.device))
        if use_dora:
            self.magnitude = nn.Parameter(DoRALinear._row_norm(base.weight.detach()))
        else:
            self.register_parameter("magnitude", None)

    @property
    def bank(self) -> SharedVeRABank:
        return self._bank_ref[0]

    def _slices(self, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
        a_slice = self.bank.shared_a[: self.rank, : self.in_features].to(device=device, dtype=dtype)
        b_slice = self.bank.shared_b[: self.out_features, : self.rank].to(device=device, dtype=dtype)
        return a_slice, b_slice

    def _direction_weight(self) -> Tensor:
        a_slice, b_slice = self._slices(self.vera_d.dtype, self.vera_d.device)
        delta_v = (b_slice * self.vera_b.unsqueeze(1)) @ (a_slice * self.vera_d.unsqueeze(1))
        return self.base.weight + delta_v

    def forward(self, inputs: Tensor) -> Tensor:
        a_slice, b_slice = self._slices(self.vera_d.dtype, inputs.device)
        adapted_inputs = self.dropout(inputs)
        rank_input = F.linear(adapted_inputs.to(a_slice.dtype), a_slice) * self.vera_d
        delta_out = F.linear(rank_input, b_slice) * self.vera_b

        if not self.use_dora:
            base_output = F.linear(inputs, self.base.weight, self.base.bias)
            return base_output + delta_out.to(base_output.dtype)

        if self.detach_norm:
            with torch.no_grad():
                norm = DoRALinear._row_norm(self._direction_weight())
        else:
            norm = DoRALinear._row_norm(self._direction_weight())

        base_output = F.linear(inputs, self.base.weight)
        scale = self.magnitude / norm.clamp_min(torch.finfo(norm.dtype).tiny)
        scale_cast = scale.to(base_output.dtype)

        if self.training and self.dropout.p:
            dropped_base = F.linear(adapted_inputs, self.base.weight)
            output = base_output + (scale_cast - 1) * dropped_base
        else:
            output = scale_cast * base_output

        output = output + (scale * delta_out).to(output.dtype)
        if self.base.bias is not None:
            output = output + self.base.bias.to(output.dtype)
        return output

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        weight = self._direction_weight()
        merged = deepcopy(self.base)
        if self.use_dora:
            norm = DoRALinear._row_norm(weight)
            scale = self.magnitude / norm.clamp_min(torch.finfo(norm.dtype).tiny)
            merged.weight.copy_((scale.unsqueeze(1) * weight).to(merged.weight.dtype))
        else:
            merged.weight.copy_(weight.to(merged.weight.dtype))
        return merged.eval()


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def inject_adapters(
    model: nn.Module,
    method: str,
    *,
    rank: int,
    alpha: float | None = None,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"),
    vera_seed: int = 42,
    vera_d_init: float = 0.1,
    detach_norm: bool = True,
) -> dict[str, int]:
    """Freeze base model and replace matching Linear layers with the chosen PEFT adapter."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}")

    model.requires_grad_(False)
    targets: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.split(".")[-1] in target_modules:
            targets.append((name, module))
    if not targets:
        raise ValueError(f"No nn.Linear layers matched target_modules={target_modules}")

    bank: SharedVeRABank | None = None
    if method in ("vera", "dvora"):
        max_out = max(m.out_features for _, m in targets)
        max_in = max(m.in_features for _, m in targets)
        first_weight = targets[0][1].weight
        bank_dtype = torch.float32 if first_weight.dtype in (torch.float16, torch.bfloat16) else first_weight.dtype
        bank = SharedVeRABank(max_out, max_in, rank, seed=vera_seed, dtype=bank_dtype).to(first_weight.device)
        model.vera_bank = bank

    for name, linear in targets:
        if method == "lora":
            wrapped: nn.Module = LoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout)
        elif method == "dora":
            wrapped = DoRALinear(linear, rank=rank, alpha=alpha, dropout=dropout, detach_norm=detach_norm)
        else:
            assert bank is not None
            wrapped = DVoRALinear(
                linear,
                rank=rank,
                bank=bank,
                use_dora=(method == "dvora"),
                d_init=vera_d_init,
                dropout=dropout,
                detach_norm=detach_norm,
            )
        _set_submodule(model, name, wrapped)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "replaced_layers": len(targets),
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def extract_adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Collect trainable adapter weights (plus shared VeRA bank if present) for compact Drive saving."""
    state: dict[str, Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[f"param::{name}"] = param.detach().cpu()
    if hasattr(model, "vera_bank"):
        for buf_name, buf in model.vera_bank.named_buffers():
            state[f"bank::{buf_name}"] = buf.detach().cpu()
    return state


def load_adapter_state_dict(model: nn.Module, state: dict[str, Tensor]) -> None:
    """Restore trainable adapter parameters and shared VeRA buffers saved by extract_adapter_state_dict."""
    params = dict(model.named_parameters())
    for key, tensor in state.items():
        if key.startswith("param::"):
            pname = key[len("param::") :]
            if pname not in params:
                raise KeyError(f"Adapter parameter {pname} missing in model")
            params[pname].data.copy_(tensor.to(device=params[pname].device, dtype=params[pname].dtype))
        elif key.startswith("bank::") and hasattr(model, "vera_bank"):
            bname = key[len("bank::") :]
            buf = dict(model.vera_bank.named_buffers())[bname]
            buf.data.copy_(tensor.to(device=buf.device, dtype=buf.dtype))
