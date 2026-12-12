"""Model injection, parameter accounting, and checkpoint save/load utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .layers import DoRALinear, LoRALinear


@dataclass
class AdapterConfig:
    """Configuration for injecting DoRA or LoRA into any PyTorch model."""

    method: str = "dora"  # "dora" | "lora" | "ft"
    r: int = 128
    alpha: float = 128.0
    dropout: float = 0.0
    detach_norm: bool = True
    target_modules: Tuple[str, ...] = ("q_proj", "k_proj")
    unfreeze_bias: bool = False
    unfreeze_layer_norms: bool = False
    extra_trainable_patterns: Tuple[str, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        if self.method not in {"dora", "lora", "ft"}:
            raise ValueError(f"Unsupported method: {self.method}")
        if self.method in {"dora", "lora"} and self.r <= 0:
            raise ValueError(f"Rank r must be > 0, got {self.r}")


def _matches_target(module_name: str, target_modules: Sequence[str]) -> bool:
    leaf = module_name.split(".")[-1]
    return any(leaf == t or module_name.endswith(f".{t}") for t in target_modules)


def _get_parent_and_attr(root: nn.Module, qualified_name: str) -> Tuple[nn.Module, str]:
    parts = qualified_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_adapters(model: nn.Module, config: AdapterConfig) -> List[str]:
    """Inject DoRA/LoRA adapters in-place into matching ``nn.Linear`` layers.

    For ``config.method == "ft"``, unfreezes all model parameters and returns an
    empty list of wrapped module names.
    """
    config.validate()

    if config.method == "ft":
        for p in model.parameters():
            p.requires_grad_(True)
        return []

    # Freeze base model first.
    for p in model.parameters():
        p.requires_grad_(False)

    # Collect targets before mutating the module tree.
    targets: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and _matches_target(name, config.target_modules):
            targets.append((name, module))

    replaced: List[str] = []
    for name, linear in targets:
        parent, attr = _get_parent_and_attr(model, name)
        if config.method == "dora":
            wrapped: nn.Module = DoRALinear(
                linear,
                r=config.r,
                alpha=config.alpha,
                dropout=config.dropout,
                detach_norm=config.detach_norm,
            )
        else:
            wrapped = LoRALinear(
                linear,
                r=config.r,
                alpha=config.alpha,
                dropout=config.dropout,
            )
        setattr(parent, attr, wrapped)
        replaced.append(name)

    # Optionally unfreeze biases, LayerNorms, or extra named modules (e.g., VL-BART visual_embedding).
    for name, module in model.named_modules():
        if config.unfreeze_layer_norms and isinstance(module, (nn.LayerNorm,)):
            for p in module.parameters():
                p.requires_grad_(True)
        if config.unfreeze_bias and hasattr(module, "bias") and isinstance(module.bias, nn.Parameter):
            module.bias.requires_grad_(True)
        if config.extra_trainable_patterns and any(pat in name for pat in config.extra_trainable_patterns):
            for p in module.parameters():
                p.requires_grad_(True)

    return replaced


def iter_adapter_layers(model: nn.Module) -> Iterable[Tuple[str, Union[DoRALinear, LoRALinear]]]:
    for name, module in model.named_modules():
        if isinstance(module, (DoRALinear, LoRALinear)):
            yield name, module


def merge_adapters(model: nn.Module) -> int:
    count = 0
    for _, module in iter_adapter_layers(model):
        module.merge()
        count += 1
    return count


def unmerge_adapters(model: nn.Module) -> int:
    count = 0
    for _, module in iter_adapter_layers(model):
        module.unmerge()
        count += 1
    return count


def extract_adapter_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract only trainable parameters (DoRA/LoRA weights + optional unfrozen params)."""
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def load_adapter_state_dict(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
) -> Tuple[List[str], List[str]]:
    """Load saved adapter parameters back into an injected model."""
    model_params = dict(model.named_parameters())
    missing: List[str] = []
    unexpected: List[str] = []

    with torch.no_grad():
        for name, tensor in state_dict.items():
            if name not in model_params:
                unexpected.append(name)
                continue
            target = model_params[name]
            target.copy_(tensor.to(device=target.device, dtype=target.dtype))

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    for name in sorted(trainable_names):
        if name not in state_dict:
            missing.append(name)

    if strict and (missing or unexpected):
        raise RuntimeError(
            f"Adapter state_dict mismatch: missing={missing[:5]} ({len(missing)}), "
            f"unexpected={unexpected[:5]} ({len(unexpected)})"
        )
    return missing, unexpected


def extract_effective_weights(
    model: nn.Module,
    target_suffixes: Optional[Sequence[str]] = None,
) -> Dict[str, torch.Tensor]:
    """Extract effective 2D weight matrices W' for weight decomposition analysis (§3).

    Works uniformly for FT (plain ``nn.Linear``), ``LoRALinear``, and ``DoRALinear``.
    """
    weights: Dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, (DoRALinear, LoRALinear)):
            if target_suffixes is None or _matches_target(name, target_suffixes):
                weights[name] = module.get_effective_weight().detach().cpu().float().clone()
        elif isinstance(module, nn.Linear):
            # Skip internal base_layer / lora_A / lora_B inside adapters.
            if any(tok in name.split(".") for tok in ("base_layer", "lora_A", "lora_B")):
                continue
            if target_suffixes is None or _matches_target(name, target_suffixes):
                weights[name] = module.weight.detach().cpu().float().clone()
    return weights


def count_parameters(model: nn.Module) -> Dict[str, float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "trainable_pct": round(pct, 4),
    }
