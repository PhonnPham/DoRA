"""Attach, persist, and analyze DoRA and LoRA on LLaMA projections."""

from copy import deepcopy
import math

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
from torch import nn

from src.dora import DoRALinear


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features, dtype=torch.float32))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, inputs):
        base = self.base(inputs)
        features = F.linear(self.dropout(inputs).to(self.lora_a.dtype), self.lora_a)
        delta = F.linear(features, self.lora_b) * self.scaling
        return base + delta.to(base.dtype)

    @torch.no_grad()
    def merged_linear(self):
        merged = deepcopy(self.base)
        merged.weight.copy_(self.base.weight + (self.lora_b @ self.lora_a) * self.scaling)
        return merged.eval()


def attach_adapters(model, config):
    names = set(config["target_modules"])
    magnitude_only = set(config["magnitude_only_modules"])
    if names & magnitude_only or (magnitude_only and config["method"] != "dora"):
        raise ValueError("Invalid magnitude-only module selection")

    model.requires_grad_(False)
    modules = {
        path: layer for path, layer in model.named_modules()
        if isinstance(layer, nn.Linear) and path.rsplit(".", 1)[-1] in names | magnitude_only
    }
    missing = (names | magnitude_only) - {path.rsplit(".", 1)[-1] for path in modules}
    if missing:
        raise ValueError(f"Requested linear modules are missing: {sorted(missing)}")
    adapters = {}
    for path, layer in modules.items():
        if config["method"] == "dora":
            rank = 0 if path.rsplit(".", 1)[-1] in magnitude_only else config["rank"]
            adapter = DoRALinear(layer, rank, alpha=config["alpha"], dropout=config["dropout"],
                                 detach_norm=config["detach_norm"])
        else:
            adapter = LoRALinear(layer, config["rank"], config["alpha"], config["dropout"])
        parent, _, name = path.rpartition(".")
        setattr(model.get_submodule(parent), name, adapter)
        adapters[path] = adapter
    return adapters


def save_adapter(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {n: parameter.detach().cpu().contiguous()
               for n, parameter in model.named_parameters() if parameter.requires_grad}
    temporary = path.with_suffix(".partial")
    save_file(weights, str(temporary))
    temporary.replace(path)


@torch.no_grad()
def load_adapter(model, path):
    weights = load_file(str(path))
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if weights.keys() != parameters.keys():
        raise ValueError("Checkpoint adapters do not match the selected model and case")
    for name, parameter in parameters.items():
        if weights[name].shape != parameter.shape:
            raise ValueError(f"Checkpoint shape mismatch: {name}")
    for name, parameter in parameters.items():
        parameter.copy_(weights[name])


@torch.no_grad()
def merge_adapters(model, adapters, *, measure=False):
    deltas = []
    for path in list(adapters):
        adapter = adapters.pop(path)
        merged = adapter.merged_linear()
        projection = path.rsplit(".", 1)[-1]
        if measure and projection in ("q_proj", "k_proj", "v_proj"):
            magnitude = direction = 0.0
            for before, after in zip(adapter.base.weight.split(256), merged.weight.split(256)):
                before, after = before.float(), after.float()
                magnitude += (after.norm(dim=1) - before.norm(dim=1)).abs().sum().item()
                cosine = F.cosine_similarity(before, after, dim=1).clamp(-1, 1)
                both_zero = ~before.any(dim=1) & ~after.any(dim=1)
                direction += (1 - cosine).masked_fill(both_zero, 0).sum().item()
            count = adapter.base.out_features
            deltas.append({"module": path, "projection": projection, "delta_m": magnitude / count,
                           "delta_d": direction / count})
        parent, _, name = path.rpartition(".")
        setattr(model.get_submodule(parent), name, merged)
    return deltas
