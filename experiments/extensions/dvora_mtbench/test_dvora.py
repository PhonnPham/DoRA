"""Unit tests for VeRA/DVoRA/LoRA/DoRA adapter injection and equivalence."""

import sys
import unittest
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

EXT_DIR = Path(__file__).resolve().parent
if str(EXT_DIR) not in sys.path:
    sys.path.insert(0, str(EXT_DIR))

from dvora_adapter import (  # noqa: E402
    DVoRALinear,
    LoRALinear,
    SharedVeRABank,
    extract_adapter_state_dict,
    inject_adapters,
    load_adapter_state_dict,
)


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(6, 4, dtype=torch.float64)
        self.up_proj = nn.Linear(4, 8, dtype=torch.float64)
        self.lm_head = nn.Linear(8, 3, bias=False, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(torch.relu(self.up_proj(torch.relu(self.q_proj(x)))))


class DVoRAAdapterTest(unittest.TestCase):
    def test_dvora_and_vera_init_and_merge_match_forward(self) -> None:
        torch.manual_seed(13)
        x = torch.randn(2, 5, 6, dtype=torch.float64)
        base = nn.Linear(6, 4, dtype=torch.float64)
        expected = base(x)
        bank = SharedVeRABank(8, 6, rank=16, seed=42, dtype=torch.float64)

        for use_dora in (False, True):
            layer = DVoRALinear(base, rank=16, bank=bank, use_dora=use_dora)
            torch.testing.assert_close(layer(x), expected)

            with torch.no_grad():
                layer.vera_b.normal_()
                layer.vera_d.mul_(1.5)
                if use_dora:
                    layer.magnitude.mul_(1.2)
            merged = layer.eval().merged_linear()
            torch.testing.assert_close(layer(x), merged(x))

    def test_lora_init_and_merge_match_forward(self) -> None:
        torch.manual_seed(17)
        x = torch.randn(3, 6, dtype=torch.float64)
        base = nn.Linear(6, 4, dtype=torch.float64)
        expected = base(x)
        layer = LoRALinear(base, rank=2, alpha=4)
        torch.testing.assert_close(layer(x), expected)
        with torch.no_grad():
            layer.lora_b.normal_()
        merged = layer.eval().merged_linear()
        torch.testing.assert_close(layer(x), merged(x))

    def test_inject_and_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(21)
        x = torch.randn(2, 6, dtype=torch.float64)
        base_template = TinyMLP()
        for method, rank in (("lora", 2), ("dora", 2), ("vera", 8), ("dvora", 8)):
            model = deepcopy(base_template)
            stats = inject_adapters(
                model,
                method,
                rank=rank,
                target_modules=("q_proj", "up_proj"),
            )
            self.assertEqual(stats["replaced_layers"], 2)
            loss = model(x).square().sum()
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.requires_grad:
                        p.add_(0.05)
            expected = model.eval()(x)
            saved = extract_adapter_state_dict(model)

            fresh = deepcopy(base_template)
            inject_adapters(fresh, method, rank=rank, target_modules=("q_proj", "up_proj"))
            load_adapter_state_dict(fresh, saved)
            torch.testing.assert_close(fresh.eval()(x), expected)


if __name__ == "__main__":
    unittest.main()
