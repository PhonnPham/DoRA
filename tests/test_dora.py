import unittest
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from src.dora import DoRALinear


class DoRALinearTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.linear = nn.Linear(5, 3, dtype=torch.float64)
        self.inputs = torch.randn(2, 4, 5, dtype=torch.float64)

    def test_initialization_and_merge_preserve_linear_semantics(self):
        base_weight = self.linear.weight.detach().clone()
        expected = self.linear(self.inputs)
        adapter = DoRALinear(self.linear, rank=2, alpha=4)
        torch.testing.assert_close(adapter(self.inputs), expected)

        with torch.no_grad():
            adapter.lora_b.normal_()
            adapter.magnitude.mul_(1.4)
        merged = adapter.eval().merged_linear()
        torch.testing.assert_close(adapter(self.inputs), merged(self.inputs))
        torch.testing.assert_close(adapter.base.weight, base_weight)
        torch.testing.assert_close(merged.bias, self.linear.bias)

    def test_detach_changes_direction_gradient_only(self):
        detached = DoRALinear(self.linear, rank=2)
        with torch.no_grad():
            detached.lora_b.normal_()
        full = deepcopy(detached)
        full.detach_norm = False

        torch.testing.assert_close(detached(self.inputs), full(self.inputs))
        for layer in (detached, full):
            layer(self.inputs).square().sum().backward()
            self.assertIsNone(layer.base.weight.grad)
            self.assertIsNone(layer.base.bias.grad)
        torch.testing.assert_close(detached.magnitude.grad, full.magnitude.grad)
        self.assertFalse(torch.allclose(detached.lora_a.grad, full.lora_a.grad))

    def test_magnitude_only_uses_same_dropout_for_the_residual(self):
        adapter = DoRALinear(self.linear, rank=0, dropout=0.5)
        with torch.no_grad():
            adapter.magnitude.mul_(2.0)
        torch.manual_seed(11)
        expected = self.linear(self.inputs) + F.linear(
            F.dropout(self.inputs, p=0.5, training=True), self.linear.weight
        )
        torch.manual_seed(11)
        torch.testing.assert_close(adapter(self.inputs), expected)
        self.assertIsNone(adapter.lora_a)
        self.assertIsNone(adapter.lora_b)
        self.assertEqual(sum(p.numel() for p in adapter.parameters() if p.requires_grad), 3)

    def test_adapter_parameters_use_fp32_with_fp16_backbone(self):
        adapter = DoRALinear(self.linear.half(), rank=2)
        self.assertEqual(adapter.base.weight.dtype, torch.float16)
        self.assertEqual({p.dtype for p in adapter.parameters() if p.requires_grad}, {torch.float32})


if __name__ == "__main__":
    unittest.main()
