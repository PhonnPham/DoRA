"""Unit tests for standalone DoRA/LoRA implementation and ΔM/ΔD analysis."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

# Allow running via `pytest` or `python -m unittest` from repo root.
MULTIMODAL_ROOT = Path(__file__).resolve().parents[1]
if str(MULTIMODAL_ROOT) not in sys.path:
    sys.path.insert(0, str(MULTIMODAL_ROOT))

from dora import (
    AdapterConfig,
    DoRALinear,
    LoRALinear,
    count_parameters,
    extract_adapter_state_dict,
    inject_adapters,
    load_adapter_state_dict,
    merge_adapters,
    unmerge_adapters,
)
from analysis.delta_md import (
    compute_delta_m_and_d,
    reconstruct_effective_weights_from_state_dict,
)


class TinyAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)
        return self.norm(self.out_proj(torch.relu(h)))


def test_dora_init_exact_equivalence() -> None:
    """At step 0 (B=0, m=||W_0||_row), DoRA output must equal base nn.Linear."""
    torch.manual_seed(0)
    base = nn.Linear(64, 48, bias=True)
    x = torch.randn(4, 10, 64)
    ref_out = base(x).detach()

    dora_layer = DoRALinear(copy.deepcopy(base), r=8, alpha=16.0, dropout=0.0, detach_norm=True)
    out = dora_layer(x)
    assert torch.allclose(out, ref_out, atol=1e-5), f"max diff={(out - ref_out).abs().max().item()}"


def test_dora_merge_unmerge_equivalence() -> None:
    """Merged DoRA forward must match unmerged forward after non-zero updates."""
    torch.manual_seed(1)
    base = nn.Linear(32, 24, bias=True)
    dora_layer = DoRALinear(base, r=8, alpha=16.0, dropout=0.05, detach_norm=True)
    dora_layer.eval()

    with torch.no_grad():
        dora_layer.lora_B.weight.normal_(0.0, 0.05)
        dora_layer.magnitude.mul_(1.05)

    x = torch.randn(3, 7, 32)
    unmerged_out = dora_layer(x).detach()

    dora_layer.merge()
    assert dora_layer.merged
    merged_out = dora_layer(x).detach()
    assert torch.allclose(unmerged_out, merged_out, atol=1e-5)

    dora_layer.unmerge()
    assert not dora_layer.merged
    restored_out = dora_layer(x).detach()
    assert torch.allclose(unmerged_out, restored_out, atol=1e-5)


def test_dora_detach_norm_vs_full_norm_gradients() -> None:
    """Verify detach_norm=True vs False both train m, A, B while yielding distinct A/B grads."""
    torch.manual_seed(42)
    base = nn.Linear(32, 24, bias=False)
    x = torch.randn(5, 32)
    target = torch.randn(5, 24)

    grads = {}
    for detach in (True, False):
        torch.manual_seed(99)
        layer = DoRALinear(copy.deepcopy(base), r=4, alpha=8.0, dropout=0.0, detach_norm=detach)
        with torch.no_grad():
            layer.lora_B.weight.fill_(0.05)
        out = layer(x)
        loss = nn.functional.mse_loss(out, target)
        loss.backward()

        assert layer.magnitude.grad is not None and layer.magnitude.grad.abs().sum() > 0
        assert layer.lora_A.weight.grad is not None and layer.lora_A.weight.grad.abs().sum() > 0
        assert layer.lora_B.weight.grad is not None and layer.lora_B.weight.grad.abs().sum() > 0
        assert layer.base_layer.weight.grad is None
        grads[detach] = (
            layer.lora_A.weight.grad.clone(),
            layer.lora_B.weight.grad.clone(),
            layer.magnitude.grad.clone(),
        )

    # Magnitude gradient is identical because dL/dm does not differentiate through ||V||_row.
    assert torch.allclose(grads[True][2], grads[False][2], atol=1e-5)
    # Directional gradients (A, B) differ because detach_norm drops d(||V||)/dV term (§4.3).
    assert not torch.allclose(grads[True][0], grads[False][0], atol=1e-5)
    assert not torch.allclose(grads[True][1], grads[False][1], atol=1e-5)


def test_inject_save_load_and_parameter_count() -> None:
    """Test model-level injection, param counting, checkpoint save/load, and merge."""
    torch.manual_seed(7)
    model = nn.Sequential(TinyAttentionBlock(32), TinyAttentionBlock(32))
    cfg = AdapterConfig(
        method="dora",
        r=8,
        alpha=16.0,
        dropout=0.0,
        detach_norm=True,
        target_modules=("q_proj", "k_proj"),
        unfreeze_bias=False,
        unfreeze_layer_norms=False,
    )
    replaced = inject_adapters(model, cfg)
    assert len(replaced) == 4  # 2 blocks x (q_proj, k_proj)

    stats = count_parameters(model)
    # Each DoRALinear(32, 32, r=8) adds 32*8 + 8*32 + 32 = 544 trainable params.
    assert stats["trainable_params"] == 4 * 544

    # One optimizer step
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randn(2, 6, 32)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()

    expected_out = model(x).detach()
    ckpt = extract_adapter_state_dict(model)

    # Recreate fresh model with identical base weights and load adapter checkpoint.
    torch.manual_seed(7)
    fresh = nn.Sequential(TinyAttentionBlock(32), TinyAttentionBlock(32))
    inject_adapters(fresh, cfg)
    load_adapter_state_dict(fresh, ckpt, strict=True)
    reloaded_out = fresh(x).detach()
    assert torch.allclose(expected_out, reloaded_out, atol=1e-5)

    # Merge & unmerge across whole model
    assert merge_adapters(fresh) == 4
    assert torch.allclose(expected_out, fresh(x).detach(), atol=1e-5)
    assert unmerge_adapters(fresh) == 4
    assert torch.allclose(expected_out, fresh(x).detach(), atol=1e-5)


def test_lora_baseline_layer() -> None:
    torch.manual_seed(3)
    base = nn.Linear(16, 16)
    x = torch.randn(2, 16)
    ref = base(x).detach()
    lora = LoRALinear(copy.deepcopy(base), r=4, alpha=8.0)
    assert torch.allclose(lora(x), ref, atol=1e-5)
    with torch.no_grad():
        lora.lora_B.weight.fill_(0.1)
    unmerged = lora(x).detach()
    lora.merge()
    assert torch.allclose(lora(x), unmerged, atol=1e-5)
    lora.unmerge()
    assert torch.allclose(lora(x), unmerged, atol=1e-5)


def test_delta_m_and_d_math() -> None:
    """Verify Eq. (3)-(4) on exact analytical cases and state_dict reconstruction."""
    w0 = torch.tensor([[3.0, 4.0], [0.0, 2.0]])  # row norms: [5.0, 2.0]
    # Pure scaling by 2x -> Delta M = mean(|10-5|, |4-2|) = 3.5, Delta D = 0.0
    wt_scaled = w0 * 2.0
    dm, dd = compute_delta_m_and_d(w0, wt_scaled)
    assert abs(dm - 3.5) < 1e-5, f"Expected 3.5, got {dm}"
    assert abs(dd - 0.0) < 1e-5, f"Expected 0.0, got {dd}"

    # Pure 90-degree rotation -> Delta M = 0.0, Delta D = 1 - cos(90) = 1.0
    wt_rot = torch.tensor([[-4.0, 3.0], [2.0, 0.0]])
    dm_r, dd_r = compute_delta_m_and_d(w0, wt_rot)
    assert abs(dm_r - 0.0) < 1e-5, f"Expected 0.0, got {dm_r}"
    assert abs(dd_r - 1.0) < 1e-5, f"Expected 1.0, got {dd_r}"

    # Reconstruct effective weight from DoRA state_dict
    base = nn.Linear(8, 6, bias=False)
    layer = DoRALinear(base, r=2, alpha=4.0, detach_norm=True)
    with torch.no_grad():
        layer.lora_B.weight.fill_(0.1)
        layer.magnitude.mul_(1.1)
    expected_w = layer.get_effective_weight().detach().cpu().float()
    sd = {f"layers.0.q_proj.{k}": v for k, v in layer.state_dict().items()}
    reconstructed = reconstruct_effective_weights_from_state_dict(sd, alpha=4.0, rank=2, target_types=("Q",))
    assert "layers.0.q_proj" in reconstructed
    assert torch.allclose(reconstructed["layers.0.q_proj"], expected_w, atol=1e-5)


if __name__ == "__main__":
    test_dora_init_exact_equivalence()
    test_dora_merge_unmerge_equivalence()
    test_dora_detach_norm_vs_full_norm_gradients()
    test_inject_save_load_and_parameter_count()
    test_lora_baseline_layer()
    test_delta_m_and_d_math()
    print("All DoRA/LoRA & Delta M/D unit tests passed!")
