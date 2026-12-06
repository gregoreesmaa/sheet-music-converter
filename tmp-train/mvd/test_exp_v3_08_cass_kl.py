"""CPU unit tests for EXP-V3-08 training hooks (`--cass-prob-end` & `--cross-style-kl-weight`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_uni_v2 as tuv2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def test_cass_prob_linear_ramp_and_constant_fallback():
    """compute_cass_prob supports warmup gating, linear ramp, and constant backward-compat fallback."""
    # 1. Constant fallback when cass_prob_end == 0.0
    assert tuv2.compute_cass_prob(0.10, cass_prob=0.15, cass_prob_end=0.0, cass_start_frac=0.25) == 0.0
    assert tuv2.compute_cass_prob(0.25, cass_prob=0.15, cass_prob_end=0.0, cass_start_frac=0.25) == pytest.approx(0.15)
    assert tuv2.compute_cass_prob(0.75, cass_prob=0.15, cass_prob_end=0.0, cass_start_frac=0.25) == pytest.approx(0.15)
    assert tuv2.compute_cass_prob(1.00, cass_prob=0.15, cass_prob_end=0.0, cass_start_frac=0.25) == pytest.approx(0.15)

    # 2. Linear ramp 0.0 -> 0.20 across [0.20, 1.0]
    assert tuv2.compute_cass_prob(0.00, cass_prob=0.0, cass_prob_end=0.20, cass_start_frac=0.20) == 0.0
    assert tuv2.compute_cass_prob(0.19, cass_prob=0.0, cass_prob_end=0.20, cass_start_frac=0.20) == 0.0
    assert tuv2.compute_cass_prob(0.20, cass_prob=0.0, cass_prob_end=0.20, cass_start_frac=0.20) == pytest.approx(0.0)
    assert tuv2.compute_cass_prob(0.60, cass_prob=0.0, cass_prob_end=0.20, cass_start_frac=0.20) == pytest.approx(0.10)
    assert tuv2.compute_cass_prob(1.00, cass_prob=0.0, cass_prob_end=0.20, cass_start_frac=0.20) == pytest.approx(0.20)

    # 3. Non-zero start ramp 0.05 -> 0.25 across [0.0, 1.0] is strictly monotonic
    vals = [tuv2.compute_cass_prob(f, cass_prob=0.05, cass_prob_end=0.25, cass_start_frac=0.0) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert vals == pytest.approx([0.05, 0.10, 0.15, 0.20, 0.25])


def test_cross_style_logit_kl_identity_symmetry_masking_and_gradients():
    """compute_cross_style_logit_kl is 0 on identical logits, symmetric, pad-masked, and differentiable."""
    torch.manual_seed(42)
    la = torch.randn(2, 6, 32, requires_grad=True)
    lb_same = la.detach().clone().requires_grad_(True)
    mask = torch.tensor([[True, True, True, False, False, False], [True, True, False, False, False, False]])

    # Exact 0.0 on identical logits
    kl_same = tuv2.compute_cross_style_logit_kl(la, lb_same, mask=mask, temp=1.5, stop_grad=True)
    assert float(kl_same.item()) == pytest.approx(0.0, abs=1e-6)

    # Strictly positive & symmetric on diverging logits
    lb = torch.randn(2, 6, 32, requires_grad=True)
    kl_ab = tuv2.compute_cross_style_logit_kl(la, lb, mask=mask, temp=2.0, stop_grad=True)
    kl_ba = tuv2.compute_cross_style_logit_kl(lb, la, mask=mask, temp=2.0, stop_grad=True)
    assert float(kl_ab.item()) > 0.05
    assert float(kl_ab.item()) == pytest.approx(float(kl_ba.item()), rel=1e-5)

    # Pad masking invariance: huge perturbation on masked-out positions does not alter loss
    lb_pad_corrupt = lb.detach().clone()
    lb_pad_corrupt[~mask] = 100.0
    kl_corrupt = tuv2.compute_cross_style_logit_kl(la, lb_pad_corrupt, mask=mask, temp=2.0, stop_grad=True)
    assert float(kl_corrupt.item()) == pytest.approx(float(kl_ab.item()), rel=1e-5)

    # Finite non-zero gradients wrt both views
    kl_ab.backward()
    assert la.grad is not None and torch.isfinite(la.grad).all() and float(la.grad.abs().sum()) > 0.0
    assert lb.grad is not None and torch.isfinite(lb.grad).all() and float(lb.grad.abs().sum()) > 0.0
    assert float(la.grad[~mask].abs().sum()) == 0.0

    # All-False mask returns exact 0.0 with zero NaN
    empty_mask = torch.zeros_like(mask)
    kl_empty = tuv2.compute_cross_style_logit_kl(la.detach().requires_grad_(True), lb.detach().requires_grad_(True), mask=empty_mask)
    assert float(kl_empty.item()) == 0.0

    # BF16 inputs stay finite
    kl_bf16 = tuv2.compute_cross_style_logit_kl(la.detach().to(torch.bfloat16), lb.detach().to(torch.bfloat16), mask=mask)
    assert torch.isfinite(kl_bf16) and float(kl_bf16.item()) > 0.0


def test_forward_and_loss_v2_cross_style_kl_opt_in_smoke():
    """forward_and_loss_v2 computes cross_style_kl_loss only when weight > 0 and paired_images provided."""
    torch.manual_seed(0)
    cfg = UniOMRv2Config(
        backbone_channels=(16, 32, 48, 64),
        d_model=64,
        n_dec_layers=1,
        n_heads=4,
        n_kv_heads=2,
        vocab_size=64,
        max_mem_tokens=128,
        mtp_k=0,
    )
    model = UniOMRv2Net(cfg)
    imgs_a = torch.rand(1, 3, 64, 64)
    imgs_b = (imgs_a * 0.85 + 0.05).clamp(0.0, 1.0)
    seq = torch.tensor([[1, 5, 6, 7, 8, 2, 0, 0]], dtype=torch.long)

    # Default (weight=0.0): no cross_style_kl_loss key
    losses_off, _ = tuv2.forward_and_loss_v2(model, imgs_a, seq, kind="fullpage")
    assert "cross_style_kl_loss" not in losses_off

    # Active (weight=0.10 + paired_images): finite positive cross_style_kl_loss + valid backward
    losses_on, _ = tuv2.forward_and_loss_v2(
        model,
        imgs_a,
        seq,
        kind="fullpage",
        cross_style_kl_weight=0.10,
        cross_style_kl_temp=1.5,
        paired_images=imgs_b,
    )
    assert "cross_style_kl_loss" in losses_on
    assert torch.isfinite(losses_on["cross_style_kl_loss"])
    assert float(losses_on["cross_style_kl_loss"].item()) >= 0.0
    losses_on["loss"].backward()
    grad_norm = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
