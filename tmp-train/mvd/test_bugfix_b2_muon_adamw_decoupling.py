#!/usr/bin/env python3
"""Comprehensive CPU unit tests for Silent Bug B2:
Decoupled Muon + AdamW gradient clipping, separate grad_norm telemetry,
and --muon-lr / match_rms_adamw LR-ratio decoupling in train_uni_v2.py.
"""

from __future__ import annotations

import copy
import math
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_uni_v2 as tv2  # noqa: E402


class _ToyHybridOMRModel(nn.Module):
    """Minimal toy model with the exact parameter namespaces partitioned by build_optimizer_v2."""

    def __init__(self, d_model: int = 32, vocab_size: int = 64) -> None:
        super().__init__()
        # AdamW params: 4D conv backbone, tok_emb, lm_head, 1D norm & bias
        self.backbone = nn.Sequential(
            nn.Conv2d(3, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(4, d_model),
        )
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

        # Muon params: 2D matrices under encoder.global_layers.* and dec_layers.*
        self.encoder = nn.Module()
        self.encoder.global_layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model * 4, bias=False),
                    nn.GELU(),
                    nn.Linear(d_model * 4, d_model, bias=False),
                )
            ]
        )
        self.dec_layers = nn.ModuleList([nn.Linear(d_model, d_model, bias=True)])

    def forward(self, img: torch.Tensor, tok: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(img).mean(dim=(-2, -1))  # (B, D)
        h = self.encoder.global_layers[0](feat) + self.tok_emb(tok).mean(dim=1)
        h = self.dec_layers[0](h)
        return self.lm_head(h)


def _compute_toy_grads(model: _ToyHybridOMRModel, img: torch.Tensor, tok: torch.Tensor, target: torch.Tensor) -> None:
    model.zero_grad(set_to_none=True)
    logits = model(img, tok)
    loss = nn.functional.cross_entropy(logits, target)
    loss.backward()


def test_b2_muon_1000x_spike_leaves_adamw_update_bit_identical():
    """A 1000x gradient spike on a Muon 2D weight matrix must leave AdamW param updates 100% bit-identical."""
    torch.manual_seed(1234)
    base_model = _ToyHybridOMRModel(d_model=32, vocab_size=64)
    spiked_model = copy.deepcopy(base_model)
    joint_model = copy.deepcopy(base_model)

    img = torch.randn(2, 3, 16, 16)
    tok = torch.randint(0, 64, (2, 6))
    target = torch.randint(0, 64, (2,))

    opt_base = tv2.build_optimizer_v2(
        base_model, optimizer_name="muon", lr=3e-4, weight_decay=0.01, device_type="cpu", allow_cpu_muon=True
    )
    opt_spiked = tv2.build_optimizer_v2(
        spiked_model, optimizer_name="muon", lr=3e-4, weight_decay=0.01, device_type="cpu", allow_cpu_muon=True
    )
    opt_joint = tv2.build_optimizer_v2(
        joint_model, optimizer_name="muon", lr=3e-4, weight_decay=0.01, device_type="cpu", allow_cpu_muon=True
    )
    assert opt_base.mode == "muon+adamw"
    assert len(opt_base.muon_param_names) == 3
    assert len(opt_base.adamw_param_names) > 0

    # Warmup step 1 so AdamW has non-zero exp_avg / exp_avg_sq state (steady-state training)
    for m, opt in ((base_model, opt_base), (spiked_model, opt_spiked), (joint_model, opt_joint)):
        _compute_toy_grads(m, img, tok, target)
        opt.clip_grad_norm_(max_norm=1.0)
        opt.step()

    # Step 2: identical baseline grads, then inject a 1000x spike into a Muon 2D weight matrix
    img2 = torch.randn(2, 3, 16, 16)
    tok2 = torch.randint(0, 64, (2, 6))
    target2 = torch.randint(0, 64, (2,))
    for m in (base_model, spiked_model, joint_model):
        _compute_toy_grads(m, img2, tok2, target2)

    with torch.no_grad():
        spiked_model.encoder.global_layers[0][0].weight.grad.mul_(1000.0)
        joint_model.encoder.global_layers[0][0].weight.grad.mul_(1000.0)

    # Decoupled clipping on base & spiked
    norms_base = opt_base.clip_grad_norm_(max_norm=1.0)
    norms_spiked = opt_spiked.clip_grad_norm_(max_norm=1.0)
    opt_base.step()
    opt_spiked.step()

    # Negative control: legacy joint clipping on joint_model
    torch.nn.utils.clip_grad_norm_(joint_model.parameters(), 1.0)
    opt_joint.step()

    # 1. Telemetry reports distinct grad_norm_muon and grad_norm_adamw; AdamW norm is bit-identical!
    assert "grad_norm_muon" in norms_base and "grad_norm_adamw" in norms_base
    assert norms_spiked["grad_norm_muon"] > 20.0 * norms_base["grad_norm_muon"]
    assert norms_spiked["grad_norm_adamw"] == pytest.approx(norms_base["grad_norm_adamw"], rel=0.0, abs=0.0)

    # 2. EVERY AdamW parameter (conv backbone, GroupNorm, tok_emb, lm_head, dec bias) is BIT-IDENTICAL!
    adamw_set = set(opt_base.adamw_param_names)
    base_sd = dict(base_model.named_parameters())
    spiked_sd = dict(spiked_model.named_parameters())
    joint_sd = dict(joint_model.named_parameters())
    for name in adamw_set:
        assert torch.equal(spiked_sd[name].data, base_sd[name].data), (
            f"AdamW param {name} drifted under 1000x Muon spike! "
            f"max_diff={(spiked_sd[name].data - base_sd[name].data).abs().max().item()}"
        )

    # 3. Confirm legacy joint clipping WOULD have corrupted AdamW updates (proving the bug was real)
    joint_drift = max(
        (joint_sd[name].data - base_sd[name].data).abs().max().item()
        for name in adamw_set
    )
    assert joint_drift > 1e-5, f"Expected legacy joint clipping to shrink AdamW step, got drift={joint_drift}"


def test_b2_telemetry_distinguishes_adamw_spike_and_zero_sync_tensors():
    """AdamW spikes must be visible in grad_norm_adamw, and clip_grad_norm_tensors_ matches floats."""
    torch.manual_seed(7)
    model = _ToyHybridOMRModel(d_model=16, vocab_size=32)
    opt = tv2.build_optimizer_v2(
        model, optimizer_name="muon", lr=1e-3, device_type="cpu", allow_cpu_muon=True
    )

    # Small Muon grad, large AdamW grad on tok_emb
    for name, p in model.named_parameters():
        if name in set(opt.muon_param_names):
            p.grad = torch.full_like(p, 1e-3)
        elif name == "tok_emb.weight":
            p.grad = torch.full_like(p, 5.0)
        else:
            p.grad = torch.zeros_like(p)

    gn_t = opt.clip_grad_norm_tensors_(max_norm=1.0)
    assert set(gn_t.keys()) == {"grad_norm_muon", "grad_norm_adamw"}
    assert all(isinstance(v, torch.Tensor) and not v.requires_grad for v in gn_t.values())
    assert float(gn_t["grad_norm_adamw"].item()) > 10.0
    assert float(gn_t["grad_norm_muon"].item()) < 0.2
    # Post-clip AdamW norm is clamped to 1.0 while Muon grads were untouched
    assert float(model.tok_emb.weight.grad.norm().item()) == pytest.approx(1.0, rel=1e-4)

    # Independent muon_max_norm=0.0 skips clipping Muon while still clipping AdamW
    for name, p in model.named_parameters():
        if name in set(opt.muon_param_names):
            p.grad = torch.full_like(p, 10.0)
        elif name == "tok_emb.weight":
            p.grad = torch.full_like(p, 10.0)
    muon_before = model.dec_layers[0].weight.grad.clone()
    norms = opt.clip_grad_norm_(max_norm=1.0, muon_max_norm=0.0)
    assert "grad_norm_adamw" in norms and "grad_norm_muon" not in norms
    assert torch.equal(model.dec_layers[0].weight.grad, muon_before)
    assert float(model.tok_emb.weight.grad.norm().item()) == pytest.approx(1.0, rel=1e-4)

    # Pure AdamW fallback mode reports grad_norm_adamw only
    opt_adam = tv2.build_optimizer_v2(model, optimizer_name="adamw", lr=1e-3, device_type="cpu")
    norms_adam = opt_adam.clip_grad_norm_(max_norm=1.0)
    assert set(norms_adam.keys()) == {"grad_norm_adamw"}
    assert opt_adam.muon_base_lr is None
    assert opt_adam.adamw_base_lr == pytest.approx(1e-3)

    # max_norm <= 0.0 is a clean no-op
    assert opt.clip_grad_norm_(max_norm=0.0) == {}


def test_b2_muon_lr_default_and_match_rms_adamw_no_double_scaling():
    """Omitting --muon-lr must default to lr (not double-scaled) and match AdamW's 0.2*lr update RMS."""
    torch.manual_seed(99)
    model = _ToyHybridOMRModel(d_model=64, vocab_size=64)
    base_lr = 3e-4

    # 1. Default muon_lr=None -> eff_muon_lr == lr (no double-scaling with match_rms_adamw)
    opt_def = tv2.build_optimizer_v2(
        model, optimizer_name="muon", lr=base_lr, muon_lr=None, device_type="cpu", allow_cpu_muon=True
    )
    assert opt_def.muon_base_lr == pytest.approx(base_lr)
    assert opt_def.adamw_base_lr == pytest.approx(base_lr)

    # 2. Empirical RMS check on rectangular & square 2D matrices with BatchedMuon(match_rms_adamw)
    for shape in ((64, 256), (256, 64), (128, 128)):
        w = nn.Parameter(torch.zeros(shape, dtype=torch.float32))
        w.grad = torch.randn(shape, dtype=torch.float32)
        opt_m = tv2.BatchedMuon([w], lr=base_lr, weight_decay=0.0, momentum=0.95, nesterov=True, ns_steps=5, adjust_lr_fn="match_rms_adamw")
        opt_m.step()
        update_rms = float(w.data.pow(2).mean().sqrt().item())
        target_rms = 0.2 * base_lr
        # Newton-Schulz 5-step quintic yields singular values in ~[0.75, 1.15], so RMS ~ 0.2 * lr (never 10x off)
        assert 0.5 * target_rms <= update_rms <= 1.5 * target_rms, (
            f"shape={shape}: update_rms={update_rms:.3e} vs target 0.2*lr={target_rms:.3e}"
        )

    # 3. Explicit muon_lr preserves exact ratio through set_lr(lr_scale)
    opt_sep = tv2.build_optimizer_v2(
        model, optimizer_name="muon", lr=1.5e-4, muon_lr=5.0e-4, device_type="cpu", allow_cpu_muon=True
    )
    assert opt_sep.muon_base_lr == pytest.approx(5.0e-4)
    assert opt_sep.adamw_base_lr == pytest.approx(1.5e-4)
    opt_sep.set_lr(0.25)
    assert opt_sep.optimizers[0].param_groups[0]["lr"] == pytest.approx(5.0e-4 * 0.25)
    assert opt_sep.optimizers[1].param_groups[0]["lr"] == pytest.approx(1.5e-4 * 0.25)
    assert math.isclose(
        opt_sep.optimizers[0].param_groups[0]["lr"] / opt_sep.optimizers[1].param_groups[0]["lr"],
        5.0e-4 / 1.5e-4,
        rel_tol=1e-9,
    )


def test_b2_no_joint_clip_grad_norm_call_sites_remain_in_train_uni_v2():
    """Source guard: train_uni_v2.py must never call torch.nn.utils.clip_grad_norm_ outside HybridOptimizerV2."""
    src_v2 = (Path(__file__).resolve().parent / "train_uni_v2.py").read_text(encoding="utf-8")
    matches = list(re.finditer(r"torch\.nn\.utils\.clip_grad_norm_\(", src_v2))
    assert len(matches) == 1, (
        f"Expected exactly 1 torch.nn.utils.clip_grad_norm_ call (inside HybridOptimizerV2), found {len(matches)}"
    )
    # Verify the training loop calls opt.clip_grad_norm_tensors_ (zero-sync decoupled)
    assert "opt.clip_grad_norm_tensors_(grad_clip, muon_max_norm=muon_grad_clip)" in src_v2

    # Verify uni_omr.py (v1) has no Muon / HybridOptimizer (pure AdamW only)
    src_v1 = (Path(__file__).resolve().parent / "uni_omr.py").read_text(encoding="utf-8")
    assert "HybridOptimizer" not in src_v1
    assert "torch.optim.Muon" not in src_v1
