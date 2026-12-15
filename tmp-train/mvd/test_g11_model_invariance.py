"""Unit tests for GPU Model Visual Invariance Modules (G11) and UniOMRv2 integration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import uni_omr_v2
from visual_invariance_g11 import (
    BatchFDA2d,
    EncPatchDrop,
    LocalBandMixStyle,
    OnlinePolarityAug,
    StochasticStyleNormDrop2d,
    StyleAdversarialHead,
)


def _tiny_v2_cfg(**overrides) -> uni_omr_v2.UniOMRv2Config:
    base = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=256,
        n_bg_summary=2,
        n_register_tokens=2,
        dropout=0.0,
        coord_dropout=0.0,
        backbone_drop_path=0.0,
        p2_lateral_drop_prob=0.0,
        sa_attn_dropout=0.0,
        rope_jitter=0.0,
    )
    base.update(overrides)
    return uni_omr_v2.UniOMRv2Config(**base)


# ---------------------------------------------------------------------------
# 1. BatchFDA2d: NC zero-bleed, staff-notched, B=1 safe, eval no-op
# ---------------------------------------------------------------------------

def test_batch_fda_nc_zero_bleed_and_staff_notch() -> None:
    torch.manual_seed(0)
    mod = BatchFDA2d(p=1.0, beta_range=(0.05, 0.12))
    assert sum(p.numel() for p in mod.parameters()) == 0

    # B=1 safe no-op
    x1 = torch.rand(1, 3, 64, 64)
    mod.train()
    assert torch.equal(mod(x1), x1)

    # Pure horizontal stripes in sample 0, blank paper in sample 1, NC blank in sample 2
    x = torch.full((3, 3, 64, 64), 0.95)
    for y in range(0, 64, 8):
        x[0, :, y : y + 2, :] = 0.05
    nc_mask = torch.tensor([False, False, True], dtype=torch.bool)

    out = mod(x, is_neg_control=nc_mask)
    # NC row must be 100% bit-exact untouched
    assert torch.equal(out[2], x[2]), "BatchFDA2d must never bleed into neg_control rows"
    # Sample 1 must not receive horizontal stripes from sample 0 because kx ~= 0 is notched
    row_std = float(out[1].mean(dim=(0, 2)).std().item())
    assert row_std < 0.01, f"Staff harmonics leaked across BatchFDA2d kx=0 notch: row_std={row_std}"

    # Eval mode: bit-exact no-op
    mod.eval()
    assert torch.equal(mod(x), x)


# ---------------------------------------------------------------------------
# 2. LocalBandMixStyle: 0 params, 0 eval cost, B=1 safe
# ---------------------------------------------------------------------------

def test_local_band_mixstyle_b1_safe_and_eval_noop() -> None:
    torch.manual_seed(1)
    mod = LocalBandMixStyle(p=1.0, band_range=(2, 6))
    assert sum(p.numel() for p in mod.parameters()) == 0

    # B=1 safe
    x1 = torch.randn(1, 16, 32, 32)
    mod.train()
    assert torch.equal(mod(x1), x1)

    # B=3 modifies features during training
    x3 = torch.randn(3, 16, 32, 32) * torch.tensor([1.0, 3.0, 0.2]).view(3, 1, 1, 1)
    x3 = x3 + torch.tensor([0.0, 5.0, -4.0]).view(3, 1, 1, 1)
    y3 = mod(x3)
    assert y3.shape == x3.shape
    assert not torch.allclose(y3, x3)

    # Eval mode: bit-exact no-op
    mod.eval()
    assert torch.equal(mod(x3), x3)


# ---------------------------------------------------------------------------
# 3. StochasticStyleNormDrop2d: contrast >= 12% guard & eval no-op
# ---------------------------------------------------------------------------

def test_stochastic_style_norm_drop_contrast_guard() -> None:
    torch.manual_seed(2)
    mod = StochasticStyleNormDrop2d(p=1.0, min_contrast=0.12)
    assert sum(p.numel() for p in mod.parameters()) == 0

    # Low-contrast image (~0.15 contrast) with strong channel tint
    x = torch.full((2, 3, 64, 64), 0.85)
    x[:, 0] = 0.90
    x[:, 2] = 0.72
    x[:, :, 10:14, 5:60] -= 0.16  # thin dark line
    pre_c = StochasticStyleNormDrop2d._spatial_contrast(x)
    assert bool((pre_c >= 0.12).all().item())

    mod.train()
    y = mod(x)
    post_c = StochasticStyleNormDrop2d._spatial_contrast(y)
    assert bool((post_c >= 0.12 - 1e-5).all().item()), f"Post-drop contrast dropped below 12%: {post_c}"

    mod.eval()
    assert torch.equal(mod(x), x)


# ---------------------------------------------------------------------------
# 4. OnlinePolarityAug: p <= 0.02, skip offline polarity==-1, 0% Stage 1 & cooldown
# ---------------------------------------------------------------------------

def test_online_polarity_aug_guards() -> None:
    # Clamp p_inv_on strictly to <= 0.02
    mod = OnlinePolarityAug(p_inv_on=0.50, stage=2, train_progress=0.50)
    assert mod.p_inv_on <= 0.02 + 1e-9
    assert sum(p.numel() for p in mod.parameters()) == 0

    x = torch.full((64, 3, 16, 16), 0.90)
    mod.train()

    # Stage 1 -> strictly 0% inversion
    assert torch.equal(mod(x, stage=1, train_progress=0.5), x)

    # Final 10% cooldown -> strictly 0% inversion
    assert torch.equal(mod(x, stage=2, train_progress=0.90), x)
    assert torch.equal(mod(x, stage=2, train_progress=0.99), x)

    # Offline polarity == -1 rows are NEVER inverted
    off_pol = torch.full((64,), -1, dtype=torch.long)
    for _ in range(20):
        assert torch.equal(mod(x, offline_polarity=off_pol, stage=2, train_progress=0.5), x)

    # Non-inverted rows DO invert occasionally at ~2% in Stage 2 mid-training
    torch.manual_seed(42)
    n_inv = 0
    for _ in range(20):
        out = mod(x, offline_polarity=torch.ones(64, dtype=torch.long), stage=2, train_progress=0.5)
        n_inv += int((out[:, 0, 0, 0] < 0.5).sum().item())
    assert n_inv > 0, "Expected at least 1 inversion across 1280 draws at p=0.02"

    # Eval mode: bit-exact no-op
    mod.eval()
    assert torch.equal(mod(x, stage=2, train_progress=0.5), x)


# ---------------------------------------------------------------------------
# 5. EncPatchDrop: 5-15% drop in train, 0 eval cost
# ---------------------------------------------------------------------------

def test_enc_patch_drop_train_and_eval() -> None:
    torch.manual_seed(5)
    mod = EncPatchDrop(drop_prob=0.10, drop_range=(0.05, 0.15))
    assert sum(p.numel() for p in mod.parameters()) == 0

    tokens = torch.randn(2, 104, 64)  # 100 fg + 4 bg_summary
    mod.train()
    kept, keep_idx = mod(tokens, n_bg_summary=4)
    assert keep_idx is not None
    # Dropped between 5% and 15% of 100 fg tokens -> kept fg in [85, 95], total in [89, 99]
    assert 89 <= kept.shape[1] <= 99
    # Last 4 indices must be the 4 bg summary tokens [100, 101, 102, 103]
    assert torch.equal(keep_idx[:, -4:], torch.tensor([[100, 101, 102, 103]] * 2))

    # Eval mode: bit-exact no-op
    mod.eval()
    kept_e, idx_e = mod(tokens, n_bg_summary=4)
    assert idx_e is None
    assert torch.equal(kept_e, tokens)


# ---------------------------------------------------------------------------
# 6. StyleAdversarialHead: < 0.5M params & exact GRL gradient sign flip
# ---------------------------------------------------------------------------

def test_style_adversarial_head_params_and_grl_sign_flip() -> None:
    head = StyleAdversarialHead(d_model=768, num_styles=32, hidden_dim=256, lambd=1.5)
    n_params = sum(p.numel() for p in head.parameters())
    assert n_params < 500_000, f"StyleAdversarialHead params {n_params} >= 0.5M"

    torch.manual_seed(7)
    x_pos = torch.randn(2, 16, 768, requires_grad=True)
    x_neg = x_pos.detach().clone().requires_grad_(True)
    targets = torch.tensor([0, 3], dtype=torch.long)

    # Reference gradient without GRL (manual forward through norm/fc1/act/fc2)
    pooled_pos = x_pos.mean(dim=1)
    logits_pos = head.fc2(head.act(head.fc1(head.norm(pooled_pos))))
    loss_pos = F.cross_entropy(logits_pos, targets)
    loss_pos.backward()

    # Gradient WITH GRL (lambd=1.5)
    head.zero_grad()
    logits_neg = head(x_neg)
    assert logits_neg is not None
    loss_neg = F.cross_entropy(logits_neg, targets)
    loss_neg.backward()

    assert torch.allclose(x_neg.grad, -1.5 * x_pos.grad, atol=1e-5, rtol=1e-4), (
        "GRL must flip gradient sign and scale by -lambd"
    )


# ---------------------------------------------------------------------------
# 7. UniOMRv2Net: checkpoint compat (missing=0, unexpected=0) & eval bit-exact
# ---------------------------------------------------------------------------

def test_uni_omr_v2_g11_checkpoint_compat_and_eval_parity() -> None:
    torch.manual_seed(10)
    cfg_legacy = _tiny_v2_cfg()
    m_legacy = uni_omr_v2.UniOMRv2Net(cfg_legacy)
    legacy_sd = m_legacy.state_dict()

    # Enable all 0-param G11 modules (BatchFDA, LocalBandMixStyle, StyleNormDrop, PolarityAug, EncPatchDrop)
    cfg_g11 = _tiny_v2_cfg(
        g11_batch_fda_prob=0.5,
        g11_local_band_mixstyle_prob=0.5,
        g11_style_norm_drop_prob=0.5,
        g11_polarity_aug_prob=0.02,
        g11_enc_patch_drop_prob=0.10,
    )
    m_g11 = uni_omr_v2.UniOMRv2Net(cfg_g11)
    missing, unexpected = m_g11.load_state_dict(legacy_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0

    # Eval mode must be 100% bit-exact vs legacy model
    m_legacy.eval()
    m_g11.eval()
    imgs = torch.rand(2, 3, 64, 64)
    tgt_ids = torch.tensor([[1, 5, 6, 7], [1, 8, 9, 2]], dtype=torch.long)
    with torch.no_grad():
        out_leg = m_legacy(imgs, tgt_ids)
        out_g11 = m_g11(imgs, tgt_ids)
    assert torch.equal(out_leg["logits"], out_g11["logits"]), "G11 modules must be bit-exact no-op in eval()"

    # Full G11 + StyleAdversarialHead training forward + backward + strip_aux_heads()
    cfg_full = _tiny_v2_cfg(
        g11_batch_fda_prob=0.5,
        g11_local_band_mixstyle_prob=0.5,
        g11_style_norm_drop_prob=0.5,
        g11_polarity_aug_prob=0.02,
        g11_enc_patch_drop_prob=0.10,
        g11_enable_style_adv_head=True,
        g11_style_adv_num_classes=8,
    )
    m_full = uni_omr_v2.UniOMRv2Net(cfg_full)
    m_full.train()
    nc = torch.tensor([False, True], dtype=torch.bool)
    off_pol = torch.tensor([1, -1], dtype=torch.long)
    out_tr = m_full(imgs, tgt_ids, is_neg_control=nc, offline_polarity=off_pol)
    assert "style_adv_logits" in out_tr
    assert out_tr["style_adv_logits"].shape == (2, 8)
    loss = out_tr["logits"].mean() + out_tr["style_adv_logits"].mean()
    loss.backward()

    # strip_aux_heads() removes style_adv_head, batch_fda, polarity_aug for 0%-cost ONNX export
    m_full.strip_aux_heads()
    assert m_full.style_adv_head is None
    assert m_full.batch_fda is None
    assert m_full.polarity_aug is None
