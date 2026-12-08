"""Focused CPU unit tests for Stage 3 confirmed fixes (C4.1, C4.2, C4.3, C4.4A, C3.5a)."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import preprocess_dewarp
from uni_omr import MixStyle2d, _resize_fullpage_pil
from uni_omr_v2 import HybridAxialMergerEncoder, InkTokenRouterV2, UniOMRv2Config


# ---------------------------------------------------------------------------
# C4.1: _resize_fullpage_pil upscale branch rounds to exact multiples of 16
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "orig_size",
    [
        (613, 437),
        (500, 357),
        (701, 989),
        (333, 211),
    ],
)
def test_c4_1_resize_fullpage_pil_upscale_mult16(orig_size: tuple[int, int]) -> None:
    img = Image.new("RGB", orig_size, color=(240, 240, 240))
    out = _resize_fullpage_pil(
        img,
        fullpage_max_dim=1536,
        min_max_dim=1024,
        area_budget=False,
    )
    w, h = out.size
    assert w % 16 == 0, f"Upscaled width {w} is not a multiple of 16 (orig={orig_size})"
    assert h % 16 == 0, f"Upscaled height {h} is not a multiple of 16 (orig={orig_size})"
    assert 16 <= w <= 1536
    assert 16 <= h <= 1536
    assert max(w, h) == 1024


# ---------------------------------------------------------------------------
# C4.2: crop_dark_borders ignores stray bright border specks via 2% threshold
# ---------------------------------------------------------------------------

def test_c4_2_crop_dark_borders_ignores_stray_speck() -> None:
    h, w = 400, 300
    arr = np.full((h, w, 3), 12, dtype=np.uint8)  # dark desk border (~0.047 luma)
    # Central bright paper sheet
    arr[60:340, 50:250, :] = 230
    # Stray bright specks at the very corners/edges inside the dark border
    arr[0:2, 0:2, :] = 250
    arr[h - 2 : h, w - 2 : w, :] = 250
    arr[0, w // 2, :] = 250

    img = Image.fromarray(arr, mode="RGB")
    cropped, meta = preprocess_dewarp.crop_dark_borders(img, margin_px=6)

    assert meta["cropped"] is True, f"Expected dark borders to be cropped despite specks: {meta}"
    x0, y0, x1, y1 = meta["bbox"]
    assert x0 > 20 and x1 < w - 20
    assert y0 > 20 and y1 < h - 20
    # Paper interior (50..250, 60..340) plus safety margin must be preserved
    assert x0 <= 50 and x1 >= 250
    assert y0 <= 60 and y1 >= 340
    assert cropped.size == (x1 - x0, y1 - y0)


def test_c4_2_crop_dark_borders_tiny_paper_fallback_no_crash() -> None:
    # Paper region is < 2% of width/height so mean(axis)>=0.02 is empty -> .any() fallback must work
    h, w = 256, 256
    arr = np.full((h, w, 3), 10, dtype=np.uint8)
    arr[126:129, 126:129, :] = 240  # ~1.1% coverage
    img = Image.fromarray(arr, mode="RGB")
    out, meta = preprocess_dewarp.crop_dark_borders(img, margin_px=6)
    # Too small to pass the >=25% size guard, so it cleanly returns uncropped without IndexError
    assert meta["cropped"] is False
    assert out.size == (w, h)


# ---------------------------------------------------------------------------
# C4.3: percentile_border_thr cap (0.22 / 0.35) & UniOMRv2Config wiring
# ---------------------------------------------------------------------------

def test_c4_3_percentile_border_thr_capped_at_default_ceiling() -> None:
    # Bright parchment interior (luma=0.95 -> 0.35*0.95 = 0.3325 > 0.22)
    # Edge-connected medium-dark band at luma=0.26 (above 0.22 cap, below old 0.3325 uncapped)
    H, W = 128, 128
    img = torch.full((1, 3, H, W), 0.95, dtype=torch.float32)
    img[:, :, :, :24] = 0.26  # left edge luma 0.26

    _, paper_gate, effective_paper = InkTokenRouterV2._compute_ink_and_paper_gate(
        img,
        h_p=H // 16,
        w_p=W // 16,
        patch_stride_hw=(16, 16),
        percentile_border_thr=True,
    )
    assert bool(effective_paper.all()), "Capped dark_thr<=0.22 must not mask luma=0.26 edge notation"
    assert torch.allclose(paper_gate, torch.ones_like(paper_gate))


def test_c4_3_percentile_border_thr_config_wiring_and_backward_compat() -> None:
    cfg_default = UniOMRv2Config(d_model=64, n_heads=4, n_kv_heads=2, n_axial_layers=1, n_global_layers=1, n_dec_layers=1)
    assert cfg_default.percentile_border_thr is False
    assert cfg_default.vrfm_band_alpha == pytest.approx(0.30)
    enc_default = HybridAxialMergerEncoder(cfg_default)
    assert enc_default.router.percentile_border_thr is False

    cfg_enabled = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=1,
        percentile_border_thr=True,
    )
    assert cfg_enabled.percentile_border_thr is True
    enc_enabled = HybridAxialMergerEncoder(cfg_enabled)
    assert enc_enabled.router.percentile_border_thr is True

    # Confirm paper_gate for true dark border remains 0.05 (untouched)
    img_dark_edge = torch.full((1, 3, 128, 128), 0.90, dtype=torch.float32)
    img_dark_edge[:, :, :, :32] = 0.02
    _, paper_gate, effective_paper = InkTokenRouterV2._compute_ink_and_paper_gate(
        img_dark_edge, h_p=8, w_p=8, patch_stride_hw=(16, 16), percentile_border_thr=True
    )
    assert not bool(effective_paper[:, :, :, 0].any())
    assert torch.allclose(paper_gate[:, :, :, 0], torch.full_like(paper_gate[:, :, :, 0], 0.05))


# ---------------------------------------------------------------------------
# C4.4 Part A: DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX raised to 40.0
# ---------------------------------------------------------------------------

def test_c4_4a_dewarp_2d_guard_px_is_40() -> None:
    assert preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX == 40.0
    sig = inspect.signature(preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp)
    assert sig.parameters["max_dy_guard_px"].default == 40.0


# ---------------------------------------------------------------------------
# C3.5(a): MixStyle2d deterministic [1, 0] swap when B == 2
# ---------------------------------------------------------------------------

def test_c3_5a_mixstyle2d_b2_deterministic_swap() -> None:
    torch.manual_seed(0)
    ms = MixStyle2d(p=1.0, alpha=2.0)
    ms.train()

    # Sample 0: mean ~ 0, std ~ 1; Sample 1: mean ~ 10, std ~ 2
    base = torch.randn(1, 8, 16, 16)
    base = (base - base.mean(dim=(2, 3), keepdim=True)) / (base.std(dim=(2, 3), keepdim=True) + 1e-6)
    x0 = base.clone()
    x1 = base * 2.0 + 10.0
    x = torch.cat([x0, x1], dim=0)  # B == 2

    # First prove deterministic [1, 0] swap across 25 calls with fixed lmda=0.5 (would fail ~50% with randperm(2))
    orig_sample = ms._sample_beta
    ms._sample_beta = lambda shape, device, dtype: torch.full(shape, 0.5, device=device, dtype=dtype)  # type: ignore[method-assign]
    try:
        for _ in range(25):
            out = ms(x)
            assert torch.isfinite(out).all()
            assert float(out[0].mean()) == pytest.approx(5.0, abs=1e-4)
            assert float(out[1].mean()) == pytest.approx(5.0, abs=1e-4)
    finally:
        ms._sample_beta = orig_sample  # type: ignore[method-assign]

    # Also verify with real Beta(2.0, 2.0) sampling: every call mixes strictly toward partner
    for _ in range(25):
        out = ms(x)
        assert torch.isfinite(out).all()
        m0 = float(out[0].mean())
        m1 = float(out[1].mean())
        assert m0 > 1e-3, f"Sample 0 was not mixed with sample 1 (mean={m0})"
        assert m1 < 10.0 - 1e-3, f"Sample 1 was not mixed with sample 0 (mean={m1})"


def test_c3_5a_mixstyle2d_b3_still_works() -> None:
    torch.manual_seed(42)
    ms = MixStyle2d(p=1.0, alpha=0.1)
    ms.train()
    x = torch.randn(3, 8, 8, 8)
    out = ms(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
