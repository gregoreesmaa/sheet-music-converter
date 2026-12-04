"""B4 Verification Suite: 2D FFT/autocorrelation non-periodic noise, cover-crop, double-paper, blank margins."""
from __future__ import annotations

import pathlib
import random
import sys

import cv2
import numpy as np
import pytest

MVD_DIR = pathlib.Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import build_real_substrate_bank as brsb  # type: ignore
import uni_omr  # type: ignore


def _autocorr_and_fft_power(img_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized 2D circular spatial autocorrelation and mean-normalized 2D FFT power."""
    x = img_2d.astype(np.float64) - float(np.mean(img_2d))
    f = np.fft.rfft2(x)
    p = np.abs(f) ** 2
    ac = np.fft.irfft2(p, s=x.shape)
    ac /= max(float(ac[0, 0]), 1e-12)
    p_norm = p / max(float(np.mean(p)), 1e-12)
    return ac, p_norm


# ---------------------------------------------------------------------------
# 1. 2D FFT / spatial autocorrelation test for _apply_tiled_u8_noise_cv2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [42, 12345, 99991])
def test_b4_tiled_noise_zero_256px_autocorrelation_and_fft_peak(seed: int) -> None:
    """Prove _apply_tiled_u8_noise_cv2 has ZERO 256-px periodic peak on a 1536x1024 image."""
    h, w = 1536, 1024
    base = np.full((h, w, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    noisy = uni_omr._apply_tiled_u8_noise_cv2(base, rng, sigma=12.0)

    assert noisy.shape == (h, w, 3)
    assert noisy.dtype == np.uint8
    # Sanity: actual noise was applied (std close to ~12, accounting for uint8 rounding)
    noise_std = float(np.std(noisy[:, :, 0].astype(np.float64)))
    assert 9.0 < noise_std < 15.0

    ac, p_norm = _autocorr_and_fft_power(noisy[:, :, 0])

    # Contrast with periodic 256x256 np.tile where ac(256,0) == ac(0,256) == ac(256,256) == 1.0!
    assert abs(float(ac[256, 0])) < 0.02, f"Periodic 256px Y-lag peak detected: {ac[256, 0]:.4f}"
    assert abs(float(ac[0, 256])) < 0.02, f"Periodic 256px X-lag peak detected: {ac[0, 256]:.4f}"
    assert abs(float(ac[256, 256])) < 0.02, f"Periodic 256px diag peak detected: {ac[256, 256]:.4f}"
    assert abs(float(ac[512, 0])) < 0.02, f"Periodic 512px Y-lag peak detected: {ac[512, 0]:.4f}"
    assert abs(float(ac[0, 512])) < 0.02, f"Periodic 512px X-lag peak detected: {ac[0, 512]:.4f}"

    # 2D FFT harmonics for period 256 on 1536x1024 are (ky=6, kx=0), (ky=0, kx=4), (ky=6, kx=4).
    # Periodic 256x256 tiling concentrates >10,000x mean power at these harmonics; non-periodic is near noise floor.
    assert float(p_norm[6, 0]) < 60.0, f"256px Y-harmonic FFT spike: {p_norm[6, 0]:.1f}"
    assert float(p_norm[0, 4]) < 60.0, f"256px X-harmonic FFT spike: {p_norm[0, 4]:.1f}"
    assert float(p_norm[6, 4]) < 60.0, f"256px XY-harmonic FFT spike: {p_norm[6, 4]:.1f}"


@pytest.mark.parametrize("shape", [(180, 300), (300, 180), (500, 700), (128, 128)])
def test_b4_tiled_noise_non_multiple_shapes(shape: tuple[int, int]) -> None:
    h, w = shape
    base = np.full((h, w, 3), 128, dtype=np.uint8)
    noisy = uni_omr._apply_tiled_u8_noise_cv2(base, np.random.default_rng(7), sigma=10.0)
    assert noisy.shape == (h, w, 3)
    assert float(np.std(noisy[:, :, 0].astype(np.float64))) > 6.0


# ---------------------------------------------------------------------------
# 2. Aspect-preserving cover-crop matrix (smaller/larger, portrait/landscape)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "target_hw,sub_hw",
    [
        ((600, 400), (200, 150)),    # substrate smaller than target
        ((400, 300), (1200, 900)),   # substrate larger than target
        ((200, 500), (600, 200)),    # portrait substrate on landscape target
        ((500, 200), (200, 600)),    # landscape substrate on portrait target
        ((300, 300), (300, 300)),    # exact match
    ],
)
def test_b4_cover_crop_aspect_ratio_preserved_all_orientations(
    target_hw: tuple[int, int],
    sub_hw: tuple[int, int],
) -> None:
    """Verify aspect-preserving cover-crop preserves 1:1 circle aspect with zero distortion/crashes."""
    th, tw = target_hw
    sh, sw = sub_hw
    clean = np.full((th, tw, 3), 255, dtype=np.uint8)
    clean[10:20, 10:40, :] = 15  # tiny ink mark

    # Draw a centered circle on the substrate; after center cover-crop, circle MUST stay circular (aspect ~ 1.0)!
    sub = np.full((sh, sw, 3), 235, dtype=np.uint8)
    r = max(12, min(sh, sw) // 6)
    cv2.circle(sub, (sw // 2, sh // 2), r, (160, 160, 160), -1)

    blended, stats = brsb.blend_ink_on_real_substrate(clean, sub, alpha=1.0, gamma=1.0, rng=None)
    assert blended.shape == (th, tw, 3)
    assert blended.dtype == np.uint8
    assert stats["ink_snr"] >= 3.5

    # Measure bounding box of the circular spot in the blended image (exclude top-left ink mark)
    mask = blended[:, :, 0] < 195
    mask[:25, :45] = False
    ys, xs = np.where(mask)
    assert ys.size > 50, "Centered substrate circle should be visible after center cover-crop"
    circ_h = int(ys.max() - ys.min() + 1)
    circ_w = int(xs.max() - xs.min() + 1)
    aspect = float(circ_w) / max(1.0, float(circ_h))
    assert 0.90 <= aspect <= 1.12, f"Substrate distorted! Circle bbox {circ_w}x{circ_h} (aspect={aspect:.3f})"

    # Also verify both Python random.Random and numpy.random.Generator rng objects work without crash
    b_py, _ = brsb.blend_ink_on_real_substrate(clean, sub, rng=random.Random(123))
    b_np, _ = brsb.blend_ink_on_real_substrate(clean, sub, rng=np.random.default_rng(123))
    assert b_py.shape == (th, tw, 3)
    assert b_np.shape == (th, tw, 3)


# ---------------------------------------------------------------------------
# 3. MetaAudit-06 double-paper elimination (bg_flatten=True vs False)
# ---------------------------------------------------------------------------


def test_b4_bg_flatten_eliminates_double_paper_on_synth_hw() -> None:
    """Verify bg_flatten=True suppresses synthetic paper yellowing/grain/vignette from hw-score-sim."""
    h, w = 512, 384
    rng = np.random.default_rng(2026)

    # Simulate an hw-score-sim page that ALREADY has yellowed, vignetted, grainy synthetic paper
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    vignette = 22.0 * (((yy - h / 2) / (h / 2)) ** 2 + ((xx - w / 2) / (w / 2)) ** 2)
    synth_paper = np.stack(
        [
            222.0 - vignette + rng.normal(0.0, 6.5, (h, w)),
            204.0 - vignette + rng.normal(0.0, 6.5, (h, w)),
            172.0 - vignette + rng.normal(0.0, 6.5, (h, w)),
        ],
        axis=2,
    )
    hw_sim_page = np.clip(synth_paper, 0, 255).astype(np.uint8)
    for li in range(5):
        cv2.line(hw_sim_page, (30, 180 + li * 14), (w - 30, 180 + li * 14), (25, 22, 20), 2)
    cv2.circle(hw_sim_page, (190, 208), 8, (18, 16, 15), -1)

    # Clean neutral-warm real archival substrate (low grain std ~2.0, mean ~232)
    real_sub = np.stack(
        [
            236.0 + rng.normal(0.0, 2.0, (h, w)),
            230.0 + rng.normal(0.0, 2.0, (h, w)),
            220.0 + rng.normal(0.0, 2.0, (h, w)),
        ],
        axis=2,
    )
    real_sub = np.clip(real_sub, 0, 255).astype(np.uint8)

    # Without bg_flatten: double-paper yellowing & darkening leaks into background
    comp_raw, stats_raw = brsb.blend_ink_on_real_substrate(hw_sim_page, real_sub, bg_flatten=False)
    # With bg_flatten: synthetic paper is cleanly removed before Beer-Lambert blending
    comp_flat, stats_flat = brsb.blend_ink_on_real_substrate(hw_sim_page, real_sub, bg_flatten=True)

    assert stats_raw["bg_flattened"] == 0.0
    assert stats_flat["bg_flattened"] == 1.0
    assert stats_flat["ink_snr"] >= 3.5

    # Check pure-paper region in top corner (y: 10..90, x: 10..90, where vignette + yellowing are strong)
    sub_patch = real_sub[10:90, 10:90].astype(np.float32)
    raw_patch = comp_raw[10:90, 10:90].astype(np.float32)
    flat_patch = comp_flat[10:90, 10:90].astype(np.float32)

    raw_luma_err = abs(float(raw_patch.mean()) - float(sub_patch.mean()))
    flat_luma_err = abs(float(flat_patch.mean()) - float(sub_patch.mean()))
    # Raw leaks heavy double-paper darkening (>35 luma drop in corner!), flattened matches real substrate (<3 luma!)
    assert raw_luma_err > 30.0, f"Expected raw double-paper darkening, got {raw_luma_err:.2f}"
    assert flat_luma_err < 3.0, f"bg_flatten failed to suppress synthetic paper: err={flat_luma_err:.2f}"

    # Background grain std should match real substrate (not inflated by synthetic paper grain)
    sub_std = float(sub_patch[:, :, 0].std())
    flat_std = float(flat_patch[:, :, 0].std())
    assert abs(flat_std - sub_std) < 1.5, f"Double-grain leaked: flat_std={flat_std:.2f} vs sub_std={sub_std:.2f}"

    # Foreground ink remains crisp and dark
    assert float(comp_flat[208, 190].mean()) < 65.0


# ---------------------------------------------------------------------------
# 4. --extract-blank-margins (zero-TELEA archival margin/verso extractor)
# ---------------------------------------------------------------------------


def test_b4_extract_blank_margin_from_half_empty_page_zero_telea() -> None:
    """Extracts genuinely ink-free archival bottom margin with ZERO TELEA inpainting."""
    h, w = 800, 600
    rng = np.random.default_rng(77)
    paper = np.stack(
        [
            228.0 + rng.normal(0.0, 2.5, (h, w)),
            218.0 + rng.normal(0.0, 2.5, (h, w)),
            198.0 + rng.normal(0.0, 2.5, (h, w)),
        ],
        axis=2,
    )
    page = np.clip(paper, 0, 255).astype(np.uint8)
    # Dark 24px scan border around all edges
    page[:24, :] = 30
    page[-24:, :] = 30
    page[:, :24] = 30
    page[:, -24:] = 30
    # Dense music staves in top half (y=60..380), blank archival paper in bottom half (y=400..776)
    for sy in (90, 200, 310):
        for li in range(5):
            cv2.line(page, (50, sy + li * 12), (w - 50, sy + li * 12), (25, 22, 20), 2)

    crop, meta = brsb.extract_blank_margin_substrate(page, min_margin_dim=256)
    assert crop is not None
    assert meta["ok"] is True
    assert meta["extraction_mode"] == "blank_margin"
    assert meta["inpainted"] is False
    assert meta["residual_ink_frac"] <= 0.015
    assert crop.shape[0] >= 256 and crop.shape[1] >= 256
    # Crop must exclude dark scan border (all pixels warm archival paper)
    assert float(crop.min()) > 140.0
    # Crop box must lie strictly in the blank bottom half (y0 >= 350)
    x0, y0, x1, y1 = meta["crop_box"]
    assert y0 >= 350 and x0 >= 24 and x1 <= w - 24 and y1 <= h - 24


def test_b4_extract_blank_margin_rejects_wall_to_wall_dense_music() -> None:
    """Wall-to-wall dense staves with no 256x256 blank margin must be rejected cleanly."""
    h, w = 640, 480
    page = np.full((h, w, 3), 225, dtype=np.uint8)
    for sy in range(30, h - 30, 80):
        for li in range(5):
            cv2.line(page, (20, sy + li * 10), (w - 20, sy + li * 10), (20, 20, 20), 2)
    crop, meta = brsb.extract_blank_margin_substrate(page, min_margin_dim=256)
    assert crop is None
    assert meta["ok"] is False
    assert meta["error"] == "no_blank_margin_found"
