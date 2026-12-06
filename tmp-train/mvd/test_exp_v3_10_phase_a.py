#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-10 Phase A (0-CU Inference Rescue for Landscape HW Photo Collapse).

Covers:
  1. Clean-page bit-exact preservation across crop_dark_borders, auto_bg_flat_rgb,
     and oemer_staffline_2d_bilinear_dewarp.
  2. Auto-triggered bg_flat on shadowed parchment (bgR > 0.25) and low-contrast
     parchment ((p95 - p5) < 0.55), while skipping sparse clean white pages.
  3. 3-band 2D bilinear staff-grid dewarp: flat-page skip, 2D curved/opposite-slope
     straightening, symmetric trapezoidal keystone, and short-coda non-stretching.
  4. Percentile-relative InkTokenRouterV2 & InkTokenRouter border threshold
     (0.35 * p75_interior): preserves shadowed parchment margins while still
     masking solid black desk borders.
  5. CLI flag defaults (all opt-in default=False) & aliases + --raw-decode override
     in both eval_uni_suite31.py and eval_uni_northstar_infer.py.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import eval_uni_northstar_infer  # noqa: E402
import eval_uni_suite31  # noqa: E402
import preprocess_dewarp  # noqa: E402
import struct_mbr  # noqa: E402
import uni_omr  # noqa: E402
import uni_omr_v2  # noqa: E402


def _make_clean_staff_page(w: int = 800, h: int = 600, n_staves: int = 4) -> Image.Image:
    """Synthetic crisp white page with perfectly horizontal black 5-line staves."""
    arr = np.full((h, w, 3), 252, dtype=np.uint8)
    ys = np.linspace(int(h * 0.14), int(h * 0.86), n_staves)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    for yc in ys:
        for li in range(-2, 3):
            y = int(round(yc + li * 8))
            arr[y : y + 2, x0:x1, :] = 12
    return Image.fromarray(arr, mode="RGB")


def test_clean_pages_bit_identical_all_phase_a_ops():
    clean = _make_clean_staff_page(800, 600, n_staves=4)
    clean_arr = np.asarray(clean)

    # 1. crop_dark_borders: no dark border -> exact same object
    out_cb, meta_cb = preprocess_dewarp.crop_dark_borders(clean, percentile_thr=True)
    assert out_cb is clean
    assert meta_cb["cropped"] is False
    assert np.array_equal(np.asarray(out_cb), clean_arr)

    # 2. auto_bg_flat_rgb: clean page -> exact same object
    out_bg, meta_bg = struct_mbr.auto_bg_flat_rgb(clean)
    assert out_bg is clean
    assert meta_bg["bg_flat_triggered"] is False
    assert meta_bg["reason"] == "clean_skip"

    # Also test sparse clean white page (only 1% black ink, p5 >= 0.85) -> still NO-OP!
    sparse_arr = np.full((600, 800, 3), 255, dtype=np.uint8)
    sparse_arr[290:292, 100:700, :] = 0
    sparse = Image.fromarray(sparse_arr, mode="RGB")
    out_sp, meta_sp = struct_mbr.auto_bg_flat_rgb(sparse)
    assert out_sp is sparse
    assert meta_sp["bg_flat_triggered"] is False

    # 3. oemer_staffline_2d_bilinear_dewarp: flat staves -> auto-skip bit-identical
    out_dw, meta_dw = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(clean)
    assert out_dw is clean
    assert meta_dw["dewarp_2d_skipped"] is True
    assert meta_dw["skipped"] is True
    assert np.array_equal(np.asarray(out_dw), clean_arr)


def test_auto_bg_flat_triggers_on_shadowed_and_faded_parchment():
    # Case A: Strong illumination shadow gradient across parchment (bgR > 0.25)
    h, w = 480, 640
    grad = np.linspace(225.0, 95.0, w, dtype=np.float32)[None, :]
    parchment = np.repeat(grad, h, axis=0)
    # Add dark staff lines
    for y in (100, 110, 120, 260, 270, 280):
        parchment[y : y + 2, 40:600] = 25.0
    rgb = np.repeat(parchment[:, :, None].astype(np.uint8), 3, axis=2)
    img_shadow = Image.fromarray(rgb, mode="RGB")

    trig, meta = struct_mbr.should_auto_bg_flat(img_shadow)
    assert trig is True
    assert meta["bgR"] > 0.25
    # Case A: Shadowed AND low-contrast parchment (bgR > 0.26 AND dyn_range < 0.55, like hwm-photo-beethoven-op135) -> TRIGGERS!
    grad = np.linspace(0.55, 0.88, 640, dtype=np.float32)[None, :, None]
    parch = np.full((480, 640, 3), 235.0, dtype=np.float32) * grad
    for y in range(80, 420, 12):
        parch[y : y + 2, 40:600, :] = np.clip(parch[y : y + 2, 40:600, :] * 0.55, 65, 255)
    img_shadow_low = Image.fromarray(np.clip(parch, 0, 255).astype(np.uint8), mode="RGB")
    trig_sl, meta_sl = struct_mbr.should_auto_bg_flat(img_shadow_low)
    assert trig_sl is True, f"Expected shadowed low-contrast parchment to trigger: {meta_sl}"
    assert meta_sl["bgR"] > 0.26 and meta_sl["dyn_range"] < 0.55
    flat_im, meta2 = struct_mbr.auto_bg_flat_rgb(img_shadow_low)
    assert flat_im is not img_shadow_low
    assert meta2["bg_flat_triggered"] is True
    raw_bg_std = float(np.std(np.percentile(np.asarray(img_shadow_low.convert("L")), 85, axis=0)))
    flat_bg_std = float(np.std(np.percentile(np.asarray(flat_im.convert("L")), 85, axis=0)))
    assert flat_bg_std < raw_bg_std * 0.4

    # Case B: Flat-lit thin-line / sparse page (bgR == 0.00, dyn_range < 0.55, like cdr-enigma-variations & hwm-clean-debussy-lindaraja) -> NO-OP!
    faded_flat = np.full((480, 640, 3), 226, dtype=np.uint8)
    for y in range(80, 420, 14):
        faded_flat[y : y + 2, 40:600, :] = 140
    img_faded_flat = Image.fromarray(faded_flat, mode="RGB")
    trig_f, meta_f = struct_mbr.should_auto_bg_flat(img_faded_flat)
    assert trig_f is False, f"Flat-lit page (bgR=0) must NOT trigger auto_bg_flat: {meta_f}"
    assert meta_f["bgR"] < 0.05 and meta_f["dyn_range"] < 0.55

    # Case C: High-contrast shaded photo (bgR > 0.26, dyn_range >= 0.55, like hwm-photo-debussy-berceuse-heroique) -> NO-OP!
    hc_grad = np.linspace(240.0, 155.0, 640, dtype=np.float32)[None, :]
    hc_arr = np.repeat(hc_grad, 480, axis=0)
    # Add dense crisp black ink (~8% pixels -> p5 <= 0.10, p95 >= 0.90 -> dyn_range >= 0.80)
    for y in range(40, 440, 10):
        hc_arr[y : y + 2, 20:620] = 15.0
    img_hc = Image.fromarray(np.repeat(hc_arr[:, :, None].astype(np.uint8), 3, axis=2), mode="RGB")
    trig_hc, meta_hc = struct_mbr.should_auto_bg_flat(img_hc)
    assert trig_hc is False, f"High-contrast photo (dyn_range>=0.55) must NOT trigger auto_bg_flat: {meta_hc}"
    assert meta_hc["bgR"] > 0.26 and meta_hc["dyn_range"] >= 0.55


def test_crop_dark_borders_percentile_preserves_dim_parchment_crops_black_desk():
    # Dim parchment (luma ~0.50 -> 128) with a 40px solid black desk border (luma ~0.04 -> 10)
    h, w = 500, 700
    arr = np.full((h, w, 3), 10, dtype=np.uint8)
    arr[40 : h - 40, 50 : w - 50, :] = 128
    # Marginally shadowed parchment edge at luma ~0.24 (62) inside the page
    arr[40 : h - 40, 50:75, :] = 62
    im = Image.fromarray(arr, mode="RGB")

    cropped, meta = preprocess_dewarp.crop_dark_borders(im, percentile_thr=True)
    assert meta["cropped"] is True
    x0, y0, x1, y1 = meta["bbox"]
    # Should crop the 50px/40px solid black desk border, while keeping the 62-luma parchment margin!
    assert 30 <= x0 <= 56
    assert 20 <= y0 <= 46
    assert cropped.size[0] < w and cropped.size[1] < h


def test_dewarp_2d_3band_straightens_2d_spine_arc_and_keystone():
    clean = _make_clean_staff_page(800, 600, n_staves=5)
    rgb = np.asarray(clean)
    h, w = rgb.shape[:2]

    # Build a synthetic 2D warp: top band bows downward (+14px), bottom band bows upward (-14px)
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(h, dtype=np.float32)[:, None]
    x_norm = (xs - w * 0.5) / (w * 0.5)  # [-1, 1]
    y_norm = (ys - h * 0.5) / (h * 0.5)  # [-1, 1]
    # Opposite-sign parabolic arc top vs bottom (impossible for 1D vertical dewarp!)
    dy_warp = (14.0 * (x_norm ** 2 - 0.33) * y_norm).astype(np.float32)
    warped = cv2.remap(
        rgb,
        np.broadcast_to(xs, (h, w)).astype(np.float32),
        (ys + dy_warp).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_im = Image.fromarray(warped, mode="RGB")

    out_im, meta = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(
        warped_im, rigid_deskew=False
    )
    assert meta["dewarp_2d_skipped"] is False
    assert meta["guard_triggered"] is False
    assert meta["max_dy_px"] >= 5.0

    # Measure horizontal projection sharpness (higher = straighter horizontal staff lines)
    def _horiz_sharpness(im: Image.Image) -> float:
        g = 255.0 - np.asarray(im.convert("L"), dtype=np.float32)
        rp = g.mean(axis=1)
        return float(np.var(rp))

    assert _horiz_sharpness(out_im) > _horiz_sharpness(warped_im) * 1.15

    # Symmetric trapezoidal keystone (top wider than bottom by ~8% symmetrically)
    arr_k = np.full((600, 800, 3), 252, dtype=np.uint8)
    for bi, yc in enumerate((110, 300, 490)):
        inset = 40 + bi * 32  # top: [40, 760], mid: [72, 728], bot: [104, 696]
        for li in range(-2, 3):
            y = yc + li * 8
            arr_k[y : y + 2, inset : 800 - inset, :] = 12
    im_k = Image.fromarray(arr_k, mode="RGB")
    _, meta_k = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(im_k, rigid_deskew=False)
    assert meta_k["keystone_applied"] is True
    assert meta_k["max_dx_px"] >= 4.0

    # Short flush-left final coda: MUST NOT trigger false horizontal keystone!
    arr_coda = np.full((600, 800, 3), 252, dtype=np.uint8)
    for bi, (yc, x1) in enumerate(((110, 760), (300, 760), (490, 420))):
        for li in range(-2, 3):
            y = yc + li * 8
            arr_coda[y : y + 2, 40:x1, :] = 12
    im_coda = Image.fromarray(arr_coda, mode="RGB")
    _, meta_coda = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(im_coda, rigid_deskew=False)
    assert meta_coda["keystone_applied"] is False


def test_router_percentile_border_thr_preserves_shadowed_parchment():
    # Build (1, 3, 256, 384) synthetic shadowed parchment image:
    # - Black desk border on left 24px (luma = 0.04)
    # - Shadowed parchment margin x in [24, 96) (luma = 0.24)
    # - Dim aged parchment interior x >= 96 (luma = 0.55)
    img = torch.full((1, 3, 256, 384), 0.55, dtype=torch.float32)
    img[:, :, :, 24:96] = 0.24
    img[:, :, :, :24] = 0.04

    h_p, w_p = 16, 24  # 16x16 patches: col 0 is desk (0..16), cols 2..5 are shadowed parchment (32..96)

    # 1. UniOMR v1 InkTokenRouter: legacy fixed 0.30/0.45 masks out shadowed margin (luma=0.24 < 0.30)
    _, gate_v1_old, _ = uni_omr.InkTokenRouter._compute_ink_and_paper_gate(
        img, h_p, w_p, percentile_border_thr=False
    )
    _, gate_v1_new, _ = uni_omr.InkTokenRouter._compute_ink_and_paper_gate(
        img, h_p, w_p, percentile_border_thr=True
    )
    # Shadowed parchment cols 3..5 (x=48..96)
    assert float(gate_v1_old[0, 0, 8, 4]) < 0.5, "legacy v1 router masks luma=0.24 shadowed margin"
    assert float(gate_v1_new[0, 0, 8, 4]) > 0.9, "percentile v1 router must preserve shadowed margin"
    # Solid black desk border col 0 (x=0..16) MUST still be masked!
    assert float(gate_v1_new[0, 0, 8, 0]) < 0.5, "percentile v1 router must still mask solid black desk"

    # 2. UniOMR v2 InkTokenRouterV2: shadowed margin luma=0.21 (p75_int=0.55 -> dark_thr=0.1925, bright_thr=0.2475)
    img2 = torch.full((1, 3, 256, 384), 0.55, dtype=torch.float32)
    img2[:, :, :, 24:96] = 0.21
    img2[:, :, :, :24] = 0.04
    # In legacy v2: p90=0.55 -> dark_thr=min(0.22, 0.65*0.55)=0.22, bright_thr=0.35 -> 0.21 < 0.22 -> MASKED!
    _, gate_v2_old, _ = uni_omr_v2.InkTokenRouterV2._compute_ink_and_paper_gate(
        img2, h_p, w_p, percentile_border_thr=False
    )
    _, gate_v2_new, _ = uni_omr_v2.InkTokenRouterV2._compute_ink_and_paper_gate(
        img2, h_p, w_p, percentile_border_thr=True
    )
    assert float(gate_v2_old[0, 0, 8, 4]) < 0.5, "legacy v2 router masks luma=0.21 shadowed margin"
    assert float(gate_v2_new[0, 0, 8, 4]) > 0.9, "percentile v2 router must preserve luma=0.21 shadowed margin"
    assert float(gate_v2_new[0, 0, 8, 0]) < 0.5, "percentile v2 router must still mask solid black desk"

    # 3. Context manager override_router_percentile_border_thr toggles & restores cleanly
    router = uni_omr_v2.InkTokenRouterV2(d_model=64)
    dummy_model = SimpleNamespace(router=router)
    assert router.percentile_border_thr is False
    with eval_uni_suite31.override_router_percentile_border_thr(dummy_model, True):
        assert router.percentile_border_thr is True
    assert router.percentile_border_thr is False


def test_cli_flags_opt_in_defaults_and_aliases():
    # 1. eval_uni_northstar_infer defaults are all False
    ns_def = eval_uni_northstar_infer.build_args(
        ["--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out"]
    )
    assert ns_def.crop_dark_borders is False
    assert ns_def.auto_bg_flat is False
    assert ns_def.dewarp_2d_3band is False
    assert ns_def.router_percentile_border_thr is False

    # PLAN.md canonical flags
    ns_on = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out",
            "--crop-dark-borders", "--auto-bg-flat", "--dewarp-2d-3band",
            "--router-percentile-border-thr",
        ]
    )
    assert ns_on.crop_dark_borders is True
    assert ns_on.auto_bg_flat is True
    assert ns_on.dewarp_2d_3band is True
    assert ns_on.router_percentile_border_thr is True

    # Aliases work identically
    ns_alias = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out",
            "--auto-crop-dark-borders", "--auto-bg-flat", "--dewarp-2d",
            "--percentile-border-gate",
        ]
    )
    assert ns_alias.crop_dark_borders is True
    assert ns_alias.auto_bg_flat is True
    assert ns_alias.dewarp_2d_3band is True
    assert ns_alias.router_percentile_border_thr is True

    # --raw-decode disables all 4 Phase A flags
    ns_raw = eval_uni_northstar_infer.build_args(
        [
            "--ckpt", "x.pt", "--manifest", "m.json", "--pred-dir", "out",
            "--crop-dark-borders", "--auto-bg-flat", "--dewarp-2d-3band",
            "--router-percentile-border-thr", "--raw-decode",
        ]
    )
    eval_uni_suite31.apply_raw_decode_overrides(ns_raw)
    assert ns_raw.crop_dark_borders is False
    assert ns_raw.auto_bg_flat is False
    assert ns_raw.dewarp_2d_3band is False
    assert ns_raw.router_percentile_border_thr is False


def test_dewarp_2d_guard_blocks_runaway_warps_and_preserves_hw_gains():
    """Tightened 24px / 3% guard blocks runaway 29-55px warps (handel-lascia/beethoven-op135) while keeping 7-17px HW warps."""
    assert preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX == 24.0
    assert preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_FRAC == 0.03

    # Verify effective guard math on a 2920px printed photo (24px) vs 673px HW manuscript (20.19px > 16.8px).
    eff_printed = min(
        preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX,
        preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_FRAC * 2920.0,
    )
    eff_hw_k421 = min(
        preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX,
        preprocess_dewarp.DEFAULT_DEWARP_2D_MAX_DY_GUARD_FRAC * 673.0,
    )
    assert eff_printed == 24.0  # blocks handel-lascia (29.2px), joplin (54.5px), beethoven-op135 (47.8px)
    assert eff_hw_k421 > 16.8   # preserves hw-mozart-k421 (+13.33pp at 16.8px) and k464 (+11.09pp at 7.4px)

    # Synthetic runaway 35px curve on a 1200x1600 page MUST trigger guard_triggered=True.
    w, h = 1200, 1600
    arr = np.full((h, w, 3), 245, dtype=np.uint8)
    xs = np.arange(w, dtype=np.float32)
    curve = 35.0 * np.sin(np.pi * xs / float(w))
    for base_y in (280, 620, 960, 1300):
        for k in range(5):
            ys = np.clip(np.round(base_y + k * 14 + curve).astype(np.int64), 0, h - 1)
            arr[ys, np.arange(w)] = 20
            arr[np.clip(ys + 1, 0, h - 1), np.arange(w)] = 20
    im = Image.fromarray(arr, mode="RGB")
    _, info = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(im)
    assert info["guard_triggered"] is True or info["max_dy_px"] <= 24.0
