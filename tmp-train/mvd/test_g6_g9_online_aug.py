"""Unit tests for Online Visual Aug (G6) and Loader Anti-Fingerprint Parity (G9)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import online_visual_aug as ova
import uni_omr


def _make_staff_page(h: int = 256, w: int = 256, bg: int = 245, ink: int = 25, sp: int = 8) -> np.ndarray:
    """Create a synthetic RGB sheet-music-like page with 5-line staves and vertical stems."""
    arr = np.full((h, w, 3), bg, dtype=np.uint8)
    for sys_y in (40, 140):
        for k in range(5):
            y = sys_y + k * sp
            if y < h:
                arr[y, 20 : w - 20, :] = ink
        # Add some vertical stems / noteheads
        for x in range(40, w - 30, 28):
            arr[sys_y - 4 : sys_y + 4 * sp + 4, x : x + 2, :] = ink
            arr[sys_y + sp : sys_y + sp + 5, x - 4 : x + 2, :] = ink
    return arr


def _make_boxed_page(h: int = 256, w: int = 256, box_norm=(0.25, 0.20, 0.65, 0.40)) -> tuple[np.ndarray, list[dict]]:
    arr = np.full((h, w, 3), 250, dtype=np.uint8)
    x0, y0, x1, y1 = box_norm
    px0, py0, px1, py1 = int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h))
    arr[py0:py1, px0:px1, :] = 20
    boxes = [{"class_id": 1, "bbox": [x0, y0, x1, y1], "orientation_deg": 0}]
    return arr, boxes


# ---------------------------------------------------------------------------
# 1. 5-Kernel Online Resize + strict 0% NEAREST guard when sp@1024 < 4.5
# ---------------------------------------------------------------------------

def test_5kernel_resize_zero_nearest_below_4_5() -> None:
    rng = np.random.default_rng(12345)
    for sp in (2.0, 3.5, 4.49):
        drawn = [ova.sample_5kernel_name(sp_at_1024=sp, rng=rng) for _ in range(400)]
        assert "nearest" not in drawn, f"NEAREST must be 0% when sp_at_1024={sp} < 4.5"

    # Explicit override also guarded when sp_at_1024 < 4.5
    img = _make_staff_page(128, 128)
    out, used_k = ova.resize_5kernel_rgb(
        img, 96, 96, sp_at_1024=4.0, kernel_override="nearest", return_kernel=True
    )
    assert used_k != "nearest"
    assert out.shape == (96, 96, 3) and out.dtype == np.uint8

    # When sp_at_1024 >= 4.5, all 5 kernels including nearest appear with expected ~8% share
    drawn_hi = [ova.sample_5kernel_name(sp_at_1024=6.0, rng=rng) for _ in range(2000)]
    counts = {k: drawn_hi.count(k) / len(drawn_hi) for k in ("area", "cubic_lanczos", "linear", "linear_light_g22", "nearest")}
    assert counts["nearest"] > 0.04 and counts["nearest"] < 0.13
    assert counts["area"] > 0.28 and counts["area"] < 0.42
    for k in counts:
        r = ova.resize_5kernel_rgb(img, 100, 110, sp_at_1024=6.0, kernel_override=k, rng=rng)
        assert r.shape == (110, 100, 3) and r.dtype == np.uint8


# ---------------------------------------------------------------------------
# 2. Fractional Zoom + Anisotropic Jitter + prose_gt_boxes co-transform
# ---------------------------------------------------------------------------

def test_fractional_zoom_and_box_cotransform() -> None:
    rng = np.random.default_rng(7)
    arr, boxes = _make_boxed_page(256, 256, (0.30, 0.25, 0.65, 0.45))

    for z_val in (0.78, 1.18):
        out, out_boxes, meta = ova.apply_fractional_zoom(
            arr, boxes, z_override=z_val, aniso_override=1.05, preserve_canvas=True, rng=rng
        )
        assert out.shape == arr.shape and out.dtype == np.uint8
        assert out_boxes is not None and len(out_boxes) == 1
        bx0, by0, bx1, by1 = out_boxes[0]["bbox"]
        # Verify the dark pixels in `out` align with the transformed bounding box
        ys, xs = np.where(out.mean(axis=-1) < 100)
        assert ys.size > 0
        emp_x0, emp_x1 = xs.min() / 256.0, (xs.max() + 1) / 256.0
        emp_y0, emp_y1 = ys.min() / 256.0, (ys.max() + 1) / 256.0
        assert abs(bx0 - emp_x0) < 0.025
        assert abs(bx1 - emp_x1) < 0.025
        assert abs(by0 - emp_y0) < 0.025
        assert abs(by1 - emp_y1) < 0.025

    # Default random sampling stays in [0.73, 1.25] \ {1.0}
    for _ in range(30):
        _, _, m = ova.apply_fractional_zoom(arr, boxes, rng=rng)
        assert 0.73 <= m["z"] <= 1.25
        assert abs(m["z"] - 1.0) >= 0.019


# ---------------------------------------------------------------------------
# 3. ClearType RGB subpixel AA + gamma [1.0, 2.2] + thin-line contrast >= 12%
# ---------------------------------------------------------------------------

def test_cleartype_subpixel_aa_contrast_guard() -> None:
    rng = np.random.default_rng(42)
    # Create a thin-line image with low but valid contrast (~14%)
    arr = _make_staff_page(128, 128, bg=220, ink=184, sp=8)
    pre_c = ova.measure_thin_line_contrast(arr)
    assert pre_c >= 0.12

    for gamma in (1.0, 1.4, 1.8, 2.2):
        for bgr in (False, True):
            out, meta = ova.apply_cleartype_subpixel_aa(
                arr, gamma_override=gamma, bgr_layout=bgr, min_contrast=0.12, rng=rng
            )
            assert out.shape == arr.shape and out.dtype == np.uint8
            post_c = ova.measure_thin_line_contrast(out)
            assert post_c >= 0.12 - 1e-6, f"Contrast dropped below 12%: {post_c} (gamma={gamma}, bgr={bgr})"
            assert meta["post_contrast"] >= 0.12 - 1e-6


# ---------------------------------------------------------------------------
# 4. Staff-notched FDA: kx ~= 0 notch & strict 0 bleed on neg_control
# ---------------------------------------------------------------------------

def test_staff_notched_fda_zero_nc_bleed_and_staff_notch() -> None:
    rng = np.random.default_rng(99)
    blank_nc = np.full((128, 128, 3), 240, dtype=np.uint8)
    staff_ref = _make_staff_page(128, 128, bg=230, ink=10, sp=8)

    # Strict 0 bleed on neg_control
    out_nc, meta_nc = ova.apply_staff_notched_fda(
        blank_nc, staff_ref, beta=0.10, is_neg_control=True, rng=rng
    )
    assert meta_nc["applied"] is False
    assert np.array_equal(out_nc, blank_nc), "neg_control must have 0.0 staff bleed (bit-exact)"

    # For a normal clean page with a pure horizontal-bar reference (pure kx=0 harmonics),
    # staff-notched FDA must NOT bleed horizontal stripes into the target
    pure_horiz_ref = np.full((128, 128, 3), 240, dtype=np.uint8)
    for y in range(0, 128, 8):
        pure_horiz_ref[y : y + 2, :, :] = 15
    clean_src = np.full((128, 128, 3), 240, dtype=np.uint8)
    out_notched, meta_n = ova.apply_staff_notched_fda(
        clean_src, pure_horiz_ref, beta=0.12, is_neg_control=False, rng=rng
    )
    assert meta_n["applied"] is True
    # Row-mean std of output should be ~0 because all pure-horizontal harmonics live at kx=0 (notched!)
    row_means = out_notched.mean(axis=(1, 2))
    assert float(row_means.std()) < 1.0, f"Staff harmonics leaked across kx=0 notch: row_std={row_means.std()}"


# ---------------------------------------------------------------------------
# 5. Anisotropic MTF / Wiener Ringing, Halftone, Masked L*a*b* WCT
# ---------------------------------------------------------------------------

def test_mtf_halftone_and_masked_lab_wct() -> None:
    rng = np.random.default_rng(11)
    src = _make_staff_page(128, 128, bg=248, ink=20, sp=8)
    # Warm yellowed parchment reference with brownish ink
    ref = _make_staff_page(128, 128, bg=210, ink=65, sp=8)
    ref[..., 0] = np.clip(ref[..., 0].astype(int) + 15, 0, 255).astype(np.uint8)
    ref[..., 2] = np.clip(ref[..., 2].astype(int) - 35, 0, 255).astype(np.uint8)

    mtf_out, mtf_meta = ova.apply_anisotropic_mtf_ringing(src, rng=rng)
    assert mtf_out.shape == src.shape and mtf_out.dtype == np.uint8
    assert abs(mtf_meta["sigma_x"] - mtf_meta["sigma_y"]) >= 0.10

    for mode in ("am", "fm", "haar"):
        ht_out, ht_meta = ova.apply_halftone_screen(src, mode=mode, rng=rng)
        assert ht_out.shape == src.shape and ht_out.dtype == np.uint8
        assert ht_meta["mode"] == mode

    wct_out, wct_meta = ova.apply_masked_lab_wct(src, ref, rng=rng)
    assert wct_out.shape == src.shape and wct_out.dtype == np.uint8
    assert wct_meta["post_contrast"] >= 0.12


# ---------------------------------------------------------------------------
# 6. Diffeomorphic Simplex/Worley Elastic Warp: det(J) > 0.7 & |dy_rel| <= 0.08 sp
# ---------------------------------------------------------------------------

def test_diffeomorphic_elastic_warp_invariants() -> None:
    arr, boxes = _make_boxed_page(160, 160, (0.25, 0.25, 0.70, 0.55))
    sp = 8.0
    for seed in range(15):
        rng = np.random.default_rng(1000 + seed)
        # Deliberately pass a large raw amplitude to stress-test the Jacobian & dy_rel clamps
        out, out_boxes, meta = ova.apply_diffeomorphic_elastic_warp(
            arr, boxes, staff_space_px=sp, amp_px=12.0, min_det_j=0.70, max_rel_dy_sp=0.08, rng=rng
        )
        assert out.shape == arr.shape and out.dtype == np.uint8
        assert meta["min_det_j"] > 0.70, f"Seed {seed}: det(J)={meta['min_det_j']} <= 0.70"
        assert meta["max_rel_dy_px"] <= 0.08 * sp + 1e-4, (
            f"Seed {seed}: |dy_rel|={meta['max_rel_dy_px']} > 0.08*sp={0.08*sp}"
        )
        assert out_boxes is not None and len(out_boxes) == 1
        x0, y0, x1, y1 = out_boxes[0]["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0


# ---------------------------------------------------------------------------
# 7. G9 Loader Parity + UniFullPageDataset Opt-In & paired_images Anchor
# ---------------------------------------------------------------------------

def test_g9_loader_parity_and_dataset_opt_in(tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    arr, boxes = _make_boxed_page(160, 160)
    out, out_boxes, meta = ova.apply_g9_loader_parity(arr, boxes, rng=rng)
    assert out.shape == arr.shape and out.dtype == np.uint8
    assert 0.94 <= meta["scale"] <= 1.06
    assert 0.0 <= meta["aa_sigma"] <= 0.45
    assert out_boxes is not None and len(out_boxes) == 1

    # Write dummy image, paired anchor, and bekern file on disk
    img_p = tmp_path / "page_photo.png"
    anchor_p = tmp_path / "page_clean.png"
    bk_p = tmp_path / "page.bekern"
    Image.fromarray(arr, mode="RGB").save(img_p)
    Image.fromarray(_make_staff_page(160, 160), mode="RGB").save(anchor_p)
    bk_p.write_text("C 4 quarter D 4 quarter E 4 quarter bar", encoding="utf-8")

    entry = {
        "image": str(img_p),
        "clean_image": str(anchor_p),
        "paired_image": str(anchor_p),
        "bekerns": [str(bk_p)],
        "domain": "printed",
        "prose_gt_boxes": boxes,
        "staff_space_px": 8.0,
    }

    # 1. Default opt-in=False: no paired_image loaded, stream_telemetry intact
    ds_default = uni_omr.UniFullPageDataset([entry], fullpage_max_dim=160, augment=False)
    s0 = ds_default[0]
    assert "paired_image" not in s0
    assert "stream_telemetry" in s0

    # 2. Opt-in G6 + G9 + paired_images enabled: collates and unpacks cleanly
    ds_optin = uni_omr.UniFullPageDataset(
        [entry, entry],
        fullpage_max_dim=160,
        augment=True,
        enable_g6_visual_aug=True,
        enable_g9_loader_parity=True,
        g6_aug_prob=1.0,
        g9_parity_prob=1.0,
        load_paired_images=True,
    )
    samples = [ds_optin[0], ds_optin[1]]
    assert "paired_image" in samples[0]
    assert samples[0]["paired_image"].shape == samples[0]["image"].shape
    assert "stream_telemetry" in samples[0]

    batch = uni_omr.collate_uni_batch(samples)
    assert "paired_images" in batch and "has_paired_image" in batch
    assert batch["paired_images"].shape == batch["images"].shape
    assert bool(batch["has_paired_image"].all().item())

    unpacked = uni_omr.unpack_collated_batch(batch, fallback_kind="fullpage")
    assert len(unpacked) == 2
    assert "paired_image" in unpacked[0]
    assert "stream_telemetry" in unpacked[0]
