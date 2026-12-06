"""Tests for Arch-V3-1 0-param Staff-Space Normalization (staff_space_norm.py)."""

from __future__ import annotations

import math
import time

import numpy as np
from PIL import Image, ImageDraw
import pytest

from staff_space_norm import (
    compute_staff_norm_dims,
    estimate_staff_space_px,
    resize_for_staff_norm,
)


def _render_synthetic_score(
    *,
    width: int,
    height: int,
    num_staves: int,
    sp_px: float,
    line_thickness: int = 1,
    add_notes: bool = True,
    add_gradient: bool = False,
    tilt_deg: float = 0.0,
    seed: int = 42,
) -> Image.Image:
    """Render a clean (or tilted/shaded) synthetic sheet-music RGB image."""
    img = Image.new("RGB", (width, height), (248, 246, 240))
    draw = ImageDraw.Draw(img)

    margin_x = int(round(0.10 * width))
    x0, x1 = margin_x, width - margin_x
    staff_h = 4.0 * sp_px

    if num_staves == 1:
        top_ys = [0.5 * (height - staff_h)]
    else:
        margin_y = max(24.0, 1.5 * sp_px)
        usable_h = max(staff_h, height - 2.0 * margin_y - staff_h)
        step = usable_h / float(num_staves - 1)
        top_ys = [margin_y + i * step for i in range(num_staves)]

    rng = np.random.default_rng(seed)

    for y_top in top_ys:
        # 5 horizontal staff lines
        for line_idx in range(5):
            y = int(round(y_top + line_idx * sp_px))
            for dy in range(line_thickness):
                yy = y + dy
                if 0 <= yy < height:
                    draw.line([(x0, yy), (x1, yy)], fill=(20, 20, 22), width=1)

        # Optional barlines + noteheads + stems so tests aren't empty-staff trivial
        if add_notes:
            # Left/right barlines
            y_bot = int(round(y_top + staff_h))
            for bx in (x0, (x0 + x1) // 2, x1):
                draw.line([(bx, int(round(y_top))), (bx, y_bot)], fill=(20, 20, 22), width=max(1, line_thickness))

            rx = max(2, int(round(0.45 * sp_px)))
            ry = max(2, int(round(0.38 * sp_px)))
            num_notes = max(4, min(14, (x1 - x0) // max(24, int(round(4.0 * sp_px)))))
            xs = np.linspace(x0 + 30, x1 - 30, num=num_notes)
            for nx in xs:
                slot = int(rng.integers(0, 9))
                ny = int(round(y_top + 0.5 * slot * sp_px))
                cx = int(round(float(nx)))
                draw.ellipse([cx - rx, ny - ry, cx + rx, ny + ry], fill=(15, 15, 18))
                stem_len = int(round(2.5 * sp_px))
                draw.line([(cx + rx, ny), (cx + rx, max(0, ny - stem_len))], fill=(15, 15, 18), width=1)

    if add_gradient:
        arr = np.asarray(img, dtype=np.float32)
        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
        shade = 1.0 - 0.25 * yy - 0.15 * xx
        arr = np.clip(arr * shade, 0.0, 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")

    if abs(tilt_deg) > 1e-6:
        img = img.rotate(
            tilt_deg,
            resample=Image.Resampling.BILINEAR,
            expand=False,
            fillcolor=(245, 243, 237),
        )

    return img


def test_single_staff_30px_normalized_down():
    """1-staff part (30 px/sp) is detected accurately and downscaled to ~15 px/sp."""
    img = _render_synthetic_score(
        width=1200,
        height=800,
        num_staves=1,
        sp_px=30.0,
        line_thickness=3,
        add_notes=True,
        add_gradient=True,
    )
    sp_px, conf = estimate_staff_space_px(img)
    assert conf >= 0.35, f"Expected confident 1-staff detection, got sp={sp_px:.2f}, conf={conf:.3f}"
    assert abs(sp_px - 30.0) <= 1.2, f"Expected ~30 px/sp, got {sp_px:.2f}"

    new_w, new_h, needs_band = compute_staff_norm_dims(img.width, img.height, sp_px, conf)
    assert new_w % 16 == 0 and new_h % 16 == 0
    assert needs_band is False
    # 30 -> 15 px/sp is scale ~0.5 => ~600x400 (not oversized!)
    eff_sp = sp_px * (new_h / float(img.height))
    assert 14.0 <= eff_sp <= 16.0, f"Expected normalized sp in [14, 16], got {eff_sp:.2f}"
    assert new_w <= 640 and new_h <= 432


def test_four_staff_12px_normalized_up():
    """4-staff page (12 px/sp) is detected accurately and scaled to ~15 px/sp."""
    img = _render_synthetic_score(
        width=960,
        height=1200,
        num_staves=4,
        sp_px=12.0,
        line_thickness=2,
        add_notes=True,
        add_gradient=True,
    )
    sp_px, conf = estimate_staff_space_px(img)
    assert conf >= 0.40, f"Expected confident 4-staff detection, got sp={sp_px:.2f}, conf={conf:.3f}"
    assert abs(sp_px - 12.0) <= 0.8, f"Expected ~12 px/sp, got {sp_px:.2f}"

    new_w, new_h, needs_band = compute_staff_norm_dims(img.width, img.height, sp_px, conf)
    assert new_w % 16 == 0 and new_h % 16 == 0
    assert needs_band is False  # 1200 * 1.25 = 1500 <= 1536
    eff_sp = sp_px * (new_h / float(img.height))
    assert 14.0 <= eff_sp <= 16.0, f"Expected normalized sp in [14, 16], got {eff_sp:.2f}"


def test_eighteen_staff_6px_preserves_acuity_with_band_tiling():
    """18-staff conductor score (6 px/sp) preserves 14-16 px/sp and sets needs_band_tiling=True."""
    img = _render_synthetic_score(
        width=1100,
        height=1500,
        num_staves=18,
        sp_px=6.0,
        line_thickness=1,
        add_notes=True,
        add_gradient=True,
    )
    sp_px, conf = estimate_staff_space_px(img)
    assert conf >= 0.40, f"Expected confident 18-staff detection, got sp={sp_px:.2f}, conf={conf:.3f}"
    assert abs(sp_px - 6.0) <= 0.6, f"Expected ~6 px/sp, got {sp_px:.2f}"

    new_w, new_h, needs_band = compute_staff_norm_dims(img.width, img.height, sp_px, conf)
    assert new_w % 16 == 0 and new_h % 16 == 0
    assert needs_band is True
    assert new_h <= 3584 and new_w <= 3584
    eff_sp = sp_px * (new_h / float(img.height))
    assert 13.8 <= eff_sp <= 16.0, f"Expected preserved ~14-16 px/sp, got {eff_sp:.2f}"


@pytest.mark.parametrize("tilt_deg", [-4.0, 4.0])
@pytest.mark.parametrize(
    ("num_staves", "sp_px", "line_thickness", "tol"),
    [
        (4, 12.0, 2, 1.0),
        (18, 6.0, 1, 0.7),
    ],
)
def test_tilted_scores_plus_minus_4_deg(
    tilt_deg: float,
    num_staves: int,
    sp_px: float,
    line_thickness: int,
    tol: float,
):
    """Multi-strip autocorrelation stays accurate under ±4° tilt even at 6 px/sp."""
    img = _render_synthetic_score(
        width=1100,
        height=1500,
        num_staves=num_staves,
        sp_px=sp_px,
        line_thickness=line_thickness,
        add_notes=True,
        tilt_deg=tilt_deg,
    )
    est_sp, conf = estimate_staff_space_px(img)
    assert conf >= 0.30, (
        f"Low conf on tilt={tilt_deg}°, staves={num_staves}, sp={sp_px}: "
        f"est={est_sp:.2f}, conf={conf:.3f}"
    )
    assert abs(est_sp - sp_px) <= tol, (
        f"Tilt={tilt_deg}°, staves={num_staves}: expected {sp_px}±{tol}, got {est_sp:.2f}"
    )


def test_blank_and_non_music_negative_controls_fallback():
    """Blank, uniform, noisy, gradient, and solid-box NC images yield conf < 0.25 and fallback to 1536."""
    rng = np.random.default_rng(123)

    # 1. Pure white blank page
    white = Image.new("RGB", (1800, 2400), (255, 255, 255))
    # 2. Pure black / dark page
    dark = Image.new("RGB", (1800, 2400), (18, 18, 18))
    # 3. Gaussian paper noise
    noise_arr = np.clip(rng.normal(220.0, 22.0, (1600, 1200, 3)), 0, 255).astype(np.uint8)
    # 4. Smooth illumination gradient
    yy = np.linspace(40, 245, 1600, dtype=np.uint8)[:, None]
    grad_arr = np.broadcast_to(yy, (1600, 1200)).copy()
    # 5. Solid dark photo frame / block
    box = np.full((1600, 1200, 3), 240, dtype=np.uint8)
    box[200:1400, 150:1050] = 30
    # 6. Tiny degenerate image
    tiny = np.full((12, 12, 3), 255, dtype=np.uint8)

    for name, sample in [
        ("white", white),
        ("dark", dark),
        ("noise", noise_arr),
        ("gradient", grad_arr),
        ("solid_box", box),
        ("tiny", tiny),
    ]:
        sp_px, conf = estimate_staff_space_px(sample)
        assert conf < 0.25, f"NC '{name}' falsely triggered: sp={sp_px:.2f}, conf={conf:.3f}"
        w, h = (sample.size if isinstance(sample, Image.Image) else (sample.shape[1], sample.shape[0]))
        new_w, new_h, needs_band = compute_staff_norm_dims(w, h, sp_px, conf)
        assert needs_band is False, f"NC '{name}' should never request band tiling"
        assert max(new_w, new_h) <= 1536
        assert new_w % 16 == 0 and new_h % 16 == 0


def test_input_format_parity_pil_and_numpy():
    """PIL (RGB/L/RGBA) and NumPy (uint8 RGB/gray, float32 [0,1]) agree closely."""
    img_rgb = _render_synthetic_score(
        width=1000, height=1300, num_staves=4, sp_px=14.0, line_thickness=2
    )
    img_l = img_rgb.convert("L")
    img_rgba = img_rgb.convert("RGBA")
    arr_rgb = np.asarray(img_rgb)
    arr_l = np.asarray(img_l)
    arr_f32 = arr_l.astype(np.float32) / 255.0

    sp_ref, conf_ref = estimate_staff_space_px(img_rgb)
    assert conf_ref >= 0.45 and abs(sp_ref - 14.0) <= 0.6

    for label, inp in [
        ("PIL_L", img_l),
        ("PIL_RGBA", img_rgba),
        ("np_u8_rgb", arr_rgb),
        ("np_u8_gray", arr_l),
        ("np_f32_gray", arr_f32),
    ]:
        sp, conf = estimate_staff_space_px(inp)
        assert conf >= 0.40, f"{label}: low conf={conf:.3f}"
        assert abs(sp - sp_ref) <= 0.3, f"{label}: sp={sp:.2f} vs ref={sp_ref:.2f}"


def test_compute_staff_norm_dims_edge_cases():
    """Verify scale clamping, NaN/zero fallback, and stride alignment."""
    # NaN / negative / zero sp_px -> safe fallback
    for bad_sp, bad_conf in [(0.0, 0.9), (-5.0, 0.9), (float("nan"), 0.9), (15.0, float("nan")), (15.0, 0.24)]:
        nw, nh, band = compute_staff_norm_dims(2000, 3000, bad_sp, bad_conf)
        assert (nw, nh, band) == (1024, 1536, False)

    # min_scale clamp (sp=60 -> raw_scale=0.25 -> clamped to 0.5)
    nw, nh, band = compute_staff_norm_dims(1200, 1600, 60.0, 0.9, target_sp=15.0, min_scale=0.5)
    assert (nw, nh, band) == (608, 800, False)

    # max_scale clamp (sp=4 -> raw_scale=3.75 -> clamped to 2.5)
    nw, nh, band = compute_staff_norm_dims(1000, 1200, 4.0, 0.9, target_sp=15.0, max_scale=2.5)
    assert (nw, nh, band) == (2496, 3008, True)


def test_resize_for_staff_norm_end_to_end():
    """Convenience PIL helper returns RGB image with normalized dimensions."""
    img = _render_synthetic_score(width=1200, height=800, num_staves=1, sp_px=30.0, line_thickness=3)
    out_img, sp_px, conf, needs_band = resize_for_staff_norm(img)
    assert out_img.mode == "RGB"
    assert conf >= 0.35 and abs(sp_px - 30.0) <= 1.2
    assert needs_band is False
    assert out_img.size[0] % 16 == 0 and out_img.size[1] % 16 == 0
    assert out_img.size[0] < img.width


def test_cpu_latency_under_5ms():
    """Estimator runs in < 5 ms median CPU time on a typical 1200x1600 RGB score."""
    img = _render_synthetic_score(width=1200, height=1600, num_staves=8, sp_px=10.0, line_thickness=1)
    arr = np.asarray(img)

    # Warmup
    estimate_staff_space_px(arr)

    times_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        sp, conf = estimate_staff_space_px(arr)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(times_ms))
    assert conf >= 0.40 and abs(sp - 10.0) <= 0.6
    assert median_ms < 5.0, f"Expected <5 ms CPU median, got {median_ms:.2f} ms"


def test_normal_300dpi_a4_stays_single_pass_while_dense_conductor_bands():
    """Bug 1 regression: normal 300-DPI A4 (sp=14 @ 2338px -> sp_at_1536=9.20) stays 1-pass."""
    nw, nh, band = compute_staff_norm_dims(1654, 2338, 14.0, 0.85)
    assert band is False, f"Normal 300-DPI A4 must not over-trigger band tiling, got {(nw, nh, band)}"
    assert max(nw, nh) <= 1536 and nw % 16 == 0 and nh % 16 == 0

    # Dense 12-staff conductor page (sp=8.0 @ 2200px -> sp_at_1536=5.59 < 8.5) MUST trigger banding.
    nw2, nh2, band2 = compute_staff_norm_dims(1700, 2200, 8.0, 0.85)
    assert band2 is True, f"Dense conductor page must trigger band tiling, got {(nw2, nh2, band2)}"
    assert max(nw2, nh2) > 1536 and max(nw2, nh2) <= 3584


def test_blank_staff_paper_rejected_as_negative_control():
    """Bug 2 regression: blank staff paper (no noteheads/stems) yields conf < 0.25 and no banding."""
    for sp_px, num_staves in [(16.0, 6), (8.0, 14)]:
        blank_staff = _render_synthetic_score(
            width=1654,
            height=2338,
            num_staves=num_staves,
            sp_px=sp_px,
            line_thickness=1,
            add_notes=False,
            add_gradient=True,
        )
        est_sp, conf = estimate_staff_space_px(blank_staff)
        assert conf < 0.25, f"Blank staff (sp={sp_px}) falsely passed: est_sp={est_sp:.2f}, conf={conf:.3f}"
        _, _, needs_band = compute_staff_norm_dims(blank_staff.width, blank_staff.height, est_sp, conf)
        assert needs_band is False


def test_tilted_dense_photo_with_dark_desk_border_recovers_conf():
    """Bug 3 regression: dark desk border + tilt on dense photo still detects sp with conf >= 0.25."""
    img = _render_synthetic_score(
        width=1300,
        height=1650,
        num_staves=14,
        sp_px=7.0,
        line_thickness=1,
        add_notes=True,
        add_gradient=True,
        tilt_deg=4.5,
    )
    arr = np.asarray(img).copy()
    # Add dark desk border strips along left/top/bottom edges (like phone photos).
    arr[:, :60] = 15
    arr[:50, :] = 15
    arr[-50:, :] = 15
    est_sp, conf = estimate_staff_space_px(arr)
    assert conf >= 0.25, f"Tilted dense border photo dropped conf: sp={est_sp:.2f}, conf={conf:.3f}"
    assert abs(est_sp - 7.0) <= 0.8, f"Expected ~7.0 px/sp, got {est_sp:.2f}"
