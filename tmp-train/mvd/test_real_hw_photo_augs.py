"""CPU-only unit tests for RW-04 (real-HW phone-photo photometric upgrades + variance_v4)
and RW-18 (staff-aware musician-pencil markup).
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import build_full_rerender_v1 as rerender  # noqa: E402
import uni_omr  # noqa: E402


def _make_staff_page(
    width: int = 384,
    height: int = 512,
    parchment: bool = False,
    staff_ys: tuple[int, ...] = (90, 220, 350),
    asymmetric_note_cluster: bool = False,
) -> Image.Image:
    """Create a synthetic multi-staff sheet-music page with crisp horizontal staff lines."""
    bg = (234, 222, 198) if parchment else (248, 246, 242)
    ink = (72, 58, 44) if parchment else (24, 24, 24)
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    for sys_y in staff_ys:
        for line_i in range(5):
            y = sys_y + line_i * 7
            if 0 <= y + 2 <= height:
                arr[y : y + 2, 32 : width - 32] = ink
        # Add vertical barlines & notehead blobs
        for bx in (width // 3, (2 * width) // 3):
            arr[sys_y : sys_y + 30, bx : bx + 2] = ink
        if asymmetric_note_cluster:
            # Heavy dark note cluster strictly on the left third so horizontal flip shows up on the right third
            arr[sys_y + 4 : sys_y + 24, 48:112] = ink
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# RW-04: Photometric upgrades in apply_real_hw_phone_photo_augment
# ---------------------------------------------------------------------------


def test_specular_glare_determinism_and_bounded_legibility():
    src = _make_staff_page(320, 400, parchment=True)
    arr = np.asarray(src, dtype=np.uint8)

    out_a = uni_omr._apply_specular_glare(src, random.Random(101))
    out_b = uni_omr._apply_specular_glare(src, random.Random(101))
    out_arr = uni_omr._apply_specular_glare(arr, random.Random(101))

    assert isinstance(out_a, Image.Image)
    assert isinstance(out_arr, np.ndarray)
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))
    np.testing.assert_array_equal(np.asarray(out_a), out_arr)

    # Glare must strictly brighten some pixels without washing out all dark ink
    diff = out_arr.astype(np.int16) - arr.astype(np.int16)
    assert int(diff.max()) >= 8, f"Expected specular brightening, got max diff={int(diff.max())}"
    assert int(out_arr.min()) < 160, f"Ink washed out under glare: min={int(out_arr.min())}"


def test_deeper_cast_shadow_range_and_determinism():
    # Uniform bright parchment so shadow multiplier is directly measurable
    arr = np.full((256, 256, 3), 240, dtype=np.uint8)
    out1 = uni_omr._apply_cast_shadow(arr, random.Random(202), min_mult_range=(0.35, 0.55))
    out2 = uni_omr._apply_cast_shadow(arr, random.Random(202), min_mult_range=(0.35, 0.55))
    np.testing.assert_array_equal(out1, out2)

    # Check across multiple seeds that umbra reaches deeper range [0.35, 0.55] (~78..138 on 240 bg)
    min_ratios = []
    for s in range(12):
        res = uni_omr._apply_cast_shadow(arr, random.Random(300 + s), min_mult_range=(0.35, 0.55))
        min_ratios.append(float(res.mean(axis=2).min()) / 240.0)
    assert min(min_ratios) < 0.56, f"Expected deeper shadow (<0.56), got min ratio={min(min_ratios):.3f}"
    assert min(min_ratios) >= 0.30, f"Shadow too dark/unreadable: min ratio={min(min_ratios):.3f}"


def test_verso_bleed_through_flipped_ghosting_and_legibility():
    src = _make_staff_page(320, 400, parchment=True, asymmetric_note_cluster=True)
    arr = np.asarray(src, dtype=np.uint8)

    out1 = uni_omr._apply_verso_bleed_through(arr, random.Random(404))
    out2 = uni_omr._apply_verso_bleed_through(arr, random.Random(404))
    np.testing.assert_array_equal(out1, out2)

    # Right side (where flipped left note cluster lands) should show faint darkening <= 48 levels
    delta = arr.astype(np.int16) - out1.astype(np.int16)
    assert int(delta.max()) >= 4, f"Expected faint verso ghosting, got max darkening={int(delta.max())}"
    assert int(delta.max()) <= 52, f"Verso bleed too strong (hurts recto legibility): {int(delta.max())}"
    # Recto ink stays much darker than paper
    assert float(out1.max()) - float(out1.min()) >= 110.0


def test_pencil_lift_lifts_blacks_and_preserves_contrast():
    src = _make_staff_page(256, 320, parchment=False)
    arr = np.asarray(src, dtype=np.uint8)

    out1 = uni_omr._apply_pencil_lift(arr, random.Random(505))
    out2 = uni_omr._apply_pencil_lift(arr, random.Random(505))
    np.testing.assert_array_equal(out1, out2)

    assert int(out1.min()) > int(arr.min()), "Expected pencil lift to raise black floor"
    assert 20 <= int(out1.min()) <= 95
    assert int(out1.max()) - int(out1.min()) >= 135, "Pencil lift collapsed dynamic range"


def test_usm_hdr_halo_sharpens_edges_deterministically():
    src = _make_staff_page(256, 320, parchment=True)
    arr = np.asarray(src, dtype=np.uint8)

    out1 = uni_omr._apply_usm_hdr_halo(arr, random.Random(606))
    out2 = uni_omr._apply_usm_hdr_halo(arr, random.Random(606))
    np.testing.assert_array_equal(out1, out2)

    # Near staff edges, USM creates bright haloing (> original parchment) and darker ink cores
    assert int(out1.max()) > int(arr.max()), "Expected bright USM halo next to ink strokes"
    assert int(out1.min()) < int(arr.min()), "Expected deepened ink core under USM"


@pytest.mark.parametrize("aug_severity", [None, 0.35, 1.0])
def test_real_hw_phone_photo_augment_end_to_end_determinism_and_legibility(aug_severity):
    src = _make_staff_page(320, 400, parchment=True, asymmetric_note_cluster=True)
    arr = np.asarray(src, dtype=np.uint8)

    out_pil_a = uni_omr.apply_real_hw_phone_photo_augment(src, rng=random.Random(777), aug_severity=aug_severity)
    out_pil_b = uni_omr.apply_real_hw_phone_photo_augment(src, rng=random.Random(777), aug_severity=aug_severity)
    out_arr = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(777), aug_severity=aug_severity)

    assert isinstance(out_pil_a, Image.Image)
    assert isinstance(out_arr, np.ndarray)
    np.testing.assert_array_equal(np.asarray(out_pil_a), np.asarray(out_pil_b))
    np.testing.assert_array_equal(np.asarray(out_pil_a), out_arr)

    # Across 12 seeds, notation must stay legible (non-degenerate spread)
    for s in range(12):
        res = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(800 + s), aug_severity=aug_severity)
        assert res.shape == arr.shape and res.dtype == np.uint8
        assert float(res.std()) > 4.0
        assert int(res.max()) - int(res.min()) >= 60


def test_real_hw_phone_photo_augment_speed_budget():
    arr = np.asarray(_make_staff_page(768, 1024, parchment=True), dtype=np.uint8)
    _ = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(0))
    times_ms = []
    for i in range(10):
        t0 = time.perf_counter()
        _ = uni_omr.apply_real_hw_phone_photo_augment(arr, rng=random.Random(900 + i))
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med_ms = sorted(times_ms)[len(times_ms) // 2]
    assert med_ms < 60.0, f"apply_real_hw_phone_photo_augment median too slow: {med_ms:.2f} ms"


# ---------------------------------------------------------------------------
# RW-18: Staff-aware musician-pencil markup in _apply_performer_pencil_markup
# ---------------------------------------------------------------------------


def test_detect_staff_bands_row_luma_finds_horizontal_staves():
    page = _make_staff_page(400, 560, staff_ys=(90, 240, 390))
    bands, (x_lo, x_hi) = uni_omr._detect_staff_bands_row_luma(page)
    assert len(bands) == 3, f"Expected 3 staff bands, got {bands}"
    for (y0, y1), expected_y in zip(bands, (90, 240, 390)):
        assert abs(y0 - expected_y) <= 4
        assert abs(y1 - (expected_y + 29)) <= 4
    assert 20 <= x_lo <= 48
    assert 352 <= x_hi <= 380

    # Blank page returns empty bands cleanly
    blank = Image.new("RGB", (256, 320), (245, 245, 245))
    blank_bands, _ = uni_omr._detect_staff_bands_row_luma(blank)
    assert blank_bands == []


def test_performer_pencil_markup_determinism_inplace_parity_and_staff_proximity():
    page = _make_staff_page(512, 640, staff_ys=(140, 320, 480))
    arr_src = np.asarray(page, dtype=np.uint8)

    out_a = uni_omr._apply_performer_pencil_markup(page, random.Random(4242), in_place=False)
    out_b = uni_omr._apply_performer_pencil_markup(page, random.Random(4242), in_place=False)
    out_ip = uni_omr._apply_performer_pencil_markup(page.copy(), random.Random(4242), in_place=True)

    assert out_a.size == page.size and out_a.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_b))
    np.testing.assert_array_equal(np.asarray(out_a), np.asarray(out_ip))

    # Over 20 seeds, check that marks land near detected staves (much higher density than top empty margin [0:70])
    near_staff_changed = 0
    far_margin_changed = 0
    saw_blue = False
    saw_red = False
    saw_graphite = False
    near_mask = np.zeros((640, 512), dtype=bool)
    for sy in (140, 320, 480):
        near_mask[max(0, sy - 40) : min(640, sy + 72), :] = True
    far_mask = np.zeros((640, 512), dtype=bool)
    far_mask[:65, :] = True

    for s in range(20):
        out = np.asarray(uni_omr._apply_performer_pencil_markup(page, random.Random(1000 + s)), dtype=np.uint8)
        diff_mask = np.any(out != arr_src, axis=2)
        near_staff_changed += int(diff_mask[near_mask].sum())
        far_margin_changed += int(diff_mask[far_mask].sum())

        changed_px = out[diff_mask]
        if changed_px.size > 0:
            r_c, g_c, b_c = changed_px[:, 0].astype(np.int16), changed_px[:, 1].astype(np.int16), changed_px[:, 2].astype(np.int16)
            if np.any((b_c - r_c) > 25):
                saw_blue = True
            if np.any((r_c - b_c) > 25) and np.any((r_c - g_c) > 20):
                saw_red = True
            if np.any((np.abs(r_c - g_c) <= 10) & (np.abs(g_c - b_c) <= 10) & (r_c < 220)):
                saw_graphite = True

    near_density = near_staff_changed / float(near_mask.sum() * 20)
    far_density = far_margin_changed / float(far_mask.sum() * 20)
    assert near_density > far_density * 4.0, (
        f"Expected performer marks concentrated near staves: near={near_density:.5f} vs far={far_density:.5f}"
    )
    assert saw_graphite and saw_blue and saw_red, (
        f"Expected graphite+blue+red performer pencils across 20 seeds: g={saw_graphite} b={saw_blue} r={saw_red}"
    )


def test_performer_pencil_markup_speed_budget_1280x960():
    page = _make_staff_page(1280, 960, staff_ys=(120, 300, 480, 660, 820))
    _ = uni_omr._apply_performer_pencil_markup(page, random.Random(0))
    t0 = time.perf_counter()
    n = 10
    for s in range(n):
        im = uni_omr._apply_performer_pencil_markup(page, random.Random(2000 + s))
        assert im.size == (1280, 960)
    ms_per_img = (time.perf_counter() - t0) * 1000.0 / n
    assert ms_per_img < 20.0, f"_apply_performer_pencil_markup too slow: {ms_per_img:.2f} ms/img"


def test_performer_pencil_markup_preserves_gt_unchanged(tmp_path: Path):
    img_path = tmp_path / "printed_score_p01.png"
    _make_staff_page(320, 400, parchment=False).save(img_path)
    bek_path = tmp_path / "printed_score_s00.txt"
    bek_path.write_text(
        "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar\n",
        encoding="utf-8",
    )

    ds_clean = uni_omr.UniFullPageDataset([(img_path, [bek_path], "printed")], fullpage_max_dim=320, augment=False)
    ds_aug = uni_omr.UniFullPageDataset([(img_path, [bek_path], "printed")], fullpage_max_dim=320, augment=True, aug_prob=1.0)
    gt_clean = ds_clean[0]["seq"].tolist()
    for _ in range(5):
        assert ds_aug[0]["seq"].tolist() == gt_clean


# ---------------------------------------------------------------------------
# build_full_rerender_v1.py: --profile-mix variance_v4 wiring & opt-out
# ---------------------------------------------------------------------------


def test_build_full_rerender_photo_degrade_passes_profile_mix_variance_v4(tmp_path: Path):
    in_img = tmp_path / "score_p01.png"
    _make_staff_page(256, 320).save(in_img)
    out_dir = tmp_path / "out"
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, env=None, capture_output=True, text=True, timeout=120):
        captured_cmds.append(list(cmd))
        out_jpg = out_dir / f"{in_img.stem}_photo.jpg"
        Image.new("RGB", (256, 320), (240, 236, 228)).save(out_jpg, format="JPEG", quality=80)
        m = mock.Mock()
        m.returncode = 0
        m.stdout = ""
        m.stderr = ""
        return m

    with mock.patch.object(rerender.subprocess, "run", side_effect=_fake_run):
        out_jpg, err = rerender.run_photo_degrade_cpu(in_img, out_dir, seed=42)
        assert err is None and out_jpg is not None and out_jpg.is_file()
        assert "--profile-mix" in captured_cmds[-1]
        idx = captured_cmds[-1].index("--profile-mix")
        assert captured_cmds[-1][idx + 1] == "variance_v4"

        # Opt-out via profile_mix=None and profile_mix="none"
        for opt_out in (None, "none", ""):
            out_jpg2, err2 = rerender.run_photo_degrade_cpu(in_img, out_dir, seed=42, profile_mix=opt_out)
            assert err2 is None and out_jpg2 is not None
            assert "--profile-mix" not in captured_cmds[-1]


def test_build_full_rerender_parse_args_photo_profile_mix_default_and_opt_out():
    args_default = rerender.parse_args([])
    assert args_default.photo_profile_mix == "variance_v4"

    args_opt_out = rerender.parse_args(["--photo-profile-mix", "none"])
    assert args_opt_out.photo_profile_mix == "none"
