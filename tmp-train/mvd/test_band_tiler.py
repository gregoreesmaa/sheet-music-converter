#!/usr/bin/env python3
"""Unit tests for Arch-V3-2 Global Thumbnail + Overlapping Native-DPI Band Tiler & Seam-Stitcher."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from band_tiler import (
    BandSpec,
    crop_band_image,
    make_global_thumbnail,
    plan_overlapping_bands,
    stitch_band_bekern_streams,
)


# ---------------------------------------------------------------------------
# 1. Global Thumbnail Tests
# ---------------------------------------------------------------------------


def test_make_global_thumbnail_portrait_and_landscape():
    portrait = Image.new("RGB", (2480, 3508), (255, 255, 255))
    thumb_p = make_global_thumbnail(portrait, max_dim=512)
    assert thumb_p.size[1] == 512
    assert thumb_p.size[0] == round(2480 * (512 / 3508))
    assert max(thumb_p.size) == 512

    landscape = Image.new("RGB", (3508, 2480), (255, 255, 255))
    thumb_l = make_global_thumbnail(landscape, max_dim=512)
    assert thumb_l.size[0] == 512
    assert thumb_l.size[1] == round(2480 * (512 / 3508))
    assert max(thumb_l.size) == 512


def test_make_global_thumbnail_no_upscale_and_numpy_support():
    small = Image.new("L", (320, 480), 255)
    thumb = make_global_thumbnail(small, max_dim=512)
    assert thumb.size == (320, 480)

    arr_f = np.ones((1024, 768, 3), dtype=np.float32)
    # Draw thin 2px dark staff lines so BOX anti-aliasing preserves ink contrast
    for y in (200, 214, 228, 242, 256):
        arr_f[y : y + 2, 60:708, :] = 0.0
    thumb_np = make_global_thumbnail(arr_f, max_dim=512)
    assert thumb_np.size == (384, 512)
    gray = np.asarray(thumb_np.convert("L"))
    assert gray.min() < 200  # Thin staff lines did not vanish

    with pytest.raises(ValueError):
        make_global_thumbnail(small, max_dim=0)


# ---------------------------------------------------------------------------
# 2. Overlapping Band Planning Tests
# ---------------------------------------------------------------------------


def test_plan_single_pass_small_page_and_six_staves():
    # Standard <= 6-staff page fitting within max_band_h=1280 preserves 1-pass mode
    staves_6 = [180 + i * 170 for i in range(6)]
    bands_guided = plan_overlapping_bands(
        img_h=1240,
        sp_px=14.0,
        staff_centers_y=staves_6,
        staves_per_band=5,
        overlap_staves=1.5,
        max_band_h=1280,
    )
    assert bands_guided == [BandSpec(0, 1240, 0, True)]
    y0, y1, idx, is_last = bands_guided[0]
    assert (y0, y1, idx, is_last) == (0, 1240, 0, True)

    bands_geom = plan_overlapping_bands(
        img_h=1280,
        sp_px=14.0,
        staff_centers_y=None,
        max_band_h=1280,
    )
    assert bands_geom == [BandSpec(0, 1280, 0, True)]


def test_plan_empty_and_nc_pages():
    # Degenerate zero height
    assert plan_overlapping_bands(img_h=0, sp_px=14.0) == []
    assert plan_overlapping_bands(img_h=-10, sp_px=14.0) == []

    # Tall blank / negative-control page with 0 detected staves stays single-pass
    bands_nc = plan_overlapping_bands(
        img_h=3200,
        sp_px=14.0,
        staff_centers_y=[],
        max_band_h=1280,
    )
    assert bands_nc == [BandSpec(0, 3200, 0, True)]


@pytest.mark.parametrize("n_staves,pitch_px,sp_px", [(15, 160, 14.0), (24, 140, 12.0)])
def test_plan_dense_15_and_24_staff_pages_guided(n_staves: int, pitch_px: int, sp_px: float):
    top_margin = 160
    bot_margin = 180
    centers = [top_margin + i * pitch_px for i in range(n_staves)]
    img_h = centers[-1] + bot_margin
    max_band_h = 1280

    bands = plan_overlapping_bands(
        img_h=img_h,
        sp_px=sp_px,
        staff_centers_y=centers,
        staves_per_band=5,
        overlap_staves=1.5,
        max_band_h=max_band_h,
    )

    assert len(bands) >= 3
    assert bands[0].y0 == 0
    assert bands[-1].y1 == img_h

    for i, b in enumerate(bands):
        assert b.band_idx == i
        assert b.is_last == (i == len(bands) - 1)
        assert 0 <= b.y0 < b.y1 <= img_h
        assert (b.y1 - b.y0) <= max_band_h

    # Consecutive bands must have >= 1.5-staff overlap (never tight hard-crops)
    min_required_overlap = 1.5 * pitch_px - 2.0
    for prev, curr in zip(bands, bands[1:]):
        overlap_px = prev.y1 - curr.y0
        assert overlap_px >= min_required_overlap, (
            f"Insufficient overlap {overlap_px}px < {min_required_overlap}px between {prev} and {curr}"
        )

    # Every staff must sit cleanly inside at least one band with >= 0.5*pitch slur margin
    safe_margin = 0.5 * pitch_px
    for cy in centers:
        assert any(
            (b.y0 == 0 or (cy - b.y0) >= safe_margin)
            and (b.y1 == img_h or (b.y1 - cy) >= safe_margin)
            for b in bands
        ), f"Staff at y={cy} lacks safe slur margin in all bands: {bands}"

    # Verify crop helper matches band dimensions
    page = Image.new("RGB", (1800, img_h), (255, 255, 255))
    for b in bands:
        crop = crop_band_image(page, b)
        assert crop.size == (1800, b.y1 - b.y0)


def test_plan_dense_pages_geometric_fallback_and_overlap_floor():
    # Geometric fallback (no staff detector) on a 24-staff-height page (3600 px)
    bands = plan_overlapping_bands(
        img_h=3600,
        sp_px=14.0,
        staff_centers_y=None,
        staves_per_band=5,
        overlap_staves=0.2,  # Must be clamped up to >= 1.0 staff
        max_band_h=1280,
    )
    assert len(bands) >= 3
    assert bands[0].y0 == 0
    assert bands[-1].y1 == 3600
    for i, b in enumerate(bands):
        assert b.band_idx == i
        assert b.is_last == (i == len(bands) - 1)
        assert (b.y1 - b.y0) <= 1280
    # Clamped >= 1.0 staff overlap (10 * sp_px = 140 px)
    for prev, curr in zip(bands, bands[1:]):
        assert (prev.y1 - curr.y0) >= 135


# ---------------------------------------------------------------------------
# 3. Seam-Stitching & Deduplication Tests
# ---------------------------------------------------------------------------


def _make_system(sys_num: int) -> list[str]:
    """Deterministic distinct multi-measure bekern system."""
    pitches = ["c", "d", "e", "f", "g", "a", "b"]
    p0 = pitches[sys_num % len(pitches)]
    p1 = pitches[(sys_num + 2) % len(pitches)]
    p2 = pitches[(sys_num + 4) % len(pitches)]
    return [
        "clef-G2",
        "key-0",
        "time-4/4",
        f"4{p0}",
        f"4{p1}",
        f"4{p2}",
        f"4{p0}",
        "bar",
        f"2{p1}",
        f"2{p2}",
        "bar",
        f"8{p0}",
        f"8{p1}",
        f"4{p2}",
        f"2{p0}",
        "bar",
    ]


def test_stitch_preserves_page1_headers_and_dedups_exact_overlap():
    header = ["<schema:full>", "<score_meta>", "<part_name>", "Violin", "</text_span>", "</score_meta>"]
    systems = [_make_system(i) for i in range(6)]

    # Band 0: systems 0, 1, 2
    # Band 1: systems 1, 2, 3, 4 (repeats <schema:full> + <score_meta>, overlaps systems 1, 2)
    # Band 2: systems 3, 4, 5 (repeats <schema:full>, overlaps systems 3, 4)
    def join_sys(hdr: list[str], syss: list[list[str]]) -> list[str]:
        out = ["<bos>"] + list(hdr)
        for idx, s in enumerate(syss):
            if idx > 0:
                out.append("<sys>")
            out.extend(s)
        out.append("<eos>")
        return out

    b0 = join_sys(header, systems[0:3])
    b1 = join_sys(header, systems[1:5])
    b2 = join_sys(["<schema:full>"], systems[3:6])

    stitched = stitch_band_bekern_streams([b0, b1, b2])
    assert isinstance(stitched, list)

    # Header appears exactly once at the beginning
    assert stitched[: len(header)] == header
    assert stitched.count("<schema:full>") == 1
    assert stitched.count("<score_meta>") == 1
    assert stitched.count("</score_meta>") == 1

    # Exactly 6 deduplicated systems (5 <sys> delimiters)
    assert stitched.count("<sys>") == 5
    expected = list(header)
    for idx, s in enumerate(systems):
        if idx > 0:
            expected.append("<sys>")
        expected.extend(s)
    assert stitched == expected


def test_stitch_string_inputs_and_noisy_lcs_overlap():
    header = "<schema:full> <score_meta> <part_name> Piano </text_span> </score_meta>"
    s0 = _make_system(0)
    s1 = _make_system(1)
    s2 = _make_system(2)
    s3 = _make_system(3)

    # Introduce mild OCR jitter on the overlapping boundary system s1 in Band 1
    s1_noisy = list(s1)
    s1_noisy[4] = "4c#"  # single pitch substitution out of 16 tokens

    band0 = f"{header} {' '.join(s0)} <sys> {' '.join(s1)}"
    band1 = f"<schema:full> {' '.join(s1_noisy)} <sys> {' '.join(s2)} <sys> {' '.join(s3)}"

    stitched = stitch_band_bekern_streams([band0, band1])
    assert isinstance(stitched, str)
    toks = stitched.split()
    assert toks[0] == "<schema:full>"
    assert toks.count("<schema:full>") == 1
    assert toks.count("<score_meta>") == 1
    assert toks.count("<sys>") == 3  # 4 unique systems: s0, s1, s2, s3


def test_stitch_clipped_boundary_keeps_complete_system():
    s0 = _make_system(0)
    s1_full = _make_system(1)
    # Bottom edge of Band 0 clipped the last bar of s1
    s1_clipped = s1_full[:10]
    s2 = _make_system(2)

    b0 = ["<schema:full>"] + s0 + ["<sys>"] + s1_clipped
    b1 = ["<schema:full>"] + s1_full + ["<sys>"] + s2

    stitched = stitch_band_bekern_streams([b0, b1])
    assert stitched.count("<sys>") == 2  # s0, s1_full, s2
    assert stitched == ["<schema:full>"] + s0 + ["<sys>"] + s1_full + ["<sys>"] + s2


def test_stitch_empty_and_nc_streams():
    assert stitch_band_bekern_streams([]) == []
    assert stitch_band_bekern_streams([[], []]) == []
    assert stitch_band_bekern_streams([["<bos>", "<eos>"], ["<pad>"]]) == []
    assert stitch_band_bekern_streams(["", "   "]) == ""
    assert stitch_band_bekern_streams(["<bos> <eos>", ""]) == ""


def test_end_to_end_24_staff_tile_and_stitch():
    # Simulate a 24-staff page (12 two-staff systems) tiled at native DPI & stitched
    n_systems = 12
    staves_per_sys = 2
    pitch_px = 140
    centers = [160 + i * pitch_px for i in range(n_systems * staves_per_sys)]
    img_h = centers[-1] + 180

    bands = plan_overlapping_bands(
        img_h=img_h,
        sp_px=12.0,
        staff_centers_y=centers,
        staves_per_band=5,
        overlap_staves=1.5,
        max_band_h=1280,
    )
    assert len(bands) >= 5

    all_systems = [_make_system(i) for i in range(n_systems)]
    header = ["<schema:full>", "<score_meta>", "<part_name>", "Score", "</text_span>", "</score_meta>"]

    band_streams = []
    for b in bands:
        # Collect systems whose staves fall inside [b.y0, b.y1]
        in_band = []
        for s_idx in range(n_systems):
            c_top = centers[s_idx * staves_per_sys]
            c_bot = centers[s_idx * staves_per_sys + 1]
            if c_top >= b.y0 and c_bot <= b.y1:
                in_band.append(all_systems[s_idx])
        if not in_band:
            band_streams.append([])
            continue
        toks = list(header) if b.band_idx == 0 else ["<schema:full>"]
        for j, sys_toks in enumerate(in_band):
            if j > 0:
                toks.append("<sys>")
            toks.extend(sys_toks)
        band_streams.append(toks)

    stitched = stitch_band_bekern_streams(band_streams)
    assert stitched[: len(header)] == header
    assert stitched.count("<schema:full>") == 1
    assert stitched.count("<sys>") == n_systems - 1
