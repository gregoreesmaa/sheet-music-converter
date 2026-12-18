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


# ---------------------------------------------------------------------------
# 4. Task 6: Gutter-Partitioned Two-Mode Planner, GT Slicer, Mode-A & Mode-B
# ---------------------------------------------------------------------------


def _count_staves_in_system(stream: str) -> int:
    toks = stream.split()
    # Count clef-* in leading header before first bar/note
    count = 0
    for t in toks:
        if t in ("bar", "bar-double", "bar-light-heavy", "bar-repeat-right", "<staff>"):
            break
        if t.startswith("clef-"):
            count += 1
    return count


def _count_systems(stream: str) -> int:
    toks = stream.split()
    if not toks:
        return 0
    return toks.count("<sys>") + 1


def test_gutter_partition_solo_piano_and_24_staff_conductor():
    """Pre-band gutter partitioning: absent left-edge barline ink across gap > 2.5*sp_px splits systems."""
    from band_tiler import plan_two_mode_bands

    # 1) 1-staff solo part (4 systems of 1 staff each, uniform spacing, no left-edge barline ink)
    solo_centers = [200.0, 420.0, 640.0, 860.0]
    plan_solo = plan_two_mode_bands(
        image_meta={"height": 2200, "width": 1600, "left_barline_ink": [False, False, False]},
        staff_centers=solo_centers,
        sp_px=12.0,
        max_band_h=1280,
    )
    assert len(plan_solo.systems) == 4
    assert all(b.mode == "mode_b" for b in plan_solo.bands)

    # 2) 24-staff tall conductor system (continuous left-edge barline ink across all 23 gaps)
    cond_centers = [140.0 + i * 110.0 for i in range(24)]
    plan_24 = plan_two_mode_bands(
        image_meta={"height": 2900, "width": 2000, "left_barline_ink": [True] * 23},
        staff_centers=cond_centers,
        sp_px=10.0,
        max_band_h=1280,
        staves_per_band=9,
        overlap_staves=1,
    )
    assert len(plan_24.systems) == 1
    assert plan_24.systems[0].mode == "mode_a"
    assert len(plan_24.bands) >= 3
    assert all(b.mode == "mode_a" for b in plan_24.bands)
    # Adjacent Mode-A bands must overlap by >= 1 staff and cover [0, 24)
    assert plan_24.bands[0].staff_start == 0
    assert plan_24.bands[-1].staff_end == 24
    for prev, curr in zip(plan_24.bands, plan_24.bands[1:]):
        assert prev.staff_end > curr.staff_start


def test_vertical_gt_slicer_and_prev_state_band_slice():
    """Vertical GT slicer injects active time-* & <part> on bisected brace; prev_state slices per-band."""
    from band_tiler import TwoModeBandSpec, slice_gt_for_band, slice_prev_state_for_band

    full_score = (
        "<schema:full> "
        "<group> brace <part> <part_name> Piano </text_span> "
        "<staff-def> lines-5 clef-G-2 key-1 time-3-4 "
        "<staff-def> lines-5 clef-F-4 key-1 "
        "<part> <part_name> Cello </text_span> "
        "<staff-def> lines-5 clef-F-4 key-1 "
        "quarter C 5 <staff> quarter C 3 <staff> quarter G 2 bar "
        "<sys_lyr> v=1 top @0 bot @1 cel @2 </text_span>"
    )
    # Slice [1, 3) which bisects the Piano brace at staff 1
    band = TwoModeBandSpec(
        band_idx=1, y0=400, y1=1200, mode="mode_a",
        sys_indices=(0,), staff_start=1, staff_end=3,
        is_last=True, y0_norm=0.3, y1_norm=1.0,
    )
    sliced = slice_gt_for_band(full_score, band)
    # Bisected staff 1 must start with <part> <staff-def> and receive injected time-3-4
    assert "<part> <staff-def> lines-5 clef-F-4 key-1 time-3-4" in sliced
    # Notes for staff 1 (C 3) and staff 2 (G 2) are remapped to @0 and @1; staff 0's 'top' dropped
    assert "top" not in sliced
    assert "bot @0" in sliced
    assert "cel @1" in sliced

    # Page-2+ <prev_state> band slice
    prev_state = "<prev_state> clef-G-2 key-1 time-3-4 <staff> clef-F-4 key-1 <staff> clef-C-3 key-1 </prev_state>"
    sliced_ps = slice_prev_state_for_band(prev_state, staff_start=1, staff_end=3, active_time="time-3-4")
    assert sliced_ps.startswith("<prev_state>") and sliced_ps.endswith("</prev_state>")
    assert "clef-G-2" not in sliced_ps
    assert "clef-F-4" in sliced_ps and "clef-C-3" in sliced_ps
    assert "time-3-4" in sliced_ps


def test_mode_a_24_staff_tempo_beat0_layer3_prune_and_mode_b_strophic():
    """Review Focus #3: 24-staff Mode-A (beat-0 tempo, overlap L3 prune) + 2x12-staff Mode-B strophic."""
    from band_tiler import _split_body_into_measures, stitch_mode_a_bands, stitch_mode_b_bands

    # Build a 24-staff system tiled into 3 Mode-A bands:
    #   Band 0: staves 0..8   (9 staves)
    #   Band 1: staves 8..16  (9 staves, overlaps staff 8)
    #   Band 2: staves 16..23 (8 staves, overlaps staff 16)
    def make_mode_a_band(
        staff_start: int,
        staff_end: int,
        *,
        extra_hallucinated_note_on_first_staff: bool = False,
        include_largo_beat0: bool = False,
        include_mid_m1_dir: bool = False,
        include_bisected_brace: bool = False,
    ) -> dict:
        n_st = staff_end - staff_start
        toks = ["<schema:full>"]
        for s_local in range(n_st):
            s_glob = staff_start + s_local
            if s_glob == 7:
                toks.extend(["<group>", "brace", "<part>", "<staff-def>", "lines-5", "clef-G-2", "key0", "time-4-4"])
            elif s_glob == 8 and include_bisected_brace:
                toks.extend(["<part>", "<staff-def>", "lines-5", "clef-F-4", "key0", "time-4-4"])
            else:
                toks.extend(["<part>", "<staff-def>", "lines-5", "clef-G-2", "key0", "time-4-4"])
        # Measure 1 & Measure 2
        ca_xy = [[0.05, 0.5, 0.01, 0.01]] * len(toks)
        for m_idx in range(2):
            m_x = 0.25 if m_idx == 0 else 0.65
            for s_local in range(n_st):
                if s_local > 0:
                    toks.append("<staff>")
                    ca_xy.append([m_x, 0.5, 0.01, 0.01])
                s_glob = staff_start + s_local
                if m_idx == 0 and s_local == 0 and extra_hallucinated_note_on_first_staff:
                    # Hallucinated extra note on discarded overlap copy
                    toks.extend(["quarter", "C", "4", "quarter", "D", "4"])
                    ca_xy.extend([[m_x, 0.5, 0.01, 0.01]] * 3 + [[m_x + 0.08, 0.5, 0.01, 0.01]] * 3)
                else:
                    pitch = "C" if (s_glob % 2 == 0) else "E"
                    toks.extend(["whole", pitch, "4"])
                    ca_xy.extend([[m_x, 0.5, 0.01, 0.01]] * 3)
            toks.append("bar")
            ca_xy.append([m_x + 0.25, 0.5, 0.01, 0.01])

        # Layer-3 spans
        # On Band 1's discarded overlap staff 0 (global staff 8), attach a bogus lyric to @0 and @1
        if extra_hallucinated_note_on_first_staff:
            toks.extend(["<sys_lyr>", "v=1", "GHOST", "@0", "DUP", "@1", "</text_span>"])
            ca_xy.extend([[0.25, 0.5, 0.01, 0.01]] * 7)
        else:
            # Legitimate v=1 lyric on first staff of Band 0 (Soprano, global staff 0) and Band 2 (Tenor, global staff 17)
            if staff_start == 0:
                toks.extend(["<sys_lyr>", "v=1", "Sop", "@0", "</text_span>"])
                ca_xy.extend([[0.25, 0.5, 0.01, 0.01]] * 5)
            elif staff_start == 16:
                # Local staff 1 is global staff 17 -> notehead index 1 in M1
                toks.extend(["<sys_lyr>", "v=1", "Ten", "@1", "</text_span>"])
                ca_xy.extend([[0.25, 0.5, 0.01, 0.01]] * 5)

        if include_largo_beat0:
            # Measure-1 beat-0 <tempo> Largo </text_span> anchored to @0, x in beat-0 start x-zone
            toks.extend(["<tempo>", "Largo", "@0", "</text_span>"])
            ca_xy.extend([[0.20, 0.1, 0.01, 0.01]] * 4)

        if include_mid_m1_dir:
            # Mid-measure mark at x > beat-0 must NOT be pulled back to beat 0.0
            toks.extend(["<tempo>", "poco", "@1", "</text_span>"])
            ca_xy.extend([[0.36, 0.1, 0.01, 0.01]] * 4)

        return {
            "tokens": toks,
            "ca_xy_stats": ca_xy,
            "staff_start": staff_start,
            "staff_end": staff_end,
            "bisected_brace": include_bisected_brace,
        }

    bands_24_staves = [
        make_mode_a_band(0, 9, include_largo_beat0=True),
        make_mode_a_band(8, 17, extra_hallucinated_note_on_first_staff=True, include_largo_beat0=True, include_bisected_brace=True),
        make_mode_a_band(16, 24, include_largo_beat0=True),
    ]
    stitched_a = stitch_mode_a_bands(bands_24_staves)
    assert isinstance(stitched_a, str)
    assert _count_staves_in_system(stitched_a) == 24
    # Measure-1 beat-0 Largo deduplicated across all 3 bands and emitted as standalone unanchored block
    assert stitched_a.count("Largo") == 1
    assert "<tempo> Largo </text_span>" in stitched_a
    # Discarded overlap staff's hallucinated GHOST/DUP lyric pruned BEFORE @i_global dedup
    assert "GHOST" not in stitched_a and "DUP" not in stitched_a
    # Distinct Soprano vs Tenor v=1 lines BOTH preserved (dedup by (verse, @i_global), not verse alone)
    assert "Sop @0" in stitched_a
    assert "Ten @17" in stitched_a

    # 2x12-staff Mode-B with identical strophic ostinato bars in adjacent bands
    ostinato_sys = (
        "<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
        "quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
        "quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar"
    )
    toks_s = ostinato_sys.split()
    bands_strophic_2x12 = [
        {
            "tokens": ["<schema:full>"] + toks_s,
            "y0": 0,
            "y1": 1220,
            "ca_xy_stats": [[0.5, 0.25, 0.01, 0.05]] * (1 + len(toks_s)),  # sys 0 at y_norm=0.25 (y=600)
            "page_h": 2400,
        },
        {
            "tokens": ["<schema:full>"] + toks_s,
            "y0": 1150,
            "y1": 2400,
            "ca_xy_stats": [[0.5, 0.75, 0.01, 0.05]] * (1 + len(toks_s)),  # sys 1 at y_norm=0.75 (y=1800)
            "page_h": 2400,
        },
    ]
    stitched_b = stitch_mode_b_bands(bands_strophic_2x12)
    assert _count_systems(stitched_b) == 2  # 0 strophic deletions


def test_mode_a_dp_1_to_2_bar_split_with_tie_split_i_remap():
    """Mode-A monotonic DP splits a merged 1->2 bar at beat cursor barlen(m_j) and updates @i."""
    from band_tiler import _split_body_into_measures, stitch_mode_a_bands

    # Band 0 (staves 0..1): 2 measures of 4/4 (bar 0: whole C4, bar 1: whole D4)
    # Band 1 (staves 1..2): overlap staff 1 + staff 2 merged into 1 bar (half C4 + whole E4 + half G4)
    # Splitting staff 2 at beat 4.0 splits `whole E 4` (beats 2..6) into `half E 4 tie-start` | `half E 4 tie-stop` + `half G 4`.
    b0 = {
        "tokens": (
            "<schema:full> "
            "<part> <staff-def> lines-5 clef-G-2 key0 time-4-4 "
            "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 "
            "whole C 4 <staff> whole A 3 bar "
            "whole D 4 <staff> whole B 3 bar"
        ).split(),
        "staff_start": 0,
        "staff_end": 2,
    }
    b1 = {
        "tokens": (
            "<schema:full> "
            "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 "
            "<part> <staff-def> lines-5 clef-F-4 key0 time-4-4 "
            "whole A 3 whole B 3 <staff> half C 3 whole E 3 half G 3 bar "
            "<sys_lyr> v=1 tail @4 </text_span>"
        ).split(),
        "staff_start": 1,
        "staff_end": 3,
    }
    stitched = stitch_mode_a_bands([b0, b1])
    assert stitched.count("bar") == 2
    assert "tie-start" in stitched and "tie-stop" in stitched
    # Global noteheads in stitched:
    # M0: st0=C4(@0), st1=A3(@1), st2=C3(@2), E3_tie_start(@3)
    # M1: st0=D4(@4), st1=B3(@5), st2=E3_tie_stop(@6), G3(@7)
    # Original @4 in Band 1 was G3 (index 4: A3=0, B3=1, C3=2, E3=3, G3=4) -> must remap to @7!
    assert "tail @7" in stitched


def test_plan_two_mode_bands_gear2_trigger_est_sp_px_and_est_staves():
    """plan_two_mode_bands triggers Gear-2 when est_sp_px < 10.0 or est_staves >= 10, keeping default None backward-compat."""
    from band_tiler import plan_two_mode_bands

    # 1. Mozart T4 quartet: img_h=800 <= max_band_h=1536, 3 systems x 4 staves = 12 staves, small sp_px=6.0
    t4_centers = [
        40, 80, 120, 160,       # sys 0 (4 staves)
        310, 350, 390, 430,     # sys 1 (4 staves)
        580, 620, 660, 700,     # sys 2 (4 staves)
    ]
    t4_ink = [True, True, True, False, True, True, True, False, True, True, True]

    # Backward-compatible default (est_sp_px=None, est_staves=None) stays single pass
    plan_default = plan_two_mode_bands(
        {"height": 800, "width": 600, "left_barline_ink": t4_ink},
        t4_centers,
        sp_px=6.0,
        max_band_h=1536,
    )
    assert len(plan_default.bands) == 1
    assert plan_default.bands[0].mode == "single"

    # est_sp_px=6.0 (< 10.0) triggers Gear-2 Mode-B tiling across the 3 systems
    plan_t4 = plan_two_mode_bands(
        {"height": 800, "width": 600, "left_barline_ink": t4_ink},
        t4_centers,
        sp_px=6.0,
        max_band_h=1536,
        staves_per_band=8,
        est_sp_px=6.0,
    )
    assert len(plan_t4.bands) >= 2
    assert all(b.mode == "mode_b" for b in plan_t4.bands)
    covered_sys = {s_id for b in plan_t4.bands for s_id in b.sys_indices}
    assert covered_sys == {0, 1, 2}
    assert plan_t4.bands[-1].is_last is True

    # 2. 26-stave orchestral enigma-variations: img_h=1195 <= max_band_h=1536, 1 system x 26 staves
    orch_centers = [30.0 + i * 44.0 for i in range(26)]
    orch_ink = [True] * 25
    plan_orch = plan_two_mode_bands(
        {"height": 1195, "width": 850, "left_barline_ink": orch_ink},
        orch_centers,
        sp_px=5.5,
        max_band_h=1536,
        staves_per_band=8,
        overlap_staves=1,
        est_staves=26,
    )
    assert len(plan_orch.bands) >= 3
    assert all(b.mode == "mode_a" for b in plan_orch.bands)
    assert all((b.staff_end - b.staff_start) <= 8 for b in plan_orch.bands)
    assert plan_orch.bands[0].staff_start == 0
    assert plan_orch.bands[-1].staff_end == 26
    assert plan_orch.bands[-1].is_last is True


def _build_mode_a_synthetic_band(
    staff_start: int,
    staff_end: int,
    measure_specs: list[tuple[list[list[str]], float]],
) -> dict:
    """Build a synthetic Mode-A band dict with exact per-token `ca_xy_stats` barline E[x]."""
    n_st = staff_end - staff_start
    toks = ["<schema:full>"]
    ca_xy: list[list[float]] = [[0.02, 0.5, 0.01, 0.01]]
    for _ in range(n_st):
        blk = ["<part>", "<staff-def>", "lines-5", "clef-G-2", "key0", "time-4-4"]
        toks.extend(blk)
        ca_xy.extend([[0.05, 0.5, 0.01, 0.01]] * len(blk))

    for st_segs, bar_x in measure_specs:
        assert len(st_segs) == n_st
        for st_i, seg in enumerate(st_segs):
            if st_i > 0:
                toks.append("<staff>")
                ca_xy.append([bar_x - 0.1, 0.5, 0.01, 0.01])
            for t in seg:
                toks.append(t)
                ca_xy.append([bar_x - 0.1, 0.5, 0.01, 0.01])
        toks.append("bar")
        ca_xy.append([bar_x, 0.5, 0.01, 0.01])

    return {
        "tokens": toks,
        "ca_xy_stats": ca_xy,
        "staff_start": staff_start,
        "staff_end": staff_end,
    }


def test_mode_a_cross_band_consensus_beats_band0_bias():
    """Cross-band consensus measure count beats Band-0 bias when Band 0 drops a bar while Bands 1-3 agree."""
    from band_tiler import _split_body_into_measures, stitch_mode_a_bands

    bar_xs_4 = [0.25, 0.50, 0.75, 0.95]
    pitches = ["C", "D", "E", "F"]

    def make_st_segs(n_st: int, m_idx: int, rest_only: bool = False) -> list[list[str]]:
        if rest_only:
            return [["bar-rest"] for _ in range(n_st)]
        return [["quarter", pitches[m_idx], "4"] for _ in range(n_st)]

    # Band 0 (staves 0..5) dropped M1 (only 3 measures at x=[0.25, 0.75, 0.95])
    b0 = _build_mode_a_synthetic_band(
        0,
        6,
        [(make_st_segs(6, m_idx), bar_xs_4[m_idx]) for m_idx in (0, 2, 3)],
    )
    # Bands 1-3 all agree on all 4 measures at x=[0.25, 0.50, 0.75, 0.95]
    b1 = _build_mode_a_synthetic_band(
        4,
        10,
        [(make_st_segs(6, m_idx), bar_xs_4[m_idx]) for m_idx in range(4)],
    )
    b2 = _build_mode_a_synthetic_band(
        8,
        14,
        [(make_st_segs(6, m_idx), bar_xs_4[m_idx]) for m_idx in range(4)],
    )
    b3 = _build_mode_a_synthetic_band(
        12,
        18,
        [(make_st_segs(6, m_idx), bar_xs_4[m_idx]) for m_idx in range(4)],
    )

    stitched = stitch_mode_a_bands([b0, b1, b2, b3])
    # Consensus 4 bars preserved (Band-0 bias of 3 bars defeated!)
    assert stitched.split().count("bar") == 4
    # Split body into measures and verify Band 0's kept top staff (staff 0) got M0=C, M1=bar-rest, M2=E, M3=F
    body_toks = stitched.split("time-4-4")[-1].strip().split()
    bars = _split_body_into_measures(body_toks)
    assert len(bars) == 4
    m0_staves = [" ".join(s) for s in bars[0][0]]
    m1_staves = [" ".join(s) for s in bars[1][0]]
    m2_staves = [" ".join(s) for s in bars[2][0]]
    m3_staves = [" ".join(s) for s in bars[3][0]]
    assert len(m0_staves) == 18
    assert m0_staves[0] == "quarter C 4"
    assert m1_staves[0] == "bar-rest"
    assert m1_staves[10] == "quarter D 4"  # Band 2 keeps M1 intact!
    assert m2_staves[0] == "quarter E 4"
    assert m3_staves[0] == "quarter F 4"

    # Also verify 2-band tie break: Band 0 (all bar-rest, 3 bars) vs Band 1 (non-rest notes, 4 bars)
    b0_rest = _build_mode_a_synthetic_band(
        0,
        4,
        [(make_st_segs(4, m_idx, rest_only=True), bar_xs_4[m_idx]) for m_idx in (0, 2, 3)],
    )
    b1_notes = _build_mode_a_synthetic_band(
        2,
        6,
        [(make_st_segs(4, m_idx, rest_only=False), bar_xs_4[m_idx]) for m_idx in range(4)],
    )
    stitched_2 = stitch_mode_a_bands([b0_rest, b1_notes])
    assert stitched_2.split().count("bar") == 4


def test_mode_a_multi_overlap_staff_dp_with_ex_prevents_bar_rest_slide():
    """When overlap_staves >= 2, joint multi-staff + E[x] DP prevents bar-rest-heavy staves from sliding."""
    from band_tiler import _align_measures_monotonic_dp, _split_body_into_measures, stitch_mode_a_bands

    # 1. Direct DP test where BOTH overlap staves are pure `bar-rest` and cand dropped M0:
    #    E[x] (0.5 weight) MUST prevent sliding [0,1,2] onto [0,1,2] and align [1,2,3] -> [0,1,2].
    ref_all_rest = [
        ([["bar-rest"], ["bar-rest"]], 0.25),
        ([["bar-rest"], ["bar-rest"]], 0.50),
        ([["bar-rest"], ["bar-rest"]], 0.75),
        ([["bar-rest"], ["bar-rest"]], 0.95),
    ]
    cand_drop_m0 = [
        ([["bar-rest"], ["bar-rest"]], 0.50),
        ([["bar-rest"], ["bar-rest"]], 0.75),
        ([["bar-rest"], ["bar-rest"]], 0.95),
    ]
    align = _align_measures_monotonic_dp(ref_all_rest, cand_drop_m0)
    assert align == [([0], []), ([1], [0]), ([2], [1]), ([3], [2])]

    # 2. End-to-end Mode-A stitch with 2 overlap staves (staff 0 of overlap = all bar-rest brass,
    #    staff 1 of overlap = pitched strings) where Band 1 dropped M0 -> kept staff 5 must NOT slide left!
    bar_xs = [0.25, 0.50, 0.75, 0.95]
    # Band 0: staves 0..4 (overlap with Band 1 is local staves 3, 4)
    #   staves 0..2: whole C 4; staff 3 (ov0): bar-rest; staff 4 (ov1): distinct M0..M3 pitches
    ov1_notes = [["quarter", "C", "4"], ["quarter", "D", "4"], ["quarter", "E", "4"], ["quarter", "F", "4"]]
    b0_specs = []
    for m in range(4):
        segs = [["whole", "C", "4"], ["whole", "C", "4"], ["whole", "C", "4"], ["bar-rest"], ov1_notes[m]]
        b0_specs.append((segs, bar_xs[m]))
    b0 = _build_mode_a_synthetic_band(0, 5, b0_specs)

    # Band 1: staves 3..6 (local staves 0, 1 overlap Band 0's 3, 4; local staves 2, 3 are kept global staves 5, 6)
    # Band 1 dropped M0 -> has only M1, M2, M3 at bar_xs=[0.50, 0.75, 0.95]
    kept_notes = [["quarter", "G", "4"], ["quarter", "A", "4"], ["quarter", "B", "4"]]
    b1_specs = []
    for j, m_orig in enumerate((1, 2, 3)):
        segs = [["bar-rest"], ov1_notes[m_orig], kept_notes[j], kept_notes[j]]
        b1_specs.append((segs, bar_xs[m_orig]))
    b1 = _build_mode_a_synthetic_band(3, 7, b1_specs)

    stitched = stitch_mode_a_bands([b0, b1])
    assert stitched.split().count("bar") == 4
    body_toks = stitched.split("time-4-4")[-1].strip().split()
    bars = _split_body_into_measures(body_toks)
    assert len(bars) == 4
    # Global staff 5 (Band 1 kept) MUST have M0=bar-rest, M1=G4, M2=A4, M3=B4 (NO left slide!)
    assert " ".join(bars[0][0][5]) == "bar-rest"
    assert " ".join(bars[1][0][5]) == "quarter G 4"
    assert " ".join(bars[2][0][5]) == "quarter A 4"
    assert " ".join(bars[3][0][5]) == "quarter B 4"



