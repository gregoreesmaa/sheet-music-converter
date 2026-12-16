"""Unit tests for ocr_regions.py (seam union before NMS, Layer-3 dedup, lyric partitioning, staff-safe crop)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ocr_regions import (  # noqa: E402
    CleanedCrop,
    emit_ocr_regions,
    estimate_span_bboxes_from_sys_y,
    extract_clean_ocr_crop,
)


def mock_90deg_part_label_over_staff(sp_px: float = 15.0):
    """Build a synthetic 90°-rotated crop containing 5 staff lines and a 't'-like glyph with crossbar + '-'."""
    # First build upright canvas (H=120, W=240): white bg (255), black ink (0)
    h, w = 120, 240
    upright = np.full((h, w), 255, dtype=np.uint8)
    # 5 horizontal staff lines spaced by sp_px (thickness = 2 px <= round(0.32 * 15) = 5)
    base_y = 25
    for k in range(5):
        y = int(round(base_y + k * sp_px))
        upright[y : y + 2, 10 : w - 10] = 0

    # Draw a letter 't' with vertical stem crossing staff lines + short horizontal crossbar (width 11 px)
    # Stem at x=80..83, y=18..75 (vertical run > 5 px)
    upright[18:75, 80:83] = 0
    # Crossbar at y=34..36, x=75..88 (between staff lines 0 and 1, width 13 px < staff open length)
    crossbar_mask = np.zeros((h, w), dtype=bool)
    upright[34:36, 75:88] = 0
    crossbar_mask[34:36, 75:88] = True
    # Hyphen '-' at y=50..52, x=115..124 (width 9 px)
    upright[50:52, 115:124] = 0
    crossbar_mask[50:52, 115:124] = True

    # Rotate 90 degrees CW (so orientation_deg=90 needs CCW rot90(k=1) to restore upright)
    rotated = np.rot90(upright, k=-1).copy()
    return rotated, crossbar_mask


def test_ocr_regions_seam_union_before_nms_and_staff_safe_crop():
    # Two Gear-2 band boxes straddling seam with x_IoU >= 0.6 union before class-aware NMS
    b1 = {"cls": "lyric_block", "orientation_deg": 0, "bbox": [0.1, 0.45, 0.8, 0.51], "conf": 0.88}
    b2 = {"cls": "lyric_block", "orientation_deg": 0, "bbox": [0.12, 0.49, 0.79, 0.56], "conf": 0.85}
    regions = emit_ocr_regions([b1, b2], tokens=[], ca_xy_stats=None)
    assert len(regions) == 1
    assert regions[0]["bbox"] == pytest.approx([0.1, 0.45, 0.8, 0.56], abs=1e-6)
    assert regions[0]["conf"] == pytest.approx(0.88, abs=1e-6)

    # Vertical-run <= max(2, round(0.32 * sp_px)) strips staff lines while keeping 't' crossbars & '-'
    rot_img, crossbar_mask = mock_90deg_part_label_over_staff(sp_px=15.0)
    cleaned = extract_clean_ocr_crop(
        rot_img,
        orientation_deg=90,
        sp_px=15.0,
        comb_conf=0.8,
        expected_preserve_mask=crossbar_mask,
    )
    assert isinstance(cleaned, CleanedCrop)
    assert cleaned.upright_deg == 0
    assert cleaned.staff_lines_removed is True
    assert cleaned.crossbar_pixels_preserved == cleaned.expected_crossbar_pixels
    assert cleaned.expected_crossbar_pixels > 0
    # Verify staff lines away from glyphs were actually erased (row y=25, x=150..200 should be white)
    assert np.mean(cleaned.image[25:27, 150:200]) > 240.0
    # Verify vertical stem crossing staff line 0 (y=25..27, x=80..83) was preserved (dark)
    assert np.mean(cleaned.image[25:27, 80:83]) < 50.0


def test_extract_clean_ocr_crop_skips_when_comb_conf_below_threshold():
    rot_img, crossbar_mask = mock_90deg_part_label_over_staff(sp_px=15.0)
    cleaned = extract_clean_ocr_crop(
        rot_img,
        orientation_deg=90,
        sp_px=15.0,
        comb_conf=0.10,  # below 0.25 gate
    )
    assert cleaned.upright_deg == 0
    assert cleaned.staff_lines_removed is False
    # Staff lines must remain untouched when comb_conf < 0.25
    assert np.mean(cleaned.image[25:27, 150:200]) < 50.0


def test_gear2_band_y_range_mapping_and_class_aware_nms():
    bands = [
        {
            "y_range_norm": [0.0, 0.55],
            "boxes": [
                # Local y=[0.80, 0.96] -> page y=[0.44, 0.528]
                {"cls": "verbal_directive_comment", "orientation_deg": 0, "bbox": [0.2, 0.80, 0.5, 0.96], "conf": 0.90},
                # Duplicate overlapping box with lower conf -> suppressed by NMS
                {"cls": "verbal_directive_comment", "orientation_deg": 0, "bbox": [0.21, 0.81, 0.49, 0.95], "conf": 0.72},
                # Different class at same location -> must NOT be suppressed by class-aware NMS
                {"cls": "tempo_prose", "orientation_deg": 0, "bbox": [0.2, 0.80, 0.5, 0.96], "conf": 0.82},
            ],
        },
        {
            "y_range_norm": [0.45, 1.0],
            "boxes": [
                # Local y=[0.05, 0.20] -> page y=[0.4775, 0.56] -> straddles seam with band 0 box
                {"cls": "verbal_directive_comment", "orientation_deg": 0, "bbox": [0.21, 0.05, 0.51, 0.20], "conf": 0.84},
            ],
        },
    ]
    regions = emit_ocr_regions(bands, tokens=[], ca_xy_stats=None)
    by_cls = {r["cls"]: r for r in regions}
    assert len(regions) == 2
    assert set(by_cls.keys()) == {"verbal_directive_comment", "tempo_prose"}
    assert by_cls["verbal_directive_comment"]["bbox"] == pytest.approx([0.2, 0.44, 0.51, 0.56], abs=1e-5)


def test_layer3_dedup_and_lyric_partitioning():
    # Tokens with <tempo>, <dir>, and <sys_lyr> for 2 verses on system 0, staff 0
    tokens = [
        "clef-G-2", "time-4-4",
        "quarter", "C", "4",
        "quarter", "D", "4",
        "half", "E", "4",
        "bar",
        "<tempo>", "Allegro", "</text_span>",
        "<dir>", "@0", "con sord.", "</text_span>",
        "<sys_lyr>", "v1", "@0", "lyr-beg", "@1", "lyr-mid", "@2", "lyr-end", "</text_span>",
        "<sys_lyr>", "v2", "@0", "lyr-beg", "@1", "lyr-mid", "@2", "lyr-end", "</text_span>",
    ]
    ca_xy_stats = {
        "notes": {
            0: {"E_x": 0.20, "E_y": 0.30, "staff_index": 0, "system_index": 0, "measure": 1, "beat_num": 0, "beat_den": 1},
            1: {"E_x": 0.35, "E_y": 0.30, "staff_index": 0, "system_index": 0, "measure": 1, "beat_num": 1, "beat_den": 1},
            2: {"E_x": 0.55, "E_y": 0.30, "staff_index": 0, "system_index": 0, "measure": 1, "beat_num": 2, "beat_den": 1},
        },
        "spans": {
            0: {"norm_bbox": [0.15, 0.18, 0.32, 0.23]},  # <tempo>
            1: {"norm_bbox": [0.18, 0.24, 0.34, 0.28]},  # <dir>
            2: {"norm_bbox": [0.18, 0.34, 0.60, 0.38]},  # <sys_lyr> v1
            3: {"norm_bbox": [0.18, 0.39, 0.60, 0.43]},  # <sys_lyr> v2
        },
    }
    # ProseLayoutHead also detects "con sord." overlapping the <dir> span (containment >= 0.60)
    head_boxes = [
        {"cls": "verbal_directive_comment", "orientation_deg": 0, "bbox": [0.17, 0.235, 0.35, 0.285], "conf": 0.91},
        {"cls": "page_number", "orientation_deg": 0, "bbox": [0.90, 0.02, 0.95, 0.05], "conf": 0.96},
    ]
    regions = emit_ocr_regions(head_boxes, tokens=tokens, ca_xy_stats=ca_xy_stats)

    # Expect: page_number (1) + tempo_prose (1) + deduplicated verbal_directive_comment (1) + 2 lyric_block verses (2) = 5
    assert len(regions) == 5
    dirs = [r for r in regions if r["cls"] == "verbal_directive_comment"]
    assert len(dirs) == 1
    assert dirs[0]["musical_anchor"]["measure"] == 1
    assert dirs[0]["omr_draft"] == "con sord."

    lyrics = [r for r in regions if r["cls"] == "lyric_block"]
    assert len(lyrics) == 2
    verses = sorted(r["musical_anchor"]["verse"] for r in lyrics)
    assert verses == [1, 2]
    v1 = next(r for r in lyrics if r["musical_anchor"]["verse"] == 1)
    assert len(v1["musical_anchor"]["syllables"]) == 3
    assert "omr_draft" not in v1
    assert all("omr_draft" not in s for s in v1["musical_anchor"]["syllables"])
    assert [s["syllable_affix"] for s in v1["musical_anchor"]["syllables"]] == ["begin", "middle", "end"]

    page_nums = [r for r in regions if r["cls"] == "page_number"]
    assert len(page_nums) == 1 and page_nums[0]["is_boilerplate"] is True
    assert all(r["is_dummy_bbox"] is False for r in regions)
    assert dirs[0]["musical_anchor"]["span_index"] == 1
    assert v1["musical_anchor"]["span_index"] == 2


def test_lyric_affix_bekern_control_tokens_and_verse_equals_syntax():
    tokens = [
        "clef-G-2", "time-4-4",
        "quarter", "C", "4",
        "quarter", "D", "4",
        "quarter", "E", "4",
        "quarter", "F", "4",
        "bar",
        "<sys_lyr>", "v=1",
        "@0", "Al", "lyr-beg",
        "@1", "le", "lyr-mid",
        "@2", "lu", "lyr-end",
        "@3", "ja",
        "</text_span>",
        "<sys_lyr>", "v=2",
        "@0", "lyr-beg", "Glo",
        "@1", "lyr-end", "ry",
        "</text_span>",
    ]
    regions = emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=[0.25])
    assert len(regions) == 2

    by_verse = {r["musical_anchor"]["verse"]: r for r in regions}
    assert set(by_verse.keys()) == {1, 2}

    v1 = by_verse[1]
    assert v1["musical_anchor"]["span_index"] == 0
    assert "omr_draft" not in v1
    assert all("omr_draft" not in s for s in v1["musical_anchor"]["syllables"])
    assert [s["syllable_affix"] for s in v1["musical_anchor"]["syllables"]] == ["begin", "middle", "end", "single"]

    v2 = by_verse[2]
    assert v2["musical_anchor"]["span_index"] == 1
    assert "omr_draft" not in v2
    assert all("omr_draft" not in s for s in v2["musical_anchor"]["syllables"])
    assert [s["syllable_affix"] for s in v2["musical_anchor"]["syllables"]] == ["begin", "end"]
    # Verse 2 strip sits below verse 1 strip
    assert v2["bbox"][1] > v1["bbox"][1]


def test_sys_y_norms_fallback_bboxes_and_harm_span_index():
    tokens = [
        "<schema:full>",
        "<sys>",
        "<part_name>", "Soprano", "</text_span>",
        "<tempo>", "Andante", "</text_span>",
        "clef-G-2", "time-4-4",
        "<harm>", "@0", "Cmaj7", "</text_span>",
        "quarter", "C", "4",
        "quarter", "D", "4",
        "bar",
        "<reh>", "A", "</text_span>",
        "<dir>", "@2", "dolce", "</text_span>",
        "quarter", "E", "4",
        "quarter", "F", "4",
        "bar",
        "<sys_lyr>", "v=1", "@0", "Sing", "@1", "to", "@2", "me", "@3", "now", "</text_span>",
        "<sys>",
        "<part_name>", "Sop.", "</text_span>",
        "clef-G-2",
        "quarter", "G", "4",
        "bar",
        "<dir>", "@0", "cresc.", "</text_span>",
    ]

    # 1. Without ca_xy_stats OR sys_y_norms -> dummy bboxes flagged
    dummy_regions = emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=None)
    assert len(dummy_regions) == 8
    assert all(r["is_dummy_bbox"] is True for r in dummy_regions)
    assert sorted(r["musical_anchor"]["span_index"] for r in dummy_regions) == list(range(8))

    # 2. With float center sys_y_norms -> 100% real bboxes, zero dummy flags
    sys_centers = [0.22, 0.68]
    est = estimate_span_bboxes_from_sys_y(tokens, sys_centers)
    assert set(est["spans"].keys()) == set(range(8))

    regions = emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=sys_centers)
    assert len(regions) == 8
    assert all(r["is_dummy_bbox"] is False for r in regions)

    by_span = {r["musical_anchor"]["span_index"]: r for r in regions}

    # Span 0: <part_name> on sys 0 -> left margin [0.0, 0.20] around y=0.22
    pn0 = by_span[0]
    assert pn0["cls"] == "part_label"
    assert pn0["bbox"][0] == pytest.approx(0.0)
    assert pn0["bbox"][2] == pytest.approx(0.20)
    assert pn0["bbox"][1] < 0.22 < pn0["bbox"][3]

    # Span 1: <tempo> at measure 0 of sys 0 -> above sys 0 near left
    tempo0 = by_span[1]
    assert tempo0["cls"] == "tempo_prose"
    assert tempo0["bbox"][3] <= 0.22

    # Span 2: <harm> at @0 of sys 0 -> verbal_directive_comment with tag=<harm>, above sys 0
    harm0 = by_span[2]
    assert harm0["cls"] == "verbal_directive_comment"
    assert harm0["musical_anchor"]["tag"] == "<harm>"
    assert harm0["omr_draft"] == "Cmaj7"
    assert harm0["bbox"][3] <= 0.22

    # Span 3: <reh> at measure 1 of sys 0 -> above sys 0 and strictly to the right of <tempo>
    reh0 = by_span[3]
    assert reh0["cls"] == "section_header"
    assert reh0["bbox"][0] > tempo0["bbox"][0]
    assert reh0["bbox"][3] <= 0.22

    # Span 4: <dir> at @2 of sys 0 -> bi-sided corridor covering BOTH above and below sys 0
    dir0 = by_span[4]
    assert dir0["cls"] == "verbal_directive_comment"
    assert dir0["musical_anchor"]["tag"] == "<dir>"
    assert dir0["bbox"][1] < 0.22 < dir0["bbox"][3]

    # Span 5: <sys_lyr> on sys 0 -> strip [0.05, 0.96] below sys 0 with increasing syllable x_norms
    lyr0 = by_span[5]
    assert lyr0["cls"] == "lyric_block"
    assert lyr0["bbox"][0] == pytest.approx(0.05)
    assert lyr0["bbox"][2] == pytest.approx(0.96)
    assert lyr0["bbox"][1] >= 0.22
    syl_xs = [s["x_norm"] for s in lyr0["musical_anchor"]["syllables"]]
    assert syl_xs == sorted(syl_xs) and syl_xs[0] < syl_xs[-1]

    # Span 6 & 7 on sys 1 (y=0.68) sit well below sys 0 spans
    pn1 = by_span[6]
    dir1 = by_span[7]
    assert pn1["musical_anchor"]["system_index"] == 1
    assert pn1["bbox"][1] > 0.50
    assert dir1["musical_anchor"]["system_index"] == 1
    assert dir1["bbox"][1] < 0.68 < dir1["bbox"][3]

    # 3. Tuple (y0, y1) sys_y_norms + fusion with ProseLayoutHead box
    sys_bands = [(0.16, 0.28), (0.62, 0.74)]
    head_boxes = [
        {"cls": "part_label", "orientation_deg": 0, "bbox": [0.01, 0.17, 0.18, 0.27], "conf": 0.95},
    ]
    fused = emit_ocr_regions(head_boxes, tokens=tokens, ca_xy_stats=None, sys_y_norms=sys_bands)
    assert len(fused) == 8  # head box fused with span 0 <part_name>
    f_pn0 = next(r for r in fused if r["musical_anchor"]["span_index"] == 0)
    assert f_pn0["bbox"] == pytest.approx([0.01, 0.17, 0.18, 0.27])
    assert f_pn0["omr_draft"] == "Soprano"
    assert f_pn0["is_dummy_bbox"] is False


def test_a2_sys_lyr_v_tag_and_lyr_ext_affix():
    """A2 #3 & #6: <sys_lyr:v=2> preserves span_index & verse=2, and lyr-ext is stripped without clobbering lyr-end."""
    tokens = [
        "<schema:full>",
        "<sys>",
        "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<tempo>", "Andante", "</text_span>",
        "<sys_lyr:v=2>", "@0", "lyr-end", "lyr-ext", "love", "@1", "lyr-ext", "ah", "</text_span>",
    ]
    regs = emit_ocr_regions([], tokens=tokens, ca_xy_stats={}, sys_y_norms=[(0.10, 0.25)])
    lyr_regs = [r for r in regs if r["cls"] == "lyric_block"]
    assert len(lyr_regs) == 1
    anchor = lyr_regs[0]["musical_anchor"]
    assert anchor["span_index"] == 1
    assert anchor["verse"] == 2
    syls = anchor["syllables"]
    assert len(syls) == 2
    assert "omr_draft" not in lyr_regs[0]
    assert all("omr_draft" not in s for s in syls)
    assert syls[0]["syllable_affix"] == "end"
    assert syls[1]["syllable_affix"] == "single"

    # Even if a head_box carries stale omr_draft on lyric_block, emit_ocr_regions strips it.
    stale_head = [
        {"cls": "lyric_block", "orientation_deg": 0, "bbox": [0.05, 0.25, 0.96, 0.30], "conf": 0.95, "omr_draft": "stale"}
    ]
    regs_with_head = emit_ocr_regions(stale_head, tokens=tokens, ca_xy_stats={}, sys_y_norms=[(0.10, 0.25)])
    for r in regs_with_head:
        if r["cls"] == "lyric_block":
            assert "omr_draft" not in r


def test_multistaff_voice_piano_lyric_corridor_and_tempo_anchor():
    """Voice+Piano 3-staff system places staff_index=0 lyric_block inside [sys_y0, sys_y1] below staff 0,
    single-staff places generous >=0.045 strip below sys_y1, and <tempo> @0 anchors on the left.
    """
    from ocr_regions import refresh_synthetic_l3_regions

    # 3-staff Voice + Piano RH + Piano LH system (modeled after Lindenbaum sys 2: [0.464, 0.619])
    tokens_3staff = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4",
        "<staff>", "clef-G-2", "quarter", "E", "4",
        "<staff>", "clef-F-4", "quarter", "C", "3",
        "bar",
        "quarter", "D", "4",
        "<staff>", "quarter", "F", "4",
        "<staff>", "quarter", "D", "3",
        "bar",
        "<tempo>", "@0", "Moderato", "</text_span>",
        "<sys_lyr>", "v=1", "@0", "Am", "@3", "Brun", "lyr-beg", "</text_span>",
    ]
    sys_bands = [(0.464, 0.619)]
    regs = emit_ocr_regions([], tokens=tokens_3staff, ca_xy_stats=None, sys_y_norms=sys_bands)

    lyr = next(r for r in regs if r["cls"] == "lyric_block")
    # Must sit INSIDE [0.464, 0.619] directly below Voice (staff 0), covering real lyrics at [0.498, 0.512]
    assert lyr["bbox"][1] >= 0.464
    assert lyr["bbox"][3] <= 0.619
    assert lyr["bbox"][1] <= 0.498 and lyr["bbox"][3] >= 0.512

    # <tempo> @0 emitted after barlines must anchor on the LEFT (not far right x > 0.70!)
    tempo = next(r for r in regs if r["cls"] == "tempo_prose")
    assert tempo["bbox"][0] <= 0.12
    assert tempo["bbox"][2] <= 0.45

    # Single-staff system places lyric_block below sys_y1 with generous height >= 0.045
    tokens_1staff = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "quarter", "D", "4", "bar",
        "<sys_lyr>", "v=1", "@0", "Sing", "@1", "now", "</text_span>",
    ]
    regs_1 = emit_ocr_regions([], tokens=tokens_1staff, ca_xy_stats=None, sys_y_norms=[(0.20, 0.30)])
    lyr_1 = next(r for r in regs_1 if r["cls"] == "lyric_block")
    assert lyr_1["bbox"][1] >= 0.30
    assert (lyr_1["bbox"][3] - lyr_1["bbox"][1]) >= 0.044

    # refresh_synthetic_l3_regions updates old cached synthetic lyric_block & tempo boxes while keeping learned title
    stale = [
        {"cls": "title", "bbox": [0.35, 0.02, 0.65, 0.05], "conf": 0.98, "is_boilerplate": False, "is_dummy_bbox": False},
        dict(tempo, bbox=[0.75, 0.41, 0.98, 0.48]),
        dict(lyr, bbox=[0.05, 0.619, 0.96, 0.657]),
    ]
    refreshed = refresh_synthetic_l3_regions(stale, tokens_3staff, sys_bands)
    assert refreshed[0]["bbox"] == pytest.approx([0.35, 0.02, 0.65, 0.05])
    assert refreshed[1]["bbox"][0] <= 0.12
    assert refreshed[2]["bbox"][1] <= 0.498 and refreshed[2]["bbox"][3] >= 0.512


def test_dir_corridor_bi_sided_covers_above_and_below_clamped():
    """<dir> synthetic corridor must search BOTH above and below the system, clamped to
    neighboring systems and [0, 1] page bounds (fixes 63.7% missed above-staff <dir> spans).
    """
    from ocr_regions import refresh_synthetic_l3_regions

    tokens = [
        "<schema:full>",
        "<sys>",
        "clef-G-2", "quarter", "C", "4", "bar",
        "<dir>", "@0", "dolce", "</text_span>",
        "<sys>",
        "clef-G-2", "quarter", "D", "4", "bar",
        "<dir>", "@0", "espressivo", "</text_span>",
    ]
    # System 0 near top edge, System 1 near bottom edge
    sys_bands = [(0.02, 0.12), (0.86, 0.97)]
    regs = emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=sys_bands)
    dirs = sorted(
        [r for r in regs if r["cls"] == "verbal_directive_comment"],
        key=lambda r: r["musical_anchor"]["system_index"],
    )
    assert len(dirs) == 2

    # System 0: covers above y_top=0.02 (clamped to 0.0) AND below y_bot=0.12
    d0 = dirs[0]["bbox"]
    assert 0.0 <= d0[1] < 0.02
    assert 0.12 < d0[3] <= 0.86

    # System 1: covers above y_top=0.86 AND below y_bot=0.97 (clamped to 1.0)
    d1 = dirs[1]["bbox"]
    assert 0.12 <= d1[1] < 0.86
    assert 0.97 < d1[3] <= 1.0

    # Mid-page closely spaced systems: bi-sided corridor never bleeds into neighboring systems
    tight_bands = [(0.30, 0.38), (0.42, 0.50)]
    regs_tight = emit_ocr_regions([], tokens=tokens, ca_xy_stats=None, sys_y_norms=tight_bands)
    dirs_tight = sorted(
        [r for r in regs_tight if r["cls"] == "verbal_directive_comment"],
        key=lambda r: r["musical_anchor"]["system_index"],
    )
    assert dirs_tight[0]["bbox"][1] < 0.30
    assert 0.38 < dirs_tight[0]["bbox"][3] <= 0.42
    assert 0.38 <= dirs_tight[1]["bbox"][1] < 0.42
    assert dirs_tight[1]["bbox"][3] > 0.50

    # refresh_synthetic_l3_regions upgrades stale below-only <dir> boxes to bi-sided corridors
    stale = [dict(dirs_tight[0], bbox=[0.02, 0.38, 0.28, 0.42])]
    refreshed = refresh_synthetic_l3_regions(stale, tokens, tight_bands)
    assert refreshed[0]["bbox"][1] < 0.30
    assert refreshed[0]["bbox"][3] > 0.38

