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
        "<sys_lyr>", "v1", "@0", "Al-", "@1", "le-", "@2", "lu", "</text_span>",
        "<sys_lyr>", "v2", "@0", "Glo-", "@1", "ri-", "@2", "a", "</text_span>",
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
    assert [s["omr_draft"] for s in v1["musical_anchor"]["syllables"]] == ["Al-", "le-", "lu"]
    assert [s["syllable_affix"] for s in v1["musical_anchor"]["syllables"]] == ["begin", "middle", "end"]

    page_nums = [r for r in regions if r["cls"] == "page_number"]
    assert len(page_nums) == 1 and page_nums[0]["is_boilerplate"] is True
