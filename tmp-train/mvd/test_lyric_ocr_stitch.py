"""CPU unit tests for ``lyric_ocr_stitch.py`` (including real RapidOCR PP-OCRv5)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

# Ensure tmp-train/mvd is importable regardless of pytest working directory
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from lyric_ocr_stitch import (  # noqa: E402
    CompactedLyricStrip,
    LyricIsland,
    RecoveredSyllable,
    StitchedSyllableSlot,
    StitchedWordGroup,
    _char_advance_weight,
    recognize_lyric_corridor,
    segment_lyric_strip,
    slice_verse_strips,
    split_ocr_chars_by_x,
    split_ocr_text_to_syllables,
    stitch_compacted_lyric_strip,
)


# ---------------------------------------------------------------------------
# Synthetic Sheet-Music Lyric Strip Renderer (PIL, Pure CPU)
# ---------------------------------------------------------------------------


def _load_latin_font(size: int = 32) -> ImageFont.FreeTypeFont:
    """Load a TrueType font with full European Latin diacritic support."""
    candidates = [
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSerif.ttf",
        "DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _render_lyric_line(
    tokens: List[Tuple[str, str]],
    *,
    width: int = 1200,
    height: int = 72,
    font_size: int = 32,
    bg_rgb: Tuple[int, int, int] = (248, 245, 238),
    ink_rgb: Tuple[int, int, int] = (20, 20, 22),
    x_start: int = 40,
    musical_gap_px: int = 95,
    word_extra_gap_px: int = 25,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Render widely spaced sheet-music lyric tokens onto a synthetic score strip.

    ``tokens`` is a list of ``(kind, text)`` where ``kind`` is one of:
      - ``"syl"``: syllable text
      - ``"hyphen"``: draw a mid-line ``-`` centered in the musical gap
      - ``"melisma"``: draw a baseline ``___`` underscore after the preceding syllable
      - ``"space"``: word boundary gap (no hyphen)

    Returns ``(strip_rgb, expected_syllables)`` where each entry in
    ``expected_syllables`` records ``text`` and exact ``x_center_norm``.
    """
    font = _load_latin_font(font_size)
    # Compute reference baseline metrics from standard ascender/descender sample
    tmp = Image.new("RGB", (200, 100), bg_rgb)
    tmp_draw = ImageDraw.Draw(tmp)
    ascent, descent = font.getmetrics()
    baseline_y = max(ascent + 12, int(height * 0.68))

    # First pass: compute layout positions so we can auto-expand width if needed
    placements: List[Tuple[str, str, int, int]] = []
    cur_x = x_start
    for kind, txt in tokens:
        if kind == "syl":
            bbox = tmp_draw.textbbox((0, 0), txt, font=font, anchor="ls")
            tw = max(1, bbox[2] - bbox[0])
            placements.append(("syl", txt, cur_x, cur_x + tw))
            cur_x += tw
        elif kind == "hyphen":
            gap_x0 = cur_x
            gap_x1 = cur_x + musical_gap_px
            placements.append(("hyphen", "-", gap_x0, gap_x1))
            cur_x = gap_x1
        elif kind == "melisma":
            mel_x0 = cur_x + 12
            mel_x1 = mel_x0 + max(55, int(2.2 * font_size))
            placements.append(("melisma", "___", mel_x0, mel_x1))
            cur_x = mel_x1 + 20
        elif kind == "space":
            cur_x += musical_gap_px + word_extra_gap_px

    final_w = max(width, cur_x + x_start)
    img = Image.new("RGB", (final_w, height), bg_rgb)
    draw = ImageDraw.Draw(img)

    expected: List[Dict[str, float]] = []
    for kind, txt, x0, x1 in placements:
        if kind == "syl":
            bbox = draw.textbbox((x0, baseline_y), txt, font=font, anchor="ls")
            draw.text((x0, baseline_y), txt, fill=ink_rgb, font=font, anchor="ls")
            # Measure actual drawn ink bbox for exact expected x_center_norm
            expected.append(
                {
                    "text": txt,
                    "x0": float(bbox[0]),
                    "x1": float(bbox[2]),
                    "x_center_norm": float(0.5 * (bbox[0] + bbox[2]) / float(final_w)),
                }
            )
        elif kind == "hyphen":
            mid_x = (x0 + x1) // 2
            hy_w = max(10, int(0.35 * font_size))
            hy_h = max(3, int(0.09 * font_size))
            hy_y = baseline_y - int(0.30 * ascent)
            draw.rectangle(
                [mid_x - hy_w // 2, hy_y - hy_h // 2, mid_x + hy_w // 2, hy_y + hy_h // 2],
                fill=ink_rgb,
            )
        elif kind == "melisma":
            mel_h = max(2, int(0.08 * font_size))
            mel_y = baseline_y + 2
            draw.rectangle([x0, mel_y, x1, mel_y + mel_h], fill=ink_rgb)

    return np.asarray(img, dtype=np.uint8), expected


# ---------------------------------------------------------------------------
# Test 1: Verse Slicing (with Tall Vertical Stem Artifact)
# ---------------------------------------------------------------------------


def test_slice_verse_strips_splits_two_verses_ignoring_vertical_stem() -> None:
    """slice_verse_strips cleanly splits 2 stacked verses even with a vertical stem crossing both."""
    v1_rgb, _ = _render_lyric_line(
        [("syl", "Hal"), ("hyphen", "-"), ("syl", "le"), ("space", ""), ("syl", "praise")],
        width=900,
        height=64,
        font_size=30,
    )
    v2_rgb, _ = _render_lyric_line(
        [("syl", "Blüm"), ("hyphen", "-"), ("syl", "lein"), ("space", ""), ("syl", "blüht")],
        width=900,
        height=64,
        font_size=30,
    )
    spacer = np.full((26, 900, 3), (248, 245, 238), dtype=np.uint8)
    corridor = np.concatenate([v1_rgb, spacer, v2_rgb], axis=0)

    # Draw a thin tall vertical barline/stem spanning 92% of the corridor height
    h, _ = corridor.shape[:2]
    stem_y0 = int(0.04 * h)
    stem_y1 = int(0.96 * h)
    corridor[stem_y0:stem_y1, 450:453, :] = (20, 20, 22)

    verses = slice_verse_strips(corridor, max_verses=4)
    assert len(verses) == 2, f"Expected 2 verse strips, got {len(verses)}"

    (strip1, (y0_1, y1_1)), (strip2, (y0_2, y1_2)) = verses
    assert 0.0 <= y0_1 < y1_1 <= y0_2 < y1_2 <= 1.0
    assert strip1.shape[1] == 900
    assert strip2.shape[1] == 900
    # Verse 1 sits in upper half, Verse 2 in lower half
    assert y1_1 < 0.55
    assert y0_2 > 0.45

    # Single-verse input returns 1 trimmed strip cleanly
    single = slice_verse_strips(v1_rgb, max_verses=4)
    assert len(single) == 1
    assert single[0][0].shape[0] > 15


# ---------------------------------------------------------------------------
# Test 2: Segmentation (Diacritics, Hyphens, Melismas, Exact x_center_norm)
# ---------------------------------------------------------------------------


def test_segment_lyric_strip_preserves_diacritics_and_detects_hyphens_melisma() -> None:
    """segment_lyric_strip keeps ä/ö/ü/é dots attached, detects - and ___, and records x_center_norm."""
    strip_rgb, expected = _render_lyric_line(
        [
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein"),
            ("space", ""),
            ("syl", "schön"),
            ("hyphen", "-"),
            ("syl", "stä"),
            ("hyphen", "-"),
            ("syl", "té"),
            ("melisma", "___"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1300,
        height=76,
        font_size=32,
        musical_gap_px=85,
    )

    islands = segment_lyric_strip(strip_rgb)
    assert len(islands) == len(expected) == 6, f"Expected 6 syllables, got {len(islands)}: {islands}"
    assert all(isl.kind == "syllable" for isl in islands)

    # Check hyphen flags: Blüm-, lein, schön-, stä-, té (melisma), blüht
    assert [isl.is_hyphen_after for isl in islands] == [True, False, True, True, False, False]
    assert [isl.has_melisma_after for isl in islands] == [False, False, False, False, True, False]

    # Check exact x_center_norm accuracy (within 0.005 of rendered bbox center)
    for isl, exp in zip(islands, expected):
        assert abs(isl.x_center_norm - exp["x_center_norm"]) < 0.005, (
            f"x_center_norm mismatch for {exp['text']}: got {isl.x_center_norm:.4f}, "
            f"expected {exp['x_center_norm']:.4f}"
        )

    # Verify diacritic dots are vertically included in the syllable bounding boxes
    # ("Blüm", "schön", "stä", "té", "blüht" should include upper diacritic ink)
    for idx in (0, 2, 3, 4, 5):
        isl = islands[idx]
        crop = strip_rgb[isl.y0 : isl.y1, isl.x0 : isl.x1, :]
        # Top quarter of crop must contain dark diacritic/ascender pixels
        top_band = crop[: max(4, crop.shape[0] // 3), :, :]
        assert int(top_band.min()) < 140, f"Diacritic/ascender clipped on syllable {idx}"


# ---------------------------------------------------------------------------
# Test 3: Stitching & Proportional Splitting Round-Trip
# ---------------------------------------------------------------------------


def test_stitch_and_split_round_trip_hallelujah_and_blumlein() -> None:
    """stitch_compacted_lyric_strip + split_ocr_text_to_syllables round-trips cleanly."""
    # Case 1: "Hal - le - lu - jah ___   praise"
    strip1, exp1 = _render_lyric_line(
        [
            ("syl", "Hal"),
            ("hyphen", "-"),
            ("syl", "le"),
            ("hyphen", "-"),
            ("syl", "lu"),
            ("hyphen", "-"),
            ("syl", "jah"),
            ("melisma", "___"),
            ("space", ""),
            ("syl", "praise"),
        ],
        width=1200,
        height=74,
        font_size=32,
        musical_gap_px=100,
    )
    islands1 = segment_lyric_strip(strip1)
    assert len(islands1) == 5
    comp1 = stitch_compacted_lyric_strip(strip1, islands1, strip_hyphens=True)

    assert isinstance(comp1, CompactedLyricStrip)
    assert comp1.total_syllables == 5
    assert len(comp1.word_groups) == 2
    assert len(comp1.word_groups[0].slots) == 4
    assert len(comp1.word_groups[1].slots) == 1
    assert [s.affix for s in comp1.word_groups[0].slots] == ["begin", "middle", "middle", "end"]
    assert comp1.word_groups[0].slots[3].has_melisma is True
    assert comp1.word_groups[1].slots[0].affix == "single"
    # Compacted strip must be dramatically narrower than the widely spaced musical strip
    assert comp1.image_rgb.shape[1] < strip1.shape[1] * 0.45

    rec1 = split_ocr_text_to_syllables("Hallelujah praise", comp1.word_groups)
    assert rec1 is not None
    assert [r.text for r in rec1] == ["Hal", "le", "lu", "jah", "praise"]
    assert [r.affix for r in rec1] == ["begin", "middle", "middle", "end", "single"]
    assert [r.has_melisma for r in rec1] == [False, False, False, True, False]
    for r, e in zip(rec1, exp1):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # Case 2: "Blüm - lein   blüht"
    strip2, exp2 = _render_lyric_line(
        [
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1000,
        height=74,
        font_size=32,
        musical_gap_px=100,
    )
    islands2 = segment_lyric_strip(strip2)
    assert len(islands2) == 3
    comp2 = stitch_compacted_lyric_strip(strip2, islands2, strip_hyphens=True)
    assert len(comp2.word_groups) == 2

    rec2 = split_ocr_text_to_syllables("Blümlein blüht", comp2.word_groups)
    assert rec2 is not None
    assert [r.text for r in rec2] == ["Blüm", "lein", "blüht"]
    assert [r.affix for r in rec2] == ["begin", "end", "single"]
    for r, e in zip(rec2, exp2):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # Case 3: strip_hyphens=False with OCR emitting hyphens still splits cleanly
    comp2_hy = stitch_compacted_lyric_strip(strip2, islands2, strip_hyphens=False)
    assert comp2_hy.image_rgb.shape[1] > comp2.image_rgb.shape[1]
    rec2_hy = split_ocr_text_to_syllables("Blüm-lein blüht", comp2_hy.word_groups)
    assert rec2_hy is not None
    assert [r.text for r in rec2_hy] == ["Blüm", "lein", "blüht"]

    # Case 4: 1-to-1 syllable fallback when OCR outputs space-separated syllables
    rec1_sep = split_ocr_text_to_syllables("Hal le lu jah praise", comp1.word_groups)
    assert rec1_sep is not None
    assert [r.text for r in rec1_sep] == ["Hal", "le", "lu", "jah", "praise"]
    assert [r.affix for r in rec1_sep] == ["begin", "middle", "middle", "end", "single"]

    # Case 5: Ambiguous word-count mismatch returns None safely
    assert split_ocr_text_to_syllables("OnlyOneWord", comp1.word_groups) is None
    assert split_ocr_text_to_syllables("One Two Three", comp1.word_groups) is None


# ---------------------------------------------------------------------------
# Test 4: REAL RapidOCRBackend PP-OCRv5 End-to-End Test on CPU
# ---------------------------------------------------------------------------


def test_real_rapidocr_end_to_end_cpu() -> None:
    """End-to-end CPU test with real RapidOCRBackend PP-OCRv5 Latin ONNX."""
    from ocr_bridge import RapidOCRBackend

    backend = RapidOCRBackend(lang="LATIN", ocr_version="PPOCRV5", model_type="MOBILE", use_det=False)

    # 1) Widely spaced "Hal - le - lu - jah ___   praise" (95-115 px musical gaps)
    strip_en, exp_en = _render_lyric_line(
        [
            ("syl", "Hal"),
            ("hyphen", "-"),
            ("syl", "le"),
            ("hyphen", "-"),
            ("syl", "lu"),
            ("hyphen", "-"),
            ("syl", "jah"),
            ("melisma", "___"),
            ("space", ""),
            ("syl", "praise"),
        ],
        width=1250,
        height=76,
        font_size=34,
        musical_gap_px=105,
    )
    verses_en, stats_en = recognize_lyric_corridor(
        strip_en,
        backend.recognize_crop,
        strip_hyphens=True,
        conf_thresh=0.65,
    )
    assert stats_en["num_verses"] == 1
    assert stats_en["verses_recovered"] == 1, f"RapidOCR failed on EN strip: {stats_en}"
    assert len(verses_en) == 1
    rec_en = verses_en[0]
    assert [r.text for r in rec_en] == ["Hal", "le", "lu", "jah", "praise"], (
        f"Unexpected EN syllables: {rec_en}, stats={stats_en}"
    )
    assert [r.affix for r in rec_en] == ["begin", "middle", "middle", "end", "single"]
    assert [r.has_melisma for r in rec_en] == [False, False, False, True, False]
    for r, e in zip(rec_en, exp_en):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # 2) Widely spaced German UTF-8 "Blüm - lein   blüht"
    strip_de, exp_de = _render_lyric_line(
        [
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1050,
        height=76,
        font_size=34,
        musical_gap_px=105,
    )
    verses_de, stats_de = recognize_lyric_corridor(
        strip_de,
        backend.recognize_crop,
        strip_hyphens=True,
        conf_thresh=0.65,
    )
    assert stats_de["num_verses"] == 1
    assert stats_de["verses_recovered"] == 1, f"RapidOCR failed on DE strip: {stats_de}"
    assert len(verses_de) == 1
    rec_de = verses_de[0]
    assert [r.text for r in rec_de] == ["Blüm", "lein", "blüht"], (
        f"Unexpected DE syllables: {rec_de}, stats={stats_de}"
    )
    assert [r.affix for r in rec_de] == ["begin", "end", "single"]
    assert [r.has_melisma for r in rec_de] == [False, False, False]
    for r, e in zip(rec_de, exp_de):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # 3) Stacked 2-verse corridor (EN verse 1 + DE verse 2) with vertical stem artifact
    pad_w = max(strip_en.shape[1], strip_de.shape[1])

    def _pad_right(arr: np.ndarray, target_w: int) -> np.ndarray:
        if arr.shape[1] >= target_w:
            return arr
        bg = arr[0, 0]
        extra = np.broadcast_to(bg, (arr.shape[0], target_w - arr.shape[1], 3)).copy()
        return np.concatenate([arr, extra], axis=1)

    v1 = _pad_right(strip_en, pad_w)
    v2 = _pad_right(strip_de, pad_w)
    gap = np.broadcast_to(v1[0, 0], (28, pad_w, 3)).copy()
    corridor_2v = np.concatenate([v1, gap, v2], axis=0)
    ch = corridor_2v.shape[0]
    corridor_2v[int(0.05 * ch) : int(0.95 * ch), 600:603, :] = (20, 20, 22)

    verses_2v, stats_2v = recognize_lyric_corridor(
        corridor_2v,
        backend.recognize_crop,
        strip_hyphens=True,
        conf_thresh=0.65,
    )
    assert stats_2v["num_verses"] == 2
    assert stats_2v["verses_recovered"] == 2, f"RapidOCR 2-verse failed: {stats_2v}"
    assert [r.text for r in verses_2v[0]] == ["Hal", "le", "lu", "jah", "praise"]
    assert [r.text for r in verses_2v[1]] == ["Blüm", "lein", "blüht"]


# ---------------------------------------------------------------------------
# Test 5: Proportional Glyph-Advance Weighting ("iiii-wwww", "mil-lion", "wil-low")
# ---------------------------------------------------------------------------


def test_advance_weighted_splitting_extreme_width_ratios() -> None:
    """Advance-weighted splitting handles extreme narrow-vs-wide syllables where naive equal-width fails."""
    # Sanity check _char_advance_weight tiers
    assert _char_advance_weight("i") < _char_advance_weight("t") < _char_advance_weight("a")
    assert _char_advance_weight("a") < _char_advance_weight("A") < _char_advance_weight("w")
    assert _char_advance_weight("w") < _char_advance_weight("中")
    assert _char_advance_weight("í") == _char_advance_weight("i")

    # 1) Extreme synthetic case: "iiii-wwww" (~24% / 76% pixel width ratio)
    #    Naive equal-width slicing: round(8 * 0.24) = 2 -> "ii" | "iiwwww" (WRONG!)
    #    Advance-weighted slicing: 4*0.42 / (4*0.42 + 4*1.48) = 22.1% -> "iiii" | "wwww" (EXACT!)
    slots_iw = [
        StitchedSyllableSlot(0.20, 10, 34, 10, 34, pixel_width=24, affix="begin", has_melisma=False),
        StitchedSyllableSlot(0.75, 130, 206, 36, 112, pixel_width=76, affix="end", has_melisma=False),
    ]
    wg_iw = [StitchedWordGroup(word_index=0, slots=slots_iw, dst_x0=10, dst_x1=112)]
    rec_iw = split_ocr_text_to_syllables("iiiiwwww", wg_iw)
    assert rec_iw is not None
    assert [r.text for r in rec_iw] == ["iiii", "wwww"]
    assert [r.affix for r in rec_iw] == ["begin", "end"]

    # 2) Real rendered "iiii - wwww", "mil - lion", "wil - low" round-trips
    for syl_a, syl_b in [("iiii", "wwww"), ("mil", "lion"), ("wil", "low")]:
        strip, _ = _render_lyric_line(
            [("syl", syl_a), ("hyphen", "-"), ("syl", syl_b)],
            width=900,
            height=72,
            font_size=34,
            musical_gap_px=100,
        )
        islands = segment_lyric_strip(strip)
        assert len(islands) == 2, f"Expected 2 syllables for {syl_a}-{syl_b}, got {islands}"
        comp = stitch_compacted_lyric_strip(strip, islands, strip_hyphens=True)
        rec = split_ocr_text_to_syllables(syl_a + syl_b, comp.word_groups)
        assert rec is not None
        assert [r.text for r in rec] == [syl_a, syl_b], (
            f"Advance-weighted split failed for {syl_a}-{syl_b}: got {[r.text for r in rec]}"
        )


# ---------------------------------------------------------------------------
# Test 6: Exact CTC / Char-Box X-Position Splitter (split_ocr_chars_by_x)
# ---------------------------------------------------------------------------


def test_split_ocr_chars_by_x_exact_ctc_alignment() -> None:
    """split_ocr_chars_by_x maps (char, x_px) directly into stitched [dst_x0, dst_x1] slots."""
    # Construct two word groups: "iiii-wwww" (slots [10..34], [36..112]) + "go" (slot [130..162])
    slot_0 = StitchedSyllableSlot(0.15, 10, 34, 10, 34, pixel_width=24, affix="begin", has_melisma=False)
    slot_1 = StitchedSyllableSlot(0.50, 120, 196, 36, 112, pixel_width=76, affix="end", has_melisma=True)
    slot_2 = StitchedSyllableSlot(0.85, 300, 332, 130, 162, pixel_width=32, affix="single", has_melisma=False)
    word_groups = [
        StitchedWordGroup(word_index=0, slots=[slot_0, slot_1], dst_x0=10, dst_x1=112),
        StitchedWordGroup(word_index=1, slots=[slot_2], dst_x0=130, dst_x1=162),
    ]

    # Simulated CTC argmax peaks: exact char x-positions + a space in the word gap + stray hyphen in intra-gap
    chars_with_x = [
        ("i", 13.0),
        ("i", 19.0),
        ("i", 25.0),
        ("i", 31.0),
        ("-", 35.0),  # stray hyphen sitting in the kerning gap [34..36] -> ignored
        ("w", 46.0),
        ("w", 64.0),
        ("w", 82.0),
        ("w", 100.0),
        (" ", 121.0),  # space in word gap -> ignored
        ("g", 138.0),
        ("o", 154.0),
    ]
    rec = split_ocr_chars_by_x(chars_with_x, word_groups)
    assert [r.text for r in rec] == ["iiii", "wwww", "go"]
    assert [r.affix for r in rec] == ["begin", "end", "single"]
    assert [r.x_center_norm for r in rec] == [0.15, 0.50, 0.85]
    assert [r.has_melisma for r in rec] == [False, True, False]


# ---------------------------------------------------------------------------
# Test 7: Tiled Valley Verse Slicing (Tilted + Touching Descenders/Ascenders)
# ---------------------------------------------------------------------------


def test_slice_verse_strips_tilted_and_touching_two_verses() -> None:
    """3-tile valley slicing splits both touching-descender and ~2.5 deg tilted 2-verse corridors."""
    v1_rgb, _ = _render_lyric_line(
        [("syl", "Hal"), ("hyphen", "-"), ("syl", "le"), ("space", ""), ("syl", "praise")],
        width=900,
        height=56,
        font_size=28,
    )
    v2_rgb, _ = _render_lyric_line(
        [("syl", "Blüm"), ("hyphen", "-"), ("syl", "lein"), ("space", ""), ("syl", "blüht")],
        width=900,
        height=56,
        font_size=28,
    )
    bg = (248, 245, 238)

    # Case A: Touching descender/ascender bridge (no zero row anywhere in global projection)
    v1_tight = v1_rgb[8:48, :, :]
    v2_tight = v2_rgb[8:48, :, :]
    spacer_touch = np.full((6, 900, 3), bg, dtype=np.uint8)
    corridor_touch = np.concatenate([v1_tight, spacer_touch, v2_tight], axis=0)
    # Paint 2 narrow descender/ascender bridges connecting actual letters of verse 1 and verse 2
    corridor_touch[26:62, 60:62, :] = (20, 20, 22)
    corridor_touch[26:62, 375:377, :] = (20, 20, 22)

    verses_touch = slice_verse_strips(corridor_touch, max_verses=4)
    assert len(verses_touch) == 2, f"Expected 2 verses on touching corridor, got {len(verses_touch)}"
    assert len(segment_lyric_strip(verses_touch[0][0])) == 3
    assert len(segment_lyric_strip(verses_touch[1][0])) == 3

    # Case B: Tilted ~2.5 deg 2-verse corridor (global row_proj smears both verses together)
    spacer_tilt = np.full((18, 900, 3), bg, dtype=np.uint8)
    flat_2v = np.concatenate([v1_rgb, spacer_tilt, v2_rgb], axis=0)
    pad_top_bot = np.full((32, 900, 3), bg, dtype=np.uint8)
    padded = np.concatenate([pad_top_bot, flat_2v, pad_top_bot], axis=0)
    pil_tilted = Image.fromarray(padded).rotate(
        2.5, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg
    )
    tilted_rgb = np.asarray(pil_tilted, dtype=np.uint8)

    verses_tilt = slice_verse_strips(tilted_rgb, max_verses=4)
    assert len(verses_tilt) == 2, f"Expected 2 verses on tilted corridor, got {len(verses_tilt)}"
    (s1, (y0_1, y1_1)), (s2, (y0_2, y1_2)) = verses_tilt
    assert 0.0 <= y0_1 < y1_1 <= y0_2 + 0.05 < y1_2 <= 1.0
    assert len(segment_lyric_strip(s1)) == 3
    assert len(segment_lyric_strip(s2)) == 3


# ---------------------------------------------------------------------------
# Test 8: Strict Hyphen Guard ('=' vs '-'), Top-Edge Slur Drop, Trailing Punct
# ---------------------------------------------------------------------------


def test_segment_rejects_equals_as_hyphen_drops_top_artifact_and_keeps_punct() -> None:
    """'=' is rejected as a hyphen, flat top-edge slur fragments are dropped, and ',' stays attached."""
    strip_rgb, _ = _render_lyric_line(
        [
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein,"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1050,
        height=76,
        font_size=32,
        musical_gap_px=100,
    )
    # Paint a flat top-edge slur/staff fragment near top of strip (yc_rel < 0.22, gw >= 2 * gh)
    strip_rgb = strip_rgb.copy()
    strip_rgb[4:7, 680:720, :] = (20, 20, 22)

    islands = segment_lyric_strip(strip_rgb)
    assert len(islands) == 3, f"Expected 3 syllables (top artifact dropped, comma kept), got {islands}"
    assert [isl.is_hyphen_after for isl in islands] == [True, False, False]

    # Now build a strip with an isolated '=' between two words (2 vertical ink runs -> NOT a hyphen)
    strip_eq, exp_eq = _render_lyric_line(
        [("syl", "Hal"), ("space", ""), ("syl", "praise")],
        width=900,
        height=76,
        font_size=32,
        musical_gap_px=95,
    )
    strip_eq = strip_eq.copy()
    mid_x = int(0.5 * (exp_eq[0]["x1"] + exp_eq[1]["x0"]))
    # Two stacked 12x3 horizontal bars separated by a 4px vertical gap ('=')
    strip_eq[36:39, mid_x - 6 : mid_x + 6, :] = (20, 20, 22)
    strip_eq[43:46, mid_x - 6 : mid_x + 6, :] = (20, 20, 22)

    islands_eq = segment_lyric_strip(strip_eq)
    assert all(not isl.is_hyphen_after for isl in islands_eq), (
        f"'=' must NEVER be classified as a hyphen: {islands_eq}"
    )


# ---------------------------------------------------------------------------
# Test 9: Leading Verse-Number Stripping ("1.", "2.")
# ---------------------------------------------------------------------------


def test_leading_verse_number_stripping() -> None:
    """Leading '1.' / '2.' verse numbers never become syllable #0 or shift alignment."""
    strip_v1, exp_v1 = _render_lyric_line(
        [
            ("syl", "1."),
            ("space", ""),
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1100,
        height=76,
        font_size=32,
        musical_gap_px=95,
    )
    islands = segment_lyric_strip(strip_v1)
    assert len(islands) == 4  # "1.", "Blüm-", "lein", "blüht"
    comp = stitch_compacted_lyric_strip(strip_v1, islands, strip_hyphens=True)

    # Case A: text-splitting path with isolated leftmost "1."
    rec = split_ocr_text_to_syllables("1. Blümlein blüht", comp.word_groups)
    assert rec is not None
    assert [r.text for r in rec] == ["Blüm", "lein", "blüht"]
    assert [r.affix for r in rec] == ["begin", "end", "single"]
    for r, e in zip(rec, exp_v1[1:]):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # Case B: OCR prefix attached to first word without separate "1." island
    rec_pref = split_ocr_text_to_syllables("2. Blümlein blüht", comp.word_groups[1:])
    assert rec_pref is not None
    assert [r.text for r in rec_pref] == ["Blüm", "lein", "blüht"]

    rec_glued = split_ocr_text_to_syllables("1.Blümlein blüht", comp.word_groups[1:])
    assert rec_glued is not None
    assert [r.text for r in rec_glued] == ["Blüm", "lein", "blüht"]

    # Case C: CTC char-x path with "1." in slot 0
    slots = [s for g in comp.word_groups for s in g.slots]
    chars_x: List[Tuple[str, float]] = []
    for text_i, slot in zip(["1.", "Blüm", "lein", "blüht"], slots):
        xs = np.linspace(slot.dst_x0 + 2, slot.dst_x1 - 2, len(text_i))
        for ch, x in zip(text_i, xs):
            chars_x.append((ch, float(x)))
    rec_x = split_ocr_chars_by_x(chars_x, comp.word_groups)
    assert [r.text for r in rec_x] == ["Blüm", "lein", "blüht"]
    assert abs(rec_x[0].x_center_norm - exp_v1[1]["x_center_norm"]) < 0.005


# ---------------------------------------------------------------------------
# Test 10: Multilingual Rules (FR/IT Apostrophes, Elision Slur ‿, CJK)
# ---------------------------------------------------------------------------


def test_multilingual_apostrophe_elision_and_cjk() -> None:
    """FR/IT apostrophes stay internal, ‿ elision never splits, and CJK splits 1 cluster = 1 syllable."""
    # 1) FR/IT apostrophes: "l'a-mor" -> ["l'a", "mor"], "d'un" -> ["d'un"]
    wg_fr = [
        StitchedWordGroup(
            word_index=0,
            slots=[
                StitchedSyllableSlot(0.20, 10, 42, 10, 42, pixel_width=32, affix="begin", has_melisma=False),
                StitchedSyllableSlot(0.50, 110, 166, 44, 100, pixel_width=56, affix="end", has_melisma=False),
            ],
            dst_x0=10,
            dst_x1=100,
        ),
        StitchedWordGroup(
            word_index=1,
            slots=[
                StitchedSyllableSlot(0.80, 260, 320, 120, 180, pixel_width=60, affix="single", has_melisma=False),
            ],
            dst_x0=120,
            dst_x1=180,
        ),
    ]
    for ocr_variant in ("l'a-mor d'un", "l'amor d'un", "l' amor d' un"):
        rec_fr = split_ocr_text_to_syllables(ocr_variant, wg_fr)
        assert rec_fr is not None, f"Failed on FR/IT variant: {ocr_variant}"
        assert [r.text for r in rec_fr] == ["l'a", "mor", "d'un"]
        assert [r.affix for r in rec_fr] == ["begin", "end", "single"]

    # 2) Elision slur ‿ (U+203F): "e‿in" stays on 1 syllable slot; "e‿in-no" never splits across ‿
    wg_elision_1 = [
        StitchedWordGroup(
            word_index=0,
            slots=[
                StitchedSyllableSlot(0.50, 10, 70, 10, 70, pixel_width=60, affix="single", has_melisma=False),
            ],
            dst_x0=10,
            dst_x1=70,
        )
    ]
    for variant in ("e‿in", "e ‿ in"):
        rec_el = split_ocr_text_to_syllables(variant, wg_elision_1)
        assert rec_el is not None
        assert [r.text for r in rec_el] == ["e‿in"]

    wg_elision_2 = [
        StitchedWordGroup(
            word_index=0,
            slots=[
                StitchedSyllableSlot(0.25, 10, 56, 10, 56, pixel_width=46, affix="begin", has_melisma=False),
                StitchedSyllableSlot(0.75, 120, 154, 58, 92, pixel_width=34, affix="end", has_melisma=False),
            ],
            dst_x0=10,
            dst_x1=92,
        )
    ]
    rec_el2 = split_ocr_text_to_syllables("e‿inno", wg_elision_2)
    assert rec_el2 is not None
    assert [r.text for r in rec_el2] == ["e‿in", "no"]

    # 3) CJK: 1 grapheme cluster (fusing small kana ゃゅょっー) = 1 syllable, hyphen-chaining disabled
    wg_cjk = [
        StitchedWordGroup(
            word_index=0,
            slots=[
                StitchedSyllableSlot(0.20, 10, 42, 10, 42, pixel_width=32, affix="begin", has_melisma=False),
                StitchedSyllableSlot(0.50, 100, 132, 44, 76, pixel_width=32, affix="middle", has_melisma=False),
                StitchedSyllableSlot(0.80, 190, 222, 78, 110, pixel_width=32, affix="end", has_melisma=False),
            ],
            dst_x0=10,
            dst_x1=110,
        )
    ]
    rec_kana = split_ocr_text_to_syllables("きゃーくら", wg_cjk)
    assert rec_kana is not None
    assert [r.text for r in rec_kana] == ["きゃー", "く", "ら"]
    assert [r.affix for r in rec_kana] == ["single", "single", "single"]

    wg_han = [
        StitchedWordGroup(
            word_index=0,
            slots=[
                StitchedSyllableSlot(0.15, 10, 40, 10, 40, pixel_width=30, affix="single", has_melisma=False),
                StitchedSyllableSlot(0.40, 80, 110, 50, 80, pixel_width=30, affix="single", has_melisma=False),
                StitchedSyllableSlot(0.65, 150, 180, 90, 120, pixel_width=30, affix="single", has_melisma=False),
                StitchedSyllableSlot(0.90, 220, 250, 130, 160, pixel_width=30, affix="single", has_melisma=False),
            ],
            dst_x0=10,
            dst_x1=160,
        )
    ]
    rec_han = split_ocr_text_to_syllables("春夏秋冬", wg_han)
    assert rec_han is not None
    assert [r.text for r in rec_han] == ["春", "夏", "秋", "冬"]
    assert [r.affix for r in rec_han] == ["single", "single", "single", "single"]


# ---------------------------------------------------------------------------
# Test 11: Digraph-Safe Maximal Onset Tie-Breaker ("Blüm-lein", "schö-ne", "ma-chen")
# ---------------------------------------------------------------------------


def test_digraph_safe_maximal_onset_tie_breaker() -> None:
    """Soft tie-breaker protects indivisible digraphs and prefers clean V|CV & VC|CV cuts."""

    def _two_slot_wg(w0: int, w1: int) -> List[StitchedWordGroup]:
        return [
            StitchedWordGroup(
                word_index=0,
                slots=[
                    StitchedSyllableSlot(0.25, 10, 10 + w0, 10, 10 + w0, pixel_width=w0, affix="begin", has_melisma=False),
                    StitchedSyllableSlot(0.75, 120, 120 + w1, 12 + w0, 12 + w0 + w1, pixel_width=w1, affix="end", has_melisma=False),
                ],
                dst_x0=10,
                dst_x1=12 + w0 + w1,
            )
        ]

    # Slightly perturbed slot widths that would naively split "Blü|mlein" -> VC|CV picks "Blüm|lein"
    rec_bl = split_ocr_text_to_syllables("Blümlein", _two_slot_wg(48, 52))
    assert rec_bl is not None
    assert [r.text for r in rec_bl] == ["Blüm", "lein"]

    # Slightly perturbed slot widths that would naively split "sch|öne" -> vowelless + V|CV picks "schö|ne"
    rec_sc = split_ocr_text_to_syllables("schöne", _two_slot_wg(56, 44))
    assert rec_sc is not None
    assert [r.text for r in rec_sc] == ["schö", "ne"]

    # Slightly perturbed slot widths that would naively split "mac|hen" -> digraph 'ch' protection picks "ma|chen"
    rec_ma = split_ocr_text_to_syllables("machen", _two_slot_wg(46, 54))
    assert rec_ma is not None
    assert [r.text for r in rec_ma] == ["ma", "chen"]

    # Slightly perturbed slot widths that would naively split "was|chen" -> trigraph 'sch' protection picks "wa|schen"
    rec_wa = split_ocr_text_to_syllables("waschen", _two_slot_wg(42, 58))
    assert rec_wa is not None
    assert [r.text for r in rec_wa] == ["wa", "schen"]


# ---------------------------------------------------------------------------
# Test 12: Direct CTC Frame-X Hook (recognize_char_x_fn) in recognize_lyric_corridor
# ---------------------------------------------------------------------------


def test_recognize_lyric_corridor_char_x_hook_and_fallback() -> None:
    """recognize_char_x_fn uses CTC x-coords first and falls back to text splitting when empty."""
    strip_rgb, exp = _render_lyric_line(
        [
            ("syl", "Blüm"),
            ("hyphen", "-"),
            ("syl", "lein"),
            ("space", ""),
            ("syl", "blüht"),
        ],
        width=1000,
        height=74,
        font_size=32,
        musical_gap_px=100,
    )
    islands = segment_lyric_strip(strip_rgb)
    comp = stitch_compacted_lyric_strip(strip_rgb, islands, strip_hyphens=True)
    flat_slots = [s for g in comp.word_groups for s in g.slots]
    true_syls = ["Blüm", "lein", "blüht"]

    def _mock_ctc_char_x(crop_rgb: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        chars_x: List[Tuple[str, float]] = []
        for syl_txt, slot in zip(true_syls, flat_slots):
            xs = np.linspace(slot.dst_x0 + 2, slot.dst_x1 - 2, len(syl_txt))
            for ch, x in zip(syl_txt, xs):
                chars_x.append((ch, float(x)))
        # Even if raw text had no spaces between words, CTC char-x aligns directly!
        return "Blümleinblüht", 0.96, chars_x

    def _should_not_be_called(_: np.ndarray) -> Tuple[str, float]:
        raise AssertionError("recognize_fn should not be called when recognize_char_x_fn is provided")

    verses_x, stats_x = recognize_lyric_corridor(
        strip_rgb,
        _should_not_be_called,
        recognize_char_x_fn=_mock_ctc_char_x,
    )
    assert stats_x["verses_recovered"] == 1
    assert stats_x["per_verse"][0]["align_method"] == "ctc_x"
    assert [r.text for r in verses_x[0]] == ["Blüm", "lein", "blüht"]
    assert [r.affix for r in verses_x[0]] == ["begin", "end", "single"]
    for r, e in zip(verses_x[0], exp):
        assert abs(r.x_center_norm - e["x_center_norm"]) < 0.005

    # Fallback: when recognize_char_x_fn returns empty chars_with_x, fall back to text splitter
    def _mock_empty_char_x(_: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        return "Blümlein blüht", 0.92, []

    verses_fb, stats_fb = recognize_lyric_corridor(
        strip_rgb,
        _should_not_be_called,
        recognize_char_x_fn=_mock_empty_char_x,
    )
    assert stats_fb["verses_recovered"] == 1
    assert stats_fb["per_verse"][0]["align_method"] == "text"
    assert [r.text for r in verses_fb[0]] == ["Blüm", "lein", "blüht"]


# ---------------------------------------------------------------------------
# Test 13: Steep Local Tilt (> 6 deg) Deskew in slice_verse_strips (Scout 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tilt_deg", [8.0, -8.0])
def test_slice_verse_strips_steep_8deg_tilted_two_verses(tilt_deg: float) -> None:
    """CC-centroid slope regression + cv2.warpAffine deskew splits +-8 deg tilted 2-verse corridors."""
    v1_rgb, _ = _render_lyric_line(
        [("syl", "Hal"), ("hyphen", "-"), ("syl", "le"), ("space", ""), ("syl", "praise")],
        width=900,
        height=56,
        font_size=28,
    )
    v2_rgb, _ = _render_lyric_line(
        [("syl", "Blüm"), ("hyphen", "-"), ("syl", "lein"), ("space", ""), ("syl", "blüht")],
        width=900,
        height=56,
        font_size=28,
    )
    bg = (248, 245, 238)
    spacer = np.full((22, 900, 3), bg, dtype=np.uint8)
    flat_2v = np.concatenate([v1_rgb, spacer, v2_rgb], axis=0)
    # Pad vertically so an 8-deg rotation over 900px width keeps all ink inside the frame
    pad_tb = np.full((90, 900, 3), bg, dtype=np.uint8)
    padded = np.concatenate([pad_tb, flat_2v, pad_tb], axis=0)

    tilted_rgb = np.asarray(
        Image.fromarray(padded).rotate(
            tilt_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg
        ),
        dtype=np.uint8,
    )

    verses = slice_verse_strips(tilted_rgb, max_verses=4)
    assert len(verses) == 2, f"Expected 2 verses on {tilt_deg:+.1f} deg tilted corridor, got {len(verses)}"
    (s1, (y0_1, y1_1)), (s2, (y0_2, y1_2)) = verses
    assert 0.0 <= y0_1 < y1_1 <= y0_2 + 0.05 < y1_2 <= 1.0
    assert len(segment_lyric_strip(s1)) == 3
    assert len(segment_lyric_strip(s2)) == 3


# ---------------------------------------------------------------------------
# Test 14: Perspective Scale Gradient Normalization (1.5x) in stitch_compacted_lyric_strip
# ---------------------------------------------------------------------------


def test_stitch_compacted_lyric_strip_perspective_scale_normalization() -> None:
    """When p90_h / p10_h > 1.35, syllables deviating > 15% from med_h are resized to med_h
    while preserving baseline alignment and updating slot.pixel_width.
    """
    bg = (248, 245, 238)
    fg = (20, 20, 22)
    h, w = 110, 820
    strip = np.full((h, w, 3), bg, dtype=np.uint8)
    baseline_y = 92

    # 4 syllables on a shared baseline with a 1.5x+ perspective height gradient:
    # heights = [20, 30, 30, 48] -> med_h = 30.0, p10_h ~ 23.0, p90_h ~ 42.6 -> ratio ~ 1.85 > 1.35
    specs = [
        (40, 24, 20, True),    # small (20px -> scales up ~1.5x to 30px, width 24 -> ~36)
        (200, 36, 30, False),  # median (30px -> stays 1.0x, width 36)
        (400, 36, 30, True),   # median (30px -> stays 1.0x, width 36)
        (600, 56, 48, False),  # large (48px -> scales down ~0.65x clamped to ~31px, width 56 -> ~36)
    ]
    islands: List[LyricIsland] = []
    for x0, cw, ch, is_hy in specs:
        y0 = baseline_y - ch
        y1 = baseline_y
        # Draw a hollow glyph frame ('O') so the crop contains both dark ink and paper background
        t = max(2, ch // 8)
        strip[y0 : y0 + t, x0 : x0 + cw, :] = fg
        strip[y1 - t : y1, x0 : x0 + cw, :] = fg
        strip[y0:y1, x0 : x0 + t, :] = fg
        strip[y0:y1, x0 + cw - t : x0 + cw, :] = fg
        islands.append(
            LyricIsland(
                x0=x0,
                x1=x0 + cw,
                y0=y0,
                y1=y1,
                x_center_norm=float((x0 + 0.5 * cw) / float(w)),
                kind="syllable",
                is_hyphen_after=is_hy,
            )
        )

    comp = stitch_compacted_lyric_strip(strip, islands, strip_hyphens=True)
    flat_slots = [s for g in comp.word_groups for s in g.slots]
    assert len(flat_slots) == 4

    # 1. Small syllable (20px) was scaled up -> pixel_width increased from 24 to ~36
    assert flat_slots[0].pixel_width == int(round(24 * (30.0 / 20.0)))
    assert flat_slots[0].dst_x1 - flat_slots[0].dst_x0 == flat_slots[0].pixel_width
    # 2. Median syllables stayed unchanged (width 36)
    assert flat_slots[1].pixel_width == 36
    assert flat_slots[2].pixel_width == 36
    # 3. Large syllable (48px) was scaled down (clamped at 0.65x) -> pixel_width shrunk from 56 to 36
    assert flat_slots[3].pixel_width == int(round(56 * 0.65))
    assert flat_slots[3].dst_x1 - flat_slots[3].dst_x0 == flat_slots[3].pixel_width

    # 4. Baseline alignment preserved: bottom ink row of all 4 pasted syllables matches within 1 px
    canvas = comp.image_rgb
    bottoms: List[int] = []
    heights: List[int] = []
    for slot in flat_slots:
        sub = canvas[:, slot.dst_x0 : slot.dst_x1, :]
        ink_rows = np.flatnonzero(sub.mean(axis=(1, 2)) < 150.0)
        assert ink_rows.size > 0
        bottoms.append(int(ink_rows[-1]))
        heights.append(int(ink_rows[-1] - ink_rows[0] + 1))

    assert max(bottoms) - min(bottoms) <= 1, f"Baseline misaligned after scale norm: bottoms={bottoms}"
    assert max(heights) / max(1, min(heights)) <= 1.15, f"Heights not normalized: heights={heights}"


def test_a2_cjk_verse_number_slot_drop_guarded() -> None:
    """A2 #6: CJK verse-number prefix drops slot 0 ONLY when the verse number occupied a slot."""
    # Case 1: 3 note slots for 3 CJK syllables, OCR emits leading "1." with no slot of its own
    slots_3 = [
        StitchedSyllableSlot(0.20, 10, 40, 10, 40, pixel_width=30, affix="single", has_melisma=False),
        StitchedSyllableSlot(0.50, 100, 130, 50, 80, pixel_width=30, affix="single", has_melisma=False),
        StitchedSyllableSlot(0.80, 190, 220, 90, 120, pixel_width=30, affix="single", has_melisma=False),
    ]
    wg_3 = [StitchedWordGroup(word_index=i, slots=[s], dst_x0=s.dst_x0, dst_x1=s.dst_x1) for i, s in enumerate(slots_3)]
    rec_3 = split_ocr_text_to_syllables("1. さくら", wg_3)
    assert rec_3 is not None
    assert [r.text for r in rec_3] == ["さ", "く", "ら"]

    # Case 2: 4 slots where slot 0 was the verse number itself
    slots_4 = [
        StitchedSyllableSlot(0.05, 0, 8, 0, 8, pixel_width=8, affix="single", has_melisma=False),
        *slots_3,
    ]
    wg_4 = [StitchedWordGroup(word_index=i, slots=[s], dst_x0=s.dst_x0, dst_x1=s.dst_x1) for i, s in enumerate(slots_4)]
    rec_4 = split_ocr_text_to_syllables("1. さくら", wg_4)
    assert rec_4 is not None
    assert [r.text for r in rec_4] == ["さ", "く", "ら"]
    assert [r.x_center_norm for r in rec_4] == [0.20, 0.50, 0.80]


def test_split_ocr_chars_by_x_splits_merged_multiword_island() -> None:
    """When tight engraving merges multiple space/hyphen-separated syllables into one wide
    island, split_ocr_chars_by_x splits them into individual RecoveredSyllable items with
    interpolated monotonic x_center_norm and proper affixes.
    """
    merged_slot = StitchedSyllableSlot(
        orig_x_center_norm=0.50,
        orig_x0=200,
        orig_x1=800,
        dst_x0=10,
        dst_x1=210,
        pixel_width=200,
        affix="single",
        has_melisma=False,
    )
    wg = [StitchedWordGroup(word_index=0, slots=[merged_slot], dst_x0=10, dst_x1=210)]
    text = "Am Bru-nnen"
    xs = np.linspace(15.0, 205.0, len(text))
    chars_x = [(ch, float(x)) for ch, x in zip(text, xs)]

    rec = split_ocr_chars_by_x(chars_x, wg, orig_strip_w=1000)
    assert [r.text for r in rec] == ["Am", "Bru", "nnen"]
    assert [r.affix for r in rec] == ["single", "begin", "end"]
    assert rec[0].x_center_norm < rec[1].x_center_norm < rec[2].x_center_norm
    assert 0.20 <= rec[0].x_center_norm and rec[2].x_center_norm <= 0.80




