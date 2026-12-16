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

