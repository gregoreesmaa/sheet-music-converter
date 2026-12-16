"""Pure-Python/NumPy/PIL sheet-music lyric OCR stitching & syllable recovery.

Pipeline for optimal sheet-music lyric OCR without corrupting note alignment:
  1. ``slice_verse_strips``: Adaptive luma thresholding + horizontal ink
     projection (suppressing tall vertical stems/barlines spanning > 75% of
     corridor height) to split stacked 1-4 vocal verses into 1-verse strips.
  2. ``segment_lyric_strip``: Connected-component segmentation that merges
     vertically overlapping glyph parts (``i``/``j`` dots, ``ä``/``ö``/``ü``/``é``
     diacritics), classifies isolated ``-`` hyphens and ``___`` melisma
     underscores, and groups close letters into syllable islands with exact
     normalized horizontal centers ``x_center_norm``.
  3. ``stitch_compacted_lyric_strip``: Groups hyphen-connected syllables into
     word groups, aligns them on a seamless paper-tone compacted RGB strip
     (tight intra-word kerning, normal inter-word spaces), and records exact
     destination pixel-column slots and widths.
  4. ``split_ocr_text_to_syllables``: Maps OCR word output back onto the
     stitched word groups using typographic-width-weighted pixel-proportion
     splitting, restoring exact syllable affixes (``single``/``begin``/
     ``middle``/``end``), melisma flags, and original ``x_center_norm``s.
  5. ``recognize_lyric_corridor``: High-level end-to-end entry point combining
     all stages with any ``(crop_rgb) -> (text, conf)`` OCR callable.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class LyricIsland:
    """A segmented horizontal ink island in a single-verse lyric strip."""

    x0: int
    x1: int
    y0: int
    y1: int
    x_center_norm: float
    kind: str  # "syllable" | "hyphen" | "melisma"
    is_hyphen_after: bool = False
    has_melisma_after: bool = False


@dataclass
class StitchedSyllableSlot:
    """Mapping between a syllable's original strip position and stitched slot."""

    orig_x_center_norm: float
    orig_x0: int
    orig_x1: int
    dst_x0: int
    dst_x1: int
    pixel_width: int
    affix: str  # "single" | "begin" | "middle" | "end"
    has_melisma: bool


@dataclass
class StitchedWordGroup:
    """A compacted word composed of one or more hyphen-linked syllable slots."""

    word_index: int
    slots: List[StitchedSyllableSlot]
    dst_x0: int
    dst_x1: int


@dataclass
class CompactedLyricStrip:
    """Compacted single-verse RGB strip ready for OCR + exact slot metadata."""

    image_rgb: np.ndarray
    word_groups: List[StitchedWordGroup]
    total_syllables: int


@dataclass
class RecoveredSyllable:
    """Final OCR-recovered syllable anchored back to its original note x-center."""

    text: str
    affix: str  # "single" | "begin" | "middle" | "end"
    x_center_norm: float
    has_melisma: bool


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

_VOWELS = frozenset(
    "aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿœ"
    "AEIOUYÀÁÂÃÄÅÆÈÉÊËÌÍÎÏÒÓÔÕÖØÙÚÛÜÝŸŒ"
)
_ULTRA_NARROW_CHARS = frozenset("iljI!|.',:;`()")
_SEMI_NARROW_CHARS = frozenset("tfr1-[]")
_WIDE_CHARS = frozenset("mwMWæœÆŒ@#%&")
_DASH_ONLY_RE = re.compile(r"^[-–—_]+$")
_WS_RE = re.compile(r"\s+")


def _ensure_rgb_uint8(img: np.ndarray) -> Optional[np.ndarray]:
    """Normalize an input array to contiguous HxWx3 uint8 RGB."""
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.size == 0 or arr.ndim < 2:
        return None
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return None

    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return None

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
            arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _compute_ink_mask(rgb: np.ndarray) -> np.ndarray:
    """Adaptive local-background luma thresholding returning a boolean HxW ink mask."""
    h, w = rgb.shape[:2]
    luma = (
        0.299 * rgb[:, :, 0].astype(np.float32)
        + 0.587 * rgb[:, :, 1].astype(np.float32)
        + 0.114 * rgb[:, :, 2].astype(np.float32)
    )
    bg_luma = float(np.percentile(luma, 88))
    fg_luma = float(np.percentile(luma, 1))
    dyn = bg_luma - fg_luma
    if dyn < 20.0:
        return np.zeros((h, w), dtype=bool)

    # Morphological dilation estimates local paper brightness without being
    # pulled down by dense text strokes.
    kh = min(max(9, (h // 3) | 1), 31)
    kw = min(max(15, (h // 2) | 1), 41)
    kernel = np.ones((kh, kw), dtype=np.uint8)
    local_bg = cv2.dilate(luma, kernel)

    delta = max(22.0, 0.30 * dyn)
    ink = (local_bg - luma) >= delta
    return ink


def _estimate_border_rgb(rgb: np.ndarray) -> np.ndarray:
    """Estimate median paper RGB from the strip border."""
    h, w = rgb.shape[:2]
    b = min(2, h, w)
    top = rgb[:b, :, :].reshape(-1, 3)
    bot = rgb[h - b :, :, :].reshape(-1, 3)
    left = rgb[:, :b, :].reshape(-1, 3)
    right = rgb[:, w - b :, :].reshape(-1, 3)
    border = np.concatenate([top, bot, left, right], axis=0)
    med = np.median(border, axis=0)
    return np.clip(np.round(med), 0, 255).astype(np.uint8)


def _split_grapheme_clusters(text: str) -> List[str]:
    """Split a Unicode string into base-char + combining-mark grapheme clusters."""
    clusters: List[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if clusters and cat in ("Mn", "Mc", "Me"):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def _char_advance_weight(ch: str) -> float:
    """Proportional glyph-advance-width weight for a character or grapheme cluster."""
    if not ch:
        return 1.0
    base = ch[0]
    # Check CJK / full-width glyphs first
    if unicodedata.east_asian_width(base) in ("W", "F"):
        return 1.60
    if base in _WIDE_CHARS:
        return 1.48
    # Decompose Latin diacritics (e.g. í/ì/î/ï -> i) to match base letter width
    decomp = unicodedata.normalize("NFD", base)
    root = decomp[0] if decomp else base
    if root in _ULTRA_NARROW_CHARS:
        return 0.42
    if root in _SEMI_NARROW_CHARS:
        return 0.58
    if root in _WIDE_CHARS:
        return 1.48
    if root.isupper():
        return 1.22
    return 1.00


def _has_vowel(text: str) -> bool:
    for ch in text:
        if ch in _VOWELS:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Verse Slicing
# ---------------------------------------------------------------------------


def slice_verse_strips(
    corridor_rgb: np.ndarray,
    *,
    max_verses: int = 4,
) -> List[Tuple[np.ndarray, Tuple[float, float]]]:
    """Split a stacked 1-4 verse lyric corridor into clean 1-verse horizontal strips.

    Ignores thin tall vertical stems/barlines spanning > 75% of corridor height
    before computing horizontal ink projections.

    Returns ``[(strip_rgb, (y0_frac, y1_frac)), ...]`` sorted top-to-bottom.
    """
    rgb = _ensure_rgb_uint8(corridor_rgb)
    if rgb is None:
        return []
    h, w = rgb.shape[:2]
    if max_verses < 1:
        max_verses = 1

    ink = _compute_ink_mask(rgb)
    if not np.any(ink):
        return []

    ink_u8 = ink.astype(np.uint8)

    # 1) Remove continuous vertical stems/barlines spanning > 75% of corridor height
    #    using a 1-px-wide vertical morphological opening (works even when a stem
    #    touches letters in a verse).
    stem_mask = np.zeros((h, w), dtype=bool)
    stem_h = max(3, int(round(0.75 * h)) | 1)
    if stem_h <= h:
        v_kernel = np.ones((stem_h, 1), dtype=np.uint8)
        tall_stems = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, v_kernel)
        stem_mask |= tall_stems > 0
        clean_u8 = np.where(tall_stems > 0, 0, ink_u8).astype(np.uint8)
    else:
        clean_u8 = ink_u8.copy()

    # 2) Also remove thin tall disconnected components (> 75% height) and 1-px dust
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=8)
    for lbl in range(1, num_labels):
        comp_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if comp_h > 0.75 * h and comp_w <= max(10, int(0.20 * comp_h)):
            clean_u8[labels == lbl] = 0
            stem_mask |= labels == lbl
        elif area <= 1 and h >= 16:
            clean_u8[labels == lbl] = 0

    row_proj = clean_u8.sum(axis=1)
    active = row_proj > 0
    if not np.any(active):
        return []

    # Extract contiguous active row runs [r0, r1)
    runs: List[List[int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if active[y] and not in_run:
            start = y
            in_run = True
        elif not active[y] and in_run:
            runs.append([start, y])
            in_run = False
    if in_run:
        runs.append([start, h])

    if not runs:
        return []

    # Merge thin diacritic / descender satellite bands into their nearest main verse band
    max_run_h = max(r[1] - r[0] for r in runs)
    thin_h_thresh = max(5, int(round(0.35 * max_run_h)))
    sat_gap_thresh = max(6, int(round(0.45 * max_run_h)))

    merged = True
    while merged and len(runs) > 1:
        merged = False
        for i, (r0, r1) in enumerate(runs):
            rh = r1 - r0
            if rh > thin_h_thresh:
                continue
            gap_up = (r0 - runs[i - 1][1]) if i > 0 else 10**9
            gap_dn = (runs[i + 1][0] - r1) if i + 1 < len(runs) else 10**9
            best_gap = min(gap_up, gap_dn)
            if best_gap <= sat_gap_thresh:
                # Prefer merging downward on ties (diacritics sit above letters)
                if gap_dn <= gap_up:
                    runs[i + 1][0] = r0
                    runs.pop(i)
                else:
                    runs[i - 1][1] = r1
                    runs.pop(i)
                merged = True
                break

    # Merge tiny micro-gaps between parts of the same verse
    i = 0
    while i + 1 < len(runs):
        h_a = runs[i][1] - runs[i][0]
        h_b = runs[i + 1][1] - runs[i + 1][0]
        gap = runs[i + 1][0] - runs[i][1]
        if gap <= max(2, int(round(0.12 * min(h_a, h_b)))):
            runs[i][1] = runs[i + 1][1]
            runs.pop(i + 1)
        else:
            i += 1

    # Drop tiny noise bands (< 2% of total ink) if multiple bands exist
    if len(runs) > 1:
        total_ink = float(row_proj.sum())
        kept = [r for r in runs if float(row_proj[r[0] : r[1]].sum()) >= 0.02 * total_ink]
        if kept:
            runs = kept

    # Cap to max_verses by merging closest adjacent bands
    while len(runs) > max_verses:
        best_idx = min(range(len(runs) - 1), key=lambda k: runs[k + 1][0] - runs[k][1])
        runs[best_idx][1] = runs[best_idx + 1][1]
        runs.pop(best_idx + 1)

    # Erase detected corridor-spanning vertical stems/barlines from output strips
    # so they are not segmented as spurious lyric islands downstream.
    rgb_clean = rgb
    if np.any(stem_mask):
        rgb_clean = rgb.copy()
        bg_rgb = _estimate_border_rgb(rgb)
        rgb_clean[stem_mask] = bg_rgb

    # Slice each verse with clean non-overlapping vertical padding
    out: List[Tuple[np.ndarray, Tuple[float, float]]] = []
    for idx, (r0, r1) in enumerate(runs):
        rh = r1 - r0
        pad = min(max(3, int(round(0.15 * rh))), 10)
        lo_lim = 0 if idx == 0 else (runs[idx - 1][1] + r0) // 2
        hi_lim = h if idx + 1 == len(runs) else (r1 + runs[idx + 1][0]) // 2
        y0 = max(lo_lim, r0 - pad)
        y1 = min(hi_lim, r1 + pad)
        if y1 <= y0:
            continue
        strip = rgb_clean[y0:y1, :, :].copy()
        out.append((strip, (float(y0) / float(h), float(y1) / float(h))))

    return out


# ---------------------------------------------------------------------------
# 2. Single-Verse Segmentation (Syllables, Hyphens, Melismas)
# ---------------------------------------------------------------------------


def segment_lyric_strip(strip_rgb: np.ndarray) -> List[LyricIsland]:
    """Segment a 1-verse lyric strip into sorted syllable islands.

    Preserves vertically overlapping glyph parts (``i``/``j`` dots, ``ä``/``ö``/
    ``ü``/``é`` diacritics), detects isolated ``-`` hyphens and ``___`` melisma
    underscores, marks ``is_hyphen_after`` / ``has_melisma_after`` on preceding
    syllables, and returns sorted ``kind="syllable"`` islands with exact
    ``x_center_norm``.
    """
    rgb = _ensure_rgb_uint8(strip_rgb)
    if rgb is None:
        return []
    h, w = rgb.shape[:2]

    ink = _compute_ink_mask(rgb)
    if not np.any(ink):
        return []

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )

    raw_boxes: List[List[int]] = []
    for lbl in range(1, num_labels):
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area <= 1 and h >= 16:
            continue
        raw_boxes.append([x0, y0, x0 + cw, y0 + ch])

    if not raw_boxes:
        return []

    # Preliminary height estimate (excluding very flat strokes) to guard melismas
    max_raw_h = max(b[3] - b[1] for b in raw_boxes)
    non_flat_raw = [
        b[3] - b[1]
        for b in raw_boxes
        if not ((b[2] - b[0]) >= 2.0 * (b[3] - b[1]) and (b[3] - b[1]) <= 0.40 * max_raw_h)
    ]
    est_h = float(np.median(non_flat_raw)) if non_flat_raw else float(max_raw_h)
    est_h = max(4.0, est_h)

    def _is_long_horizontal(box: List[int]) -> bool:
        bw = box[2] - box[0]
        bh = max(1, box[3] - box[1])
        return (bw >= 4.0 * bh or bw >= 1.8 * est_h) and bh <= 0.35 * est_h

    # Merge vertically overlapping glyph parts (diacritics, i/j dots, split strokes)
    # without ever absorbing a long melisma underscore.
    raw_boxes.sort(key=lambda b: (b[0], b[1]))
    merged_boxes: List[List[int]] = []
    for box in raw_boxes:
        if _is_long_horizontal(box):
            merged_boxes.append(box)
            continue

        bw = box[2] - box[0]
        bh = box[3] - box[1]
        is_small_mark = bh <= 0.45 * est_h and bw <= 0.70 * est_h
        tol = 2 if is_small_mark else 0

        best_idx = -1
        best_overlap = -1
        for idx, mb in enumerate(merged_boxes):
            if _is_long_horizontal(mb):
                continue
            ov = min(box[2] + tol, mb[2] + tol) - max(box[0] - tol, mb[0] - tol)
            # Require strict X overlap for normal strokes, or within tol for diacritic marks
            if ov > 0:
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx = idx
        if best_idx >= 0:
            mb = merged_boxes[best_idx]
            mb[0] = min(mb[0], box[0])
            mb[1] = min(mb[1], box[1])
            mb[2] = max(mb[2], box[2])
            mb[3] = max(mb[3], box[3])
        else:
            merged_boxes.append(box)

    # Second pass: catch any small diacritic mark that appeared before its base letter
    merged_boxes.sort(key=lambda b: (b[0], b[1]))
    glyphs: List[List[int]] = []
    for box in merged_boxes:
        if _is_long_horizontal(box) or not glyphs:
            glyphs.append(box)
            continue
        prev = glyphs[-1]
        if _is_long_horizontal(prev):
            glyphs.append(box)
            continue
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        pw = prev[2] - prev[0]
        ph = prev[3] - prev[1]
        small_either = (bh <= 0.45 * est_h and bw <= 0.70 * est_h) or (
            ph <= 0.45 * est_h and pw <= 0.70 * est_h
        )
        tol = 2 if small_either else 0
        if min(box[2] + tol, prev[2] + tol) > max(box[0] - tol, prev[0] - tol):
            prev[0] = min(prev[0], box[0])
            prev[1] = min(prev[1], box[1])
            prev[2] = max(prev[2], box[2])
            prev[3] = max(prev[3], box[3])
        else:
            glyphs.append(box)

    # Compute letter-band geometry from non-flat glyphs
    letter_glyphs = [
        g
        for g in glyphs
        if not ((g[2] - g[0]) >= 1.5 * max(1, g[3] - g[1]) and (g[3] - g[1]) <= 0.38 * est_h)
    ]
    if not letter_glyphs:
        letter_glyphs = glyphs

    med_char_h = float(np.median([g[3] - g[1] for g in letter_glyphs]))
    med_char_h = max(4.0, med_char_h)
    band_y0 = float(np.percentile([g[1] for g in letter_glyphs], 10))
    band_y1 = float(np.percentile([g[3] for g in letter_glyphs], 90))
    band_h = max(med_char_h, band_y1 - band_y0, 1.0)

    # Classify each glyph as "melisma", "hyphen", or "letter"
    tagged: List[Tuple[str, List[int]]] = []
    for g in glyphs:
        gw = g[2] - g[0]
        gh = max(1, g[3] - g[1])
        yc_rel = (0.5 * (g[1] + g[3]) - band_y0) / band_h

        is_melisma = (
            (gw >= 4.0 * gh or gw >= 1.8 * med_char_h)
            and gh <= 0.32 * med_char_h
            and yc_rel >= 0.60
        )
        is_hyphen = (
            not is_melisma
            and gw >= 1.5 * gh
            and gh <= 0.38 * med_char_h
            and gw <= 1.6 * med_char_h
            and 0.25 <= yc_rel <= 0.75
        )
        if is_melisma:
            tagged.append(("melisma", g))
        elif is_hyphen:
            tagged.append(("hyphen", g))
        else:
            tagged.append(("letter", g))

    # Group close letters into syllables while keeping hyphens/melismas & wide gaps separate
    gap_thresh = max(3, int(0.28 * med_char_h))
    raw_islands: List[LyricIsland] = []
    cur_syl: Optional[List[int]] = None

    def _flush_syl() -> None:
        nonlocal cur_syl
        if cur_syl is not None:
            x0, y0, x1, y1 = cur_syl
            raw_islands.append(
                LyricIsland(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    x_center_norm=float(0.5 * (x0 + x1) / float(w)),
                    kind="syllable",
                )
            )
            cur_syl = None

    for kind, box in tagged:
        if kind in ("hyphen", "melisma"):
            _flush_syl()
            x0, y0, x1, y1 = box
            raw_islands.append(
                LyricIsland(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    x_center_norm=float(0.5 * (x0 + x1) / float(w)),
                    kind=kind,
                )
            )
        else:
            if cur_syl is None:
                cur_syl = list(box)
            elif (box[0] - cur_syl[2]) <= gap_thresh:
                cur_syl[0] = min(cur_syl[0], box[0])
                cur_syl[1] = min(cur_syl[1], box[1])
                cur_syl[2] = max(cur_syl[2], box[2])
                cur_syl[3] = max(cur_syl[3], box[3])
            else:
                _flush_syl()
                cur_syl = list(box)
    _flush_syl()

    # Attach hyphen/melisma flags to preceding syllables and return syllables only
    syllables: List[LyricIsland] = []
    for isl in raw_islands:
        if isl.kind == "syllable":
            syllables.append(isl)
        elif isl.kind == "hyphen":
            if syllables:
                syllables[-1].is_hyphen_after = True
        elif isl.kind == "melisma":
            if syllables:
                syllables[-1].has_melisma_after = True

    syllables.sort(key=lambda s: s.x0)
    return syllables


# ---------------------------------------------------------------------------
# 3. Compacted Dash-Free Word Stitching
# ---------------------------------------------------------------------------


def stitch_compacted_lyric_strip(
    strip_rgb: np.ndarray,
    islands: Sequence[LyricIsland],
    *,
    strip_hyphens: bool = True,
    pad_px: int = 10,
) -> CompactedLyricStrip:
    """Stitch segmented syllables into a clean compacted word-spaced RGB strip.

    Hyphen-connected syllables are joined with tight kerning (when
    ``strip_hyphens=True``) or a compact hyphen (when ``strip_hyphens=False``)
    into ``StitchedWordGroup``s, while distinct words are separated by a normal
    word space. Preserves seamless paper tone and typographic baseline alignment.
    """
    rgb = _ensure_rgb_uint8(strip_rgb)
    if rgb is None:
        empty = np.full((max(1, 2 * pad_px), max(1, 2 * pad_px), 3), 255, dtype=np.uint8)
        return CompactedLyricStrip(image_rgb=empty, word_groups=[], total_syllables=0)

    h, w = rgb.shape[:2]
    bg_rgb = _estimate_border_rgb(rgb)

    # Normalize islands defensively in case hyphen/melisma items were passed in
    sorted_all = sorted(islands, key=lambda s: s.x0)
    syllables: List[LyricIsland] = []
    for isl in sorted_all:
        if isl.kind == "syllable":
            syllables.append(
                LyricIsland(
                    x0=max(0, min(w - 1, int(isl.x0))),
                    x1=max(1, min(w, int(isl.x1))),
                    y0=max(0, min(h - 1, int(isl.y0))),
                    y1=max(1, min(h, int(isl.y1))),
                    x_center_norm=float(isl.x_center_norm),
                    kind="syllable",
                    is_hyphen_after=bool(isl.is_hyphen_after),
                    has_melisma_after=bool(isl.has_melisma_after),
                )
            )
        elif isl.kind == "hyphen" and syllables:
            syllables[-1].is_hyphen_after = True
        elif isl.kind == "melisma" and syllables:
            syllables[-1].has_melisma_after = True

    if not syllables:
        canvas = np.broadcast_to(bg_rgb, (max(1, h), max(1, 2 * pad_px), 3)).copy()
        return CompactedLyricStrip(image_rgb=canvas, word_groups=[], total_syllables=0)

    # Group consecutive hyphen-linked syllables into word groups
    raw_groups: List[List[LyricIsland]] = []
    cur_group: List[LyricIsland] = []
    for syl in syllables:
        cur_group.append(syl)
        if not syl.is_hyphen_after:
            raw_groups.append(cur_group)
            cur_group = []
    if cur_group:
        raw_groups.append(cur_group)

    med_h = max(8.0, float(np.median([max(1, s.y1 - s.y0) for s in syllables])))
    intra_gap = max(1, int(0.06 * med_h))
    word_gap = max(8, int(0.55 * med_h))
    hyphen_w = max(5, int(0.32 * med_h))
    hyphen_h = max(2, int(0.10 * med_h))
    hyphen_pad = max(2, int(0.12 * med_h))

    # Baseline alignment: preserve exact strip y-coordinates on level strips
    # (so ascenders/diacritics and descenders stay aligned), and de-tilt via
    # linear trend only if there is large vertical drift across the strip.
    y1s = np.array([s.y1 for s in syllables], dtype=np.float64)
    xs = np.array([0.5 * (s.x0 + s.x1) for s in syllables], dtype=np.float64)
    if len(syllables) >= 3 and (float(y1s.max() - y1s.min()) > 0.45 * med_h):
        slope, intercept = np.polyfit(xs, y1s, 1)
        ref_y = float(np.median(y1s))
        y_shifts = [int(round(ref_y - (slope * x + intercept))) for x in xs]
    else:
        y_shifts = [0] * len(syllables)

    shifted_y0 = [s.y0 + sh for s, sh in zip(syllables, y_shifts)]
    shifted_y1 = [s.y1 + sh for s, sh in zip(syllables, y_shifts)]
    min_sy0 = min(shifted_y0)
    max_sy1 = max(shifted_y1)
    content_h = max(1, max_sy1 - min_sy0)
    pad_y = max(pad_px, int(round(0.35 * med_h)))
    canvas_h = content_h + 2 * pad_y

    # Pre-compute total canvas width
    cur_x = pad_px
    for g_idx, grp in enumerate(raw_groups):
        if g_idx > 0:
            cur_x += word_gap
        for s_idx, syl in enumerate(grp):
            if s_idx > 0:
                if strip_hyphens:
                    cur_x += intra_gap
                else:
                    cur_x += hyphen_pad + hyphen_w + hyphen_pad
            cur_x += max(1, syl.x1 - syl.x0)
    canvas_w = cur_x + pad_px

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :, :] = bg_rgb

    # Estimate dark ink color for synthetic hyphens (when strip_hyphens=False)
    ink_rgb = np.clip(bg_rgb.astype(np.int32) - 210, 15, 60).astype(np.uint8)

    # Paste syllables and build exact slot map
    word_groups: List[StitchedWordGroup] = []
    syl_flat_idx = 0
    cur_x = pad_px
    for g_idx, grp in enumerate(raw_groups):
        if g_idx > 0:
            cur_x += word_gap
        group_x0 = cur_x
        slots: List[StitchedSyllableSlot] = []
        k = len(grp)
        for s_idx, syl in enumerate(grp):
            if s_idx > 0:
                if strip_hyphens:
                    cur_x += intra_gap
                else:
                    cur_x += hyphen_pad
                    hy_mid = pad_y + int(round(0.55 * content_h))
                    hy0 = max(0, hy_mid - hyphen_h // 2)
                    hy1 = min(canvas_h, hy0 + hyphen_h)
                    canvas[hy0:hy1, cur_x : cur_x + hyphen_w, :] = ink_rgb
                    cur_x += hyphen_w + hyphen_pad

            crop = rgb[syl.y0 : syl.y1, syl.x0 : syl.x1, :]
            ch, cw = crop.shape[:2]
            dst_y0 = pad_y + (shifted_y0[syl_flat_idx] - min_sy0)
            dst_y1 = dst_y0 + ch
            dst_x0 = cur_x
            dst_x1 = cur_x + cw

            # Match local paper tone subtly if lighting varied across the strip
            crop_bg = np.percentile(crop.reshape(-1, 3), 90, axis=0)
            diff = bg_rgb.astype(np.float32) - crop_bg.astype(np.float32)
            if float(np.max(np.abs(diff))) > 8.0:
                pasted = np.clip(crop.astype(np.float32) + diff, 0, 255).astype(np.uint8)
            else:
                pasted = crop

            canvas[dst_y0:dst_y1, dst_x0:dst_x1, :] = pasted

            if k == 1:
                affix = "single"
            elif s_idx == 0:
                affix = "begin"
            elif s_idx == k - 1:
                affix = "end"
            else:
                affix = "middle"

            slots.append(
                StitchedSyllableSlot(
                    orig_x_center_norm=syl.x_center_norm,
                    orig_x0=syl.x0,
                    orig_x1=syl.x1,
                    dst_x0=dst_x0,
                    dst_x1=dst_x1,
                    pixel_width=cw,
                    affix=affix,
                    has_melisma=syl.has_melisma_after,
                )
            )
            cur_x = dst_x1
            syl_flat_idx += 1

        word_groups.append(
            StitchedWordGroup(
                word_index=g_idx,
                slots=slots,
                dst_x0=group_x0,
                dst_x1=cur_x,
            )
        )

    return CompactedLyricStrip(
        image_rgb=canvas,
        word_groups=word_groups,
        total_syllables=len(syllables),
    )


# ---------------------------------------------------------------------------
# 4. Proportional Syllable Splitting & Affix Restoration
# ---------------------------------------------------------------------------


def _split_word_into_slots(
    word: str,
    slots: Sequence[StitchedSyllableSlot],
) -> Optional[List[str]]:
    """Split a recognized word into ``len(slots)`` non-empty syllable strings."""
    k = len(slots)
    if k == 0:
        return []
    if k == 1:
        cleaned = word.strip("-–—_")
        return [cleaned] if cleaned else None

    # If OCR explicitly preserved hyphens matching the exact syllable count, use them
    if "-" in word or "–" in word or "—" in word:
        parts = [p for p in re.split(r"[-–—]+", word) if p]
        if len(parts) == k:
            return parts

    # Otherwise strip stray hyphens/underscores and split by pixel-width proportions
    clean_word = re.sub(r"[-–—_]+", "", word)
    clusters = _split_grapheme_clusters(clean_word)
    n = len(clusters)
    if n < k:
        return None

    # Cumulative proportional glyph-advance weights of the OCR word's grapheme clusters
    c_weights = [_char_advance_weight(c) for c in clusters]
    total_cw = sum(c_weights)
    cum_cw = [0.0]
    for cw in c_weights:
        cum_cw.append(cum_cw[-1] + cw)

    # Target cumulative pixel-width fractions from the stitched syllable slots
    s_widths = [max(1, int(s.pixel_width)) for s in slots]
    total_sw = float(sum(s_widths))

    cuts: List[int] = [0]
    for b in range(1, k):
        target_frac = float(sum(s_widths[:b])) / total_sw
        lo = cuts[-1] + 1
        hi = n - (k - b)
        best_pos = min(
            range(lo, hi + 1),
            key=lambda p: abs((cum_cw[p] / total_cw) - target_frac),
        )
        cuts.append(best_pos)
    cuts.append(n)

    # Gentle <= 1 char snap only when a slice lacks a vowel AND the shifted cut
    # stays close to the pixel-width proportion (never overriding clear matches
    # like all-consonant syllables).
    for b in range(1, k):
        left_txt = "".join(clusters[cuts[b - 1] : cuts[b]])
        right_txt = "".join(clusters[cuts[b] : cuts[b + 1]])
        if _has_vowel(left_txt) and _has_vowel(right_txt):
            continue
        target_frac = float(sum(s_widths[:b])) / total_sw
        cur_p = cuts[b]
        cur_err = abs((cum_cw[cur_p] / total_cw) - target_frac)
        for cand_p in (cur_p - 1, cur_p + 1):
            if cand_p <= cuts[b - 1] or cand_p >= cuts[b + 1]:
                continue
            cand_err = abs((cum_cw[cand_p] / total_cw) - target_frac)
            if cand_err > cur_err + 0.035:
                continue
            cand_l = "".join(clusters[cuts[b - 1] : cand_p])
            cand_r = "".join(clusters[cand_p : cuts[b + 1]])
            if _has_vowel(cand_l) and _has_vowel(cand_r):
                cuts[b] = cand_p
                break

    return ["".join(clusters[cuts[i] : cuts[i + 1]]) for i in range(k)]


def split_ocr_text_to_syllables(
    ocr_text: str,
    word_groups: Sequence[StitchedWordGroup],
) -> Optional[List[RecoveredSyllable]]:
    """Map OCR output text back to exact syllables, affixes, and note x-centers.

    Returns ``None`` on unresolvable word-count mismatch so callers never
    corrupt note alignment.
    """
    if not word_groups:
        return []
    if not ocr_text:
        return None

    norm = unicodedata.normalize("NFC", str(ocr_text))
    raw_tokens = [t for t in _WS_RE.split(norm.strip()) if t]
    ocr_words = [t for t in raw_tokens if not _DASH_ONLY_RE.match(t)]
    if not ocr_words:
        return None

    total_syllables = sum(len(g.slots) for g in word_groups)

    # Case A: exact word-group count match
    if len(ocr_words) == len(word_groups):
        recovered: List[RecoveredSyllable] = []
        for word, grp in zip(ocr_words, word_groups):
            parts = _split_word_into_slots(word, grp.slots)
            if parts is None or len(parts) != len(grp.slots):
                return None
            for txt, slot in zip(parts, grp.slots):
                recovered.append(
                    RecoveredSyllable(
                        text=txt,
                        affix=slot.affix,
                        x_center_norm=slot.orig_x_center_norm,
                        has_melisma=slot.has_melisma,
                    )
                )
        return recovered

    # Case B: 1-to-1 syllable count match (e.g. OCR emitted spaces between syllables)
    if len(ocr_words) == total_syllables:
        flat_slots = [slot for grp in word_groups for slot in grp.slots]
        recovered = []
        for tok, slot in zip(ocr_words, flat_slots):
            cleaned = tok.strip("-–—_")
            if not cleaned:
                return None
            recovered.append(
                RecoveredSyllable(
                    text=cleaned,
                    affix=slot.affix,
                    x_center_norm=slot.orig_x_center_norm,
                    has_melisma=slot.has_melisma,
                )
            )
        return recovered

    # Safe fallback: never misalign notes on ambiguous word counts
    return None


def split_ocr_chars_by_x(
    chars_with_x: Sequence[Tuple[str, float]],
    word_groups: Sequence[StitchedWordGroup],
) -> List[RecoveredSyllable]:
    """Assign exact ``(char, x_px)`` pairs (e.g. CTC frame peaks or char boxes)
    directly to the stitched syllable slot ``[dst_x0, dst_x1]`` containing ``x_px``.

    100% font- and width-independent when character x-coordinates are available.
    Characters whose ``x_px`` falls slightly in a kerning gap are snapped to the
    nearest slot; whitespace and out-of-slot hyphens/underscores are ignored.
    """
    flat_slots: List[StitchedSyllableSlot] = [
        slot for grp in word_groups for slot in grp.slots
    ]
    if not flat_slots:
        return []

    buckets: List[List[str]] = [[] for _ in flat_slots]
    for raw_ch, raw_x in chars_with_x:
        ch = str(raw_ch)
        if not ch or ch.isspace():
            continue
        x = float(raw_x)

        # Direct containment check first
        matched_idx = -1
        for idx, slot in enumerate(flat_slots):
            if float(slot.dst_x0) <= x <= float(slot.dst_x1):
                matched_idx = idx
                break

        if matched_idx < 0:
            # Ignore stray hyphens/underscores sitting in inter-slot gaps
            if _DASH_ONLY_RE.match(ch):
                continue
            # Snap to nearest slot interval
            best_idx = 0
            best_dist = float("inf")
            for idx, slot in enumerate(flat_slots):
                if x < float(slot.dst_x0):
                    d = float(slot.dst_x0) - x
                elif x > float(slot.dst_x1):
                    d = x - float(slot.dst_x1)
                else:
                    d = 0.0
                if d < best_dist:
                    best_dist = d
                    best_idx = idx
            matched_idx = best_idx

        buckets[matched_idx].append(ch)

    return [
        RecoveredSyllable(
            text=unicodedata.normalize("NFC", "".join(chars)),
            affix=slot.affix,
            x_center_norm=slot.orig_x_center_norm,
            has_melisma=slot.has_melisma,
        )
        for chars, slot in zip(buckets, flat_slots)
    ]


# ---------------------------------------------------------------------------
# 5. High-Level Corridor Entry Point
# ---------------------------------------------------------------------------


def recognize_lyric_corridor(
    corridor_rgb: np.ndarray,
    recognize_fn: Callable[[np.ndarray], Tuple[str, float]],
    *,
    strip_hyphens: bool = True,
    conf_thresh: float = 0.65,
    max_verses: int = 4,
) -> Tuple[List[List[RecoveredSyllable]], Dict[str, Any]]:
    """Run full lyric corridor OCR: verse slicing -> stitching -> OCR -> syllable recovery.

    Returns ``(per_verse_syllables, stats)``.
    """
    verses = slice_verse_strips(corridor_rgb, max_verses=max_verses)
    per_verse_out: List[List[RecoveredSyllable]] = []
    per_verse_stats: List[Dict[str, Any]] = []
    verses_recovered = 0
    total_recovered = 0

    for v_idx, (strip_rgb, y_frac) in enumerate(verses):
        islands = segment_lyric_strip(strip_rgb)
        if not islands:
            per_verse_out.append([])
            per_verse_stats.append(
                {
                    "verse_index": v_idx,
                    "y_frac": y_frac,
                    "num_islands": 0,
                    "num_word_groups": 0,
                    "ocr_text": "",
                    "ocr_conf": 0.0,
                    "status": "no_islands",
                    "num_recovered": 0,
                }
            )
            continue

        compacted = stitch_compacted_lyric_strip(
            strip_rgb,
            islands,
            strip_hyphens=strip_hyphens,
        )
        ocr_text, ocr_conf = recognize_fn(compacted.image_rgb)
        ocr_text_str = str(ocr_text or "").strip()
        ocr_conf_f = float(ocr_conf or 0.0)

        if not ocr_text_str or ocr_conf_f < conf_thresh:
            per_verse_out.append([])
            per_verse_stats.append(
                {
                    "verse_index": v_idx,
                    "y_frac": y_frac,
                    "num_islands": len(islands),
                    "num_word_groups": len(compacted.word_groups),
                    "ocr_text": ocr_text_str,
                    "ocr_conf": ocr_conf_f,
                    "status": "low_conf",
                    "num_recovered": 0,
                }
            )
            continue

        syllables = split_ocr_text_to_syllables(ocr_text_str, compacted.word_groups)
        if syllables is None:
            per_verse_out.append([])
            per_verse_stats.append(
                {
                    "verse_index": v_idx,
                    "y_frac": y_frac,
                    "num_islands": len(islands),
                    "num_word_groups": len(compacted.word_groups),
                    "ocr_text": ocr_text_str,
                    "ocr_conf": ocr_conf_f,
                    "status": "align_mismatch",
                    "num_recovered": 0,
                }
            )
            continue

        per_verse_out.append(syllables)
        verses_recovered += 1
        total_recovered += len(syllables)
        per_verse_stats.append(
            {
                "verse_index": v_idx,
                "y_frac": y_frac,
                "num_islands": len(islands),
                "num_word_groups": len(compacted.word_groups),
                "ocr_text": ocr_text_str,
                "ocr_conf": ocr_conf_f,
                "status": "ok",
                "num_recovered": len(syllables),
            }
        )

    stats: Dict[str, Any] = {
        "num_verses": len(verses),
        "verses_recovered": verses_recovered,
        "total_syllables": total_recovered,
        "per_verse": per_verse_stats,
    }
    return per_verse_out, stats
