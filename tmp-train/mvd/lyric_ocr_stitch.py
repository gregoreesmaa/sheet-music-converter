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

import math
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
_ULTRA_NARROW_CHARS = frozenset("iljI!|.',:;`()’")
_SEMI_NARROW_CHARS = frozenset("tfr1-[]")
_WIDE_CHARS = frozenset("mwMWæœÆŒ@#%&")
_SMALL_KANA = frozenset("ゃゅょっーぁぃぅぇぉゎャュョッァィゥェォヮヵヶ")
_ELISION_SLUR = "\u203f"  # ‿
_APOSTROPHES = frozenset("'’")
_INDIVISIBLE_DIGRAPHS = ("sch", "ch", "ck", "th", "sh", "gn", "gl", "qu", "ph")
_DASH_ONLY_RE = re.compile(r"^[-–—_]+$")
_WS_RE = re.compile(r"\s+")
_VERSE_NUM_ONLY_RE = re.compile(r"^\s*\d+[.)]?\s*$")
_VERSE_NUM_PUNCT_ONLY_RE = re.compile(r"^\s*\d+[.)]\s*$")
_VERSE_NUM_PREFIX_RE = re.compile(r"^\s*\d+[.)]\s*(?=\S)")
_APOS_SPACE_RE = re.compile(r"([^\s'’]['’])\s+(\S)")
_ELISION_SPACE_RE = re.compile(r"\s*\u203f\s*")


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


def _is_cjk_char(ch: str) -> bool:
    """Return True if ``ch`` is a CJK ideograph, Hiragana, Katakana, or Hangul syllable."""
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x3040 <= cp <= 0x309F  # Hiragana
        or 0x30A0 <= cp <= 0x30FF  # Katakana
        or 0x31F0 <= cp <= 0x31FF  # Katakana Phonetic Extensions
        or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or ch == "ー"
    )


def _is_cjk_text(text: str) -> bool:
    """Return True if at least half of non-whitespace/non-punct characters are CJK."""
    cjk = 0
    total = 0
    for ch in text:
        if ch.isspace() or ch in "-–—_.,!?;:'\"()[]「」『』、。":
            continue
        total += 1
        if _is_cjk_char(ch):
            cjk += 1
    return total > 0 and (cjk / total) >= 0.50


def _split_grapheme_clusters(text: str) -> List[str]:
    """Split a Unicode string into grapheme clusters.

    Keeps combining marks (``Mn``/``Mc``/``Me``) attached to their base char,
    fuses small kana (``ゃゅょっー`` etc.) onto the preceding CJK/kana base,
    and fuses elision slurs ``‿`` (U+203F) with both flanking characters so
    elided syllables like ``e‿in`` are never split across ``‿``.
    """
    clusters: List[str] = []
    fuse_next = False
    for ch in text:
        cat = unicodedata.category(ch)
        if clusters and cat in ("Mn", "Mc", "Me"):
            clusters[-1] += ch
        elif clusters and ch in _SMALL_KANA and _is_cjk_char(clusters[-1][0]):
            clusters[-1] += ch
        elif clusters and ch == _ELISION_SLUR:
            clusters[-1] += ch
            fuse_next = True
        elif fuse_next and clusters:
            clusters[-1] += ch
            fuse_next = False
        else:
            clusters.append(ch)
            fuse_next = False
    return clusters


def _single_char_advance_weight(base: str) -> float:
    """Proportional glyph-advance-width weight for a single non-combining character."""
    if not base:
        return 1.0
    if base == _ELISION_SLUR:
        return 0.45
    if unicodedata.east_asian_width(base) in ("W", "F"):
        return 1.60
    if base in _WIDE_CHARS:
        return 1.48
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


def _char_advance_weight(ch: str) -> float:
    """Proportional glyph-advance-width weight for a character or grapheme cluster."""
    if not ch:
        return 1.0
    if len(ch) == 1:
        return _single_char_advance_weight(ch)
    total = 0.0
    for c in ch:
        if unicodedata.category(c) in ("Mn", "Mc", "Me"):
            continue
        total += _single_char_advance_weight(c)
    return total if total > 0.0 else _single_char_advance_weight(ch[0])


def _has_vowel(text: str) -> bool:
    for ch in text:
        if ch in _VOWELS:
            return True
    return False


def _has_single_vertical_run(ink_patch: np.ndarray) -> bool:
    """Return True if at least 75% of ink-bearing columns have a single vertical ink run.

    Accepts solid horizontal hyphens ``-`` while rejecting stacked strokes like
    ``=`` or broken crossbars that exhibit >= 2 vertical runs per column.
    """
    if ink_patch.size == 0:
        return False
    col_has = ink_patch.any(axis=0)
    active_cols = np.flatnonzero(col_has)
    if active_cols.size == 0:
        return False
    multi_cols = 0
    for c in active_cols:
        col = ink_patch[:, c]
        runs = int(col[0]) + int(np.count_nonzero(col[1:] & ~col[:-1]))
        if runs > 1:
            multi_cols += 1
    return (multi_cols / float(active_cols.size)) < 0.25


def _otsu_1d_threshold(values: Sequence[float]) -> Optional[float]:
    """Compute 1D Otsu between-class-variance threshold over scalar gap values."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size < 2 or float(arr[-1] - arr[0]) <= 1e-6:
        return None
    uniq = np.unique(arr)
    if uniq.size < 2:
        return None
    best_t: Optional[float] = None
    best_var = -1.0
    n = float(arr.size)
    for i in range(uniq.size - 1):
        t = 0.5 * float(uniq[i] + uniq[i + 1])
        low = arr[arr <= t]
        high = arr[arr > t]
        if low.size == 0 or high.size == 0:
            continue
        w0 = low.size / n
        w1 = high.size / n
        var = w0 * w1 * (float(low.mean()) - float(high.mean())) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return best_t


# ---------------------------------------------------------------------------
# 1. Verse Slicing
# ---------------------------------------------------------------------------


def _find_tile_valleys(
    tile_u8: np.ndarray,
    est_line_h: float,
) -> List[Tuple[int, float]]:
    """Find inter-verse local-minima valleys in a single horizontal tile.

    Returns ``[(y_center, norm_depth), ...]`` sorted top-to-bottom where
    ``norm_depth < 0.12`` of peak ink and adjacent valleys (and top/bottom ink
    edges) are spaced by at least ``0.75 * est_line_h``.
    """
    h = tile_u8.shape[0]
    raw_proj = tile_u8.sum(axis=1).astype(np.float32)
    nz = np.flatnonzero(raw_proj > 0)
    if nz.size == 0:
        return []
    top_y = int(nz[0])
    bot_y = int(nz[-1]) + 1
    min_spacing = max(6, int(round(0.75 * est_line_h)))
    if (bot_y - top_y) < int(round(1.5 * est_line_h)):
        return []

    # Gentle 1D smoothing to suppress 1-px stroke jitter without filling real valleys
    k = max(3, int(round(0.12 * est_line_h)) | 1)
    k = min(k, 7)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    proj = np.convolve(raw_proj, kernel, mode="same")
    peak = float(proj[top_y:bot_y].max())
    if peak <= 0.0:
        return []

    valley_thresh = 0.12 * peak
    low_mask = (proj < valley_thresh) | (raw_proj == 0)

    # Collect contiguous low-ink intervals strictly inside [top_y + min_spacing, bot_y - min_spacing]
    lo_y = top_y + min_spacing
    hi_y = bot_y - min_spacing
    if lo_y >= hi_y:
        return []

    candidates: List[Tuple[int, float]] = []
    in_val = False
    v0 = 0
    for y in range(lo_y, hi_y):
        if low_mask[y] and not in_val:
            v0 = y
            in_val = True
        elif not low_mask[y] and in_val:
            seg = proj[v0:y]
            min_v = float(seg.min())
            min_idxs = np.flatnonzero(seg <= min_v + max(1e-6, 0.02 * peak))
            y_c = v0 + int(round(float(min_idxs.mean())))
            candidates.append((y_c, min_v / peak))
            in_val = False
    if in_val:
        seg = proj[v0:hi_y]
        min_v = float(seg.min())
        min_idxs = np.flatnonzero(seg <= min_v + max(1e-6, 0.02 * peak))
        y_c = v0 + int(round(float(min_idxs.mean())))
        candidates.append((y_c, min_v / peak))

    if not candidates:
        return []

    # Verify substantial text ink (>= 25% of peak) both above and below each valley
    valid: List[Tuple[int, float]] = []
    for y_c, depth in candidates:
        above_peak = float(proj[top_y:y_c].max()) if y_c > top_y else 0.0
        below_peak = float(proj[y_c + 1 : bot_y].max()) if y_c + 1 < bot_y else 0.0
        if above_peak >= 0.25 * peak and below_peak >= 0.25 * peak:
            valid.append((y_c, depth))

    if not valid:
        return []

    # Enforce >= 0.75 * est_line_h spacing AND a real verse peak (>= 25% of peak)
    # between every pair of consecutive valleys (keep deeper on conflict).
    spaced: List[Tuple[int, float]] = [valid[0]]
    for y_c, depth in valid[1:]:
        prev_y, prev_d = spaced[-1]
        between_peak = float(proj[prev_y:y_c].max()) if y_c > prev_y else 0.0
        if (y_c - prev_y) < min_spacing or between_peak < 0.25 * peak:
            if depth < prev_d:
                spaced[-1] = (y_c, depth)
        else:
            spaced.append((y_c, depth))

    return spaced


def _estimate_corridor_tilt_deg(
    stats: np.ndarray,
    num_labels: int,
    h: int,
    w: int,
    est_line_h: float,
) -> float:
    """Fast (< 1 ms) robust CC-centroid slope estimator returning local tilt in degrees.

    Pairs each letter-like CC with its nearest right-hand neighbor minimizing
    ``|dy| + 0.15 * dx`` within ``|dy/dx| <= tan(20 deg)`` so stacked multi-verse
    corridors do not cross-pair across verses. Positive angle means text slopes
    downward left-to-right (matching ``cv2.getRotationMatrix2D`` CCW deskew sign).
    """
    pts: List[Tuple[float, float]] = []
    for lbl in range(1, num_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 4 or ch < 4:
            continue
        if ch > 0.75 * h and cw <= max(10, int(0.20 * ch)):
            continue
        if cw >= 2.2 * ch and ch <= 6:
            continue
        if ch < 0.35 * est_line_h or ch > 2.2 * est_line_h:
            continue
        x0 = float(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = float(stats[lbl, cv2.CC_STAT_TOP])
        pts.append((x0 + 0.5 * float(cw), y0 + 0.5 * float(ch)))

    if len(pts) < 4:
        return 0.0

    pts.sort(key=lambda p: p[0])
    dx_min = max(16.0, 0.8 * est_line_h)
    dx_max = max(160.0, 6.5 * est_line_h, min(260.0, 0.30 * float(w)))
    max_slope = math.tan(math.radians(20.0))

    slopes: List[float] = []
    n_pts = len(pts)
    for i in range(n_pts - 1):
        xi, yi = pts[i]
        best_cost = float("inf")
        best_slope: Optional[float] = None
        for j in range(i + 1, n_pts):
            xj, yj = pts[j]
            dx = xj - xi
            if dx < dx_min:
                continue
            if dx > dx_max:
                break
            dy = yj - yi
            abs_dy = abs(dy)
            if abs_dy <= max_slope * dx:
                cost = abs_dy + 0.15 * dx
                if cost < best_cost:
                    best_cost = cost
                    best_slope = dy / dx
        if best_slope is not None:
            slopes.append(best_slope)

    if len(slopes) < 3:
        return 0.0
    return float(math.degrees(math.atan(float(np.median(slopes)))))


def slice_verse_strips(
    corridor_rgb: np.ndarray,
    *,
    max_verses: int = 4,
) -> List[Tuple[np.ndarray, Tuple[float, float]]]:
    """Split a stacked 1-4 verse lyric corridor into clean 1-verse horizontal strips.

    Ignores thin tall vertical stems/barlines spanning > 75% of corridor height
    and uses 3-tile local-minima valley splitting (``< 12%`` of peak, spaced
    ``>= 0.75 * est_line_h``) so tilted corridors and touching descenders/ascenders
    still split cleanly into separate level verse strips.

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

    # 2) Also remove thin tall disconnected components (> 75% height) and 1-px dust,
    #    and estimate single-verse line height from non-flat letter components.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=8)
    comp_hs: List[int] = []
    for lbl in range(1, num_labels):
        comp_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        comp_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if comp_h > 0.75 * h and comp_w <= max(10, int(0.20 * comp_h)):
            clean_u8[labels == lbl] = 0
            stem_mask |= labels == lbl
        elif area <= 1 and h >= 16:
            clean_u8[labels == lbl] = 0
        elif area >= 4 and comp_h >= 4 and not (comp_w >= 2.2 * comp_h and comp_h <= 6):
            comp_hs.append(comp_h)

    row_proj = clean_u8.sum(axis=1)
    active_rows = np.flatnonzero(row_proj > 0)
    if active_rows.size == 0:
        return []

    est_line_h = (
        max(8.0, float(np.percentile(comp_hs, 75)))
        if comp_hs
        else max(8.0, float(active_rows[-1] - active_rows[0] + 1))
    )

    # 2b) Steep local tilt deskew (> 4 deg, clamped +-18 deg) before valley slicing
    bg_rgb = _estimate_border_rgb(rgb)
    tilt_deg = _estimate_corridor_tilt_deg(stats, num_labels, h, w, est_line_h)
    if abs(tilt_deg) > 4.0:
        deskew_deg = float(np.clip(tilt_deg, -18.0, 18.0))
        rot_mat = cv2.getRotationMatrix2D((0.5 * float(w), 0.5 * float(h)), deskew_deg, 1.0)
        rgb = cv2.warpAffine(
            rgb,
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=tuple(int(c) for c in bg_rgb),
        )
        ink = _compute_ink_mask(rgb)
        if not np.any(ink):
            return []
        ink_u8 = ink.astype(np.uint8)
        stem_mask = np.zeros((h, w), dtype=bool)
        if stem_h <= h:
            v_kernel = np.ones((stem_h, 1), dtype=np.uint8)
            tall_stems = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, v_kernel)
            stem_mask |= tall_stems > 0
            clean_u8 = np.where(tall_stems > 0, 0, ink_u8).astype(np.uint8)
        else:
            clean_u8 = ink_u8.copy()
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clean_u8, connectivity=8)
        comp_hs = []
        for lbl in range(1, num_labels):
            comp_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            comp_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if comp_h > 0.75 * h and comp_w <= max(10, int(0.20 * comp_h)):
                clean_u8[labels == lbl] = 0
                stem_mask |= labels == lbl
            elif area <= 1 and h >= 16:
                clean_u8[labels == lbl] = 0
            elif area >= 4 and comp_h >= 4 and not (comp_w >= 2.2 * comp_h and comp_h <= 6):
                comp_hs.append(comp_h)
        row_proj = clean_u8.sum(axis=1)
        active_rows = np.flatnonzero(row_proj > 0)
        if active_rows.size == 0:
            return []
        est_line_h = (
            max(8.0, float(np.percentile(comp_hs, 75)))
            if comp_hs
            else max(8.0, float(active_rows[-1] - active_rows[0] + 1))
        )

    # Erase detected corridor-spanning vertical stems/barlines from output strips
    # so they are not segmented as spurious lyric islands downstream.
    rgb_clean = rgb
    if np.any(stem_mask):
        rgb_clean = rgb.copy()
        rgb_clean[stem_mask] = bg_rgb

    # 3) Tiled local-minima valley detection across 3 horizontal tiles
    num_tiles = 3 if w >= 30 else 1
    tile_edges = [int(round(i * w / num_tiles)) for i in range(num_tiles + 1)]
    total_ink = float(clean_u8.sum())

    tile_valleys: List[Tuple[float, List[Tuple[int, float]]]] = []
    for t in range(num_tiles):
        tx0, tx1 = tile_edges[t], tile_edges[t + 1]
        tile_u8 = clean_u8[:, tx0:tx1]
        if float(tile_u8.sum()) < 0.05 * total_ink:
            continue
        vals = _find_tile_valleys(tile_u8, est_line_h)
        xc = 0.5 * float(tx0 + tx1)
        tile_valleys.append((xc, vals))

    # Build linear seam functions y_seam(x) = slope * x + intercept for each verse boundary
    seams: List[Tuple[float, float, float]] = []  # (slope, intercept, mean_depth)
    if max_verses > 1 and tile_valleys:
        max_k = max(len(vs) for _, vs in tile_valleys)
        if max_k > 0:
            # Anchor on tiles that detected max_k valleys; match partial tiles by nearest y
            full_tiles = [(xc, vs) for xc, vs in tile_valleys if len(vs) == max_k]
            partial_tiles = [(xc, vs) for xc, vs in tile_valleys if 0 < len(vs) < max_k]
            for k_idx in range(max_k):
                pts_x = [xc for xc, _ in full_tiles]
                pts_y = [float(vs[k_idx][0]) for _, vs in full_tiles]
                depths = [float(vs[k_idx][1]) for _, vs in full_tiles]
                ref_y = float(np.median(pts_y))
                for xc, vs in partial_tiles:
                    best_y, best_d = min(vs, key=lambda vd: abs(vd[0] - ref_y))
                    if abs(best_y - ref_y) <= 0.65 * est_line_h:
                        pts_x.append(xc)
                        pts_y.append(float(best_y))
                        depths.append(float(best_d))
                if len(pts_x) >= 2:
                    slope, intercept = np.polyfit(
                        np.asarray(pts_x, dtype=np.float64),
                        np.asarray(pts_y, dtype=np.float64),
                        1,
                    )
                    slope = float(np.clip(slope, -0.12, 0.12))
                    intercept = float(np.mean(pts_y) - slope * np.mean(pts_x))
                else:
                    slope = 0.0
                    intercept = float(pts_y[0])
                seams.append((slope, intercept, float(np.mean(depths))))

            # Ensure seams are ordered top-to-bottom at midpoint x = w/2 and respect max_verses
            mid_x = 0.5 * float(w)
            seams.sort(key=lambda s: s[0] * mid_x + s[1])
            if len(seams) > max_verses - 1:
                # Keep the (max_verses - 1) deepest valleys
                keep_idx = sorted(
                    range(len(seams)),
                    key=lambda idx: seams[idx][2],
                )[: max_verses - 1]
                seams = [seams[idx] for idx in sorted(keep_idx)]

    # 4) Extract each verse band (fast horizontal slice if level; column-rectified if tilted)
    xs_col = np.arange(w, dtype=np.float64)
    seam_arrays: List[np.ndarray] = [
        np.clip(np.round(sl * xs_col + ic).astype(np.int32), 0, h)
        for sl, ic, _ in seams
    ]
    # Enforce monotonic non-crossing seams per column
    for idx in range(1, len(seam_arrays)):
        seam_arrays[idx] = np.maximum(seam_arrays[idx], seam_arrays[idx - 1])

    max_drift = max(
        (int(sa.max() - sa.min()) for sa in seam_arrays),
        default=0,
    )

    out: List[Tuple[np.ndarray, Tuple[float, float]]] = []
    num_bands = len(seam_arrays) + 1

    if max_drift <= 2:
        # Level corridor: fast horizontal slicing with clean non-overlapping padding
        cuts = [0] + [int(round(float(np.median(sa)))) for sa in seam_arrays] + [h]
        band_runs: List[Tuple[int, int, int, int]] = []  # (r0, r1, lo_lim, hi_lim)
        for b in range(num_bands):
            lo_lim, hi_lim = cuts[b], cuts[b + 1]
            if hi_lim <= lo_lim:
                continue
            sub_proj = row_proj[lo_lim:hi_lim]
            nz = np.flatnonzero(sub_proj > 0)
            if nz.size == 0:
                continue
            if num_bands > 1 and float(sub_proj.sum()) < 0.02 * total_ink:
                continue
            r0 = lo_lim + int(nz[0])
            r1 = lo_lim + int(nz[-1]) + 1
            band_runs.append((r0, r1, lo_lim, hi_lim))

        for r0, r1, lo_lim, hi_lim in band_runs:
            rh = r1 - r0
            pad = min(max(3, int(round(0.15 * rh))), 10)
            y0 = max(lo_lim, r0 - pad)
            y1 = min(hi_lim, r1 + pad)
            if y1 <= y0:
                continue
            strip = rgb_clean[y0:y1, :, :].copy()
            out.append((strip, (float(y0) / float(h), float(y1) / float(h))))
    else:
        # Tilted corridor: rectify each verse along its fitted linear seam slope so
        # cross-verse ink never contaminates adjacent strips.
        mean_slope = float(np.median([sl for sl, _, _ in seams])) if seams else 0.0
        mid_x = 0.5 * float(w)
        col_shifts = np.round(-mean_slope * (xs_col - mid_x)).astype(np.int32)
        min_sh = int(col_shifts.min())
        max_sh = int(col_shifts.max())
        rect_h = h + (max_sh - min_sh)
        y_offset = -min_sh

        for b in range(num_bands):
            y_top_col = np.zeros(w, dtype=np.int32) if b == 0 else seam_arrays[b - 1]
            y_bot_col = np.full(w, h, dtype=np.int32) if b == num_bands - 1 else seam_arrays[b]

            band_canvas = np.empty((rect_h, w, 3), dtype=np.uint8)
            band_canvas[:, :, :] = bg_rgb
            band_ink = np.zeros((rect_h, w), dtype=np.uint8)

            for x in range(w):
                yt = int(y_top_col[x])
                yb = int(y_bot_col[x])
                if yb <= yt:
                    continue
                sh = int(col_shifts[x]) + y_offset
                dst0 = yt + sh
                dst1 = yb + sh
                band_canvas[dst0:dst1, x, :] = rgb_clean[yt:yb, x, :]
                band_ink[dst0:dst1, x] = clean_u8[yt:yb, x]

            b_proj = band_ink.sum(axis=1)
            nz = np.flatnonzero(b_proj > 0)
            if nz.size == 0:
                continue
            if num_bands > 1 and float(b_proj.sum()) < 0.02 * total_ink:
                continue
            r0 = int(nz[0])
            r1 = int(nz[-1]) + 1
            rh = r1 - r0
            pad = min(max(3, int(round(0.15 * rh))), 10)
            y0 = max(0, r0 - pad)
            y1 = min(rect_h, r1 + pad)
            if y1 <= y0:
                continue
            strip = band_canvas[y0:y1, :, :].copy()

            # Report normalized vertical bounds at midpoint x = w/2
            mid_y0 = float(np.clip(y0 - y_offset, 0, h)) / float(h)
            mid_y1 = float(np.clip(y1 - y_offset, 0, h)) / float(h)
            if mid_y1 <= mid_y0:
                mid_y0 = float(y_top_col[w // 2]) / float(h)
                mid_y1 = float(y_bot_col[w // 2]) / float(h)
            out.append((strip, (mid_y0, mid_y1)))

    return out


# ---------------------------------------------------------------------------
# 2. Single-Verse Segmentation (Syllables, Hyphens, Melismas)
# ---------------------------------------------------------------------------


def segment_lyric_strip(strip_rgb: np.ndarray) -> List[LyricIsland]:
    """Segment a 1-verse lyric strip into sorted syllable islands.

    Preserves vertically overlapping glyph parts (``i``/``j`` dots, ``ä``/``ö``/
    ``ü``/``é`` diacritics) using resolution-scaled tolerance and vertical
    separation, uses column-ink overlap to avoid fusing slanted italic letters,
    strictly guards isolated ``-`` hyphens (L/R gaps, width cap, single vertical
    ink run) and ``___`` melisma underscores, drops flat top-edge artifacts,
    groups letters via adaptive 1D Otsu gap thresholding clamped to
    ``[0.25, 0.55] * p80_char_h`` with trailing-punctuation attachment, and
    returns sorted ``kind="syllable"`` islands with exact ``x_center_norm``.
    """
    rgb = _ensure_rgb_uint8(strip_rgb)
    if rgb is None:
        return []
    h, w = rgb.shape[:2]

    ink = _compute_ink_mask(rgb)
    if not np.any(ink):
        return []

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8
    )

    # Each entry: (box [x0, y0, x1, y1], set_of_cc_labels)
    raw_items: List[Tuple[List[int], List[int]]] = []
    for lbl in range(1, num_labels):
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area <= 1 and h >= 16:
            continue
        raw_items.append(([x0, y0, x0 + cw, y0 + ch], [lbl]))

    if not raw_items:
        return []

    # Preliminary height estimate (excluding very flat strokes) to guard melismas
    max_raw_h = max(b[3] - b[1] for b, _ in raw_items)
    non_flat_raw = [
        b[3] - b[1]
        for b, _ in raw_items
        if not ((b[2] - b[0]) >= 2.0 * (b[3] - b[1]) and (b[3] - b[1]) <= 0.40 * max_raw_h)
    ]
    est_h = float(np.median(non_flat_raw)) if non_flat_raw else float(max_raw_h)
    est_h = max(4.0, est_h)
    diacritic_tol = max(1, int(0.12 * est_h))

    def _is_long_horizontal(box: List[int]) -> bool:
        bw = box[2] - box[0]
        bh = max(1, box[3] - box[1])
        return (bw >= 4.0 * bh or bw >= 1.8 * est_h) and bh <= 0.35 * est_h

    def _is_small_mark(box: List[int]) -> bool:
        bw = box[2] - box[0]
        bh = box[3] - box[1]
        return bh <= 0.45 * est_h and bw <= 0.70 * est_h

    def _vertically_separated(b1: List[int], b2: List[int]) -> bool:
        """Require vertical separation above/below x-height before merging diacritics."""
        y_ov = min(b1[3], b2[3]) - max(b1[1], b2[1])
        min_h = max(1, min(b1[3] - b1[1], b2[3] - b2[1]))
        if y_ov <= int(round(0.25 * min_h)):
            return True
        # Also allow when the smaller box sits cleanly in the upper/lower 35% of the taller box
        small, tall = (b1, b2) if (b1[3] - b1[1]) <= (b2[3] - b2[1]) else (b2, b1)
        th = max(1, tall[3] - tall[1])
        return small[3] <= tall[1] + 0.35 * th or small[1] >= tall[3] - 0.35 * th

    def _col_ink_overlap(
        b1: List[int], lbls1: List[int], b2: List[int], lbls2: List[int]
    ) -> int:
        """Count columns where BOTH components actually contain ink pixels."""
        ox0 = max(b1[0], b2[0])
        ox1 = min(b1[2], b2[2])
        if ox1 <= ox0:
            return 0
        oy0 = min(b1[1], b2[1])
        oy1 = max(b1[3], b2[3])
        sub = labels[oy0:oy1, ox0:ox1]
        m1 = np.isin(sub, lbls1).any(axis=0)
        m2 = np.isin(sub, lbls2).any(axis=0)
        return int(np.count_nonzero(m1 & m2))

    def _can_merge_parts(
        b1: List[int], lbls1: List[int], b2: List[int], lbls2: List[int]
    ) -> int:
        """Return positive merge score if two CC groups belong to the same glyph, else 0."""
        if _is_long_horizontal(b1) or _is_long_horizontal(b2):
            return 0
        small_either = _is_small_mark(b1) or _is_small_mark(b2)
        if small_either and _vertically_separated(b1, b2):
            ov = min(b1[2] + diacritic_tol, b2[2] + diacritic_tol) - max(
                b1[0] - diacritic_tol, b2[0] - diacritic_tol
            )
            return ov if ov > 0 else 0

        # Non-diacritic parts: use column-ink overlap rather than raw bbox overlap
        # so slanted italic glyphs whose bboxes graze each other stay separate,
        # while truly vertically stacked strokes (e.g. '=', ':', broken stems) merge.
        ink_ov = _col_ink_overlap(b1, lbls1, b2, lbls2)
        min_w = max(1, min(b1[2] - b1[0], b2[2] - b2[0]))
        if ink_ov >= max(1, int(round(0.45 * min_w))):
            return ink_ov
        return 0

    # Pass 1: merge vertically overlapping glyph parts (diacritics, i/j dots, stacked strokes)
    raw_items.sort(key=lambda item: (item[0][0], item[0][1]))
    merged_items: List[Tuple[List[int], List[int]]] = []
    for box, lbls in raw_items:
        if _is_long_horizontal(box):
            merged_items.append((box, lbls))
            continue

        best_idx = -1
        best_score = 0
        for idx, (mb, mlbls) in enumerate(merged_items):
            score = _can_merge_parts(box, lbls, mb, mlbls)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            mb, mlbls = merged_items[best_idx]
            mb[0] = min(mb[0], box[0])
            mb[1] = min(mb[1], box[1])
            mb[2] = max(mb[2], box[2])
            mb[3] = max(mb[3], box[3])
            mlbls.extend(lbls)
        else:
            merged_items.append((box, lbls))

    # Pass 2: catch any small diacritic mark that appeared before its base letter
    merged_items.sort(key=lambda item: (item[0][0], item[0][1]))
    glyph_items: List[Tuple[List[int], List[int]]] = []
    for box, lbls in merged_items:
        if not glyph_items:
            glyph_items.append((box, lbls))
            continue
        prev_box, prev_lbls = glyph_items[-1]
        if _can_merge_parts(box, lbls, prev_box, prev_lbls) > 0:
            prev_box[0] = min(prev_box[0], box[0])
            prev_box[1] = min(prev_box[1], box[1])
            prev_box[2] = max(prev_box[2], box[2])
            prev_box[3] = max(prev_box[3], box[3])
            prev_lbls.extend(lbls)
        else:
            glyph_items.append((box, lbls))

    glyphs = [b for b, _ in glyph_items]

    # Compute letter-band geometry from non-flat glyphs
    letter_glyphs = [
        g
        for g in glyphs
        if not ((g[2] - g[0]) >= 1.5 * max(1, g[3] - g[1]) and (g[3] - g[1]) <= 0.38 * est_h)
    ]
    if not letter_glyphs:
        letter_glyphs = glyphs

    letter_hs = [g[3] - g[1] for g in letter_glyphs]
    med_char_h = max(4.0, float(np.median(letter_hs)))
    p80_char_h = max(4.0, float(np.percentile(letter_hs, 80)))
    band_y0 = float(np.percentile([g[1] for g in letter_glyphs], 20))
    band_y1 = float(np.percentile([g[3] for g in letter_glyphs], 85))
    band_h = max(med_char_h, band_y1 - band_y0, 1.0)

    # First filter out flat top-edge artifacts (e.g. dipping slurs / staff fragments)
    # so they neither become false syllables nor distort hyphen L/R gaps.
    kept_glyphs: List[List[int]] = []
    for g in glyphs:
        gw = g[2] - g[0]
        gh = max(1, g[3] - g[1])
        yc_rel = (0.5 * (g[1] + g[3]) - band_y0) / band_h
        if yc_rel < 0.22 and gw >= 2.0 * gh:
            continue
        kept_glyphs.append(g)

    if not kept_glyphs:
        return []

    # Classify each glyph as "melisma", "hyphen", or "letter"
    tagged: List[Tuple[str, List[int]]] = []
    min_hyphen_gap = 0.25 * med_char_h
    for idx, g in enumerate(kept_glyphs):
        gw = g[2] - g[0]
        gh = max(1, g[3] - g[1])
        yc_rel = (0.5 * (g[1] + g[3]) - band_y0) / band_h

        is_melisma = (
            (gw >= 4.0 * gh or gw >= 1.8 * med_char_h)
            and gh <= 0.32 * med_char_h
            and yc_rel >= 0.60
        )
        left_gap = float(g[0] - kept_glyphs[idx - 1][2]) if idx > 0 else float("inf")
        right_gap = (
            float(kept_glyphs[idx + 1][0] - g[2])
            if idx + 1 < len(kept_glyphs)
            else float("inf")
        )
        is_hyphen = (
            not is_melisma
            and gw >= 1.5 * gh
            and gh <= 0.38 * med_char_h
            and gw <= 1.0 * med_char_h
            and 0.25 <= yc_rel <= 0.75
            and left_gap >= min_hyphen_gap
            and right_gap >= min_hyphen_gap
            and _has_single_vertical_run(ink[g[1] : g[3], g[0] : g[2]])
        )
        if is_melisma:
            tagged.append(("melisma", g))
        elif is_hyphen:
            tagged.append(("hyphen", g))
        else:
            tagged.append(("letter", g))

    # Adaptive 1D Otsu gap threshold clamped to [0.25, 0.55] * p80_char_h
    lo_gap = max(3.0, 0.25 * p80_char_h)
    hi_gap = max(lo_gap + 1.0, 0.55 * p80_char_h)
    letter_gaps: List[float] = []
    for idx in range(len(tagged) - 1):
        k0, b0 = tagged[idx]
        k1, b1 = tagged[idx + 1]
        if k0 == "letter" and k1 == "letter":
            g_val = float(b1[0] - b0[2])
            if g_val > 0.0:
                letter_gaps.append(g_val)

    otsu_t = _otsu_1d_threshold(letter_gaps) if len(letter_gaps) >= 3 else None
    if otsu_t is not None:
        gap_thresh = float(np.clip(otsu_t, lo_gap, hi_gap))
    else:
        gap_thresh = float(np.clip(0.32 * p80_char_h, lo_gap, hi_gap))
    punct_max_gap = max(gap_thresh, 0.45 * est_h)

    def _is_trailing_punct(idx: int, box: List[int]) -> bool:
        """Detect small trailing punctuation (., ';:!?) to keep attached to its syllable."""
        bw = box[2] - box[0]
        bh = max(1, box[3] - box[1])
        if bw <= 0.42 * est_h and bh <= 0.55 * est_h:
            return True
        # Narrow 2-run punctuation ('!', '?') at end of a syllable/word
        if bw <= 0.45 * est_h and not _has_single_vertical_run(
            ink[box[1] : box[3], box[0] : box[2]]
        ):
            if idx + 1 >= len(tagged):
                return True
            nk, nb = tagged[idx + 1]
            if nk != "letter" or float(nb[0] - box[2]) > gap_thresh:
                return True
        return False

    # Group close letters into syllables while keeping hyphens/melismas & wide gaps separate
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

    for idx, (kind, box) in enumerate(tagged):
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
            else:
                gap = float(box[0] - cur_syl[2])
                if gap <= gap_thresh or (gap <= punct_max_gap and _is_trailing_punct(idx, box)):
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

    syl_hs = [max(1, s.y1 - s.y0) for s in syllables]
    med_h = max(8.0, float(np.median(syl_hs)))
    intra_gap = max(1, int(0.06 * med_h))
    word_gap = max(8, int(0.55 * med_h))
    hyphen_w = max(5, int(0.32 * med_h))
    hyphen_h = max(2, int(0.10 * med_h))
    hyphen_pad = max(2, int(0.12 * med_h))

    # Perspective scale gradient normalization: when p90_h / p10_h > 1.35,
    # resize syllables deviating > 15% from med_h (clamped [0.65x, 1.8x]) to med_h.
    syl_scales: List[float] = [1.0] * len(syllables)
    if len(syllables) >= 3:
        p10_h = max(1.0, float(np.percentile(syl_hs, 10)))
        p90_h = float(np.percentile(syl_hs, 90))
        if (p90_h / p10_h) > 1.35:
            for idx, sh in enumerate(syl_hs):
                if abs(float(sh) - med_h) / med_h > 0.15:
                    syl_scales[idx] = float(np.clip(med_h / float(sh), 0.65, 1.80))

    eff_chs = [max(1, int(round(max(1, s.y1 - s.y0) * sc))) for s, sc in zip(syllables, syl_scales)]
    eff_cws = [max(1, int(round(max(1, s.x1 - s.x0) * sc))) for s, sc in zip(syllables, syl_scales)]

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

    shifted_y1 = [s.y1 + sh for s, sh in zip(syllables, y_shifts)]
    shifted_y0 = [sy1 - ech for sy1, ech in zip(shifted_y1, eff_chs)]
    min_sy0 = min(shifted_y0)
    max_sy1 = max(shifted_y1)
    content_h = max(1, max_sy1 - min_sy0)
    pad_y = max(pad_px, int(round(0.35 * med_h)))
    canvas_h = content_h + 2 * pad_y

    # Pre-compute total canvas width
    cur_x = pad_px
    flat_w_idx = 0
    for g_idx, grp in enumerate(raw_groups):
        if g_idx > 0:
            cur_x += word_gap
        for s_idx, _syl in enumerate(grp):
            if s_idx > 0:
                if strip_hyphens:
                    cur_x += intra_gap
                else:
                    cur_x += hyphen_pad + hyphen_w + hyphen_pad
            cur_x += eff_cws[flat_w_idx]
            flat_w_idx += 1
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
            sc = syl_scales[syl_flat_idx]
            if sc != 1.0:
                target_w = eff_cws[syl_flat_idx]
                target_h = eff_chs[syl_flat_idx]
                interp = cv2.INTER_CUBIC if sc > 1.0 else cv2.INTER_AREA
                crop = cv2.resize(crop, (target_w, target_h), interpolation=interp)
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


def _strip_leading_verse_number_syllables(
    syllables: List[RecoveredSyllable],
) -> List[RecoveredSyllable]:
    """Strip a leading verse number (e.g. ``1.``, ``2)``, isolated ``1``) from recovered syllables."""
    if not syllables:
        return syllables
    first = syllables[0]
    txt = first.text.strip()
    # Case 1: isolated leftmost short single-slot island matching ^\d+[.)]?$
    if first.affix == "single" and len(syllables) > 1 and _VERSE_NUM_ONLY_RE.match(txt):
        return syllables[1:]
    # Case 2: leading "1. " / "2) " prefix attached to the first lyric syllable
    if _VERSE_NUM_PREFIX_RE.match(txt):
        stripped = _VERSE_NUM_PREFIX_RE.sub("", txt, count=1).strip()
        if stripped:
            out = list(syllables)
            out[0] = RecoveredSyllable(
                text=stripped,
                affix=first.affix,
                x_center_norm=first.x_center_norm,
                has_melisma=first.has_melisma,
            )
            return out
    return syllables


def _is_vowel_cluster(cluster: str) -> bool:
    return bool(cluster) and _has_vowel(cluster)


def _right_starts_with_cv(right_clusters: Sequence[str]) -> bool:
    """Return True if ``right_clusters`` begins with an onset consonant/digraph + vowel."""
    if len(right_clusters) < 2:
        return False
    if _is_vowel_cluster(right_clusters[0]):
        return False
    # Check multi-char indivisible digraph onsets (e.g. "schö", "chen", "the")
    joined = "".join(right_clusters).lower()
    for dg in _INDIVISIBLE_DIGRAPHS:
        if joined.startswith(dg):
            rem = joined[len(dg) :]
            return bool(rem) and _has_vowel(rem[0])
    return _is_vowel_cluster(right_clusters[1])


def _splits_indivisible_digraph(clusters: Sequence[str], cut_idx: int) -> bool:
    """Return True if cutting ``clusters`` at ``cut_idx`` splits an indivisible digraph."""
    if cut_idx <= 0 or cut_idx >= len(clusters):
        return False
    # Map cluster index -> char offset in lowercased joined string
    offsets: List[int] = [0]
    parts: List[str] = []
    for c in clusters:
        parts.append(c.lower())
        offsets.append(offsets[-1] + len(c))
    word_low = "".join(parts)
    cut_char = offsets[cut_idx]
    for dg in _INDIVISIBLE_DIGRAPHS:
        dg_len = len(dg)
        start = max(0, cut_char - dg_len + 1)
        end = min(len(word_low) - dg_len, cut_char - 1)
        for pos in range(start, end + 1):
            if word_low[pos : pos + dg_len] == dg:
                return True
    return False


def _split_word_into_slots(
    word: str,
    slots: Sequence[StitchedSyllableSlot],
) -> Optional[List[str]]:
    """Split a recognized word into ``len(slots)`` non-empty syllable strings.

    Uses proportional glyph-advance-width targeting plus a zero-dep Maximal
    Onset / digraph-protection soft tie-breaker within ``±1`` grapheme cluster
    (penalizing splits through ``sch``/``ch``/``ck``/``th``/``sh``/``gn``/``gl``/
    ``qu``/``ph``, apostrophes, and vowelless chunks, and rewarding clean
    ``V|CV`` and ``VC|CV`` boundaries).
    """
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
    if n == k:
        return list(clusters)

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

    # Maximal Onset / Digraph-Protection soft tie-breaker within +-1 cluster
    word_has_vowel = _has_vowel(clean_word)
    for b in range(1, k):
        target_frac = float(sum(s_widths[:b])) / total_sw
        cur_p = cuts[b]
        lo_bound = cuts[b - 1]
        hi_bound = cuts[b + 1]
        base_err = abs((cum_cw[cur_p] / total_cw) - target_frac)

        best_p = cur_p
        best_score = float("inf")
        for cand_p in (cur_p - 1, cur_p, cur_p + 1):
            if cand_p <= lo_bound or cand_p >= hi_bound:
                continue
            w_err = abs((cum_cw[cand_p] / total_cw) - target_frac)
            if cand_p != cur_p and w_err > base_err + 0.08:
                continue

            left_c = clusters[lo_bound:cand_p]
            right_c = clusters[cand_p:hi_bound]
            left_s = "".join(left_c)
            right_s = "".join(right_c)

            penalty = 0.0
            # Penalize splitting indivisible digraphs/trigraphs
            if _splits_indivisible_digraph(clusters, cand_p):
                penalty += 0.06
            # Penalize splitting immediately across FR/IT apostrophes (l'|a or l|'a)
            if (left_s and left_s[-1] in _APOSTROPHES) or (
                right_s and right_s[0] in _APOSTROPHES
            ):
                penalty += 0.06
            # Penalize vowelless chunks (gentle so all-consonant slots aren't overridden)
            if word_has_vowel:
                if not _has_vowel(left_s):
                    penalty += 0.04
                if not _has_vowel(right_s):
                    penalty += 0.04
            # Reward clean V|CV and VC|CV Maximal Onset boundaries
            if _right_starts_with_cv(right_c):
                if _is_vowel_cluster(left_c[-1]):
                    penalty -= 0.022
                elif len(left_c) >= 2 and _is_vowel_cluster(left_c[-2]):
                    penalty -= 0.018

            score = w_err + penalty
            if score < best_score - 1e-9 or (
                abs(score - best_score) <= 1e-9 and cand_p == cur_p
            ):
                best_score = score
                best_p = cand_p
        cuts[b] = best_p

    return ["".join(clusters[cuts[i] : cuts[i + 1]]) for i in range(k)]


def split_ocr_text_to_syllables(
    ocr_text: str,
    word_groups: Sequence[StitchedWordGroup],
) -> Optional[List[RecoveredSyllable]]:
    """Map OCR output text back to exact syllables, affixes, and note x-centers.

    Applies multilingual rules (FR/IT apostrophes kept word-internal, elision
    slur ``‿`` never split, CJK 1 grapheme cluster = 1 syllable with
    hyphen-chaining disabled) and strips leading verse numbers (``1.``, ``2.``).
    Returns ``None`` on unresolvable word-count mismatch so callers never
    corrupt note alignment.
    """
    if not word_groups:
        return []
    if not ocr_text:
        return None

    norm = unicodedata.normalize("NFC", str(ocr_text))
    # Keep elision slur ‿ attached to both flanking syllables even if OCR inserted spaces
    norm = _ELISION_SPACE_RE.sub(_ELISION_SLUR, norm)
    raw_tokens = [t for t in _WS_RE.split(norm.strip()) if t]
    ocr_words = [t for t in raw_tokens if not _DASH_ONLY_RE.match(t)]
    if not ocr_words:
        return None

    # Strip leading verse-number prefix when OCR emitted "1. Hallelujah" vs 2 word groups
    total_syllables = sum(len(g.slots) for g in word_groups)
    if (
        len(ocr_words) > 1
        and _VERSE_NUM_PUNCT_ONLY_RE.match(ocr_words[0])
        and len(ocr_words) - 1 in (len(word_groups), total_syllables)
    ):
        ocr_words = ocr_words[1:]
    elif ocr_words and _VERSE_NUM_PREFIX_RE.match(ocr_words[0]):
        cleaned_first = _VERSE_NUM_PREFIX_RE.sub("", ocr_words[0], count=1).strip()
        if cleaned_first:
            ocr_words[0] = cleaned_first

    # Re-join FR/IT apostrophe splits if OCR inserted a space (e.g. "l' amor" -> "l'amor")
    if len(ocr_words) > len(word_groups):
        rejoined = _APOS_SPACE_RE.sub(r"\1\2", " ".join(ocr_words))
        cand_words = [t for t in _WS_RE.split(rejoined.strip()) if t and not _DASH_ONLY_RE.match(t)]
        if len(cand_words) in (len(word_groups), total_syllables):
            ocr_words = cand_words

    # Multilingual CJK rule: 1 grapheme cluster (fusing small kana ゃゅょっー) = 1 syllable,
    # with hyphen-chaining disabled (all affixes = "single").
    if _is_cjk_text(" ".join(ocr_words)):
        flat_slots = [slot for grp in word_groups for slot in grp.slots]
        # Strip leading verse number token if present before CJK text
        cjk_words = list(ocr_words)
        stripped_verse_num = False
        if len(cjk_words) > 1 and _VERSE_NUM_ONLY_RE.match(cjk_words[0]):
            cjk_words = cjk_words[1:]
            stripped_verse_num = True
        cjk_stream = re.sub(r"[-–—_\s]+", "", "".join(cjk_words))
        cjk_clusters = _split_grapheme_clusters(cjk_stream)
        if (
            stripped_verse_num
            and len(flat_slots) > 1
            and word_groups[0].slots[0].affix == "single"
            and len(cjk_clusters) == len(flat_slots) - 1
        ):
            flat_slots = flat_slots[1:]
        if len(cjk_clusters) == len(flat_slots):
            return [
                RecoveredSyllable(
                    text=cl,
                    affix="single",
                    x_center_norm=slot.orig_x_center_norm,
                    has_melisma=slot.has_melisma,
                )
                for cl, slot in zip(cjk_clusters, flat_slots)
            ]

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
        return _strip_leading_verse_number_syllables(recovered)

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
        return _strip_leading_verse_number_syllables(recovered)

    # Safe fallback: never misalign notes on ambiguous word counts
    return None


def _map_dst_x_to_orig_norm(
    mean_dst_x: float,
    slot: StitchedSyllableSlot,
    orig_strip_w: Optional[float],
) -> float:
    """Map a character x-coordinate inside ``[slot.dst_x0, slot.dst_x1]`` back to normalized original strip x."""
    dst_w = max(1.0, float(slot.dst_x1 - slot.dst_x0))
    frac = max(0.0, min(1.0, (float(mean_dst_x) - float(slot.dst_x0)) / dst_w))
    orig_x = float(slot.orig_x0) + frac * float(max(1, slot.orig_x1 - slot.orig_x0))
    if orig_strip_w is not None and orig_strip_w > 1.0:
        return max(0.0, min(1.0, orig_x / float(orig_strip_w)))
    # Infer strip width from slot.orig_x_center_norm when available
    orig_mid = 0.5 * float(slot.orig_x0 + slot.orig_x1)
    if slot.orig_x_center_norm > 1e-4 and orig_mid > 1.0:
        inferred_w = orig_mid / float(slot.orig_x_center_norm)
        if inferred_w > 1.0:
            return max(0.0, min(1.0, orig_x / inferred_w))
    return float(slot.orig_x_center_norm)


def _split_slot_chars_into_syllables(
    slot_chars: Sequence[Tuple[str, float]],
    slot: StitchedSyllableSlot,
    *,
    is_cjk: bool,
    orig_strip_w: Optional[float],
) -> List[RecoveredSyllable]:
    """Split a slot's ``(char, x_px)`` pairs into 1+ ``RecoveredSyllable`` items.

    When a single island holds one syllable (normal case), returns a single
    ``RecoveredSyllable`` with ``slot.affix`` and ``slot.orig_x_center_norm``.
    When tight engraving merged multiple space- or hyphen-separated syllables
    into one wide island, splits them cleanly and interpolates each sub-syllable's
    normalized x-center back into the original strip.
    """
    # Trim leading/trailing whitespace
    lo = 0
    hi = len(slot_chars)
    while lo < hi and slot_chars[lo][0].isspace():
        lo += 1
    while hi > lo and slot_chars[hi - 1][0].isspace():
        hi -= 1
    trimmed = slot_chars[lo:hi]
    if not trimmed:
        return [
            RecoveredSyllable(
                text="",
                affix="single" if is_cjk else slot.affix,
                x_center_norm=slot.orig_x_center_norm,
                has_melisma=slot.has_melisma,
            )
        ]

    # Split into word runs on whitespace, then hyphen-separated syllable runs inside each word
    word_runs: List[List[Tuple[str, float]]] = []
    cur_word: List[Tuple[str, float]] = []
    for ch, x_px in trimmed:
        if ch.isspace():
            if cur_word:
                word_runs.append(cur_word)
                cur_word = []
        else:
            cur_word.append((ch, x_px))
    if cur_word:
        word_runs.append(cur_word)

    # Split each word run on internal hyphens (- / – / —)
    sub_items: List[Tuple[str, str, float]] = []  # (text, affix_hint, mean_x)
    for w_run in word_runs:
        syl_runs: List[List[Tuple[str, float]]] = []
        cur_syl: List[Tuple[str, float]] = []
        for ch, x_px in w_run:
            if _DASH_ONLY_RE.match(ch):
                if cur_syl:
                    syl_runs.append(cur_syl)
                    cur_syl = []
            else:
                cur_syl.append((ch, x_px))
        if cur_syl:
            syl_runs.append(cur_syl)
        if not syl_runs:
            continue
        k = len(syl_runs)
        for s_i, s_run in enumerate(syl_runs):
            txt = unicodedata.normalize("NFC", "".join(c for c, _ in s_run))
            if not txt:
                continue
            mx = float(sum(x for _, x in s_run)) / float(len(s_run))
            if k == 1:
                afx = "single"
            elif s_i == 0:
                afx = "begin"
            elif s_i == k - 1:
                afx = "end"
            else:
                afx = "middle"
            sub_items.append((txt, afx, mx))

    if not sub_items:
        return [
            RecoveredSyllable(
                text="",
                affix="single" if is_cjk else slot.affix,
                x_center_norm=slot.orig_x_center_norm,
                has_melisma=slot.has_melisma,
            )
        ]

    if len(sub_items) == 1:
        return [
            RecoveredSyllable(
                text=sub_items[0][0],
                affix="single" if is_cjk else slot.affix,
                x_center_norm=slot.orig_x_center_norm,
                has_melisma=slot.has_melisma,
            )
        ]

    out: List[RecoveredSyllable] = []
    for idx_sub, (txt, afx, mx) in enumerate(sub_items):
        out.append(
            RecoveredSyllable(
                text=txt,
                affix="single" if is_cjk else afx,
                x_center_norm=_map_dst_x_to_orig_norm(mx, slot, orig_strip_w),
                has_melisma=slot.has_melisma if idx_sub == len(sub_items) - 1 else False,
            )
        )
    return out


def split_ocr_chars_by_x(
    chars_with_x: Sequence[Tuple[str, float]],
    word_groups: Sequence[StitchedWordGroup],
    *,
    orig_strip_w: Optional[int] = None,
) -> List[RecoveredSyllable]:
    """Assign exact ``(char, x_px)`` pairs (e.g. CTC frame peaks or char boxes)
    directly to the stitched syllable slot ``[dst_x0, dst_x1]`` containing ``x_px``.

    100% font- and width-independent when character x-coordinates are available.
    Characters whose ``x_px`` falls slightly in a kerning gap are snapped to the
    nearest slot; internal spaces/hyphens inside a merged multi-word island split
    cleanly with interpolated ``x_center_norm``; out-of-slot hyphens/underscores
    are ignored.
    """
    flat_slots: List[StitchedSyllableSlot] = [
        slot for grp in word_groups for slot in grp.slots
    ]
    if not flat_slots:
        return []

    buckets: List[List[Tuple[str, float]]] = [[] for _ in flat_slots]
    for raw_ch, raw_x in chars_with_x:
        ch = str(raw_ch)
        if not ch:
            continue
        x = float(raw_x)

        # Direct containment check first
        matched_idx = -1
        for idx, slot in enumerate(flat_slots):
            if float(slot.dst_x0) <= x <= float(slot.dst_x1):
                matched_idx = idx
                break

        if matched_idx < 0:
            # Ignore inter-slot whitespace or stray hyphens/underscores in gaps
            if ch.isspace() or _DASH_ONLY_RE.match(ch):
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

        buckets[matched_idx].append((ch, x))

    all_text_sample = " ".join("".join(c for c, _ in b) for b in buckets)
    is_cjk = _is_cjk_text(all_text_sample)
    orig_w_f = float(orig_strip_w) if orig_strip_w is not None and orig_strip_w > 0 else None

    recovered: List[RecoveredSyllable] = []
    for slot_chars, slot in zip(buckets, flat_slots):
        recovered.extend(
            _split_slot_chars_into_syllables(
                slot_chars,
                slot,
                is_cjk=is_cjk,
                orig_strip_w=orig_w_f,
            )
        )
    return _strip_leading_verse_number_syllables(recovered)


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
    recognize_char_x_fn: Optional[
        Callable[[np.ndarray], Tuple[str, float, List[Tuple[str, float]]]]
    ] = None,
) -> Tuple[List[List[RecoveredSyllable]], Dict[str, Any]]:
    """Run full lyric corridor OCR: verse slicing -> stitching -> OCR -> syllable recovery.

    When ``recognize_char_x_fn`` is provided and returns non-empty
    ``chars_with_x`` (``[(char, x_px), ...]``), maps characters directly onto
    stitched ``[dst_x0, dst_x1]`` slots via ``split_ocr_chars_by_x`` (zero
    font-width assumptions), falling back to ``split_ocr_text_to_syllables``
    only if ``chars_with_x`` is empty or fails to populate all slots.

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
        chars_with_x: List[Tuple[str, float]] = []
        if recognize_char_x_fn is not None:
            ocr_text, ocr_conf, raw_cx = recognize_char_x_fn(compacted.image_rgb)
            chars_with_x = list(raw_cx) if raw_cx else []
        else:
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

        syllables: Optional[List[RecoveredSyllable]] = None
        align_method = "text"
        if chars_with_x:
            try:
                cand_syls = split_ocr_chars_by_x(
                    chars_with_x,
                    compacted.word_groups,
                    orig_strip_w=int(strip_rgb.shape[1]),
                )
                non_empty_syls = [s for s in cand_syls if s.text]
                if non_empty_syls:
                    syllables = non_empty_syls
                    align_method = "ctc_x"
            except Exception:
                syllables = None

        if syllables is None:
            syllables = split_ocr_text_to_syllables(ocr_text_str, compacted.word_groups)
            align_method = "text"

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
                "align_method": align_method,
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
