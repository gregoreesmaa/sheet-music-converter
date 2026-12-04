#!/usr/bin/env python3
"""EXP-U08 Phase 0 — Sub-Millisecond Staff-Relative Semantic Rasterizer + 1D-DTW
Analysis-by-Synthesis Verifier (`SA-AbS`) for label-free OMR RLVR & MBR reranking.

Architecture:
1. Image-side (computed ONCE per page and cached across all N rollouts):
   - Fast integral-image Sauvola adaptive binarization (pure NumPy) with dark-desk border masking.
   - Horizontal projection system-band extraction + valley splitting + staff-line attenuation.
   - Per-system 12-channel staff-relative column descriptors:
       ch 0..8 : 9-bin vertical staff-relative ink/notehead histogram (top->bottom)
       ch 9    : vertical barline continuity energy
       ch 10   : upper/lower beam & flag density
       ch 11   : total column ink density
2. Rollout-side (`< 1-2 ms` per rollout on CPU, pure NumPy):
   - Parses `bekern-full` tokens (`<sys>`, `<staff>`, `clef-*`, `bar*`, durations,
     pitch-step/octave, `chord`, `rest`, `bar-rest`) into per-system 12-channel
     staff-relative column descriptors, stacking multi-staff `<staff>` streams
     **vertically** across the system band (matching true score geometry).
   - Aligns predicted vs observed systems with Sakoe-Chiba banded 1D-DTW on
     vectorized cosine distance + scale-invariant ink-mass conservation +
     barline/system parity.
"""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants & Token Maps
# ---------------------------------------------------------------------------

N_PITCH_BINS = 9
N_CHANNELS = 12  # 9 pitch bins + barline + beam + total ink density

STAFF_STEP_MIN = -4.0
STAFF_STEP_MAX = 12.0

STEP_TO_DIATONIC: Dict[str, int] = {
    "C": 0,
    "D": 1,
    "E": 2,
    "F": 3,
    "G": 4,
    "A": 5,
    "B": 6,
}

CLEF_BASE_DIATONIC: Dict[str, int] = {
    "G": 4 * 7 + 4,  # G4 = 32
    "F": 3 * 7 + 3,  # F3 = 24
    "C": 4 * 7 + 0,  # C4 = 28
    "p": 4 * 7 + 4,
    "T": 4 * 7 + 4,
}

FILLED_DURS = frozenset({"quarter", "eighth", "16th", "32nd", "64th", "128th"})
HOLLOW_DURS = frozenset({"whole", "half", "breve", "long"})
BEAMED_DURS = frozenset({"eighth", "16th", "32nd", "64th", "128th"})
STEMMED_DURS = frozenset({"half", "quarter", "eighth", "16th", "32nd", "64th", "128th"})
ALL_DURS = FILLED_DURS | HOLLOW_DURS

DUR_X_WEIGHT: Dict[str, int] = {
    "long": 4,
    "breve": 4,
    "whole": 3,
    "half": 2,
    "quarter": 2,
    "eighth": 1,
    "16th": 1,
    "32nd": 1,
    "64th": 1,
    "128th": 1,
}

BAR_TOKENS = frozenset({
    "bar",
    "bar-double",
    "bar-light-heavy",
    "bar-repeat-left",
    "bar-repeat-right",
    "=",
    "==",
})

_TEXT_SPAN_OPEN = frozenset({
    "<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>",
})
_SKIP_TOKENS = frozenset({
    "<schema:full>", "<schema:v2a>", "<schema:v2>", "<schema:v1>", "<bos>", "<eos>", "<pad>",
})

_CLEF_RE = re.compile(r"^clef-([GFCpT])-(\d)(?:-(8vb|8va|15vb|15va))?$")
_OCTAVE_SET = frozenset({"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"})

_BIN_CENTERS = np.linspace(STAFF_STEP_MAX, STAFF_STEP_MIN, N_PITCH_BINS, dtype=np.float32)


def _splat_pitch_vec(staff_step: float, sigma_steps: float = 1.6) -> np.ndarray:
    diff = (_BIN_CENTERS - staff_step) / sigma_steps
    w = np.exp(-0.5 * diff * diff).astype(np.float32)
    s = float(w.sum())
    if s > 1e-8:
        w /= s
    return w


_SPLAT_CACHE: Dict[int, np.ndarray] = {
    st: _splat_pitch_vec(float(st)) for st in range(-12, 25)
}


def _get_splat(staff_step: int) -> np.ndarray:
    if staff_step < -12:
        return _SPLAT_CACHE[-12]
    if staff_step > 24:
        return _SPLAT_CACHE[24]
    return _SPLAT_CACHE[staff_step]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ImageSystemProfile:
    """Observed staff-relative 12-channel descriptor for one detected system band."""
    y0: int
    y1: int
    features: np.ndarray  # shape (W_obs, 12), float32
    ink_mass: float       # scale-invariant ink density * aspect ratio
    bar_peaks: int        # estimated number of vertical barline spikes


@dataclass
class PageImageProfile:
    """Cached per-page visual descriptors extracted once from the raw HW image."""
    image_path: str
    width: int
    height: int
    systems: List[ImageSystemProfile]
    total_ink_mass: float
    extract_ms: float


@dataclass
class RasterSystemProfile:
    """Predicted staff-relative 12-channel descriptor for one bekern system."""
    features: np.ndarray  # shape (W_pred, 12), float32
    ink_mass: float
    n_notes: int
    n_bars: int
    n_staves: int


@dataclass
class SAAbSResult:
    """Result of SA-AbS verification for one candidate rollout against a page."""
    score: float          # final reward in [0, 1]
    dtw_sim: float        # mean 1D-DTW cosine similarity in [0, 1]
    mass_cons: float      # ink-mass conservation in [0, 1]
    bar_cons: float       # barline count consistency in [0, 1]
    sys_parity: float     # system-count parity min/max in [0, 1]
    n_sys_pred: int
    n_sys_obs: int
    n_notes_pred: int
    raster_ms: float
    dtw_ms: float
    total_ms: float


# ---------------------------------------------------------------------------
# 1. Image-Side: Fast Sauvola Binarization + System-Band Profile Extraction
# ---------------------------------------------------------------------------

def sauvola_binarize(
    gray: np.ndarray,
    window: int = 25,
    k: float = 0.20,
    r_val: float = 128.0,
) -> np.ndarray:
    """Fast O(H*W) integral-image Sauvola adaptive binarization (pure NumPy)."""
    img = gray.astype(np.float32, copy=False)
    h, w = img.shape
    half = max(3, window // 2)
    win = 2 * half + 1

    padded = np.pad(img, ((half, half), (half, half)), mode="reflect")
    padded_sq = padded * padded

    ii = np.zeros((h + win, w + win), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    ii_sq = np.zeros((h + win, w + win), dtype=np.float64)
    ii_sq[1:, 1:] = np.cumsum(np.cumsum(padded_sq, axis=0), axis=1)

    area = float(win * win)
    s1 = ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]
    s2 = ii_sq[win:, win:] - ii_sq[:-win, win:] - ii_sq[win:, :-win] + ii_sq[:-win, :-win]

    mean = s1 / area
    var = np.maximum(s2 / area - mean * mean, 0.0)
    std = np.sqrt(var)

    thresh = mean * (1.0 + k * (std / r_val - 1.0))
    # Require minimum local contrast so blank paper grain isn't binarized as ink,
    # and require local neighborhood brightness > 55 so solid dark desk borders aren't treated as ink.
    ink = (img < thresh) & ((mean - img) > 10.0) & (mean > 55.0)
    return ink


def _smooth_1d(arr: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1 or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    k = min(kernel_size, arr.size)
    kern = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(arr.astype(np.float32), kern, mode="same")


def _extract_system_bands(ink: np.ndarray) -> List[Tuple[int, int]]:
    """Detect horizontal system bands via horizontal projection with desk-border masking & valley split."""
    h, w = ink.shape
    if h < 16 or w < 16:
        return [(0, h)]

    # Mask outer 5% photo borders (dark desk / frame edges)
    x0 = int(w * 0.05)
    x1 = max(x0 + 1, int(w * 0.95))
    y0_m = int(h * 0.03)
    y1_m = max(y0_m + 1, int(h * 0.97))

    row_proj = ink[:, x0:x1].mean(axis=1).astype(np.float32)
    row_proj[:y0_m] = 0.0
    row_proj[y1_m:] = 0.0
    # Zero out solid black border rows (> 65% black)
    row_proj[row_proj > 0.65] = 0.0

    sm = _smooth_1d(row_proj, max(5, int(h * 0.012)))
    pos = sm[sm > 0.005]
    if pos.size == 0:
        return []

    thr = max(0.012, float(np.percentile(pos, 35)) * 0.55)
    active = sm >= thr

    bands: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if active[y] and not in_run:
            start = y
            in_run = True
        elif not active[y] and in_run:
            bands.append((start, y))
            in_run = False
    if in_run:
        bands.append((start, h))

    min_h = max(14, int(h * 0.02))
    bands = [(a, b) for (a, b) in bands if (b - a) >= min_h]

    # Merge tiny gaps (< 0.8% page height)
    merged: List[Tuple[int, int]] = []
    max_gap = max(5, int(h * 0.008))
    for a, b in bands:
        if merged and (a - merged[-1][1]) <= max_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    # Valley-split any oversized band (> 38% of page height) at deep local minima
    split_bands: List[Tuple[int, int]] = []
    for a, b in merged:
        bh = b - a
        if bh > int(h * 0.38):
            sub = sm[a:b]
            sub_hi = float(np.percentile(sub, 85))
            # Find deep valleys (< 35% of local peak) spaced at least 12% page height apart
            min_sep = max(20, int(h * 0.12))
            cuts = [a]
            last_cut = a
            for off in range(min_sep, bh - min_sep):
                if sub[off] < sub_hi * 0.35 and sub[off] <= sub[off - 1] and sub[off] <= sub[off + 1]:
                    if (a + off) - last_cut >= min_sep:
                        cuts.append(a + off)
                        last_cut = a + off
            cuts.append(b)
            for ci in range(len(cuts) - 1):
                if cuts[ci + 1] - cuts[ci] >= min_h:
                    split_bands.append((cuts[ci], cuts[ci + 1]))
        else:
            split_bands.append((a, b))

    if len(split_bands) > 1:
        spans = []
        for a, b in split_bands:
            col_has = ink[a:b, x0:x1].any(axis=0)
            xs = np.flatnonzero(col_has)
            spans.append(int(xs[-1] - xs[0]) if xs.size > 1 else 0)
        max_span = max(spans) if spans else 1
        filtered = [
            band for band, sp in zip(split_bands, spans)
            if sp >= max(int(w * 0.22), int(max_span * 0.38))
        ]
        if filtered:
            split_bands = filtered

    return split_bands


def _band_to_12ch_features(
    band_ink: np.ndarray,
    target_cols: int = 48,
) -> Tuple[np.ndarray, float, int]:
    """Convert a binary system band (H_b, W_b) into (target_cols, 12) staff-relative features."""
    hb, wb = band_ink.shape
    if hb < 5 or wb < 8:
        return np.zeros((target_cols, N_CHANNELS), dtype=np.float32), 0.0, 0

    col_sum = band_ink.sum(axis=0)
    nz = np.flatnonzero(col_sum > 0)
    if nz.size < 4:
        return np.zeros((target_cols, N_CHANNELS), dtype=np.float32), 0.0, 0
    x_l, x_r = int(nz[0]), int(nz[-1]) + 1
    crop = band_ink[:, x_l:x_r].astype(np.float32)
    hc, wc = crop.shape

    row_fill = crop.mean(axis=1, keepdims=True)
    staff_line_rows = row_fill > 0.42
    crop_nostaff = np.where(staff_line_rows, crop * 0.25, crop)

    y_edges = np.linspace(0, hc, N_PITCH_BINS + 1, dtype=np.int32)
    x_edges = np.linspace(0, wc, target_cols + 1, dtype=np.int32)

    feats = np.zeros((target_cols, N_CHANNELS), dtype=np.float32)
    v_binned = np.zeros((N_PITCH_BINS, wc), dtype=np.float32)
    v_raw = np.zeros((N_PITCH_BINS, wc), dtype=np.float32)
    for b in range(N_PITCH_BINS):
        ya, yb = int(y_edges[b]), max(int(y_edges[b]) + 1, int(y_edges[b + 1]))
        v_binned[b] = crop_nostaff[ya:yb].mean(axis=0)
        v_raw[b] = crop[ya:yb].mean(axis=0)

    interior_active = (v_raw[1:8] > 0.12).mean(axis=0)
    col_vertical_span = crop[int(y_edges[1]):max(int(y_edges[1]) + 1, int(y_edges[8]))].mean(axis=0)
    bar_signal = interior_active * col_vertical_span
    beam_signal = 0.5 * (v_binned[0] + v_binned[1] + v_binned[7] + v_binned[8])
    density_signal = crop_nostaff.mean(axis=0)

    for c in range(target_cols):
        xa, xb = int(x_edges[c]), max(int(x_edges[c]) + 1, int(x_edges[c + 1]))
        feats[c, :N_PITCH_BINS] = v_binned[:, xa:xb].mean(axis=1)
        feats[c, 9] = float(bar_signal[xa:xb].max())
        feats[c, 10] = float(beam_signal[xa:xb].mean())
        feats[c, 11] = float(density_signal[xa:xb].mean())

    p_max = float(feats[:, :N_PITCH_BINS].max())
    if p_max > 1e-6:
        feats[:, :N_PITCH_BINS] /= p_max
    for ch in (9, 10, 11):
        c_max = float(feats[:, ch].max())
        if c_max > 1e-6:
            feats[:, ch] /= c_max

    bar_col = feats[:, 9]
    bar_peaks = 0
    last_pk = -10
    for idx in range(1, target_cols - 1):
        if bar_col[idx] >= 0.55 and bar_col[idx] >= bar_col[idx - 1] and bar_col[idx] >= bar_col[idx + 1]:
            if idx - last_pk >= 2:
                bar_peaks += 1
                last_pk = idx

    # Scale-invariant ink fill fraction (independent of aspect ratio & band merging)
    ink_mass = float(crop_nostaff.mean())
    return feats, ink_mass, bar_peaks


def extract_page_image_profile(
    image_path: Union[str, Path],
    max_width: int = 960,
    sauvola_window: int = 25,
    target_cols: int = 48,
) -> PageImageProfile:
    """Load an image, binarize with Sauvola, and extract per-system 12-ch descriptors."""
    t0 = time.perf_counter()
    p = Path(image_path)
    with Image.open(p) as im:
        gray_im = im.convert("L")
        orig_w, orig_h = gray_im.size
        if orig_w > max_width:
            scale = max_width / float(orig_w)
            new_h = max(32, int(round(orig_h * scale)))
            gray_im = gray_im.resize((max_width, new_h), Image.BILINEAR)
        gray = np.asarray(gray_im, dtype=np.uint8)

    ink = sauvola_binarize(gray, window=sauvola_window)
    bands = _extract_system_bands(ink)

    systems: List[ImageSystemProfile] = []
    total_mass = 0.0
    for y0, y1 in bands:
        feats, mass, bars = _band_to_12ch_features(ink[y0:y1], target_cols=target_cols)
        systems.append(ImageSystemProfile(y0=y0, y1=y1, features=feats, ink_mass=mass, bar_peaks=bars))
        total_mass += mass

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PageImageProfile(
        image_path=str(p),
        width=orig_w,
        height=orig_h,
        systems=systems,
        total_ink_mass=total_mass,
        extract_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# 2. Rollout-Side: < 1 ms Staff-Relative Semantic Rasterizer from bekern-full
# ---------------------------------------------------------------------------

def _parse_clef_anchor(tok: str) -> Optional[Tuple[int, int]]:
    m = _CLEF_RE.match(tok)
    if not m:
        return None
    letter = m.group(1)
    line = int(m.group(2))
    oct_shift = m.group(3)
    base = CLEF_BASE_DIATONIC.get(letter, 32)
    if oct_shift == "8vb":
        base -= 7
    elif oct_shift == "8va":
        base += 7
    elif oct_shift == "15vb":
        base -= 14
    elif oct_shift == "15va":
        base += 14
    return line, base


def _resample_cols(mat: np.ndarray, target_cols: int) -> np.ndarray:
    w, c = mat.shape
    if w == 0:
        return np.zeros((target_cols, c), dtype=np.float32)
    if w == target_cols:
        return mat.astype(np.float32, copy=False)
    xs = np.linspace(0.0, float(w - 1), target_cols, dtype=np.float32)
    idx0 = np.floor(xs).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, w - 1)
    alpha = (xs - idx0)[:, None]
    return ((1.0 - alpha) * mat[idx0] + alpha * mat[idx1]).astype(np.float32)


def _rasterize_single_staff(
    tokens: Sequence[str],
    target_cols: int = 48,
) -> Tuple[np.ndarray, int, int]:
    """Fast pre-allocated NumPy rasterizer for ONE staff's bekern tokens."""
    n_tok = len(tokens)
    if n_tok == 0:
        return np.zeros((target_cols, N_CHANNELS), dtype=np.float32), 0, 0

    # Pre-allocate generous column buffer to avoid Python list-of-array overhead
    buf = np.zeros((max(16, n_tok + 16), N_CHANNELS), dtype=np.float32)
    col = 0
    clef_line = 2
    clef_anchor = 32
    cur_dur = "quarter"
    in_text_span = False
    pending_chord = False
    n_notes = 0
    n_bars = 0

    i = 0
    while i < n_tok:
        tok = tokens[i]
        i += 1

        if tok in _TEXT_SPAN_OPEN:
            in_text_span = True
            continue
        if tok == "</text_span>":
            in_text_span = False
            continue
        if in_text_span or tok in _SKIP_TOKENS:
            continue

        if tok.startswith("clef-"):
            parsed = _parse_clef_anchor(tok)
            if parsed is not None:
                clef_line, clef_anchor = parsed
            if col < buf.shape[0]:
                buf[col, 2:7] = 0.25
                buf[col, 11] = 0.35
                col += 1
            continue

        if tok in BAR_TOKENS:
            n_bars += 1
            if col < buf.shape[0]:
                buf[col, 1:8] = 0.15
                buf[col, 9] = 1.3 if tok != "bar" else 1.0
                buf[col, 11] = 0.45
                col += 1
            pending_chord = False
            continue

        if tok == "chord":
            pending_chord = True
            continue

        if tok in ALL_DURS:
            cur_dur = tok
            continue

        if tok == "rest":
            if col < buf.shape[0]:
                buf[col, 4] = 0.35
                buf[col, 11] = 0.20
                col += 1
            pending_chord = False
            continue

        if tok == "bar-rest":
            for _ in range(2):
                if col < buf.shape[0]:
                    buf[col, 4] = 0.25
                    buf[col, 11] = 0.15
                    col += 1
            pending_chord = False
            continue

        step_idx = STEP_TO_DIATONIC.get(tok)
        if step_idx is not None:
            octave = 4
            j = i
            lim = i + 3 if i + 3 < n_tok else n_tok
            while j < lim:
                nxt = tokens[j]
                if nxt in _OCTAVE_SET:
                    octave = int(nxt)
                    i = j + 1
                    break
                if len(nxt) <= 3 and nxt.startswith("a"):
                    j += 1
                    continue
                break

            staff_step = 2 * (clef_line - 1) + (octave * 7 + step_idx - clef_anchor)
            n_notes += 1

            is_hollow = cur_dur in HOLLOW_DURS
            is_beamed = cur_dur in BEAMED_DURS
            is_stemmed = cur_dur in STEMMED_DURS
            head_mass = 0.65 if is_hollow else 1.0

            if pending_chord and col > 0:
                c_idx = col - 1
            else:
                if col >= buf.shape[0]:
                    break
                c_idx = col
                col += 1
            pending_chord = False

            buf[c_idx, :N_PITCH_BINS] += head_mass * _get_splat(staff_step)
            if is_stemmed:
                stem_target = staff_step + 5 if staff_step < 4 else staff_step - 5
                buf[c_idx, :N_PITCH_BINS] += 0.22 * _get_splat((staff_step + stem_target) // 2)
                buf[c_idx, :N_PITCH_BINS] += 0.18 * _get_splat(stem_target)
            if is_beamed:
                buf[c_idx, 10] += 1.0 if cur_dur == "eighth" else 1.35
            buf[c_idx, 11] += head_mass + (0.25 if is_stemmed else 0.0) + (0.35 if is_beamed else 0.0)

            pad_w = DUR_X_WEIGHT.get(cur_dur, 1) - 1
            if pad_w > 0:
                col = min(buf.shape[0], col + pad_w)

    if col == 0:
        return np.zeros((target_cols, N_CHANNELS), dtype=np.float32), 0, 0

    return _resample_cols(buf[:col], target_cols), n_notes, n_bars


def _rasterize_single_system(
    tokens: Sequence[str],
    target_cols: int = 48,
) -> RasterSystemProfile:
    """Rasterize one system (1 or more `<staff>` streams stacked vertically)."""
    # Split into per-staff token lists
    staves: List[List[str]] = []
    cur: List[str] = []
    for tok in tokens:
        if tok == "<staff>":
            if cur:
                staves.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        staves.append(cur)

    if not staves:
        return RasterSystemProfile(
            features=np.zeros((target_cols, N_CHANNELS), dtype=np.float32),
            ink_mass=0.0,
            n_notes=0,
            n_bars=0,
            n_staves=0,
        )

    staff_mats: List[np.ndarray] = []
    total_notes = 0
    bar_counts: List[int] = []
    for st in staves:
        m, nn, nb = _rasterize_single_staff(st, target_cols=target_cols)
        if nn > 0 or nb > 0 or len(staves) == 1:
            staff_mats.append(m)
            total_notes += nn
            bar_counts.append(nb)

    n_staves = len(staff_mats)
    if n_staves == 0:
        return RasterSystemProfile(
            features=np.zeros((target_cols, N_CHANNELS), dtype=np.float32),
            ink_mass=0.0,
            n_notes=0,
            n_bars=0,
            n_staves=0,
        )

    if n_staves == 1:
        sys_mat = staff_mats[0].copy()
    else:
        # Stack K staves VERTICALLY across the 9 system vertical bins (top staff -> low bin idx)
        # while averaging barline/beam/density channels at each aligned x-column!
        sys_mat = np.zeros((target_cols, N_CHANNELS), dtype=np.float32)
        # Concatenate each staff's 9 vertical bins -> (target_cols, 9 * K), then pool back to 9 bins
        stacked_v = np.concatenate([m[:, :N_PITCH_BINS] for m in staff_mats], axis=1)
        total_v = stacked_v.shape[1]
        v_edges = np.linspace(0, total_v, N_PITCH_BINS + 1, dtype=np.int32)
        for b in range(N_PITCH_BINS):
            va, vb = int(v_edges[b]), max(int(v_edges[b]) + 1, int(v_edges[b + 1]))
            sys_mat[:, b] = stacked_v[:, va:vb].mean(axis=1)
        # Barlines, beams, and density combine across staves at the same x-column
        sys_mat[:, 9] = np.mean([m[:, 9] for m in staff_mats], axis=0)
        sys_mat[:, 10] = np.mean([m[:, 10] for m in staff_mats], axis=0)
        sys_mat[:, 11] = np.mean([m[:, 11] for m in staff_mats], axis=0)

    # Normalize channels identically to image-side
    p_max = float(sys_mat[:, :N_PITCH_BINS].max())
    if p_max > 1e-6:
        sys_mat[:, :N_PITCH_BINS] /= p_max
    for ch in (9, 10, 11):
        c_max = float(sys_mat[:, ch].max())
        if c_max > 1e-6:
            sys_mat[:, ch] /= c_max

    # Scale-invariant predicted density (bounded in ~[0.02, 0.25], matching image crop_nostaff.mean())
    notes_per_staff = float(total_notes) / float(max(1, n_staves))
    ink_mass = min(0.30, 0.015 + notes_per_staff * 0.0022)
    n_bars = int(round(float(np.median(bar_counts)))) if bar_counts else 0

    return RasterSystemProfile(
        features=sys_mat,
        ink_mass=ink_mass,
        n_notes=total_notes,
        n_bars=n_bars,
        n_staves=n_staves,
    )


def rasterize_bekern_systems(
    bekern_text: str,
    target_cols: int = 48,
) -> List[RasterSystemProfile]:
    """Rasterize a full-page bekern-full token string into per-system 12-ch profiles."""
    if not bekern_text or not bekern_text.strip():
        return []
    toks = bekern_text.strip().split()
    if not toks:
        return []

    sys_chunks: List[List[str]] = []
    cur: List[str] = []
    for tok in toks:
        if tok == "<sys>":
            if cur:
                sys_chunks.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        sys_chunks.append(cur)

    profiles: List[RasterSystemProfile] = []
    for ch in sys_chunks:
        prof = _rasterize_single_system(ch, target_cols=target_cols)
        if prof.n_notes > 0 or prof.n_bars > 0 or len(sys_chunks) == 1:
            profiles.append(prof)
    return profiles


# ---------------------------------------------------------------------------
# Lightweight MusicXML -> bekern-full converter (for Phase-0 cached-eval gate)
# ---------------------------------------------------------------------------

_MXML_TYPE_MAP: Dict[str, str] = {
    "whole": "whole",
    "half": "half",
    "quarter": "quarter",
    "eighth": "eighth",
    "16th": "16th",
    "32nd": "32nd",
    "64th": "64th",
    "128th": "128th",
    "breve": "breve",
    "long": "long",
}


def musicxml_to_bekern_approx(xml_path: Union[str, Path]) -> str:
    """Fast stdlib XML -> bekern-full token converter for cached MusicXML eval files."""
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception:
        return ""

    parts = root.findall(".//part")
    if not parts:
        return ""

    p0_measures = parts[0].findall("measure")
    if not p0_measures:
        return ""

    sys_starts: List[int] = [0]
    for m_idx, meas in enumerate(p0_measures):
        if m_idx == 0:
            continue
        pr = meas.find("print")
        if pr is not None and (pr.get("new-system") == "yes" or pr.get("new-page") == "yes"):
            sys_starts.append(m_idx)
    sys_starts.append(len(p0_measures))

    out_systems: List[str] = []
    for s_idx in range(len(sys_starts) - 1):
        m_lo, m_hi = sys_starts[s_idx], sys_starts[s_idx + 1]
        sys_toks: List[str] = []
        for p_idx, part in enumerate(parts):
            if p_idx > 0:
                sys_toks.append("<staff>")
            p_measures = part.findall("measure")
            for m_idx in range(m_lo, min(m_hi, len(p_measures))):
                meas = p_measures[m_idx]
                attrs = meas.find("attributes")
                if attrs is not None:
                    for clef in attrs.findall("clef"):
                        sign = (clef.findtext("sign") or "G").strip()
                        line = (clef.findtext("line") or "2").strip()
                        oct_ch = (clef.findtext("clef-octave-change") or "").strip()
                        ctok = f"clef-{sign}-{line}"
                        if oct_ch == "-1":
                            ctok += "-8vb"
                        elif oct_ch == "1":
                            ctok += "-8va"
                        sys_toks.append(ctok)

                for note in meas.findall("note"):
                    is_chord = note.find("chord") is not None
                    rest_el = note.find("rest")
                    ntype = _MXML_TYPE_MAP.get((note.findtext("type") or "quarter").strip(), "quarter")
                    if rest_el is not None:
                        if rest_el.get("measure") == "yes":
                            sys_toks.append("bar-rest")
                        else:
                            sys_toks.append(ntype)
                            sys_toks.append("rest")
                        continue
                    pitch = note.find("pitch")
                    if pitch is None:
                        continue
                    step = (pitch.findtext("step") or "C").strip().upper()
                    octave = (pitch.findtext("octave") or "4").strip()
                    if is_chord:
                        sys_toks.append("chord")
                    sys_toks.append(ntype)
                    sys_toks.append(step)
                    sys_toks.append(octave)
                sys_toks.append("bar")
        if sys_toks:
            out_systems.append(" ".join(sys_toks))

    return " <sys> ".join(out_systems)


# ---------------------------------------------------------------------------
# 3. 1D Sakoe-Chiba DTW + Ink-Mass Conservation Scorer
# ---------------------------------------------------------------------------

def sakoe_chiba_dtw_cosine(
    a: np.ndarray,
    b: np.ndarray,
    band_frac: float = 0.15,
) -> float:
    """Banded 1D-DTW cosine similarity in [0, 1] between (L_a, C) and (L_b, C)."""
    la, _ = a.shape
    lb, _ = b.shape
    if la == 0 or lb == 0:
        return 0.0

    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    a_n = np.where(na > 1e-6, a / np.maximum(na, 1e-6), 0.0)
    b_n = np.where(nb > 1e-6, b / np.maximum(nb, 1e-6), 0.0)

    cost = np.clip(1.0 - (a_n @ b_n.T), 0.0, 1.0)
    a_zero = (na[:, 0] <= 1e-6)
    b_zero = (nb[:, 0] <= 1e-6)
    if np.any(a_zero) and np.any(b_zero):
        cost[np.outer(a_zero, b_zero)] = 0.15

    band = max(4, int(math.ceil(band_frac * max(la, lb)))) + abs(la - lb)
    inf = 1e9
    dp = np.full((la + 1, lb + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0

    cost_list = cost.tolist()
    dp_list = dp.tolist()
    for i in range(1, la + 1):
        j_lo = 1 if i - band < 1 else i - band
        j_hi = lb if i + band > lb else i + band
        row_c = cost_list[i - 1]
        prev_row = dp_list[i - 1]
        cur_row = dp_list[i]
        for j in range(j_lo, j_hi + 1):
            m = prev_row[j - 1]
            v1 = prev_row[j]
            if v1 < m:
                m = v1
            v2 = cur_row[j - 1]
            if v2 < m:
                m = v2
            cur_row[j] = row_c[j - 1] + m

    path_norm = float(la + lb) * 0.5
    mean_cost = dp_list[la][lb] / max(1.0, path_norm)
    return float(max(0.0, min(1.0, 1.0 - mean_cost)))


def score_bekern_against_profile(
    bekern_text: str,
    page_profile: PageImageProfile,
    *,
    band_frac: float = 0.15,
    target_cols: int = 48,
) -> SAAbSResult:
    """Compute sub-millisecond SA-AbS visual-fidelity reward for one rollout."""
    t0 = time.perf_counter()
    pred_systems = rasterize_bekern_systems(bekern_text, target_cols=target_cols)
    t1 = time.perf_counter()

    obs_systems = page_profile.systems
    n_pred = len(pred_systems)
    n_obs = len(obs_systems)
    n_notes_pred = sum(s.n_notes for s in pred_systems)

    if n_pred == 0 or n_obs == 0 or n_notes_pred == 0:
        t2 = time.perf_counter()
        return SAAbSResult(
            score=0.0,
            dtw_sim=0.0,
            mass_cons=0.0,
            bar_cons=0.0,
            sys_parity=0.0,
            n_sys_pred=n_pred,
            n_sys_obs=n_obs,
            n_notes_pred=n_notes_pred,
            raster_ms=(t1 - t0) * 1000.0,
            dtw_ms=(t2 - t1) * 1000.0,
            total_ms=(t2 - t0) * 1000.0,
        )

    sys_parity = float(min(n_pred, n_obs)) / float(max(n_pred, n_obs))

    n_match = min(n_pred, n_obs)
    dtw_sims: List[float] = []
    pred_bars_total = 0
    obs_bars_total = 0

    for k in range(n_match):
        pi = int(round(k * (n_pred - 1) / max(1, n_match - 1))) if n_match > 1 else 0
        oi = int(round(k * (n_obs - 1) / max(1, n_match - 1))) if n_match > 1 else 0
        ps = pred_systems[pi]
        osys = obs_systems[oi]
        dtw_sims.append(sakoe_chiba_dtw_cosine(ps.features, osys.features, band_frac=band_frac))
        pred_bars_total += ps.n_bars
        obs_bars_total += osys.bar_peaks

    dtw_sim = float(np.mean(dtw_sims)) if dtw_sims else 0.0

    all_pred_mass = sum(s.ink_mass for s in pred_systems)
    all_obs_mass = max(1e-6, page_profile.total_ink_mass)
    ratio = all_pred_mass / all_obs_mass
    mass_cons = float(min(ratio, 1.0 / max(ratio, 1e-6))) if ratio > 0 else 0.0

    bar_cons = float(min(pred_bars_total + 1, obs_bars_total + 1)) / float(
        max(pred_bars_total + 1, obs_bars_total + 1)
    )

    score = sys_parity * (0.55 * dtw_sim + 0.30 * mass_cons + 0.15 * bar_cons)
    t2 = time.perf_counter()

    return SAAbSResult(
        score=float(max(0.0, min(1.0, score))),
        dtw_sim=dtw_sim,
        mass_cons=mass_cons,
        bar_cons=bar_cons,
        sys_parity=sys_parity,
        n_sys_pred=n_pred,
        n_sys_obs=n_obs,
        n_notes_pred=n_notes_pred,
        raster_ms=(t1 - t0) * 1000.0,
        dtw_ms=(t2 - t1) * 1000.0,
        total_ms=(t2 - t0) * 1000.0,
    )
