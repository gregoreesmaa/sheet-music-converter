#!/usr/bin/env python3
"""Opt-in archival border auto-crop & gated sepia contrast boost for UniOMR.

Promoted from Iter 16b forensic Bucket C #8 (``s1_hw_gains_sq.md`` &
``s1_hwm_25_breakthrough.md``):
  - ``archival_autocrop``: detects dark scanner margins and high-saturation
    color calibration bars on the outer edges of historical manuscript scans
    and crops inward conservatively up to ``max_trim_frac`` per side, clamping
    every side to keep at least ``safety_margin_px >= 12 px`` before any
    detected notation/staffline ink so zero notation is ever clipped.
  - ``sepia_contrast_boost``: strictly gated on low interior luminance
    contrast (``p50 - p5 < contrast_thr``, default ``95.0``) AND warm sepia
    chroma (``mean(R - B) >= min_warmth``, default ``8.0``), ensuring 0/31
    printed pages and 0 bold dark-ink HW pages are ever modified. When
    triggered on faint iron-gall/sepia manuscripts, blends blue-channel
    luminance (``0.65 * B + 0.35 * G``) with gentle local CLAHE
    (``clipLimit=2.0, tileGridSize=(16, 16)``).

Both helpers are pure numpy/PIL/cv2, strictly deterministic on CPU, and
return the original ``img_pil`` untouched when not triggered.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

DEFAULT_MAX_TRIM_FRAC = 0.14
DEFAULT_SAFETY_MARGIN_PX = 12
DEFAULT_MIN_TRIM_PX = 4

DEFAULT_CONTRAST_THR = 95.0
DEFAULT_MIN_WARMTH = 8.0
DEFAULT_CLAHE_CLIP_LIMIT = 2.0
DEFAULT_CLAHE_TILE_GRID = (16, 16)
DEFAULT_CLAHE_BLEND = 0.65


def archival_autocrop(
    img_pil: Any,
    max_trim_frac: float = DEFAULT_MAX_TRIM_FRAC,
    safety_margin_px: int = DEFAULT_SAFETY_MARGIN_PX,
) -> Tuple[Any, Dict[str, Any]]:
    """Conservatively crop dark scanner borders and outer color calibration bars.

    Scans strictly inward from each of the 4 outer edges up to
    ``max_trim_frac`` of that axis, flagging rows/columns that belong to
    dark scanner/desk borders (``frac(luma < 60) >= 0.60`` or ``p75(luma) < 72``)
    or high-saturation color calibration bars (``frac(sat >= 0.45 & chroma >= 55) >= 0.04``).
    Every detected trim is clamped against the first interior ink/staffline
    row/column so at least ``safety_margin_px`` (default ``12 px``) of margin
    remains before any notation.

    Returns ``(cropped_pil, meta_dict)`` with ``trimmed_px=(l, t, r, b)`` and
    ``applied: bool``. Returns ``img_pil`` unchanged when no border is found.
    """
    import numpy as np

    t0 = time.perf_counter()
    w, h = img_pil.size
    safety_px = max(12, int(safety_margin_px))
    if w < 64 or h < 64 or max_trim_frac <= 0.0:
        return img_pil, {
            "applied": False,
            "trimmed_px": (0, 0, 0, 0),
            "orig_size": (w, h),
            "new_size": (w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    mx = np.max(arr, axis=2)
    mn = np.min(arr, axis=2)
    chroma = mx - mn
    sat = np.where(mx > 1.0, chroma / np.maximum(mx, 1.0), 0.0)
    is_vivid = (sat >= 0.45) & (chroma >= 55.0) & (mx >= 45.0)

    # Estimate interior paper brightness to set a conservative ink threshold.
    sub = luma[int(h * 0.20) : max(int(h * 0.80), int(h * 0.20) + 1),
               int(w * 0.20) : max(int(w * 0.80), int(w * 0.20) + 1)]
    paper_luma = float(np.percentile(sub, 75.0))
    ink_thr = min(paper_luma - max(25.0, 0.18 * paper_luma), 170.0)

    def _scan_side(luma_2d: Any, vivid_2d: Any, max_px: int) -> int:
        n_scan, n_perp = luma_2d.shape
        lim = min(int(max_px), n_scan // 3)
        if lim < DEFAULT_MIN_TRIM_PX:
            return 0

        p0 = int(n_perp * 0.05)
        p1 = max(int(n_perp * 0.95), p0 + 1)
        mid_luma = luma_2d[:lim, p0:p1]
        dark_frac = np.mean(mid_luma < 60.0, axis=1)
        p50_luma = np.percentile(mid_luma, 50.0, axis=1)
        p75_luma = np.percentile(mid_luma, 75.0, axis=1)
        vivid_frac = np.mean(vivid_2d[:lim, :], axis=1)

        is_border = (dark_frac >= 0.60) | (p75_luma < 72.0) | (vivid_frac >= 0.04)
        if not bool(is_border[0]):
            # Also allow a 1-2 px anti-aliased outer edge before a dark/color border
            if not bool(np.any(is_border[: min(3, lim)])):
                return 0

        raw = 0
        i = 0
        while i < lim:
            if is_border[i]:
                raw = i + 1
                i += 1
            else:
                # Never bridge across bright parchment/paper (prevents jumping into stafflines).
                # Only bridge <= 4 px dark/gray separator lines inside a border or color bar.
                if float(p50_luma[i]) >= 130.0:
                    break
                la_end = min(lim, i + 5)
                if i + 1 < la_end and bool(np.any(is_border[i + 1 : la_end])):
                    i += 1
                else:
                    break

        if raw < DEFAULT_MIN_TRIM_PX:
            return 0

        # Protect all notation/staffline ink beyond the border with >= safety_px margin.
        i0 = int(n_perp * 0.05)
        i1 = max(int(n_perp * 0.95), i0 + 1)
        if raw < n_scan:
            ink_frac = np.mean(luma_2d[raw:, i0:i1] < ink_thr, axis=1)
            ink_idx = np.where(ink_frac >= 0.012)[0]
            if len(ink_idx) > 0:
                first_ink = raw + int(ink_idx[0])
                safe_trim = min(raw, max(0, first_ink - safety_px))
            else:
                safe_trim = raw
        else:
            safe_trim = 0

        return int(safe_trim) if safe_trim >= DEFAULT_MIN_TRIM_PX else 0

    max_y = int(round(h * float(max_trim_frac)))
    max_x = int(round(w * float(max_trim_frac)))

    trim_t = _scan_side(luma, is_vivid, max_y)
    trim_b = _scan_side(luma[::-1, :], is_vivid[::-1, :], max_y)
    trim_l = _scan_side(luma.T, is_vivid.T, max_x)
    trim_r = _scan_side(luma.T[::-1, :], is_vivid.T[::-1, :], max_x)

    if trim_l == 0 and trim_t == 0 and trim_r == 0 and trim_b == 0:
        return img_pil, {
            "applied": False,
            "trimmed_px": (0, 0, 0, 0),
            "orig_size": (w, h),
            "new_size": (w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    x0 = trim_l
    y0 = trim_t
    x1 = w - trim_r
    y1 = h - trim_b
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return img_pil, {
            "applied": False,
            "trimmed_px": (0, 0, 0, 0),
            "orig_size": (w, h),
            "new_size": (w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    cropped = img_pil.crop((x0, y0, x1, y1))
    nw, nh = cropped.size
    return cropped, {
        "applied": True,
        "trimmed_px": (int(trim_l), int(trim_t), int(trim_r), int(trim_b)),
        "orig_size": (w, h),
        "new_size": (nw, nh),
        "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def sepia_contrast_boost(
    img_pil: Any,
    contrast_thr: float = DEFAULT_CONTRAST_THR,
    min_warmth: float = DEFAULT_MIN_WARMTH,
) -> Tuple[Any, Dict[str, Any]]:
    """Strictly gated blue-channel + local CLAHE contrast boost for faint sepia manuscripts.

    Computes interior luminance contrast (``p50 - p5``) and warm sepia chroma
    (``mean(R - B)``) over the central ``10%..90%`` interior box. ONLY activates
    when ``p50 - p5 < contrast_thr`` AND ``warmth >= min_warmth``, leaving clean
    B&W printed pages and bold dark-ink handwritten pages 100% untouched.

    When triggered, computes blue-channel-weighted luminance
    (``0.65 * B + 0.35 * G``, maximizing brown-sepia ink vs yellow parchment
    separation), applies gentle local CLAHE (``clipLimit=2.0, tileGridSize=(16, 16)``),
    blends ``0.25 * bg_luma + 0.75 * bg_clahe``, and returns an RGB ``PIL.Image``
    with measured before/after ``p50 - p5``.
    """
    import cv2
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    w, h = img_pil.size
    if w < 16 or h < 16:
        return img_pil, {
            "applied": False,
            "contrast_before": 0.0,
            "contrast_after": 0.0,
            "warmth": 0.0,
            "boost_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32)
    y0 = int(h * 0.10)
    y1 = max(int(h * 0.90), y0 + 1)
    x0 = int(w * 0.10)
    x1 = max(int(w * 0.90), x0 + 1)
    sub = arr[y0:y1, x0:x1]

    luma_int = 0.299 * sub[:, :, 0] + 0.587 * sub[:, :, 1] + 0.114 * sub[:, :, 2]
    p5_b, p50_b = np.percentile(luma_int, [5.0, 50.0])
    contrast_before = float(p50_b - p5_b)
    warmth = float(np.mean(sub[:, :, 0] - sub[:, :, 2]))

    if not (contrast_before < float(contrast_thr) and warmth >= float(min_warmth)):
        return img_pil, {
            "applied": False,
            "contrast_before": round(contrast_before, 2),
            "contrast_after": round(contrast_before, 2),
            "warmth": round(warmth, 2),
            "boost_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Maximize brown/iron-gall sepia ink vs yellow parchment separation via B/G channels,
    # anchored by an interior [p1, p95] stretch so bright parchment stays bright while
    # faint sepia ink pulls down cleanly before gentle local CLAHE.
    bg_f32 = np.clip(0.65 * arr[:, :, 2] + 0.35 * arr[:, :, 1], 0.0, 255.0)
    lo, hi = np.percentile(bg_f32[y0:y1, x0:x1], [1.0, 95.0])
    if (hi - lo) > 10.0:
        bg_norm = np.clip((bg_f32 - float(lo)) * (240.0 / float(hi - lo)) + 10.0, 0.0, 255.0)
    else:
        bg_norm = bg_f32
    bg_u8 = np.rint(bg_norm).astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=float(DEFAULT_CLAHE_CLIP_LIMIT),
        tileGridSize=DEFAULT_CLAHE_TILE_GRID,
    )
    bg_clahe = clahe.apply(bg_u8).astype(np.float32)
    blended = np.clip(
        (1.0 - DEFAULT_CLAHE_BLEND) * bg_norm + DEFAULT_CLAHE_BLEND * bg_clahe,
        0.0,
        255.0,
    )
    out_u8 = np.rint(blended).astype(np.uint8)

    p5_a, p50_a = np.percentile(out_u8[y0:y1, x0:x1].astype(np.float32), [5.0, 50.0])
    contrast_after = float(p50_a - p5_a)

    out_rgb = np.stack([out_u8, out_u8, out_u8], axis=-1)
    out_pil = Image.fromarray(out_rgb, mode="RGB")
    return out_pil, {
        "applied": True,
        "contrast_before": round(contrast_before, 2),
        "contrast_after": round(contrast_after, 2),
        "warmth": round(warmth, 2),
        "boost_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
