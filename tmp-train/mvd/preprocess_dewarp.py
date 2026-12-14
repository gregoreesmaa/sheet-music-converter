#!/usr/bin/env python3
"""Staffline-aware vertical dewarping & unit_size scale normalization for UniOMR.

Promoted from Iter 13 cloud ablation ``i13-10`` (``oemer-staff-dewarp-unitsize``):
  - ``oemer_staffline_vertical_dewarp``: OEMER/muskew-inspired column-band
    curved staff-line vertical dewarping. Computes the 24-stripe shift profile
    at a ``<= 1280px`` proxy scale for fast ``<80ms`` CPU execution and
    auto-skips flat pages when ``peak_to_peak < auto_skip_px`` (default 1.5 px),
    guaranteeing bit-identical zero-drift output on clean flat pages.
  - ``estimate_unitsize_max_dim``: Homr-inspired inter-staffline spacing
    (``unit_size``) estimator using vertical autocorrelation of horizontal
    staffline ridges with **first-local-peak** detection
    (``ac[k] > ac[k-1] and ac[k] >= ac[k+1]``) so noisy photo profiles never
    falsely pin to the left lag boundary ``4.0``.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_DEWARP_PROXY_MAX_DIM = 1280
DEFAULT_DEWARP_AUTO_SKIP_PX = 1.5
DEFAULT_DEWARP_MAX_DY_GUARD_PX = 40.0
DEFAULT_DEWARP_MAX_DY_GUARD_FRAC = 0.04
DEFAULT_DESKEW_MAX_ANGLE_DEG = 8.0
DEFAULT_DESKEW_MIN_ANGLE_DEG = 1.0
DEFAULT_DESKEW_PROXY_MAX_DIM = 512
DEFAULT_DESKEW_MIN_GAIN = 1.03

DEFAULT_UNITSIZE_BASE_DIM = 1408
DEFAULT_UNITSIZE_MIN_DIM = 1152
DEFAULT_UNITSIZE_MAX_DIM = 1600
# Reference inter-staffline spacing at 1280px is 7.5 px (scaled linearly with base_max_dim).
_REF_UNIT_PX_AT_1280 = 7.5

DEFAULT_BORDER_DARK_THR = 0.30
DEFAULT_BORDER_LUMA_STOP = 0.35
DEFAULT_BORDER_MIN_FRAC = 0.01
DEFAULT_BORDER_MARGIN_PX = 6
DEFAULT_BORDER_PROXY_MAX_DIM = 640


def _edge_dark_border_mask(
    gray_f32: Any,
    dark_thr: float = DEFAULT_BORDER_DARK_THR,
    luma_stop: float = DEFAULT_BORDER_LUMA_STOP,
    dilate_px: int = 0,
) -> Any:
    """Compute vectorized edge-connected dark-border mask on a float32 ``[0, 255]`` gray image.

    Uses 2-cumsum 4-edge inward scan stopping at the first bright pixel
    (``luma >= luma_stop``), isolating ONLY exterior dark desk/scanner borders
    (``luma < dark_thr`` connected to the outer frame). Interior dark shadows
    and dense notation ink are NEVER masked.
    """
    import cv2
    import numpy as np

    luma = gray_f32 * (1.0 / 255.0)
    bright = (luma >= float(luma_stop)).astype(np.int32)
    cs_y = np.cumsum(bright, axis=0)
    cs_x = np.cumsum(bright, axis=1)
    edge_dark = (
        (cs_y == 0)
        | (cs_y == cs_y[-1:, :])
        | (cs_x == 0)
        | (cs_x == cs_x[:, -1:])
    )
    border = (edge_dark & (luma < float(dark_thr))).astype(np.uint8)
    if dilate_px > 0 and border.any():
        k = int(dilate_px) * 2 + 1
        border = cv2.dilate(border, np.ones((1, k), dtype=np.uint8), iterations=1)
        border = cv2.dilate(border, np.ones((k, 1), dtype=np.uint8), iterations=1)
    return border.astype(np.float32)


def crop_dark_borders(
    img_pil: Any,
    dark_thr: float = DEFAULT_BORDER_DARK_THR,
    luma_stop: float = DEFAULT_BORDER_LUMA_STOP,
    min_border_frac: float = DEFAULT_BORDER_MIN_FRAC,
    margin_px: int = DEFAULT_BORDER_MARGIN_PX,
    proxy_max_dim: int = DEFAULT_BORDER_PROXY_MAX_DIM,
    percentile_thr: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Fast ``<15ms`` CPU edge-connected dark-border cropper (``ov-21`` thresholds).

    Detects exterior dark desk/scanner borders connected to the image edges,
    computes the tight bounding box of the paper interior expanded outward by
    ``+margin_px`` (default ``6px`` so no edge ink is ever clipped), and crops.
    Auto-skips (returning ``img_pil`` untouched, bit-identical) when the dark
    border covers ``< min_border_frac`` (default ``1%``) of the frame.

    When ``percentile_thr=True`` (``EXP-V3-10 Phase A``), computes
    ``dark_thr = clamp(0.35 * p75_interior, 0.05, 0.30)`` and
    ``luma_stop = clamp(0.45 * p75_interior, 0.08, 0.35)`` from the central
    ``[20%:80%, 20%:80%]`` interior crop so dim aged parchment is never clipped.
    """
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    w, h = img_pil.size
    if w < 32 or h < 32:
        return img_pil, {
            "cropped": False,
            "border_frac": 0.0,
            "bbox": (0, 0, w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    max_side = max(w, h)
    if proxy_max_dim > 0 and max_side > proxy_max_dim:
        scale = float(proxy_max_dim) / float(max_side)
        pw = max(32, int(round(w * scale)))
        ph = max(32, int(round(h * scale)))
        gray = np.asarray(
            img_pil.resize(
                (pw, ph), Image.Resampling.BILINEAR, reducing_gap=2.0
            ).convert("L"),
            dtype=np.float32,
        )
    else:
        pw, ph = w, h
        gray = np.asarray(img_pil.convert("L"), dtype=np.float32)

    eff_dark_thr = float(dark_thr)
    eff_luma_stop = float(luma_stop)
    if percentile_thr:
        iy0, iy1 = max(0, int(round(ph * 0.20))), max(1, int(round(ph * 0.80)))
        ix0, ix1 = max(0, int(round(pw * 0.20))), max(1, int(round(pw * 0.80)))
        interior = gray[iy0:iy1, ix0:ix1] * (1.0 / 255.0)
        if interior.size > 0:
            p75_int = float(np.percentile(interior, 75.0))
            eff_dark_thr = float(np.clip(0.35 * p75_int, 0.05, 0.30))
            eff_luma_stop = float(np.clip(0.45 * p75_int, 0.08, 0.35))

    border_mask = _edge_dark_border_mask(
        gray, dark_thr=eff_dark_thr, luma_stop=eff_luma_stop, dilate_px=0
    )
    border_frac = float(border_mask.mean())
    if border_frac < float(min_border_frac):
        return img_pil, {
            "cropped": False,
            "border_frac": round(border_frac, 4),
            "bbox": (0, 0, w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    paper_mask = border_mask < 0.5
    if not bool(paper_mask.any()):
        return img_pil, {
            "cropped": False,
            "border_frac": round(border_frac, 4),
            "bbox": (0, 0, w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ys = np.where(paper_mask.mean(axis=1) >= 0.02)[0]
    if ys.size == 0:
        ys = np.where(paper_mask.any(axis=1))[0]
    xs = np.where(paper_mask.mean(axis=0) >= 0.02)[0]
    if xs.size == 0:
        xs = np.where(paper_mask.any(axis=0))[0]
    y0_p, y1_p = int(ys[0]), int(ys[-1]) + 1
    x0_p, x1_p = int(xs[0]), int(xs[-1]) + 1

    sx = float(w) / float(pw)
    sy = float(h) / float(ph)
    pad = max(0, int(margin_px))
    x0 = max(0, int(np.floor(x0_p * sx)) - pad)
    y0 = max(0, int(np.floor(y0_p * sy)) - pad)
    x1 = min(w, int(np.ceil(x1_p * sx)) + pad)
    y1 = min(h, int(np.ceil(y1_p * sy)) + pad)

    if (
        (x1 - x0) < max(32, int(w * 0.25))
        or (y1 - y0) < max(32, int(h * 0.25))
        or (x0 == 0 and y0 == 0 and x1 == w and y1 == h)
    ):
        return img_pil, {
            "cropped": False,
            "border_frac": round(border_frac, 4),
            "bbox": (0, 0, w, h),
            "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    cropped = img_pil.crop((x0, y0, x1, y1))
    return cropped, {
        "cropped": True,
        "border_frac": round(border_frac, 4),
        "bbox": (x0, y0, x1, y1),
        "crop_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _paper_median_rgb(rgb: Any) -> Tuple[int, int, int]:
    """Estimate bright paper background median RGB ``(r, g, b)`` for ``BORDER_CONSTANT`` fill."""
    import numpy as np

    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return (245, 245, 245)
    sub = arr[::4, ::4, :3]
    if sub.size == 0:
        sub = arr[:, :, :3]
    flat = sub.reshape(-1, 3)
    luma = (
        0.299 * flat[:, 0].astype(np.float32)
        + 0.587 * flat[:, 1].astype(np.float32)
        + 0.114 * flat[:, 2].astype(np.float32)
    )
    thr = float(np.percentile(luma, 60.0))
    paper_px = flat[luma >= thr]
    if paper_px.shape[0] == 0:
        paper_px = flat
    med = np.median(paper_px, axis=0)
    return (
        int(np.clip(round(float(med[0])), 0, 255)),
        int(np.clip(round(float(med[1])), 0, 255)),
        int(np.clip(round(float(med[2])), 0, 255)),
    )


def _estimate_rigid_deskew_angle(
    img_pil: Any,
    max_angle_deg: float = DEFAULT_DESKEW_MAX_ANGLE_DEG,
    min_angle_deg: float = DEFAULT_DESKEW_MIN_ANGLE_DEG,
    proxy_max_dim: int = DEFAULT_DESKEW_PROXY_MAX_DIM,
    min_gain: float = DEFAULT_DESKEW_MIN_GAIN,
) -> Tuple[bool, float, float]:
    """Estimate rigid deskew angle on a ``<= 512px`` proxy without touching full-res RGB."""
    import cv2
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    w, h = img_pil.size
    if h < 128 or w < 128 or float(max_angle_deg) <= 0.0:
        return False, 0.0, round((time.perf_counter() - t0) * 1000.0, 2)

    max_side = max(w, h)
    if proxy_max_dim > 0 and max_side > proxy_max_dim:
        scale = float(proxy_max_dim) / float(max_side)
        pw = max(64, int(round(w * scale)))
        ph = max(64, int(round(h * scale)))
        gray = np.asarray(
            img_pil.convert("L").resize((pw, ph), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    else:
        pw, ph = w, h
        gray = np.asarray(img_pil.convert("L"), dtype=np.float32)

    border_mask = _edge_dark_border_mask(gray, dilate_px=6)
    paper_mask = 1.0 - border_mask
    inv = (255.0 - gray) * paper_mask
    grad_y = np.abs(cv2.Sobel(inv, cv2.CV_32F, 0, 1, ksize=3)) * paper_mask
    max_g = float(grad_y.max())
    if max_g < 1e-3:
        return False, 0.0, round((time.perf_counter() - t0) * 1000.0, 2)
    edge_u8 = np.clip(grad_y * (255.0 / max_g), 0.0, 255.0).astype(np.uint8)
    center = (pw * 0.5, ph * 0.5)

    def _proj_score(angle_deg: float) -> float:
        if angle_deg == 0.0:
            rot = edge_u8
        else:
            mat = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
            rot = cv2.warpAffine(
                edge_u8,
                mat,
                (pw, ph),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        row_proj = rot.mean(axis=1, dtype=np.float32)
        diff = np.diff(row_proj)
        return float(np.var(row_proj) + float(np.mean(diff * diff)))

    score_0 = _proj_score(0.0)
    if score_0 <= 1e-6:
        return False, 0.0, round((time.perf_counter() - t0) * 1000.0, 2)

    # Coarse search at 0.5 deg steps across [-max_angle_deg, +max_angle_deg].
    lim = float(max_angle_deg)
    n_half = int(round(lim * 2.0))
    best_coarse = 0.0
    best_coarse_score = score_0
    for k in range(-n_half, n_half + 1):
        if k == 0:
            continue
        ang = k * 0.5
        sc = _proj_score(ang)
        if sc > best_coarse_score:
            best_coarse_score = sc
            best_coarse = ang

    # Fine search at 0.1 deg steps around best_coarse.
    best_angle = best_coarse
    best_score = best_coarse_score
    for dk in range(-5, 6):
        ang = round(best_coarse + dk * 0.1, 2)
        if ang < -lim or ang > lim or ang == best_coarse:
            continue
        sc = _proj_score(ang)
        if sc > best_score:
            best_score = sc
            best_angle = ang

    deskew_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if abs(best_angle) < float(min_angle_deg) or best_score < score_0 * float(min_gain):
        return False, 0.0, deskew_ms
    return True, round(float(best_angle), 2), deskew_ms


def rigid_deskew_page(
    img_pil: Any,
    max_angle_deg: float = DEFAULT_DESKEW_MAX_ANGLE_DEG,
    min_angle_deg: float = DEFAULT_DESKEW_MIN_ANGLE_DEG,
    proxy_max_dim: int = DEFAULT_DESKEW_PROXY_MAX_DIM,
    min_gain: float = DEFAULT_DESKEW_MIN_GAIN,
) -> Tuple[Any, Dict[str, Any]]:
    """Fast deterministic global rigid deskew (``[-8 deg, +8 deg]``) via horizontal projection profile.

    Runs a coarse-to-fine search (`0.5 deg` -> `0.1 deg`) on a ``<= 512px`` grayscale
    vertical-gradient proxy (masked against exterior dark borders), maximizing horizontal
    staffline projection sharpness. Auto-skips and returns ``img_pil`` untouched
    (bit-identical) when ``|angle| < min_angle_deg`` or projection gain is below ``min_gain``.
    """
    import cv2
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    deskew_applied, best_angle, _ = _estimate_rigid_deskew_angle(
        img_pil,
        max_angle_deg=max_angle_deg,
        min_angle_deg=min_angle_deg,
        proxy_max_dim=proxy_max_dim,
        min_gain=min_gain,
    )
    if not deskew_applied:
        return img_pil, {
            "deskew_applied": False,
            "deskew_angle_deg": 0.0,
            "deskew_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    w, h = img_pil.size
    rgb = np.asarray(img_pil.convert("RGB"))
    paper_fill = _paper_median_rgb(rgb)
    mat_full = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(best_angle), 1.0)
    rotated = cv2.warpAffine(
        rgb,
        mat_full,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper_fill,
    )
    return Image.fromarray(rotated), {
        "deskew_applied": True,
        "deskew_angle_deg": round(float(best_angle), 2),
        "deskew_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def oemer_staffline_vertical_dewarp(
    img_pil: Any,
    auto_skip_px: float = DEFAULT_DEWARP_AUTO_SKIP_PX,
    proxy_max_dim: int = DEFAULT_DEWARP_PROXY_MAX_DIM,
    max_dy_guard_px: Optional[float] = DEFAULT_DEWARP_MAX_DY_GUARD_PX,
    rigid_deskew: bool = True,
    deskew_min_angle_deg: float = DEFAULT_DESKEW_MIN_ANGLE_DEG,
) -> Tuple[Any, Dict[str, Any]]:
    """Staffline-aware vertical ``y(x)`` dewarping with pre-dewarp rigid deskew.

    First applies fast global rigid deskew (``[-8 deg, +8 deg]``) so benign
    2-5 deg phone tilt does not trip the residual curvature guard. Then extracts
    horizontal staff-line ridge responses on a ``<= proxy_max_dim`` downscaled
    grayscale proxy, tracks sequential vertical phase shifts across 24 column
    stripes outward from the page center via 1D cross-correlation, fits a
    Gaussian-smoothed displacement curve ``y(x)`` clamped to ``|dy| <= 3% H``,
    guards residual curvature at ``min(40px, 0.04 * H)``, and remaps the
    full-resolution image with replicate paper-border fill.

    Clean flat pages whose rigid angle and peak-to-peak vertical shift are
    below skip thresholds return the original ``img_pil`` object untouched
    (bit-identical, zero drift).
    """
    import cv2
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d

    t0 = time.perf_counter()
    w, h = img_pil.size
    if h < 128 or w < 128:
        return img_pil, {
            "dewarp_ms": 0.0,
            "max_dy_px": 0.0,
            "skipped": True,
            "deskew_applied": False,
            "deskew_angle_deg": 0.0,
            "deskew_ms": 0.0,
        }

    if rigid_deskew:
        deskew_applied, deskew_angle_deg, deskew_ms = _estimate_rigid_deskew_angle(
            img_pil, min_angle_deg=float(deskew_min_angle_deg)
        )
    else:
        deskew_applied, deskew_angle_deg, deskew_ms = False, 0.0, 0.0
    deskew_meta = {
        "deskew_applied": deskew_applied,
        "deskew_angle_deg": deskew_angle_deg,
        "deskew_ms": deskew_ms,
    }

    # Estimate the 24-stripe shift curve at <= proxy_max_dim for <80ms CPU speed.
    max_side = max(w, h)
    if proxy_max_dim > 0 and max_side > proxy_max_dim:
        scale = float(proxy_max_dim) / float(max_side)
        pw = max(64, int(round(w * scale)))
        ph = max(64, int(round(h * scale)))
        gray = np.asarray(
            img_pil.convert("L").resize((pw, ph), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        x_scale_back = float(w) / float(pw)
        y_scale_back = float(h) / float(ph)
    else:
        pw, ph = w, h
        gray = np.asarray(img_pil.convert("L"), dtype=np.float32)
        x_scale_back = 1.0
        y_scale_back = 1.0

    # Rotate ONLY the grayscale proxy before measuring residual curvature (full-res RGB
    # is resampled at most ONCE via the fused remap below, eliminating 2x bilinear blur).
    if deskew_applied:
        p60_gray = float(np.percentile(gray, 60.0))
        mat_proxy = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), float(deskew_angle_deg), 1.0)
        gray = cv2.warpAffine(
            gray,
            mat_proxy,
            (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=p60_gray,
        )

    # Mask exterior dark desk/scanner borders before inverting so solid black
    # photo borders never generate false horizontal ridges or tilt overshoots.
    border_mask = _edge_dark_border_mask(gray, dilate_px=6)
    paper_mask = 1.0 - border_mask

    # Invert so dark ink is positive; isolate horizontal staffline ridges.
    inv = (255.0 - gray) * paper_mask
    k_len = max(15, int(round(pw * 0.025)))
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    staff_ridge = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_k)

    n_stripes = 24
    xs = np.linspace(0, pw, n_stripes + 1, dtype=np.int32)
    centers_p = 0.5 * (xs[:-1] + xs[1:])
    profiles = np.zeros((n_stripes, ph), dtype=np.float32)
    for i in range(n_stripes):
        strip = staff_ridge[:, xs[i] : xs[i + 1]]
        if strip.size == 0:
            continue
        prof = strip.mean(axis=1)
        prof = prof - prof.mean()
        norm = float(np.linalg.norm(prof))
        if norm > 1e-4:
            profiles[i] = prof / norm

    # Track sequential vertical shifts outward from the center stripe.
    max_step = max(4, int(round(ph * 0.008)))
    shifts = np.zeros(n_stripes, dtype=np.float32)
    mid = n_stripes // 2

    def _best_shift(ref: np.ndarray, cur: np.ndarray) -> float:
        if np.linalg.norm(ref) < 1e-4 or np.linalg.norm(cur) < 1e-4:
            return 0.0
        best_s = 0
        best_v = -1.0
        for s in range(-max_step, max_step + 1):
            if s >= 0:
                val = float(np.dot(ref[: ph - s], cur[s:]))
            else:
                val = float(np.dot(ref[-s:], cur[: ph + s]))
            if val > best_v:
                best_v = val
                best_s = s
        return float(best_s) if best_v > 0.15 else 0.0

    for i in range(mid + 1, n_stripes):
        shifts[i] = shifts[i - 1] + _best_shift(profiles[i - 1], profiles[i])
    for i in range(mid - 1, -1, -1):
        shifts[i] = shifts[i + 1] + _best_shift(profiles[i + 1], profiles[i])

    # Remove median offset, smooth, scale to original pixels, and clamp to <= 3% H.
    shifts = shifts - float(np.median(shifts))
    shifts = gaussian_filter1d(shifts, sigma=1.8, mode="nearest")
    shifts_orig = shifts * y_scale_back
    max_dy = float(h * 0.03)
    shifts_orig = np.clip(shifts_orig, -max_dy, max_dy)

    centers_orig = centers_p * x_scale_back
    col_x = np.arange(w, dtype=np.float32)
    col_dy = np.interp(col_x, centers_orig, shifts_orig).astype(np.float32)

    peak_to_peak = float(col_dy.max() - col_dy.min())
    eff_guard_px: Optional[float] = None
    if max_dy_guard_px is not None and float(max_dy_guard_px) > 0.0:
        if float(max_dy_guard_px) <= DEFAULT_DEWARP_MAX_DY_GUARD_PX:
            eff_guard_px = min(
                float(max_dy_guard_px), DEFAULT_DEWARP_MAX_DY_GUARD_FRAC * float(h)
            )
        else:
            eff_guard_px = float(max_dy_guard_px)

    eff_auto_skip_px = max(float(auto_skip_px), 2.0 * float(y_scale_back), 0.0025 * float(h))

    def _apply_deskew_only_rgb() -> Any:
        rgb_in = np.asarray(img_pil.convert("RGB"))
        paper_fill = _paper_median_rgb(rgb_in)
        mat_full = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(deskew_angle_deg), 1.0)
        rotated = cv2.warpAffine(
            rgb_in,
            mat_full,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=paper_fill,
        )
        return Image.fromarray(rotated)

    if peak_to_peak < eff_auto_skip_px:
        ms = (time.perf_counter() - t0) * 1000.0
        # Never blur crisp pages with sub-1 deg bilinear deskew when vertical dewarp is skipped.
        if deskew_applied and abs(float(deskew_meta["deskew_angle_deg"])) < 1.0:
            return img_pil, {
                "dewarp_ms": round(ms, 2),
                "max_dy_px": round(peak_to_peak, 2),
                "eff_auto_skip_px": round(eff_auto_skip_px, 2),
                "skipped": True,
                "vertical_dewarp_skipped": True,
                "deskew_applied": False,
                "deskew_angle_deg": 0.0,
                "deskew_ms": deskew_meta["deskew_ms"],
                "guard_triggered": False,
            }
        out_pil = _apply_deskew_only_rgb() if deskew_applied else img_pil
        return out_pil, {
            "dewarp_ms": round(ms, 2),
            "max_dy_px": round(peak_to_peak, 2),
            "eff_auto_skip_px": round(eff_auto_skip_px, 2),
            "skipped": not deskew_applied,
            "vertical_dewarp_skipped": True,
            "deskew_applied": deskew_applied,
            "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
            "deskew_ms": deskew_meta["deskew_ms"],
            "guard_triggered": False,
        }
    if eff_guard_px is not None and peak_to_peak > eff_guard_px:
        ms = (time.perf_counter() - t0) * 1000.0
        logger.warning(
            "oemer_staffline_vertical_dewarp: residual max_dy_px=%.2f exceeds guard %.2f px; "
            "skipping vertical warp",
            peak_to_peak,
            eff_guard_px,
        )
        if deskew_applied and abs(float(deskew_meta["deskew_angle_deg"])) < 1.0:
            return img_pil, {
                "dewarp_ms": round(ms, 2),
                "max_dy_px": round(peak_to_peak, 2),
                "eff_auto_skip_px": round(eff_auto_skip_px, 2),
                "skipped": True,
                "vertical_dewarp_skipped": True,
                "deskew_applied": False,
                "deskew_angle_deg": 0.0,
                "deskew_ms": deskew_meta["deskew_ms"],
                "guard_triggered": True,
                "skip_reason": "max_dy_guard",
            }
        out_pil = _apply_deskew_only_rgb() if deskew_applied else img_pil
        return out_pil, {
            "dewarp_ms": round(ms, 2),
            "max_dy_px": round(peak_to_peak, 2),
            "eff_auto_skip_px": round(eff_auto_skip_px, 2),
            "skipped": not deskew_applied,
            "vertical_dewarp_skipped": True,
            "deskew_applied": deskew_applied,
            "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
            "deskew_ms": deskew_meta["deskew_ms"],
            "guard_triggered": True,
            "skip_reason": "max_dy_guard",
        }

    row_y = np.arange(h, dtype=np.float32)[:, None]
    y_prime = (row_y + col_dy[None, :]).astype(np.float32)
    if deskew_applied:
        # Fuse rigid deskew inverse affine + vertical col_dy shift into ONE single cv2.remap
        mat_full = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(deskew_angle_deg), 1.0)
        mat_inv = cv2.invertAffineTransform(mat_full)
        x_prime = col_x[None, :]
        map_x = (mat_inv[0, 0] * x_prime + mat_inv[0, 1] * y_prime + mat_inv[0, 2]).astype(np.float32)
        map_y = (mat_inv[1, 0] * x_prime + mat_inv[1, 1] * y_prime + mat_inv[1, 2]).astype(np.float32)
    else:
        map_x = np.broadcast_to(col_x[None, :], (h, w)).astype(np.float32)
        map_y = y_prime

    rgb = np.asarray(img_pil.convert("RGB"))
    paper_fill = _paper_median_rgb(rgb)
    remapped = cv2.remap(
        rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper_fill,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return Image.fromarray(remapped), {
        "dewarp_ms": round(ms, 2),
        "max_dy_px": round(peak_to_peak, 2),
        "eff_auto_skip_px": round(eff_auto_skip_px, 2),
        "fused_single_remap": True,
        "skipped": False,
        "vertical_dewarp_skipped": False,
        "deskew_applied": deskew_applied,
        "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
        "deskew_ms": deskew_meta["deskew_ms"],
        "guard_triggered": False,
    }


DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX = 40.0
DEFAULT_DEWARP_2D_MAX_DY_GUARD_FRAC = 0.03


def oemer_staffline_2d_bilinear_dewarp(
    img_pil: Any,
    auto_skip_px: float = DEFAULT_DEWARP_AUTO_SKIP_PX,
    proxy_max_dim: int = DEFAULT_DEWARP_PROXY_MAX_DIM,
    max_dy_guard_px: Optional[float] = DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX,
    rigid_deskew: bool = True,
    deskew_min_angle_deg: float = DEFAULT_DESKEW_MIN_ANGLE_DEG,
) -> Tuple[Any, Dict[str, Any]]:
    """3-band 2D bilinear staff-grid dewarp (``EXP-V3-10 Phase A``).

    Splits the 24-stripe horizontal-ridge cross-correlation tracker into 3
    overlapping vertical bands (top / middle / bottom) to fit a lightweight
    2D ``(x, y)`` bilinear shift field:
      - Per-band vertical shift curve ``y_b(x)`` (rectifies 2D book-spine arcs
        and opposite-slope top-vs-bottom perspective tilt without tripping the
        1D global ``40 px`` guard).
      - Symmetric trapezoidal horizontal keystone ``x_b(y)`` (estimated from
        left/right staff-ridge margins across the 3 bands, gated to symmetric
        taper so short final codas never stretch).
      - Auto-skips clean flat pages bit-identically when
        ``max(peak_to_peak_y, peak_to_peak_x) < auto_skip_px`` (default ``1.5 px``).
      - Runs in ``< 100 ms`` CPU on ``<= 1280 px`` proxy.
    """
    import cv2
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d

    t0 = time.perf_counter()
    w, h = img_pil.size
    if h < 128 or w < 128:
        return img_pil, {
            "dewarp_2d_ms": 0.0,
            "max_dy_px": 0.0,
            "max_dx_px": 0.0,
            "skipped": True,
            "dewarp_2d_skipped": True,
            "deskew_applied": False,
            "deskew_angle_deg": 0.0,
            "deskew_ms": 0.0,
            "guard_triggered": False,
        }

    if rigid_deskew:
        deskew_applied, deskew_angle_deg, deskew_ms = _estimate_rigid_deskew_angle(
            img_pil, min_angle_deg=float(deskew_min_angle_deg)
        )
    else:
        deskew_applied, deskew_angle_deg, deskew_ms = False, 0.0, 0.0
    deskew_meta = {
        "deskew_applied": deskew_applied,
        "deskew_angle_deg": deskew_angle_deg,
        "deskew_ms": deskew_ms,
    }

    max_side = max(w, h)
    if proxy_max_dim > 0 and max_side > proxy_max_dim:
        scale = float(proxy_max_dim) / float(max_side)
        pw = max(64, int(round(w * scale)))
        ph = max(64, int(round(h * scale)))
        gray = np.asarray(
            img_pil.convert("L").resize((pw, ph), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        x_scale_back = float(w) / float(pw)
        y_scale_back = float(h) / float(ph)
    else:
        pw, ph = w, h
        gray = np.asarray(img_pil.convert("L"), dtype=np.float32)
        x_scale_back = 1.0
        y_scale_back = 1.0

    if deskew_applied:
        p60_gray = float(np.percentile(gray, 60.0))
        mat_proxy = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), float(deskew_angle_deg), 1.0)
        gray = cv2.warpAffine(
            gray,
            mat_proxy,
            (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=p60_gray,
        )

    border_mask = _edge_dark_border_mask(gray, dilate_px=6)
    paper_mask = 1.0 - border_mask
    inv = (255.0 - gray) * paper_mask
    k_len = max(15, int(round(pw * 0.025)))
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    staff_ridge = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_k)

    # 3 overlapping vertical bands: top [0, 42%], mid [29%, 71%], bot [58%, 100%]
    band_specs = (
        (0, max(32, int(round(ph * 0.42))), 0.21 * float(h)),
        (int(round(ph * 0.29)), max(32, int(round(ph * 0.71))), 0.50 * float(h)),
        (int(round(ph * 0.58)), ph, 0.79 * float(h)),
    )
    n_stripes = 24
    xs = np.linspace(0, pw, n_stripes + 1, dtype=np.int32)
    centers_p = 0.5 * (xs[:-1] + xs[1:])
    centers_orig = centers_p * x_scale_back
    col_x = np.arange(w, dtype=np.float32)
    mid = n_stripes // 2

    def _track_band_dy(ridge_band: np.ndarray) -> Tuple[np.ndarray, float]:
        bh = int(ridge_band.shape[0])
        if bh < 16:
            return np.zeros(w, dtype=np.float32), 0.0
        profiles = np.zeros((n_stripes, bh), dtype=np.float32)
        valid_stripes = 0
        for i in range(n_stripes):
            strip = ridge_band[:, xs[i] : xs[i + 1]]
            if strip.size == 0:
                continue
            prof = strip.mean(axis=1)
            prof = prof - prof.mean()
            norm = float(np.linalg.norm(prof))
            if norm > 1e-4:
                profiles[i] = prof / norm
                valid_stripes += 1
        if valid_stripes < 4:
            return np.zeros(w, dtype=np.float32), 0.0
        max_step = max(4, int(round(bh * 0.025)))
        shifts = np.zeros(n_stripes, dtype=np.float32)

        def _best_shift(ref: np.ndarray, cur: np.ndarray) -> float:
            if np.linalg.norm(ref) < 1e-4 or np.linalg.norm(cur) < 1e-4:
                return 0.0
            best_s = 0
            best_v = -1.0
            for s in range(-max_step, max_step + 1):
                if s >= 0:
                    val = float(np.dot(ref[: bh - s], cur[s:]))
                else:
                    val = float(np.dot(ref[-s:], cur[: bh + s]))
                if val > best_v:
                    best_v = val
                    best_s = s
            return float(best_s) if best_v > 0.15 else 0.0

        for i in range(mid + 1, n_stripes):
            shifts[i] = shifts[i - 1] + _best_shift(profiles[i - 1], profiles[i])
        for i in range(mid - 1, -1, -1):
            shifts[i] = shifts[i + 1] + _best_shift(profiles[i + 1], profiles[i])

        shifts = shifts - float(np.median(shifts))
        shifts = gaussian_filter1d(shifts, sigma=1.8, mode="nearest")
        shifts_orig = np.clip(shifts * y_scale_back, -float(h * 0.045), float(h * 0.045))
        col_dy = np.interp(col_x, centers_orig, shifts_orig).astype(np.float32)
        return col_dy, float(valid_stripes) / float(n_stripes)

    band_dys: List[np.ndarray] = []
    band_ys: List[float] = []
    band_x_bounds: List[Optional[Tuple[float, float]]] = []
    for y0_p, y1_p, yc_orig in band_specs:
        rb = staff_ridge[y0_p:y1_p, :]
        dy_b, _ = _track_band_dy(rb)
        band_dys.append(dy_b)
        band_ys.append(yc_orig)
        # Estimate left/right staff-ridge bounds for symmetric trapezoidal keystone
        col_energy = rb.mean(axis=0)
        if col_energy.size > 0:
            e_min = float(np.percentile(col_energy, 5.0))
            col_above = np.maximum(0.0, col_energy - e_min)
            e_peak = float(col_above.max())
        else:
            col_above = col_energy
            e_peak = 0.0
        if e_peak > 1.0:
            active_cols = np.where(col_above >= 0.25 * e_peak)[0]
            if active_cols.size >= max(16, int(pw * 0.25)):
                xl = float(np.percentile(active_cols, 2.0)) * x_scale_back
                xr = float(np.percentile(active_cols, 98.0)) * x_scale_back
                if (xr - xl) >= 0.35 * float(w):
                    band_x_bounds.append((xl, xr))
                    continue
        band_x_bounds.append(None)

    # Symmetric trapezoidal keystone check (top vs bottom):
    # Only engage if BOTH left and right edges taper symmetrically inward/outward
    # (prevents stretching pages with a short flush-left final coda!).
    band_dxs = [np.zeros(w, dtype=np.float32) for _ in range(3)]
    keystone_applied = False
    if band_x_bounds[0] is not None and band_x_bounds[2] is not None:
        xl_top, xr_top = band_x_bounds[0]
        xl_bot, xr_bot = band_x_bounds[2]
        d_left = xl_bot - xl_top      # > 0 if bottom is narrower on left
        d_right = xr_top - xr_bot     # > 0 if bottom is narrower on right
        w_top = xr_top - xl_top
        w_bot = xr_bot - xl_bot
        w_diff_frac = abs(w_top - w_bot) / float(w)
        # Both sides must taper in the same direction (same sign) and reasonably symmetrically
        if (
            d_left * d_right > 0.0
            and 0.02 <= w_diff_frac <= 0.25
            and min(abs(d_left), abs(d_right)) >= 0.35 * max(abs(d_left), abs(d_right))
        ):
            ref_xl = 0.5 * (xl_top + xl_bot)
            ref_xr = 0.5 * (xr_top + xr_bot)
            ref_w = max(1.0, ref_xr - ref_xl)
            max_dx = 0.035 * float(w)
            for bi in range(3):
                if band_x_bounds[bi] is None:
                    continue
                bxl, bxr = band_x_bounds[bi]
                bw = bxr - bxl
                # For destination x, sample source x_src = bxl + (x - ref_xl) * (bw / ref_w)
                x_src = bxl + (col_x - ref_xl) * (bw / ref_w)
                band_dxs[bi] = np.clip(x_src - col_x, -max_dx, max_dx).astype(np.float32)
            keystone_applied = True

    # Bilinearly interpolate dy(y, x) and dx(y, x) vertically across the 3 band centers.
    row_y = np.arange(h, dtype=np.float32)
    y0_c, y1_c, y2_c = band_ys
    w_top_y = np.clip((y1_c - row_y) / max(1.0, y1_c - y0_c), 0.0, 1.0)
    w_bot_y = np.clip((row_y - y1_c) / max(1.0, y2_c - y1_c), 0.0, 1.0)
    w_mid_y = np.clip(1.0 - w_top_y - w_bot_y, 0.0, 1.0)

    dy_field = (
        w_top_y[:, None] * band_dys[0][None, :]
        + w_mid_y[:, None] * band_dys[1][None, :]
        + w_bot_y[:, None] * band_dys[2][None, :]
    ).astype(np.float32)
    dx_field = (
        w_top_y[:, None] * band_dxs[0][None, :]
        + w_mid_y[:, None] * band_dxs[1][None, :]
        + w_bot_y[:, None] * band_dxs[2][None, :]
    ).astype(np.float32)

    peak_to_peak_y = float(dy_field.max() - dy_field.min())
    peak_to_peak_x = float(dx_field.max() - dx_field.min())
    peak_to_peak = max(peak_to_peak_y, peak_to_peak_x)

    eff_guard_px: Optional[float] = None
    if max_dy_guard_px is not None and float(max_dy_guard_px) > 0.0:
        if float(max_dy_guard_px) <= DEFAULT_DEWARP_2D_MAX_DY_GUARD_PX:
            eff_guard_px = min(
                float(max_dy_guard_px), DEFAULT_DEWARP_2D_MAX_DY_GUARD_FRAC * float(h)
            )
        else:
            eff_guard_px = float(max_dy_guard_px)

    eff_auto_skip_px = max(float(auto_skip_px), 2.0 * float(y_scale_back), 0.0025 * float(h))

    def _apply_deskew_only_rgb_2d() -> Any:
        rgb_in = np.asarray(img_pil.convert("RGB"))
        paper_fill = _paper_median_rgb(rgb_in)
        mat_full = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(deskew_angle_deg), 1.0)
        rotated = cv2.warpAffine(
            rgb_in,
            mat_full,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=paper_fill,
        )
        return Image.fromarray(rotated)

    if peak_to_peak < eff_auto_skip_px:
        ms = (time.perf_counter() - t0) * 1000.0
        out_pil = _apply_deskew_only_rgb_2d() if deskew_applied else img_pil
        return out_pil, {
            "dewarp_2d_ms": round(ms, 2),
            "max_dy_px": round(peak_to_peak_y, 2),
            "max_dx_px": round(peak_to_peak_x, 2),
            "eff_auto_skip_px": round(eff_auto_skip_px, 2),
            "keystone_applied": False,
            "skipped": not deskew_applied,
            "dewarp_2d_skipped": True,
            "deskew_applied": deskew_applied,
            "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
            "deskew_ms": deskew_meta["deskew_ms"],
            "guard_triggered": False,
        }

    if eff_guard_px is not None and peak_to_peak_y > eff_guard_px:
        ms = (time.perf_counter() - t0) * 1000.0
        logger.warning(
            "oemer_staffline_2d_bilinear_dewarp: max_dy_px=%.2f exceeds guard %.2f px; skipping",
            peak_to_peak_y,
            eff_guard_px,
        )
        out_pil = _apply_deskew_only_rgb_2d() if deskew_applied else img_pil
        return out_pil, {
            "dewarp_2d_ms": round(ms, 2),
            "max_dy_px": round(peak_to_peak_y, 2),
            "max_dx_px": round(peak_to_peak_x, 2),
            "eff_auto_skip_px": round(eff_auto_skip_px, 2),
            "keystone_applied": False,
            "skipped": not deskew_applied,
            "dewarp_2d_skipped": True,
            "deskew_applied": deskew_applied,
            "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
            "deskew_ms": deskew_meta["deskew_ms"],
            "guard_triggered": True,
            "skip_reason": "max_dy_guard",
        }

    x_prime = (col_x[None, :] + dx_field).astype(np.float32)
    y_prime = (row_y[:, None] + dy_field).astype(np.float32)
    if deskew_applied:
        mat_full = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(deskew_angle_deg), 1.0)
        mat_inv = cv2.invertAffineTransform(mat_full)
        map_x = (mat_inv[0, 0] * x_prime + mat_inv[0, 1] * y_prime + mat_inv[0, 2]).astype(np.float32)
        map_y = (mat_inv[1, 0] * x_prime + mat_inv[1, 1] * y_prime + mat_inv[1, 2]).astype(np.float32)
    else:
        map_x = x_prime
        map_y = y_prime
    rgb = np.asarray(img_pil.convert("RGB"))
    paper_fill = _paper_median_rgb(rgb)
    remapped = cv2.remap(
        rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper_fill,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return Image.fromarray(remapped), {
        "dewarp_2d_ms": round(ms, 2),
        "max_dy_px": round(peak_to_peak_y, 2),
        "max_dx_px": round(peak_to_peak_x, 2),
        "eff_auto_skip_px": round(eff_auto_skip_px, 2),
        "fused_single_remap": True,
        "keystone_applied": keystone_applied,
        "skipped": False,
        "dewarp_2d_skipped": False,
        "deskew_applied": deskew_applied,
        "deskew_angle_deg": deskew_meta["deskew_angle_deg"],
        "deskew_ms": deskew_meta["deskew_ms"],
        "guard_triggered": False,
    }


def estimate_unitsize_max_dim(
    img_pil: Any,
    base_max_dim: int = DEFAULT_UNITSIZE_BASE_DIM,
    min_dim: int = DEFAULT_UNITSIZE_MIN_DIM,
    max_dim: int = DEFAULT_UNITSIZE_MAX_DIM,
    target_unit_px: Optional[float] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Estimate adaptive ``max_dim`` from inter-staffline spacing (``unit_size``).

    Measures the dominant vertical staff-space period at ``base_max_dim`` via
    1D autocorrelation of horizontal ink ridges, using **first-local-peak**
    detection (``ac[k] > ac[k-1] and ac[k] >= ac[k+1]``) instead of raw
    ``argmax`` so monotonically decaying noisy profiles cannot pin to lag 4.0.
    """
    import cv2
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    base_dim = int(base_max_dim)
    target_u = (
        float(target_unit_px)
        if target_unit_px is not None
        else _REF_UNIT_PX_AT_1280 * (float(base_dim) / 1280.0)
    )

    work_pil, crop_meta = crop_dark_borders(img_pil)
    w0, h0 = work_pil.size
    if w0 <= 0 or h0 <= 0:
        ms = (time.perf_counter() - t0) * 1000.0
        return base_dim, {
            "unitsize_ms": round(ms, 2),
            "est_unit_px": round(target_u, 2),
            "ac_peak": 0.0,
            "target_max_dim": base_dim,
            "border_cropped": crop_meta["cropped"],
            "border_frac": crop_meta["border_frac"],
        }

    ref_scale = float(base_dim) / float(max(w0, h0))
    rw = max(64, int(round(w0 * ref_scale)))
    rh = max(64, int(round(h0 * ref_scale)))
    gray = np.asarray(
        work_pil.convert("L").resize((rw, rh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    # Zero out any residual exterior dark corners (e.g. tilted perspective frames)
    # before computing horizontal staffline ridges so ac_peak is never corrupted.
    border_mask = _edge_dark_border_mask(gray, dilate_px=6)
    inv = (255.0 - gray) * (1.0 - border_mask)

    k_len = max(15, int(round(rw * 0.025)))
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k_len, 1))
    ridge = cv2.morphologyEx(inv, cv2.MORPH_OPEN, horiz_k)
    prof = ridge.mean(axis=1)
    prof = prof - prof.mean()
    if float(np.linalg.norm(prof)) < 1e-4:
        ms = (time.perf_counter() - t0) * 1000.0
        return base_dim, {
            "unitsize_ms": round(ms, 2),
            "est_unit_px": round(target_u, 2),
            "ac_peak": 0.0,
            "target_max_dim": base_dim,
        }

    ac = np.correlate(prof, prof, mode="full")[len(prof) - 1 :]
    if ac[0] > 1e-6:
        ac = ac / ac[0]

    lo = 4
    hi = min(32, len(ac) - 2)
    if hi <= lo:
        ms = (time.perf_counter() - t0) * 1000.0
        return base_dim, {
            "unitsize_ms": round(ms, 2),
            "est_unit_px": round(target_u, 2),
            "ac_peak": 0.0,
            "target_max_dim": base_dim,
        }

    # First-local-peak detection: strictly reject monotonically decaying left edges.
    min_corr = 0.08
    peaks: List[Tuple[int, float]] = []
    for k in range(lo, hi + 1):
        val = float(ac[k])
        if val > float(ac[k - 1]) and val >= float(ac[k + 1]) and val >= min_corr:
            peaks.append((k, val))

    if not peaks:
        est_u = target_u
        best_corr = 0.0
    else:
        max_peak = max(v for _, v in peaks)
        sig_thr = max(min_corr, 0.35 * max_peak)
        best_lag, best_corr = next(
            ((k, v) for k, v in peaks if v >= sig_thr),
            peaks[0],
        )
        est_u = float(best_lag)

    ratio = target_u / max(3.5, est_u)
    target_dim = int(round(base_dim * ratio))
    target_dim = max(int(min_dim), min(int(max_dim), target_dim))
    # Snap to multiple of 32 for clean FPN/axial stride alignment.
    target_dim = int(round(target_dim / 32.0) * 32)
    target_dim = max(int(min_dim), min(int(max_dim), target_dim))

    ms = (time.perf_counter() - t0) * 1000.0
    return target_dim, {
        "unitsize_ms": round(ms, 2),
        "est_unit_px": round(est_u, 2),
        "ac_peak": round(best_corr, 4),
        "target_max_dim": target_dim,
        "border_cropped": crop_meta["cropped"],
        "border_frac": crop_meta["border_frac"],
    }
