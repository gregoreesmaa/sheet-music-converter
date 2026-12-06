"""0-parameter Staff-Space Normalization (Arch-V3-1) for arbitrary-density OMR.

Estimates the dominant inter-line staff spacing ``sp_px`` in pixels directly
from a page image using a fast (<5 ms CPU) multi-strip 1D vertical
autocorrelation + 5-line comb filter, then computes aspect-preserving target
dimensions so:

- 1-staff parts (e.g. ``30 px/sp``) are downscaled to ``~15 px/sp`` instead of
  being fed oversized.
- Dense 15-30-staff conductor scores (e.g. ``6 px/sp`` at 1536px or ``14 px/sp``
  at native 3500px) preserve ``14-16 px/sp`` acuity and signal
  ``needs_band_tiling=True`` for Arch-V3-2 band/tile reading.
- Blank, noisy, or non-music negative controls (``conf < 0.25``) fall back
  safely to standard ``max_dim=1536`` with ``needs_band_tiling=False``.

Zero learned parameters, pure NumPy + Pillow, deterministic.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from PIL import Image

__all__ = [
    "DEFAULT_TARGET_SP",
    "DEFAULT_CONF_THRESHOLD",
    "estimate_staff_space_px",
    "compute_staff_norm_dims",
    "resize_for_staff_norm",
]

DEFAULT_TARGET_SP: float = 15.0
DEFAULT_CONF_THRESHOLD: float = 0.25

ImageInput = Union[Image.Image, np.ndarray]


def _round_stride(val: float, stride: int, min_val: int, max_val: int) -> int:
    s = max(1, int(stride))
    lo = max(s, (int(min_val) + s - 1) // s * s)
    hi = max(lo, (int(max_val) // s) * s)
    rounded = int(round(float(val) / float(s))) * s
    return max(lo, min(hi, rounded))


def _extract_darkness_strips(
    img_rgb_or_gray: ImageInput,
    num_strips: int = 16,
    strip_w: int = 16,
) -> np.ndarray:
    """Extract ``(K, H)`` horizontal-mean darkness profiles from narrow vertical strips.

    Sampling narrow strips (``<= 16 px`` wide) keeps staff-line vertical drift
    below ``~1.1 px`` even at ``±4°`` tilt while touching only ``<= 256``
    columns of high-res pages via zero-copy views for <5 ms CPU latency.
    """
    if isinstance(img_rgb_or_gray, Image.Image):
        if img_rgb_or_gray.mode not in ("L", "RGB", "RGBA"):
            arr = np.asarray(img_rgb_or_gray.convert("L"))
        else:
            arr = np.asarray(img_rgb_or_gray)
    else:
        arr = np.asarray(img_rgb_or_gray)

    if arr.ndim < 2 or arr.shape[0] < 32 or arr.shape[1] < 16:
        return np.empty((0, 0), dtype=np.float32)

    h, w = int(arr.shape[0]), int(arr.shape[1])

    # Avoid outer 8% scanner/desk borders when page is wide enough.
    margin = int(round(0.08 * w))
    x0 = margin if (w - 2 * margin) >= 32 else 0
    x1 = (w - margin) if x0 > 0 else w
    span = x1 - x0

    eff_strip_w = max(8, min(int(strip_w), span // 4 if span >= 32 else span))
    max_k = max(1, span // eff_strip_w)
    k = min(int(num_strips), max_k)

    if k == 1:
        starts = [x0 + max(0, (span - eff_strip_w) // 2)]
    else:
        starts = [int(v) for v in np.linspace(x0, x1 - eff_strip_w, num=k)]

    dark_kh = np.empty((k, h), dtype=np.float32)

    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            inv = 1.0 / (255.0 * float(eff_strip_w))
            for i, s in enumerate(starts):
                dark_kh[i] = 1.0 - arr[:, s : s + eff_strip_w].sum(axis=1, dtype=np.uint32) * inv
        elif arr.dtype == np.bool_:
            inv = 1.0 / float(eff_strip_w)
            for i, s in enumerate(starts):
                dark_kh[i] = 1.0 - arr[:, s : s + eff_strip_w].sum(axis=1, dtype=np.uint32) * inv
        else:
            scale = 1.0 / 255.0 if float(np.max(arr[:, starts[0] : starts[0] + eff_strip_w])) > 1.5 else 1.0
            inv = scale / float(eff_strip_w)
            for i, s in enumerate(starts):
                dark_kh[i] = 1.0 - arr[:, s : s + eff_strip_w].sum(axis=1, dtype=np.float32) * inv
    else:
        if arr.dtype == np.uint8:
            inv = 1.0 / (255.0 * 3.0 * float(eff_strip_w))
            for i, s in enumerate(starts):
                dark_kh[i] = 1.0 - arr[:, s : s + eff_strip_w, :3].sum(axis=(1, 2), dtype=np.uint32) * inv
        else:
            sample_max = float(np.max(arr[:, starts[0] : starts[0] + eff_strip_w, :3]))
            scale = 1.0 / 255.0 if sample_max > 1.5 else 1.0
            inv = scale / (3.0 * float(eff_strip_w))
            for i, s in enumerate(starts):
                dark_kh[i] = 1.0 - arr[:, s : s + eff_strip_w, :3].sum(axis=(1, 2), dtype=np.float32) * inv

    np.clip(dark_kh, 0.0, 1.0, out=dark_kh)
    return dark_kh


def _vertical_highpass_relu(strips: np.ndarray, bg_win: int = 15) -> np.ndarray:
    """Subtract a vertical boxcar baseline via cumsum and keep positive ink peaks.

    Eliminates slow lighting gradients, dark desk borders, and thick solid blocks
    while preserving thin horizontal staff lines across ``sp in [4, 60] px``.
    """
    k, h = strips.shape
    win = max(3, int(bg_win) | 1)
    if win >= h:
        win = max(3, (h // 2) | 1)
    pad = win // 2

    # Edge-pad along axis=1 so page borders don't create false impulses.
    padded = np.pad(strips, ((0, 0), (pad, pad)), mode="edge")
    csum = np.empty((k, padded.shape[1] + 1), dtype=np.float32)
    csum[:, 0] = 0.0
    np.cumsum(padded, axis=1, out=csum[:, 1:])
    local_mean = (csum[:, win:] - csum[:, :-win]) * (1.0 / float(win))
    hp = strips - local_mean
    np.maximum(hp, 0.0, out=hp)
    return hp


def _interp_1d(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Linear interpolation of 1D array ``arr`` at float positions ``idx``."""
    n = arr.shape[0]
    idx_c = np.clip(idx, 0.0, float(n - 1))
    lo = np.floor(idx_c).astype(np.int64)
    hi = np.minimum(lo + 1, n - 1)
    frac = idx_c - lo
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def estimate_staff_space_px(
    img_rgb_or_gray: ImageInput,
    *,
    min_sp: float = 4.0,
    max_sp: float = 60.0,
    num_strips: int = 16,
    strip_w: int = 16,
) -> tuple[float, float]:
    """Estimate dominant staff-space pitch ``(sp_px, confidence)`` in <5 ms CPU.

    Uses shift-invariant 1D vertical autocorrelation summed across narrow
    vertical strips (robust to ``±4°`` tilt and page curvature) followed by a
    5-line staff comb filter (harmonics ``1..4 * sp`` minus mid-space troughs
    ``0.5, 1.5, 2.5, 3.5 * sp``) to reject subharmonics, text, and blank pages.

    Returns:
        ``(sp_px, confidence)`` where ``confidence in [0.0, 1.0]``. When no
        reliable staff-line periodicity is present (blank/non-music), returns
        ``(0.0, 0.0)`` or low confidence ``< 0.25``.
    """
    strips = _extract_darkness_strips(
        img_rgb_or_gray,
        num_strips=num_strips,
        strip_w=strip_w,
    )
    if strips.size == 0:
        return 0.0, 0.0

    k, h = strips.shape
    eff_min_sp = max(3.0, float(min_sp))
    eff_max_sp = min(float(max_sp), float(h) / 5.5)
    if eff_max_sp <= eff_min_sp:
        return 0.0, 0.0

    hp = _vertical_highpass_relu(strips, bg_win=15)

    # Gate out blank / near-uniform pages before FFT.
    peak_ink = float(np.max(hp))
    if peak_ink < 0.06:
        return 0.0, 0.0

    # Suppress very faint background noise (< 15% of peak ink or < 0.025).
    noise_floor = max(0.025, 0.15 * peak_ink)
    hp = np.where(hp >= noise_floor, hp, 0.0).astype(np.float32, copy=False)

    # Require at least some energy across the strips.
    total_energy = float(np.sum(hp * hp))
    if total_energy <= 1e-6:
        return 0.0, 0.0

    # Batch 1D autocorrelation across all K strips via real FFT.
    max_lag = int(math.ceil(4.2 * eff_max_sp)) + 2
    max_lag = min(max_lag, h - 1)
    n_fft = 1 << int(math.ceil(math.log2(max(64, h + max_lag))))
    spec = np.fft.rfft(hp, n=n_fft, axis=1)
    power = spec.real * spec.real + spec.imag * spec.imag
    ac_total = np.fft.irfft(power, n=n_fft, axis=1).sum(axis=0)[: max_lag + 1]

    r0 = float(ac_total[0])
    if r0 <= 1e-8 or not math.isfinite(r0):
        return 0.0, 0.0

    r = np.maximum(ac_total / r0, 0.0)

    # Evaluate 5-line staff comb score on a fine 0.5-px grid.
    # For an ideal 5-line staff: r(sp)=0.8, r(2sp)=0.6, r(3sp)=0.4, r(4sp)=0.2
    # and half-integer troughs r((m-0.5)*sp) = 0 -> max theoretical comb = 0.60.
    grid = np.arange(eff_min_sp, eff_max_sp + 1e-6, 0.5, dtype=np.float64)
    if grid.size == 0:
        return 0.0, 0.0

    h1 = _interp_1d(r, 1.0 * grid)
    h2 = _interp_1d(r, 2.0 * grid)
    h3 = _interp_1d(r, 3.0 * grid)
    h4 = _interp_1d(r, 4.0 * grid)

    t0 = _interp_1d(r, 0.5 * grid)
    t1 = _interp_1d(r, 1.5 * grid)
    t2 = _interp_1d(r, 2.5 * grid)
    t3 = _interp_1d(r, 3.5 * grid)

    comb = (
        0.40 * (h1 - t0)
        + 0.30 * (h2 - t1)
        + 0.20 * (h3 - t2)
        + 0.10 * (h4 - t3)
    )

    # Reject candidates where fundamental is weaker than its half-lag trough
    # or weaker than 55% of its 2nd harmonic (prevents sp/2 octave errors).
    valid = (h1 > t0) & (h1 >= 0.55 * h2) & (h2 > t1)
    comb_masked = np.where(valid, comb, -1.0)

    best_idx = int(np.argmax(comb_masked))
    best_score = float(comb_masked[best_idx])
    if best_score <= 0.0:
        return 0.0, 0.0

    # Parabolic sub-grid refinement around best_idx.
    best_sp = float(grid[best_idx])
    if 0 < best_idx < grid.size - 1:
        y_m = float(comb[best_idx - 1])
        y_0 = float(comb[best_idx])
        y_p = float(comb[best_idx + 1])
        denom = y_m - 2.0 * y_0 + y_p
        if denom < -1e-9:
            delta = 0.5 * (y_m - y_p) / denom
            delta = max(-0.5, min(0.5, delta))
            best_sp = float(grid[best_idx] + delta * 0.5)

    # Ideal 5-line comb score is 0.60; map to [0, 1] confidence.
    conf = float(max(0.0, min(1.0, best_score / 0.55)))
    return best_sp, conf


def compute_staff_norm_dims(
    w: int,
    h: int,
    sp_px: float,
    conf: float,
    target_sp: float = DEFAULT_TARGET_SP,
    min_scale: float = 0.5,
    max_scale: float = 2.5,
    max_dim_single: int = 1536,
    max_dim_banded: int = 3584,
    stride: int = 16,
    *,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> tuple[int, int, bool]:
    """Compute staff-space-normalized ``(new_w, new_h, needs_band_tiling)``.

    Args:
        w: Original image width in pixels.
        h: Original image height in pixels.
        sp_px: Estimated inter-line staff spacing in pixels.
        conf: Estimator confidence in ``[0, 1]``.
        target_sp: Desired normalized staff-space pitch (default ``15.0 px``).
        min_scale: Lower bound on resize factor (default ``0.5``).
        max_scale: Upper bound on resize factor (default ``2.5``).
        max_dim_single: Max edge for single-pass full-page encoding (default ``1536``).
        max_dim_banded: Max edge when band/tile reading is needed (default ``3584``).
        stride: Spatial multiple for encoder compatibility (default ``16``).
        conf_threshold: Minimum confidence to apply staff-space scaling
            (default ``0.25``); below this, falls back to standard
            ``max_dim_single`` with ``needs_band_tiling=False``.

    Returns:
        ``(new_w, new_h, needs_band_tiling)`` with both dimensions multiples of
        ``stride``.
    """
    orig_w = max(1, int(w))
    orig_h = max(1, int(h))
    s = max(1, int(stride))
    eff_single = max(s, int(max_dim_single))
    eff_banded = max(eff_single, int(max_dim_banded))

    # Safe fallback for blank/non-music negative controls or invalid sp_px.
    if (
        not math.isfinite(float(conf))
        or float(conf) < float(conf_threshold)
        or not math.isfinite(float(sp_px))
        or float(sp_px) <= 0.0
    ):
        max_side = max(orig_w, orig_h)
        fb_scale = min(1.0, float(eff_single) / float(max_side))
        fb_w = _round_stride(orig_w * fb_scale, s, s, eff_single)
        fb_h = _round_stride(orig_h * fb_scale, s, s, eff_single)
        return fb_w, fb_h, False

    raw_scale = float(target_sp) / float(sp_px)
    scale = max(float(min_scale), min(float(max_scale), raw_scale))

    scaled_w = float(orig_w) * scale
    scaled_h = float(orig_h) * scale
    long_edge = max(scaled_w, scaled_h)

    if long_edge > float(eff_banded):
        cap = float(eff_banded) / long_edge
        scaled_w *= cap
        scaled_h *= cap

    needs_band = max(scaled_w, scaled_h) > float(eff_single)
    cap_edge = eff_banded if needs_band else eff_single
    new_w = _round_stride(scaled_w, s, s, cap_edge)
    new_h = _round_stride(scaled_h, s, s, cap_edge)
    needs_band = max(new_w, new_h) > eff_single
    return new_w, new_h, needs_band


def resize_for_staff_norm(
    img: Image.Image,
    *,
    target_sp: float = DEFAULT_TARGET_SP,
    min_scale: float = 0.5,
    max_scale: float = 2.5,
    max_dim_single: int = 1536,
    max_dim_banded: int = 3584,
    stride: int = 16,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
) -> tuple[Image.Image, float, float, bool]:
    """Estimate staff spacing and anti-alias-resize a PIL page image.

    Uses ``BOX`` for downscaling and ``LANCZOS`` for upscaling (matching
    ``staff_unet2d.resize_page_image``) so thin 1-2 px staff lines do not alias.

    Returns:
        ``(resized_rgb_img, sp_px, conf, needs_band_tiling)``.
    """
    sp_px, conf = estimate_staff_space_px(img)
    orig_w, orig_h = img.size
    new_w, new_h, needs_band = compute_staff_norm_dims(
        orig_w,
        orig_h,
        sp_px,
        conf,
        target_sp=target_sp,
        min_scale=min_scale,
        max_scale=max_scale,
        max_dim_single=max_dim_single,
        max_dim_banded=max_dim_banded,
        stride=stride,
        conf_threshold=conf_threshold,
    )
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if (orig_w, orig_h) == (new_w, new_h):
        return rgb, sp_px, conf, needs_band
    resample = (
        Image.Resampling.BOX
        if (orig_w > new_w or orig_h > new_h)
        else Image.Resampling.LANCZOS
    )
    return rgb.resize((new_w, new_h), resample), sp_px, conf, needs_band
