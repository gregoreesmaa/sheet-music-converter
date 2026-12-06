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
    "DEFAULT_MIN_SP_SINGLE",
    "estimate_staff_space_px",
    "compute_staff_norm_dims",
    "resize_for_staff_norm",
]

DEFAULT_TARGET_SP: float = 15.0
DEFAULT_CONF_THRESHOLD: float = 0.25
DEFAULT_MIN_SP_SINGLE: float = 8.5

ImageInput = Union[Image.Image, np.ndarray]


def _to_array(img_rgb_or_gray: ImageInput) -> np.ndarray:
    if isinstance(img_rgb_or_gray, Image.Image):
        if img_rgb_or_gray.mode not in ("L", "RGB", "RGBA"):
            return np.asarray(img_rgb_or_gray.convert("L"))
        return np.asarray(img_rgb_or_gray)
    return np.asarray(img_rgb_or_gray)


def _round_stride(val: float, stride: int, min_val: int, max_val: int) -> int:
    s = max(1, int(stride))
    lo = max(s, (int(min_val) + s - 1) // s * s)
    hi = max(lo, (int(max_val) // s) * s)
    rounded = int(round(float(val) / float(s))) * s
    return max(lo, min(hi, rounded))


def _extract_darkness_strips(
    img_rgb_or_gray: ImageInput,
    num_strips: int = 16,
    strip_w: int = 8,
) -> np.ndarray:
    """Extract ``(K, H)`` horizontal-mean darkness profiles from narrow vertical strips.

    Sampling narrow strips (``8 px`` wide by default) keeps staff-line vertical
    drift below ``~0.55 px`` at ``±4°`` tilt while touching only ``<= 128``
    columns of high-res pages via zero-copy views for <5 ms CPU latency.
    """
    arr = _to_array(img_rgb_or_gray)

    if arr.ndim < 2 or arr.shape[0] < 32 or arr.shape[1] < 16:
        return np.empty((0, 0), dtype=np.float32)

    h, w = int(arr.shape[0]), int(arr.shape[1])

    # Avoid outer 8% scanner/desk borders when page is wide enough.
    margin = int(round(0.08 * w))
    x0 = margin if (w - 2 * margin) >= 32 else 0
    x1 = (w - margin) if x0 > 0 else w
    span = x1 - x0

    eff_strip_w = max(4, min(int(strip_w), span // 4 if span >= 32 else span))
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


def _extract_sheared_darkness_strips(
    arr: np.ndarray,
    angles_deg: tuple[float, ...] = (-4.0, 4.0),
    num_strips: int = 16,
    strip_w: int = 16,
) -> list[np.ndarray]:
    """Extract sheared ``(K, H)`` darkness strips for micro-tilt recovery without rotating the page."""
    if arr.ndim < 2 or arr.shape[0] < 32 or arr.shape[1] < 32:
        return []
    h, w = int(arr.shape[0]), int(arr.shape[1])
    margin = int(round(0.08 * w))
    x0 = margin if (w - 2 * margin) >= 32 else 0
    x1 = (w - margin) if x0 > 0 else w
    span = x1 - x0
    eff_w = max(8, min(int(strip_w), span // 4 if span >= 32 else span))
    k = min(int(num_strips), max(1, span // eff_w))
    starts = (
        [x0 + max(0, (span - eff_w) // 2)]
        if k == 1
        else [int(v) for v in np.linspace(x0, x1 - eff_w, num=k)]
    )

    patches = np.empty((k, h, eff_w), dtype=np.float32)
    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            inv = 1.0 / 255.0
            for i, s in enumerate(starts):
                patches[i] = 1.0 - arr[:, s : s + eff_w].astype(np.float32) * inv
        else:
            scale = 1.0 / 255.0 if float(np.max(arr[:, starts[0] : starts[0] + eff_w])) > 1.5 else 1.0
            for i, s in enumerate(starts):
                patches[i] = 1.0 - arr[:, s : s + eff_w].astype(np.float32) * scale
    else:
        if arr.dtype == np.uint8:
            inv = 1.0 / (255.0 * 3.0)
            for i, s in enumerate(starts):
                patches[i] = 1.0 - arr[:, s : s + eff_w, :3].sum(axis=2, dtype=np.uint16).astype(np.float32) * inv
        else:
            scale = 1.0 / 255.0 if float(np.max(arr[:, starts[0] : starts[0] + eff_w, :3])) > 1.5 else 1.0
            inv = scale / 3.0
            for i, s in enumerate(starts):
                patches[i] = 1.0 - arr[:, s : s + eff_w, :3].sum(axis=2, dtype=np.float32) * inv
    np.clip(patches, 0.0, 1.0, out=patches)

    half_w = 0.5 * (eff_w - 1)
    inv_w = 1.0 / float(eff_w)
    out: list[np.ndarray] = []
    for deg in angles_deg:
        slope = math.tan(math.radians(deg))
        acc = np.zeros((k, h), dtype=np.float32)
        for c in range(eff_w):
            dy = int(round((c - half_w) * slope))
            if dy == 0:
                acc += patches[:, :, c]
            elif dy > 0:
                acc[:, dy:] += patches[:, :-dy, c]
                acc[:, :dy] += patches[:, :1, c]
            else:
                sdy = -dy
                acc[:, :-sdy] += patches[:, sdy:, c]
                acc[:, -sdy:] += patches[:, -1:, c]
        acc *= inv_w
        out.append(acc)
    return out


def _non_staff_ink_density(arr: np.ndarray, sp_px: float) -> float:
    """Fast (<1.5 ms) horizontal-line-subtracted notation-ink density for blank-staff rejection.

    Measures the fraction of interior pixels with strong non-horizontal-line
    darkness (noteheads, stems, clefs, barlines, beams) after subtracting
    continuous horizontal staff lines (with ±1-row tilt tolerance).
    """
    if arr.ndim < 2 or arr.shape[0] < 32 or arr.shape[1] < 32:
        return 0.0
    h, w = int(arr.shape[0]), int(arr.shape[1])
    margin = int(round(0.08 * w))
    x0 = margin if (w - 2 * margin) >= 64 else 0
    x1 = (w - margin) if x0 > 0 else w

    # 4x vertical, 4x horizontal single-channel interior view -> <0.4 ms even on 4000px pages.
    if arr.ndim == 2:
        sub = arr[::4, x0:x1:4]
    else:
        # Green channel approximates luminance with zero 3-channel reduction overhead.
        sub = arr[::4, x0:x1:4, 1]
    if sub.dtype == np.uint8:
        dark = 1.0 - sub.astype(np.float32) * (1.0 / 255.0)
    else:
        scale = 1.0 / 255.0 if float(np.max(sub)) > 1.5 else 1.0
        dark = 1.0 - sub.astype(np.float32) * scale
    np.clip(dark, 0.0, 1.0, out=dark)

    sh, sw = dark.shape
    if sh < 8 or sw < 16:
        return 0.0

    # Local vertical baseline subtraction (removes lighting gradients / shadows).
    win = max(5, min(19, int(round(max(4.0, sp_px) * 0.5)) | 1))
    if win >= sh:
        win = max(3, (sh // 2) | 1)
    pad = win // 2
    p = np.pad(dark, ((pad, pad), (0, 0)), mode="edge")
    cs = np.empty((p.shape[0] + 1, sw), dtype=np.float32)
    cs[0] = 0.0
    np.cumsum(p, axis=0, out=cs[1:])
    bg = (cs[win:] - cs[:-win]) * (1.0 / float(win))
    fg = np.maximum(dark - bg, 0.0)

    # Suppress continuous horizontal staff lines (dark at both x-d and x+d, ±1 row for tilt).
    d = max(3, min(10, int(round(0.45 * max(6.0, sp_px)))))
    if sw <= 2 * d + 2:
        return 0.0
    c = fg[1:-1, d:-d]
    left_max = np.maximum(np.maximum(fg[:-2, : -2 * d], fg[1:-1, : -2 * d]), fg[2:, : -2 * d])
    right_max = np.maximum(np.maximum(fg[:-2, 2 * d :], fg[1:-1, 2 * d :]), fg[2:, 2 * d :])
    horiz_line = np.minimum(left_max, right_max)
    non_line = np.maximum(c - horiz_line, 0.0)
    # Contrast-adaptive threshold so faded/low-contrast photos preserve notehead
    # ink while high-contrast blank staff paper still rejects cleanly.
    p99_fg = float(np.percentile(fg, 99.0))
    ink_thr = max(0.08, min(0.25, 0.35 * p99_fg))
    return float(np.mean(non_line > ink_thr))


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


def _score_darkness_strips(
    strips: np.ndarray,
    *,
    min_sp: float = 4.0,
    max_sp: float = 60.0,
) -> tuple[float, float]:
    """Run per-strip normalized 1D FFT autocorrelation + 5-line comb filter."""
    if strips.size == 0:
        return 0.0, 0.0

    k, h = strips.shape
    eff_min_sp = max(3.0, float(min_sp))
    eff_max_sp = min(float(max_sp), float(h) / 5.5)
    if eff_max_sp <= eff_min_sp:
        return 0.0, 0.0

    hp = _vertical_highpass_relu(strips, bg_win=11)

    # Gate out blank / near-uniform pages before FFT using per-strip p98.5.
    p98 = np.percentile(hp, 98.5, axis=1, keepdims=True)
    if float(np.max(p98)) < 0.06:
        return 0.0, 0.0

    # Clip extreme dark desk-border / title-block spikes per strip so faint
    # dense photo staff lines are not swamped, then apply per-strip noise floor.
    hp = np.minimum(hp, np.maximum(p98, 0.05))
    noise_floor = np.maximum(0.015, 0.12 * p98)
    hp = np.where(hp >= noise_floor, hp, 0.0).astype(np.float32, copy=False)

    # Per-strip L2 normalization so 1-2 border/brace strips cannot dominate r0.
    norms = np.sqrt(np.sum(hp * hp, axis=1, keepdims=True))
    valid_strips = (p98[:, 0] >= 0.05) & (norms[:, 0] > 1e-3)
    if not np.any(valid_strips):
        return 0.0, 0.0
    hp = hp[valid_strips] / norms[valid_strips]

    # Batch 1D autocorrelation across all valid strips via real FFT.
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


def estimate_staff_space_px(
    img_rgb_or_gray: ImageInput,
    *,
    min_sp: float = 4.0,
    max_sp: float = 60.0,
    num_strips: int = 16,
    strip_w: int = 8,
    min_notation_ink: float = 0.0020,
    shear_fallback_conf: float = 0.30,
) -> tuple[float, float]:
    """Estimate dominant staff-space pitch ``(sp_px, confidence)`` in <5 ms CPU.

    Uses per-strip L2-normalized 1D vertical autocorrelation across narrow
    vertical strips (``8 px`` wide, robust to ``±4°`` tilt, dark desk borders,
    and page curvature) followed by a 5-line staff comb filter. When base
    confidence is below ``shear_fallback_conf`` (default ``0.30``), runs a fast
    ``{-4°, +4°}`` micro-shear recovery pass. Finally, a <1.5 ms
    horizontal-line-subtracted notation-ink check rejects blank staff paper.

    Returns:
        ``(sp_px, confidence)`` where ``confidence in [0.0, 1.0]``. When no
        reliable populated staff-line periodicity is present (blank, blank-staff,
        or non-music), returns ``(0.0, 0.0)`` or low confidence ``< 0.25``.
    """
    arr = _to_array(img_rgb_or_gray)
    strips = _extract_darkness_strips(
        arr,
        num_strips=num_strips,
        strip_w=strip_w,
    )
    if strips.size == 0:
        return 0.0, 0.0

    best_sp, conf = _score_darkness_strips(strips, min_sp=min_sp, max_sp=max_sp)

    # Fast 3-angle micro-shear fallback ({-4°, +4°}) only when 0° conf is low
    # (zero extra cost on clean upright pages).
    if conf < float(shear_fallback_conf) and arr.shape[0] >= 64 and arr.shape[1] >= 64:
        for sheared in _extract_sheared_darkness_strips(
            arr,
            angles_deg=(-4.0, 4.0),
            num_strips=num_strips,
            strip_w=max(16, int(strip_w) * 2),
        ):
            s_sp, s_conf = _score_darkness_strips(sheared, min_sp=min_sp, max_sp=max_sp)
            if s_conf > conf:
                best_sp, conf = s_sp, s_conf

    # Reject blank staff paper (strong 5-line periodicity but near-zero
    # non-horizontal-line notation ink).
    if conf >= DEFAULT_CONF_THRESHOLD and float(min_notation_ink) > 0.0:
        ink_dens = _non_staff_ink_density(arr, best_sp)
        if ink_dens < float(min_notation_ink):
            conf = min(conf, 0.10)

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
    min_sp_single: float = DEFAULT_MIN_SP_SINGLE,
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
        min_sp_single: Critical Nyquist staff-space floor at ``max_dim_single``
            (default ``8.5 px``). Band tiling is ONLY triggered when fitting
            inside ``max_dim_single`` would compress ``sp_px`` below this floor.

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

    # Only trigger multi-band tiling when fitting inside max_dim_single would
    # compress staff spacing below the critical Nyquist acuity floor.
    max_orig = max(orig_w, orig_h)
    sp_at_single = float(sp_px) * min(1.0, float(eff_single) / float(max_orig))
    allow_banding = sp_at_single < float(min_sp_single)

    if not allow_banding:
        if long_edge > float(eff_single):
            cap = float(eff_single) / long_edge
            scaled_w *= cap
            scaled_h *= cap
        new_w = _round_stride(scaled_w, s, s, eff_single)
        new_h = _round_stride(scaled_h, s, s, eff_single)
        return new_w, new_h, False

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
    min_sp_single: float = DEFAULT_MIN_SP_SINGLE,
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
        min_sp_single=min_sp_single,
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
