"""Online Visual Augmentation (G6) and Loader Anti-Fingerprint Parity (G9).

All transforms operate on RGB ``uint8`` HWC numpy arrays ``(H, W, 3)`` and
optionally co-transform normalized ``prose_gt_boxes`` (dicts with ``"bbox": [x0, y0, x1, y1]``
in ``[0, 1]``). Every transform is strictly opt-in and deterministic when given a
seeded ``np.random.Generator`` or ``random.Random``.

Implemented modules:
  G6:
    1. ``resize_5kernel_rgb``: 5-kernel online resize
       (35% AREA/BOX, 25% CUBIC/LANCZOS, 20% LINEAR, 12% linear-light gamma=2.2,
       8% NEAREST with strict 0% NEAREST guard when ``sp_at_1024 < 4.5``).
    2. ``apply_fractional_zoom``: fractional zoom ``z in [0.73, 1.25] \\ {1.0}``
       + ``+/-3..6%`` anisotropic jitter + exact ``prose_gt_boxes`` co-transform.
    3. ``apply_cleartype_subpixel_aa``: ClearType RGB subpixel AA + AA gamma in
       ``[1.0, 2.2]`` with thin-line contrast ``>= 12%`` guard.
    4. ``apply_staff_notched_fda``: Staff-notched 2D-FFT FDA (``beta in [0.01, 0.12]``,
       ``kx ~= 0`` staff-harmonic notch, strict ``0`` staff bleed on ``neg_control``).
    5. ``apply_anisotropic_mtf_ringing``: directional optical MTF blur + Wiener ringing.
    6. ``apply_halftone_screen``: Haar / AM-FM halftone print screening.
    7. ``apply_masked_lab_wct``: Foreground/background-separated ``L*a*b*`` WCT.
    8. ``apply_diffeomorphic_elastic_warp``: Smooth Simplex/Worley elastic warp
       enforcing ``det(J) > 0.7`` and ``|Delta_y_rel| <= 0.08 * sp`` with
       ``prose_gt_boxes`` co-warping.
  G9:
    9. ``apply_g9_loader_parity``: sub-pixel AA/scale jitter ``0.94..1.06x``,
       ``sigma <= 0.45 px``, unified margin/background/JPEG Q-table parity.
"""

from __future__ import annotations

import io
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

RngLike = Union[np.random.Generator, random.Random, int, None]


def _as_np_rng(rng: RngLike) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, random.Random):
        return np.random.default_rng(rng.getrandbits(64))
    if isinstance(rng, int):
        return np.random.default_rng(rng)
    return np.random.default_rng()


def _estimate_paper_color(arr: np.ndarray) -> np.ndarray:
    """Estimate background paper RGB color from border pixels (robust 85th percentile)."""
    h, w = arr.shape[:2]
    bw = max(1, min(8, h // 16, w // 16))
    border = np.concatenate(
        [
            arr[:bw, :, :].reshape(-1, 3),
            arr[h - bw :, :, :].reshape(-1, 3),
            arr[:, :bw, :].reshape(-1, 3),
            arr[:, w - bw :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.percentile(border, 85, axis=0).astype(np.uint8)


def _luma_01(arr: np.ndarray) -> np.ndarray:
    """Compute Rec.601 luminance in [0, 1] float32."""
    f = arr.astype(np.float32) * (1.0 / 255.0)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def measure_thin_line_contrast(arr: np.ndarray) -> float:
    """Measure effective ink-vs-paper contrast in ``[0, 1]`` for thin-line guard.

    Uses robust 98th percentile (paper) minus 0.5th percentile (thin ink) of
    luminance so thin 1-2 px staff lines and stems are captured accurately.
    """
    luma = _luma_01(arr)
    bg = float(np.percentile(luma, 98.0))
    fg = float(np.percentile(luma, 0.5))
    return max(0.0, bg - fg)


def _copy_box_with_bbox(box: Dict[str, Any], new_bbox: List[float]) -> Dict[str, Any]:
    out = dict(box)
    out["bbox"] = [float(v) for v in new_bbox]
    return out


# ---------------------------------------------------------------------------
# 1. G6: 5-Kernel Online Resize
# ---------------------------------------------------------------------------

_FIVE_KERNEL_WEIGHTS: Tuple[Tuple[str, float], ...] = (
    ("area", 0.35),
    ("cubic_lanczos", 0.25),
    ("linear", 0.20),
    ("linear_light_g22", 0.12),
    ("nearest", 0.08),
)


def sample_5kernel_name(
    sp_at_1024: Optional[float] = None,
    rng: RngLike = None,
) -> str:
    """Sample one of the 5 resize kernels with strict 0% NEAREST when ``sp_at_1024 < 4.5``."""
    gen = _as_np_rng(rng)
    names: List[str] = []
    weights: List[float] = []
    for name, w in _FIVE_KERNEL_WEIGHTS:
        if name == "nearest" and sp_at_1024 is not None and float(sp_at_1024) < 4.5:
            continue
        names.append(name)
        weights.append(w)
    probs = np.asarray(weights, dtype=np.float64)
    probs /= probs.sum()
    idx = int(gen.choice(len(names), p=probs))
    return names[idx]


def resize_5kernel_rgb(
    arr: np.ndarray,
    dst_w: int,
    dst_h: int,
    *,
    sp_at_1024: Optional[float] = None,
    rng: RngLike = None,
    kernel_override: Optional[str] = None,
    return_kernel: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, str]]:
    """Resize RGB ``uint8`` array using one of 5 kernels.

    Kernels:
      - ``"area"`` (35%): ``cv2.INTER_AREA`` (or PIL BOX)
      - ``"cubic_lanczos"`` (25%): 50/50 ``cv2.INTER_CUBIC`` / ``cv2.INTER_LANCZOS4``
      - ``"linear"`` (20%): ``cv2.INTER_LINEAR``
      - ``"linear_light_g22"`` (12%): sRGB->linear (``gamma=2.2``), resize, linear->sRGB
      - ``"nearest"`` (8%, strictly 0% when ``sp_at_1024 < 4.5``): ``cv2.INTER_NEAREST``
    """
    dst_w = max(1, int(dst_w))
    dst_h = max(1, int(dst_h))
    gen = _as_np_rng(rng)

    if kernel_override is not None:
        kernel = str(kernel_override).strip().lower()
        if kernel == "nearest" and sp_at_1024 is not None and float(sp_at_1024) < 4.5:
            kernel = "area"
    else:
        kernel = sample_5kernel_name(sp_at_1024=sp_at_1024, rng=gen)

    if arr.shape[1] == dst_w and arr.shape[0] == dst_h:
        out = arr.copy()
        return (out, kernel) if return_kernel else out

    if kernel == "area":
        out = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    elif kernel == "cubic_lanczos":
        interp = cv2.INTER_LANCZOS4 if float(gen.random()) < 0.5 else cv2.INTER_CUBIC
        out = cv2.resize(arr, (dst_w, dst_h), interpolation=interp)
    elif kernel == "linear":
        out = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    elif kernel == "linear_light_g22":
        lin = np.power(np.clip(arr.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0), 2.2)
        interp = cv2.INTER_AREA if (dst_w < arr.shape[1] or dst_h < arr.shape[0]) else cv2.INTER_LINEAR
        lin_r = cv2.resize(lin, (dst_w, dst_h), interpolation=interp)
        srgb = np.power(np.clip(lin_r, 0.0, 1.0), 1.0 / 2.2)
        out = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    elif kernel == "nearest":
        out = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
    else:
        raise ValueError(f"Unknown 5-kernel resize name: {kernel!r}")

    return (out, kernel) if return_kernel else out


# ---------------------------------------------------------------------------
# 2. G6: Fractional Zoom + Anisotropic Jitter + prose_gt_boxes Co-Transform
# ---------------------------------------------------------------------------

def apply_fractional_zoom(
    arr: np.ndarray,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    z_range: Tuple[float, float] = (0.73, 1.25),
    aniso_range: Tuple[float, float] = (0.03, 0.06),
    sp_at_1024: Optional[float] = None,
    preserve_canvas: bool = True,
    z_override: Optional[float] = None,
    aniso_override: Optional[float] = None,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Apply fractional zoom ``z in [0.73, 1.25] \\ {1.0}`` + ``+/-3..6%`` anisotropic jitter.

    When ``preserve_canvas=True``:
      - Zoom-out (scaled dim < original dim) pads with estimated paper color.
      - Zoom-in (scaled dim > original dim) center-crops to ``(H, W)`` (or keeps
        exact affine transform).
    When ``preserve_canvas=False``:
      - Returns the resized ``(new_h, new_w, 3)`` array directly.
    ``prose_gt_boxes`` are co-transformed using the exact affine mapping.
    """
    gen = _as_np_rng(rng)
    h, w = arr.shape[:2]

    if z_override is not None:
        z = float(z_override)
    else:
        lo, hi = float(z_range[0]), float(z_range[1])
        # Sample z in [lo, hi] \ {1.0} (avoid |z - 1.0| < 0.02)
        for _ in range(16):
            z = float(gen.uniform(lo, hi))
            if abs(z - 1.0) >= 0.02:
                break
        else:
            z = lo if float(gen.random()) < 0.5 else hi

    if aniso_override is not None:
        aniso = float(aniso_override)
    else:
        mag = float(gen.uniform(float(aniso_range[0]), float(aniso_range[1])))
        sign = 1.0 if float(gen.random()) < 0.5 else -1.0
        aniso = 1.0 + sign * mag

    # Apply anisotropic aspect ratio split symmetrically across x and y
    sqrt_a = math.sqrt(max(0.5, aniso))
    sx = z * sqrt_a
    sy = z / sqrt_a

    new_w = max(8, int(round(w * sx)))
    new_h = max(8, int(round(h * sy)))
    eff_sx = float(new_w) / float(w)
    eff_sy = float(new_h) / float(h)

    scaled, kernel = resize_5kernel_rgb(
        arr, new_w, new_h, sp_at_1024=sp_at_1024, rng=gen, return_kernel=True
    )

    if not preserve_canvas:
        out = scaled
        # Pure scaling preserves normalized [0, 1] coordinates identically
        out_boxes = [dict(b) for b in prose_gt_boxes] if prose_gt_boxes is not None else None
        meta = {
            "z": z,
            "aniso": aniso,
            "sx": eff_sx,
            "sy": eff_sy,
            "kernel": kernel,
            "out_hw": (new_h, new_w),
        }
        return out, out_boxes, meta

    paper = _estimate_paper_color(arr)
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[...] = paper.reshape(1, 1, 3)

    # Center-align scaled onto (h, w)
    # dst_x = src_x * eff_sx + ox, dst_y = src_y * eff_sy + oy
    ox = (w - new_w) // 2
    oy = (h - new_h) // 2

    src_x0 = max(0, -ox)
    src_y0 = max(0, -oy)
    dst_x0 = max(0, ox)
    dst_y0 = max(0, oy)
    copy_w = min(new_w - src_x0, w - dst_x0)
    copy_h = min(new_h - src_y0, h - dst_y0)
    if copy_w > 0 and copy_h > 0:
        canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = scaled[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]

    out_boxes: Optional[List[Dict[str, Any]]] = None
    if prose_gt_boxes is not None:
        out_boxes = []
        for b in prose_gt_boxes:
            bbox = b.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in bbox]
            nx0 = (x0 * w * eff_sx + ox) / float(w)
            ny0 = (y0 * h * eff_sy + oy) / float(h)
            nx1 = (x1 * w * eff_sx + ox) / float(w)
            ny1 = (y1 * h * eff_sy + oy) / float(h)
            nx0 = max(0.0, min(1.0, nx0))
            ny0 = max(0.0, min(1.0, ny0))
            nx1 = max(0.0, min(1.0, nx1))
            ny1 = max(0.0, min(1.0, ny1))
            if (nx1 - nx0) >= 1e-4 and (ny1 - ny0) >= 1e-4:
                out_boxes.append(_copy_box_with_bbox(b, [nx0, ny0, nx1, ny1]))

    meta = {
        "z": z,
        "aniso": aniso,
        "sx": eff_sx,
        "sy": eff_sy,
        "ox": ox,
        "oy": oy,
        "kernel": kernel,
        "out_hw": (h, w),
    }
    return canvas, out_boxes, meta


# ---------------------------------------------------------------------------
# 3. G6: ClearType RGB Subpixel AA + AA Gamma [1.0, 2.2] + Contrast >= 12% Guard
# ---------------------------------------------------------------------------

def apply_cleartype_subpixel_aa(
    arr: np.ndarray,
    *,
    gamma_range: Tuple[float, float] = (1.0, 2.2),
    gamma_override: Optional[float] = None,
    min_contrast: float = 0.12,
    bgr_layout: Optional[bool] = None,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Simulate ClearType RGB/BGR horizontal subpixel AA + AA gamma in ``[1.0, 2.2]``.

    Enforces a strict thin-line contrast ``>= min_contrast`` (default ``0.12``)
    guard whenever the input already had contrast ``>= min_contrast``.
    """
    gen = _as_np_rng(rng)
    h, w = arr.shape[:2]
    pre_contrast = measure_thin_line_contrast(arr)

    gamma = (
        float(gamma_override)
        if gamma_override is not None
        else float(gen.uniform(float(gamma_range[0]), float(gamma_range[1])))
    )
    gamma = max(1.0, min(2.2, gamma))
    use_bgr = bool(bgr_layout) if bgr_layout is not None else (float(gen.random()) < 0.25)

    # Convert to float [0, 1] and apply AA gamma space
    f = np.clip(arr.astype(np.float32) * (1.0 / 255.0), 0.0, 1.0)
    f_lin = np.power(f, gamma)

    # 3x horizontal subpixel grid with 3-tap ClearType LCD filter [0.25, 0.5, 0.25]
    up = cv2.resize(f_lin, (w * 3, h), interpolation=cv2.INTER_LINEAR)
    # Apply horizontal 3-tap FIR low-pass filter to model LCD subpixel color filter
    fir = np.array([[0.25, 0.5, 0.25]], dtype=np.float32)
    up_f = cv2.filter2D(up, -1, fir, borderType=cv2.BORDER_REPLICATE)

    out_lin = np.empty_like(f_lin)
    if not use_bgr:
        # RGB stripe: R at col 3x+0, G at 3x+1, B at 3x+2
        out_lin[..., 0] = up_f[:, 0::3, 0]
        out_lin[..., 1] = up_f[:, 1::3, 1]
        out_lin[..., 2] = up_f[:, 2::3, 2]
    else:
        # BGR stripe: B at col 3x+0, G at 3x+1, R at 3x+2
        out_lin[..., 2] = up_f[:, 0::3, 2]
        out_lin[..., 1] = up_f[:, 1::3, 1]
        out_lin[..., 0] = up_f[:, 2::3, 0]

    # Convert back to sRGB with mild AA gamma mismatch (simulates Win32/macOS AA gamma)
    inv_gamma = 1.0 / gamma
    out_f = np.power(np.clip(out_lin, 0.0, 1.0), inv_gamma)
    out_u8 = np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)

    # Thin-line contrast >= 12% guard
    post_contrast = measure_thin_line_contrast(out_u8)
    guard_triggered = False
    if pre_contrast >= min_contrast and post_contrast < min_contrast:
        guard_triggered = True
        # Stretch contrast around the 98th percentile paper level to restore >= min_contrast
        luma = _luma_01(out_u8)
        bg = float(np.percentile(luma, 98.0))
        fg = float(np.percentile(luma, 0.5))
        cur_c = max(1e-4, bg - fg)
        gain = min(4.0, (min_contrast * 1.05) / cur_c)
        bg_rgb = np.percentile(out_f.reshape(-1, 3), 98.0, axis=0).reshape(1, 1, 3)
        boosted = np.clip(bg_rgb - (bg_rgb - out_f) * gain, 0.0, 1.0)
        out_u8 = np.clip(np.rint(boosted * 255.0), 0, 255).astype(np.uint8)
        post_contrast = measure_thin_line_contrast(out_u8)
        if post_contrast < min_contrast:
            # Ultimate safety fallback: blend back to original until contrast >= min_contrast
            out_u8 = arr.copy()
            post_contrast = pre_contrast

    return out_u8, {
        "gamma": gamma,
        "bgr": use_bgr,
        "pre_contrast": pre_contrast,
        "post_contrast": post_contrast,
        "contrast_guard_triggered": guard_triggered,
    }


# ---------------------------------------------------------------------------
# 4. G6: Staff-Notched FDA (beta in [0.01, 0.12], kx ~= 0 notch, 0 NC bleed)
# ---------------------------------------------------------------------------

def apply_staff_notched_fda(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    *,
    beta: Optional[float] = None,
    beta_range: Tuple[float, float] = (0.01, 0.12),
    kx_notch_frac: float = 0.03,
    is_neg_control: bool = False,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply Staff-Notched Fourier Domain Adaptation (FDA).

    Swaps low-frequency 2D-FFT amplitude from ``ref_rgb`` into ``src_rgb``
    within ``beta in [0.01, 0.12]``, while **notching out** the ``kx ~= 0``
    vertical frequency axis (``|kx| <= max(2, int(kx_notch_frac * W))`` for
    ``|ky| >= 1``) where horizontal staff-line harmonics live.

    When ``is_neg_control=True``, strictly returns ``src_rgb.copy()`` unchanged
    so zero staff energy can ever bleed into negative controls.
    """
    if is_neg_control:
        return src_rgb.copy(), {"applied": False, "reason": "neg_control_zero_bleed"}

    gen = _as_np_rng(rng)
    b = (
        float(beta)
        if beta is not None
        else float(gen.uniform(float(beta_range[0]), float(beta_range[1])))
    )
    b = max(0.01, min(0.12, b))

    h, w = src_rgb.shape[:2]
    if ref_rgb.shape[0] != h or ref_rgb.shape[1] != w:
        ref_resized = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        ref_resized = ref_rgb

    src_f = src_rgb.astype(np.float32)
    ref_f = ref_resized.astype(np.float32)

    # Low-freq box half-widths around centered DC (cy, cx)
    bh = max(1, int(round(h * b * 0.5)))
    bw = max(1, int(round(w * b * 0.5)))
    cy, cx = h // 2, w // 2

    mask = np.zeros((h, w), dtype=np.float32)
    y0, y1 = max(0, cy - bh), min(h, cy + bh + 1)
    x0, x1 = max(0, cx - bw), min(w, cx + bw + 1)
    mask[y0:y1, x0:x1] = 1.0

    # Staff-harmonic notch along kx ~= 0 for |ky| >= 1 (preserve DC at ky==cy, kx==cx)
    kx_notch = max(2, int(round(w * float(kx_notch_frac))))
    nx0, nx1 = max(0, cx - kx_notch), min(w, cx + kx_notch + 1)
    mask[:, nx0:nx1] = 0.0
    mask[cy, cx] = 1.0  # allow DC paper luminance/tint transfer

    out = np.empty_like(src_f)
    for c in range(3):
        fft_src = np.fft.fftshift(np.fft.fft2(src_f[..., c]))
        fft_ref = np.fft.fftshift(np.fft.fft2(ref_f[..., c]))
        amp_src = np.abs(fft_src)
        pha_src = np.angle(fft_src)
        amp_ref = np.abs(fft_ref)
        amp_new = amp_src * (1.0 - mask) + amp_ref * mask
        fft_new = amp_new * np.exp(1j * pha_src)
        rec = np.fft.ifft2(np.fft.ifftshift(fft_new)).real
        out[..., c] = rec

    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out_u8, {"applied": True, "beta": b, "kx_notch_px": kx_notch}


# ---------------------------------------------------------------------------
# 5. G6: Anisotropic MTF / Wiener Ringing
# ---------------------------------------------------------------------------

def apply_anisotropic_mtf_ringing(
    arr: np.ndarray,
    *,
    sigma_x_range: Tuple[float, float] = (0.3, 1.3),
    sigma_y_range: Tuple[float, float] = (0.3, 1.3),
    ring_strength_range: Tuple[float, float] = (0.10, 0.45),
    rng: RngLike = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply anisotropic optical MTF blur + directional Wiener deconvolution ringing."""
    gen = _as_np_rng(rng)
    sx = float(gen.uniform(sigma_x_range[0], sigma_x_range[1]))
    sy = float(gen.uniform(sigma_y_range[0], sigma_y_range[1]))
    # Ensure genuine anisotropy
    if abs(sx - sy) < 0.15:
        if float(gen.random()) < 0.5:
            sx = min(sigma_x_range[1], sx + 0.25)
        else:
            sy = min(sigma_y_range[1], sy + 0.25)

    f = arr.astype(np.float32)
    kx = max(3, int(round(sx * 4.0)) | 1)
    ky = max(3, int(round(sy * 4.0)) | 1)
    blurred = cv2.GaussianBlur(f, (kx, ky), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)

    # Wiener-style ringing: 1D sinc/overshoot along dominant scan axis
    ring_s = float(gen.uniform(ring_strength_range[0], ring_strength_range[1]))
    horiz = float(gen.random()) < 0.5
    # Zero-sum ringing tap kernel: [-0.15, +0.4, -0.5, +0.4, -0.15] scaled by ring_s
    k_ring = np.array([-0.15, 0.40, -0.50, 0.40, -0.15], dtype=np.float32) * ring_s
    k_2d = k_ring.reshape(1, -1) if horiz else k_ring.reshape(-1, 1)
    ring = cv2.filter2D(blurred, -1, k_2d, borderType=cv2.BORDER_REPLICATE)

    out = np.clip(np.rint(blurred - ring), 0, 255).astype(np.uint8)
    return out, {
        "sigma_x": sx,
        "sigma_y": sy,
        "ring_strength": ring_s,
        "ring_axis": "x" if horiz else "y",
    }


# ---------------------------------------------------------------------------
# 6. G6: Haar / AM-FM Halftone Screening
# ---------------------------------------------------------------------------

def apply_halftone_screen(
    arr: np.ndarray,
    *,
    mode: Optional[str] = None,
    blend_range: Tuple[float, float] = (0.15, 0.45),
    rng: RngLike = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply Haar detail-quantized or AM/FM halftone screening to simulate print/photocopy."""
    gen = _as_np_rng(rng)
    chosen = str(mode).lower() if mode is not None else str(gen.choice(["am", "fm", "haar"]))
    blend = float(gen.uniform(blend_range[0], blend_range[1]))
    h, w = arr.shape[:2]
    f = arr.astype(np.float32) * (1.0 / 255.0)

    if chosen == "am":
        # Rotated periodic AM dot screen
        angle_deg = float(gen.uniform(15.0, 75.0))
        freq = float(gen.uniform(0.18, 0.35))  # cycles per pixel
        rad = math.radians(angle_deg)
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float32),
            np.arange(w, dtype=np.float32),
            indexing="ij",
        )
        u = xx * math.cos(rad) - yy * math.sin(rad)
        v = xx * math.sin(rad) + yy * math.cos(rad)
        screen = 0.5 + 0.25 * (np.cos(2.0 * math.pi * freq * u) + np.cos(2.0 * math.pi * freq * v))
        # Modulate luminance softly around screen threshold
        screened = np.clip((f - 0.5 * (screen[..., None] - 0.5) * 0.6), 0.0, 1.0)
        out_f = (1.0 - blend) * f + blend * screened
    elif chosen == "fm":
        # Stochastic FM blue-noise-like ordered Bayer 4x4 + high-pass dither
        bayer4 = (
            np.array(
                [
                    [0, 8, 2, 10],
                    [12, 4, 14, 6],
                    [3, 11, 1, 9],
                    [15, 7, 13, 5],
                ],
                dtype=np.float32,
            )
            + 0.5
        ) / 16.0
        tiled = np.tile(bayer4, (h // 4 + 1, w // 4 + 1))[:h, :w]
        jitter = gen.uniform(-0.08, 0.08, size=(h, w)).astype(np.float32)
        thr = np.clip(tiled + jitter, 0.05, 0.95)[..., None]
        # Soft sigmoid quantization to preserve thin staff lines
        screened = 1.0 / (1.0 + np.exp(-10.0 * (f - thr)))
        out_f = (1.0 - blend) * f + blend * screened
    elif chosen == "haar":
        # 1-level 2D Haar wavelet detail quantization (simulates scanner/JBIG2 halftone)
        h2 = (h // 2) * 2
        w2 = (w // 2) * 2
        if h2 >= 2 and w2 >= 2:
            sub = f[:h2, :w2, :]
            a = sub[0::2, 0::2]
            b = sub[0::2, 1::2]
            c = sub[1::2, 0::2]
            d = sub[1::2, 1::2]
            ll = 0.25 * (a + b + c + d)
            lh = 0.25 * (a - b + c - d)
            hl = 0.25 * (a + b - c - d)
            hh = 0.25 * (a - b - c + d)
            q = float(gen.uniform(0.06, 0.14))
            lh_q = np.round(lh / q) * q
            hl_q = np.round(hl / q) * q
            hh_q = np.round(hh / q) * q
            rec = np.empty_like(sub)
            rec[0::2, 0::2] = ll + lh_q + hl_q + hh_q
            rec[0::2, 1::2] = ll - lh_q + hl_q - hh_q
            rec[1::2, 0::2] = ll + lh_q - hl_q - hh_q
            rec[1::2, 1::2] = ll - lh_q - hl_q + hh_q
            out_f = f.copy()
            out_f[:h2, :w2, :] = np.clip((1.0 - blend) * sub + blend * np.clip(rec, 0.0, 1.0), 0.0, 1.0)
        else:
            out_f = f
    else:
        raise ValueError(f"Unknown halftone mode: {chosen!r}")

    out_u8 = np.clip(np.rint(out_f * 255.0), 0, 255).astype(np.uint8)
    return out_u8, {"mode": chosen, "blend": blend}


# ---------------------------------------------------------------------------
# 7. G6: Masked L*a*b* WCT (Foreground / Background Separated)
# ---------------------------------------------------------------------------

def _wct_transfer_3ch(src_pts: np.ndarray, ref_pts: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Whitening & Coloring Transform on ``(N, 3)`` float32 samples with shrinkage."""
    if src_pts.shape[0] < 16 or ref_pts.shape[0] < 16:
        return src_pts
    mu_s = src_pts.mean(axis=0, keepdims=True)
    mu_r = ref_pts.mean(axis=0, keepdims=True)
    cs = src_pts - mu_s
    cr = ref_pts - mu_r

    eps = 1e-3
    cov_s = (cs.T @ cs) / float(max(1, src_pts.shape[0] - 1)) + np.eye(3, dtype=np.float32) * eps
    cov_r = (cr.T @ cr) / float(max(1, ref_pts.shape[0] - 1)) + np.eye(3, dtype=np.float32) * eps

    evals_s, evecs_s = np.linalg.eigh(cov_s)
    evals_r, evecs_r = np.linalg.eigh(cov_r)
    evals_s = np.clip(evals_s, eps, None)
    evals_r = np.clip(evals_r, eps, None)

    whiten = evecs_s @ np.diag(1.0 / np.sqrt(evals_s)) @ evecs_s.T
    color = evecs_r @ np.diag(np.sqrt(evals_r)) @ evecs_r.T
    xform = (color @ whiten).astype(np.float32)
    transferred = (cs @ xform.T) + mu_r
    return (1.0 - alpha) * src_pts + alpha * transferred


def apply_masked_lab_wct(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    *,
    alpha_bg: float = 0.70,
    alpha_fg: float = 0.55,
    min_contrast: float = 0.12,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply foreground/background-separated Whitening & Coloring Transform in CIE ``L*a*b*``."""
    _ = rng
    src_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Separate ink (foreground) vs paper (background) using Otsu threshold on L*
    src_l_u8 = src_lab[..., 0].astype(np.uint8)
    ref_l_u8 = ref_lab[..., 0].astype(np.uint8)
    thr_s, _ = cv2.threshold(src_l_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_r, _ = cv2.threshold(ref_l_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Soft mask m_fg in [0, 1]: 1 on ink (L* < thr), 0 on paper (L* > thr)
    m_fg_s = 1.0 / (1.0 + np.exp((src_lab[..., 0] - float(thr_s)) / 10.0))
    m_bg_s = 1.0 - m_fg_s

    fg_idx_s = src_lab[..., 0] < float(thr_s)
    bg_idx_s = ~fg_idx_s
    fg_idx_r = ref_lab[..., 0] < float(thr_r)
    bg_idx_r = ~fg_idx_r

    flat_s = src_lab.reshape(-1, 3)
    flat_r = ref_lab.reshape(-1, 3)

    # Subsample reference points for speed when computing 3x3 covariance
    max_pts = 8192
    bg_r_pts = flat_r[bg_idx_r.reshape(-1)]
    fg_r_pts = flat_r[fg_idx_r.reshape(-1)]
    if bg_r_pts.shape[0] > max_pts:
        step = max(1, bg_r_pts.shape[0] // max_pts)
        bg_r_pts = bg_r_pts[::step]
    if fg_r_pts.shape[0] > max_pts:
        step = max(1, fg_r_pts.shape[0] // max_pts)
        fg_r_pts = fg_r_pts[::step]

    # Compute WCT separately for background and foreground
    bg_out_flat = flat_s.copy()
    if bg_idx_s.sum() >= 16 and bg_r_pts.shape[0] >= 16:
        bg_out_flat = _wct_transfer_3ch(flat_s, bg_r_pts, alpha=float(alpha_bg))
    fg_out_flat = flat_s.copy()
    if fg_idx_s.sum() >= 16 and fg_r_pts.shape[0] >= 16:
        fg_out_flat = _wct_transfer_3ch(flat_s, fg_r_pts, alpha=float(alpha_fg))

    out_lab = (
        m_bg_s[..., None] * bg_out_flat.reshape(src_lab.shape)
        + m_fg_s[..., None] * fg_out_flat.reshape(src_lab.shape)
    )
    out_lab = np.clip(out_lab, 0.0, 255.0).astype(np.uint8)
    out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)

    # Guard against inverted or collapsed ink-vs-paper contrast
    pre_c = measure_thin_line_contrast(src_rgb)
    post_c = measure_thin_line_contrast(out_rgb)
    if pre_c >= min_contrast and post_c < min_contrast:
        out_rgb = np.clip(
            np.rint(0.5 * src_rgb.astype(np.float32) + 0.5 * out_rgb.astype(np.float32)),
            0,
            255,
        ).astype(np.uint8)
        post_c = measure_thin_line_contrast(out_rgb)

    return out_rgb, {
        "thr_src": float(thr_s),
        "thr_ref": float(thr_r),
        "pre_contrast": pre_c,
        "post_contrast": post_c,
    }


# ---------------------------------------------------------------------------
# 8. G6: Diffeomorphic Simplex/Worley Elastic Displacement Field
# ---------------------------------------------------------------------------

def _generate_smooth_simplex_worley_field(
    h: int,
    w: int,
    *,
    grid_cells: int = 6,
    worley_weight: float = 0.30,
    gen: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate smooth C-infinity 2D displacement field (dx, dy) in pixels (unit amplitude)."""
    gh = max(4, int(grid_cells))
    gw = max(4, int(round(grid_cells * float(w) / float(max(1, h)))))

    # Multi-octave smooth value/Simplex-like noise via cubic upsampling
    def _octave(ch: int, cw: int) -> np.ndarray:
        coarse = gen.standard_normal((ch, cw)).astype(np.float32)
        return cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)

    dx = 0.70 * _octave(gh, gw) + 0.30 * _octave(gh * 2, gw * 2)
    dy = 0.70 * _octave(gh, gw) + 0.30 * _octave(gh * 2, gw * 2)

    # Smooth Worley cellular distance gradient contribution
    if worley_weight > 0.0:
        n_pts = max(6, min(24, gh * gw // 2))
        pts_y = gen.uniform(0.0, float(h), size=(n_pts,)).astype(np.float32)
        pts_x = gen.uniform(0.0, float(w), size=(n_pts,)).astype(np.float32)
        # Compute on a low-res grid then cubic upsample for speed & smoothness
        lw, lh = min(w, 64), min(h, 64)
        yy, xx = np.meshgrid(
            np.linspace(0.0, float(h - 1), lh, dtype=np.float32),
            np.linspace(0.0, float(w - 1), lw, dtype=np.float32),
            indexing="ij",
        )
        d2 = (yy[..., None] - pts_y[None, None, :]) ** 2 + (xx[..., None] - pts_x[None, None, :]) ** 2
        f1 = np.sqrt(np.min(d2, axis=-1) + 1e-4)
        f1 = (f1 - f1.mean()) / (f1.std() + 1e-6)
        w_gy, w_gx = np.gradient(f1)
        w_dx = cv2.resize(w_gx.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        w_dy = cv2.resize(w_gy.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        dx = (1.0 - worley_weight) * dx + worley_weight * w_dx
        dy = (1.0 - worley_weight) * dy + worley_weight * w_dy

    # Gaussian smooth so derivatives are well-behaved
    sig = max(3.0, min(h, w) / 24.0)
    dx = cv2.GaussianBlur(dx, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REPLICATE)
    dy = cv2.GaussianBlur(dy, (0, 0), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REPLICATE)

    # Normalize to unit RMS
    dx = dx / (float(np.std(dx)) + 1e-6)
    dy = dy / (float(np.std(dy)) + 1e-6)
    return dx.astype(np.float32), dy.astype(np.float32)


def compute_jacobian_det(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Compute exact 2D Jacobian determinant ``det(I + grad(disp))``."""
    ddx_dy, ddx_dx = np.gradient(dx)
    ddy_dy, ddy_dx = np.gradient(dy)
    return (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx


def compute_max_rel_dy(dy: np.ndarray, staff_space_px: float) -> float:
    """Compute maximum relative vertical displacement ``|dy(y + sp, x) - dy(y, x)|`` in pixels."""
    sp_int = max(1, int(round(float(staff_space_px))))
    h = dy.shape[0]
    if sp_int >= h:
        return float(np.max(np.abs(dy[-1] - dy[0])))
    diff = np.abs(dy[sp_int:, :] - dy[:-sp_int, :])
    return float(np.max(diff))


def _invert_backward_disp_point(
    x_src: float,
    y_src: float,
    dx: np.ndarray,
    dy: np.ndarray,
    iters: int = 8,
) -> Tuple[float, float]:
    """Given backward remap ``src = dst + disp(dst)``, solve for ``dst`` from ``src``."""
    h, w = dx.shape
    xd, yd = x_src, y_src
    for _ in range(iters):
        xi = max(0, min(w - 1, int(round(xd))))
        yi = max(0, min(h - 1, int(round(yd))))
        xd = x_src - float(dx[yi, xi])
        yd = y_src - float(dy[yi, xi])
    return xd, yd


def apply_diffeomorphic_elastic_warp(
    arr: np.ndarray,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    staff_space_px: float = 8.0,
    amp_px: Optional[float] = None,
    min_det_j: float = 0.70,
    max_rel_dy_sp: float = 0.08,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Apply diffeomorphic Simplex/Worley elastic displacement field.

    Strictly guarantees:
      1. ``min(det(J)) > min_det_j`` (default ``> 0.70``) everywhere on the image grid.
      2. ``max(|dy(y + sp, x) - dy(y, x)|) <= max_rel_dy_sp * sp`` (default ``<= 0.08 * sp``).
      3. ``prose_gt_boxes`` are co-warped accurately via the inverse displacement field.
    """
    gen = _as_np_rng(rng)
    h, w = arr.shape[:2]
    sp = max(2.0, float(staff_space_px))

    dx, dy = _generate_smooth_simplex_worley_field(h, w, gen=gen)
    base_amp = float(amp_px) if amp_px is not None else float(gen.uniform(1.5, max(2.5, 0.015 * min(h, w))))
    dx = dx * base_amp
    dy = dy * base_amp

    # 1. Enforce |Delta_y_rel| <= max_rel_dy_sp * sp
    max_allowed_rel_dy = float(max_rel_dy_sp) * sp * 0.98
    cur_rel_dy = compute_max_rel_dy(dy, sp)
    if cur_rel_dy > max_allowed_rel_dy and cur_rel_dy > 1e-8:
        dy = dy * (max_allowed_rel_dy / cur_rel_dy)

    # 2. Enforce min(det(J)) > min_det_j (strictly, with small safety margin)
    target_det = float(min_det_j) + 0.015
    det_j = compute_jacobian_det(dx, dy)
    min_det = float(np.min(det_j))
    if min_det <= target_det:
        # Scale both dx and dy down by binary search on alpha in (0, 1]
        lo_a, hi_a = 0.0, 1.0
        for _ in range(18):
            mid = 0.5 * (lo_a + hi_a)
            d_mid = float(np.min(compute_jacobian_det(dx * mid, dy * mid)))
            if d_mid > target_det:
                lo_a = mid
            else:
                hi_a = mid
        dx = dx * lo_a
        dy = dy * lo_a
        det_j = compute_jacobian_det(dx, dy)
        min_det = float(np.min(det_j))

    final_rel_dy = compute_max_rel_dy(dy, sp)

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    map_x = (xx + dx).astype(np.float32)
    map_y = (yy + dy).astype(np.float32)
    warped = cv2.remap(
        arr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    out_boxes: Optional[List[Dict[str, Any]]] = None
    if prose_gt_boxes is not None:
        out_boxes = []
        for b in prose_gt_boxes:
            bbox = b.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [float(v) for v in bbox]
            # Sample 12 perimeter points (corners + edge thirds) and map to dst
            xs = [x0, (2 * x0 + x1) / 3.0, (x0 + 2 * x1) / 3.0, x1]
            ys = [y0, (2 * y0 + y1) / 3.0, (y0 + 2 * y1) / 3.0, y1]
            pts = (
                [(px, y0) for px in xs]
                + [(px, y1) for px in xs]
                + [(x0, py) for py in ys[1:-1]]
                + [(x1, py) for py in ys[1:-1]]
            )
            dst_xs: List[float] = []
            dst_ys: List[float] = []
            for px, py in pts:
                xd, yd = _invert_backward_disp_point(px * w, py * h, dx, dy)
                dst_xs.append(max(0.0, min(1.0, xd / float(w))))
                dst_ys.append(max(0.0, min(1.0, yd / float(h))))
            nx0, nx1 = min(dst_xs), max(dst_xs)
            ny0, ny1 = min(dst_ys), max(dst_ys)
            if (nx1 - nx0) >= 1e-4 and (ny1 - ny0) >= 1e-4:
                out_boxes.append(_copy_box_with_bbox(b, [nx0, ny0, nx1, ny1]))

    return warped, out_boxes, {
        "min_det_j": min_det,
        "max_rel_dy_px": final_rel_dy,
        "max_rel_dy_sp": final_rel_dy / sp,
        "staff_space_px": sp,
    }


# ---------------------------------------------------------------------------
# 9. G9: Loader Anti-Fingerprint Parity
# ---------------------------------------------------------------------------

def apply_g9_loader_parity(
    arr: np.ndarray,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    scale_range: Tuple[float, float] = (0.94, 1.06),
    max_aa_sigma: float = 0.45,
    jpeg_q_range: Tuple[int, int] = (82, 98),
    margin_jitter_frac: float = 0.015,
    sp_at_1024: Optional[float] = None,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """G9 Loader Anti-Fingerprint Parity transform.

    Removes dataset-specific loader shortcuts via:
      1. Sub-pixel scale jitter in ``[0.94, 1.06]`` (co-transforming ``prose_gt_boxes``).
      2. Sub-pixel anti-alias Gaussian smoothing with ``sigma <= 0.45 px``.
      3. Unified margin/background paper-tone parity (small symmetric border pad/trim).
      4. Randomized high-quality JPEG Q-table re-encoding (``Q in [82, 98]``) so
         codec quantization tables do not fingerprint clean vs archival sources.
    """
    gen = _as_np_rng(rng)
    h, w = arr.shape[:2]
    out = arr.copy()
    out_boxes = [dict(b) for b in prose_gt_boxes] if prose_gt_boxes is not None else None

    # 1. Sub-pixel scale jitter 0.94..1.06x
    scale = float(gen.uniform(float(scale_range[0]), float(scale_range[1])))
    if abs(scale - 1.0) > 1e-3:
        out, out_boxes, _ = apply_fractional_zoom(
            out,
            out_boxes,
            z_override=scale,
            aniso_override=1.0,
            sp_at_1024=sp_at_1024,
            preserve_canvas=True,
            rng=gen,
        )

    # 2. Sub-pixel AA blur (sigma <= 0.45 px)
    sigma = float(gen.uniform(0.0, min(0.45, float(max_aa_sigma))))
    if sigma >= 0.05:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)

    # 3. Unified margin/background parity (mild paper-tone border equalization)
    paper = _estimate_paper_color(out)
    pad_px = int(round(min(h, w) * float(gen.uniform(0.0, margin_jitter_frac))))
    if pad_px >= 1 and (h - 2 * pad_px) >= 16 and (w - 2 * pad_px) >= 16:
        # Shrink slightly into unified paper-tone border so raw dataset margins aren't a shortcut
        inner_h = h - 2 * pad_px
        inner_w = w - 2 * pad_px
        inner = cv2.resize(out, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
        canvas = np.empty_like(out)
        canvas[...] = paper.reshape(1, 1, 3)
        canvas[pad_px : pad_px + inner_h, pad_px : pad_px + inner_w] = inner
        out = canvas
        if out_boxes is not None:
            sx_m = float(inner_w) / float(w)
            sy_m = float(inner_h) / float(h)
            ox_m = float(pad_px) / float(w)
            oy_m = float(pad_px) / float(h)
            remapped: List[Dict[str, Any]] = []
            for b in out_boxes:
                bbox = b.get("bbox")
                if not bbox or len(bbox) != 4:
                    continue
                x0, y0, x1, y1 = [float(v) for v in bbox]
                remapped.append(
                    _copy_box_with_bbox(
                        b,
                        [
                            max(0.0, min(1.0, x0 * sx_m + ox_m)),
                            max(0.0, min(1.0, y0 * sy_m + oy_m)),
                            max(0.0, min(1.0, x1 * sx_m + ox_m)),
                            max(0.0, min(1.0, y1 * sy_m + oy_m)),
                        ],
                    )
                )
            out_boxes = remapped

    # 4. Unified high-quality JPEG Q-table parity
    jpeg_q: Optional[int] = None
    if float(gen.random()) < 0.50:
        jpeg_q = int(gen.integers(int(jpeg_q_range[0]), int(jpeg_q_range[1]) + 1))
        buf = io.BytesIO()
        Image.fromarray(out, mode="RGB").save(buf, format="JPEG", quality=jpeg_q, subsampling=0)
        buf.seek(0)
        with Image.open(buf) as im_j:
            out = np.asarray(im_j.convert("RGB"), dtype=np.uint8)

    return out, out_boxes, {
        "scale": scale,
        "aa_sigma": sigma,
        "margin_pad_px": pad_px,
        "jpeg_q": jpeg_q,
    }


# ---------------------------------------------------------------------------
# 10. Composite G6 Online Visual Augmentation Pipeline
# ---------------------------------------------------------------------------

def apply_g6_online_visual_aug(
    arr: np.ndarray,
    prose_gt_boxes: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    sp_at_1024: Optional[float] = None,
    staff_space_px: float = 8.0,
    is_neg_control: bool = False,
    style_ref_rgb: Optional[np.ndarray] = None,
    rng: RngLike = None,
) -> Tuple[np.ndarray, Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Apply the composite G6 online visual augmentation suite with safety guards."""
    gen = _as_np_rng(rng)
    out = arr.copy()
    boxes = [dict(b) for b in prose_gt_boxes] if prose_gt_boxes is not None else None
    applied: List[str] = []
    meta: Dict[str, Any] = {"applied": applied}

    # 1. Fractional zoom + anisotropic jitter (35%)
    if float(gen.random()) < 0.35:
        out, boxes, z_meta = apply_fractional_zoom(
            out, boxes, sp_at_1024=sp_at_1024, preserve_canvas=True, rng=gen
        )
        applied.append("fractional_zoom")
        meta["zoom"] = z_meta

    # 2. Diffeomorphic elastic displacement field (25%)
    if float(gen.random()) < 0.25:
        out, boxes, e_meta = apply_diffeomorphic_elastic_warp(
            out, boxes, staff_space_px=staff_space_px, rng=gen
        )
        applied.append("diffeo_elastic")
        meta["elastic"] = e_meta

    # 3. ClearType RGB subpixel AA (20%)
    if float(gen.random()) < 0.20:
        out, ct_meta = apply_cleartype_subpixel_aa(out, rng=gen)
        applied.append("cleartype_aa")
        meta["cleartype"] = ct_meta

    # 4. Staff-notched FDA or Masked L*a*b* WCT when style_ref_rgb is available
    if style_ref_rgb is not None:
        u = float(gen.random())
        if u < 0.25 and not is_neg_control:
            out, fda_meta = apply_staff_notched_fda(
                out, style_ref_rgb, is_neg_control=is_neg_control, rng=gen
            )
            applied.append("staff_notched_fda")
            meta["fda"] = fda_meta
        elif u < 0.45:
            out, wct_meta = apply_masked_lab_wct(out, style_ref_rgb, rng=gen)
            applied.append("masked_lab_wct")
            meta["wct"] = wct_meta

    # 5. Anisotropic MTF / Wiener ringing (20%)
    if float(gen.random()) < 0.20:
        out, mtf_meta = apply_anisotropic_mtf_ringing(out, rng=gen)
        applied.append("aniso_mtf_ringing")
        meta["mtf"] = mtf_meta

    # 6. Haar / AM-FM halftone (15%)
    if float(gen.random()) < 0.15:
        out, ht_meta = apply_halftone_screen(out, rng=gen)
        applied.append("halftone")
        meta["halftone"] = ht_meta

    return out, boxes, meta
