#!/usr/bin/env python3
"""2-Pass High-Res Per-System Crop Decoder (EXP-INF-02A / EXP-ARCH-01A).

Bridges the strip-vs-full-page resolution chasm by:
  1. Segmenting a full-page score into ``K`` non-overlapping, vertically padded
     system bands ``(y0, y1)`` via adaptive high-pass horizontal ink projection
     fused with optional encoder ``saliency_logits`` and exact 1D Dynamic
     Programming valley cutting (``segment_system_boxes``).
  2. Cropping each system directly from the **original full-resolution** page
     image, decoding each system strip independently at high vertical pixel
     density (``crop_max_dim``), stripping inner special tokens, and stitching
     the ``K`` system streams cleanly with ``<sys>`` delimiters
     (``decode_twopass_crops`` / ``stitch_system_token_streams``).
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
import torch


SPECIAL_DROP_TOKENS = frozenset({"<pad>", "<bos>", "<eos>"})
SYS_TOKEN = "<sys>"


# ---------------------------------------------------------------------------
# 1. Adaptive High-Pass Ink Projection & 1D DP System-Band Segmentation
# ---------------------------------------------------------------------------


def _box_blur_1d(arr: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast exact 1D box mean along ``axis`` using edge padding + cumsum."""
    if radius <= 0:
        return arr.astype(np.float32, copy=False)
    k = 2 * radius + 1
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(arr.astype(np.float32, copy=False), pad_width, mode="edge")
    cs = np.cumsum(padded, axis=axis, dtype=np.float64)
    # Prepend a zero slice along `axis` for clean difference
    zero_shape = list(padded.shape)
    zero_shape[axis] = 1
    cs = np.concatenate([np.zeros(zero_shape, dtype=np.float64), cs], axis=axis)
    sl_hi = [slice(None)] * arr.ndim
    sl_lo = [slice(None)] * arr.ndim
    sl_hi[axis] = slice(k, None)
    sl_lo[axis] = slice(0, padded.shape[axis] - k + 1)
    return ((cs[tuple(sl_hi)] - cs[tuple(sl_lo)]) / float(k)).astype(np.float32)


def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Separable 2D box blur via two 1D cumsum passes."""
    if radius <= 0:
        return arr.astype(np.float32, copy=False)
    tmp = _box_blur_1d(arr, radius=radius, axis=0)
    return _box_blur_1d(tmp, radius=radius, axis=1)


def _compute_highpass_ink_profile(
    img_pil: Image.Image,
    target_h: int,
    n_systems_hint: int,
) -> np.ndarray:
    """Compute a 1D adaptive high-pass horizontal ink profile in ``[0, 1]``.

    Uses a luminance + blue-channel blend (boosts faint iron-gall / sepia ink
    on warm parchment while remaining neutral on black-on-white prints),
    subtracts a local 2D box-filtered background so uneven lighting, warm
    parchment, and uniform dark archival borders vanish, and trims outer
    left/right border strips before projecting horizontally.
    """
    orig_w, orig_h = img_pil.size
    work_h = max(16, min(orig_h, int(target_h)))
    work_w = max(32, min(orig_w, int(round(orig_w * (work_h / float(max(1, orig_h)))))))
    work_w = min(work_w, 1024)

    rgb = img_pil.convert("RGB")
    if (work_w, work_h) != (orig_w, orig_h):
        rgb = rgb.resize((work_w, work_h), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32)  # (work_h, work_w, 3)

    # Blend luma with blue channel so faint brown/sepia ink on yellow paper pops.
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    blue = arr[:, :, 2]
    gray = 0.5 * luma + 0.5 * blue

    # Trim extreme left/right archival borders / rulers / color bars (6% each side).
    margin_x = int(round(work_w * 0.06))
    if work_w - 2 * margin_x >= 16:
        gray_inner = gray[:, margin_x : work_w - margin_x]
    else:
        gray_inner = gray

    # Adaptive local background via 2D box filter (~3.5% of min dim).
    bg_radius = max(7, min(35, int(round(min(gray_inner.shape[0], gray_inner.shape[1]) * 0.035))))
    local_bg = _box_blur_2d(gray_inner, radius=bg_radius)
    dark_diff = np.maximum(0.0, local_bg - gray_inner)

    # Suppress uniform dark archival borders at top/bottom edges:
    # rows whose median intensity is very dark (< 65) are border bars, not paper+ink.
    row_med = np.median(gray_inner, axis=1)
    border_mask = row_med < 65.0

    # Adaptive noise floor to reject paper grain & JPEG ripple.
    noise_floor = max(3.0, float(np.percentile(dark_diff, 65)))
    ink_clean = np.maximum(0.0, dark_diff - noise_floor)
    prof = ink_clean.mean(axis=1).astype(np.float32)

    if np.any(border_mask):
        # Zero out contiguous dark border bands at the very top / bottom of the page.
        top_lim = min(work_h, int(round(work_h * 0.12)))
        for y in range(top_lim):
            if border_mask[y]:
                prof[y] = 0.0
            elif y > 2:
                break
        bot_lim = max(0, work_h - int(round(work_h * 0.12)))
        for y in range(work_h - 1, bot_lim - 1, -1):
            if border_mask[y]:
                prof[y] = 0.0
            elif y < work_h - 3:
                break

    p98 = float(np.percentile(prof, 98)) if prof.size > 0 else 0.0
    if p98 <= 1e-6:
        return np.zeros(work_h, dtype=np.float32)
    prof = np.clip(prof / p98, 0.0, 1.0)

    # Light vertical smoothing so intra-staffline spaces don't masquerade as
    # inter-system valleys, while inter-system gaps remain deep valleys.
    smooth_r = max(1, min(12, int(round(work_h / float(max(1, n_systems_hint) * 24.0)))))
    prof = _box_blur_1d(prof, radius=smooth_r, axis=0)
    pmax = float(prof.max()) if prof.size > 0 else 0.0
    if pmax > 1e-6:
        prof = prof / pmax
    return prof.astype(np.float32)


def _normalize_saliency_1d(
    saliency_map: Union[torch.Tensor, np.ndarray],
    target_h: int,
) -> Optional[np.ndarray]:
    """Convert an optional 1D/2D/3D/4D encoder saliency map into a 1D profile of length ``target_h``."""
    if saliency_map is None:
        return None
    if isinstance(saliency_map, torch.Tensor):
        arr = saliency_map.detach().float().cpu().numpy()
    else:
        arr = np.asarray(saliency_map, dtype=np.float32)
    if arr.size == 0:
        return None

    # Squeeze leading batch/channel dims down to (H_p, W_p) or (H_p,)
    while arr.ndim > 2:
        arr = arr[0]
    if arr.ndim == 0:
        return None

    # If values look like logits (outside [0, 1]), apply numerically stable sigmoid.
    amin = float(np.min(arr))
    amax = float(np.max(arr))
    if amin < -1e-4 or amax > 1.0 + 1e-4:
        arr = np.clip(arr, -30.0, 30.0)
        arr = 1.0 / (1.0 + np.exp(-arr))

    if arr.ndim == 2:
        prof_1d = arr.mean(axis=1).astype(np.float32)
    else:
        prof_1d = arr.astype(np.float32)

    if prof_1d.size < 2:
        return None

    # Linearly resample to target_h
    x_old = np.linspace(0.0, 1.0, num=prof_1d.size, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, num=target_h, dtype=np.float32)
    resampled = np.interp(x_new, x_old, prof_1d).astype(np.float32)

    lo = float(np.min(resampled))
    hi = float(np.max(resampled))
    if hi - lo <= 1e-6:
        return None
    return ((resampled - lo) / (hi - lo)).astype(np.float32)


def _dp_valley_cuts(
    energy: np.ndarray,
    k_systems: int,
    balance_weight: float = 0.35,
) -> List[int]:
    """Exact 1D DP partitioning of ``energy`` (length ``N``) into ``k_systems`` bands.

    Returns ``k_systems - 1`` strictly increasing internal cut indices in
    ``(0, N)`` minimizing total valley energy at cut boundaries plus a gentle
    band-height balance penalty.
    """
    n = int(energy.shape[0])
    k = int(k_systems)
    if k <= 1 or n <= k:
        return []

    # Downsample to <= 256 bins for fast deterministic O(K * M^2) DP (< 1 ms).
    m = min(n, 256)
    if m < n:
        edges = np.linspace(0, n, num=m + 1, dtype=np.int32)
        e_bin = np.empty(m, dtype=np.float32)
        for i in range(m):
            a, b = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
            e_bin[i] = float(energy[a:b].min())
    else:
        edges = np.arange(n + 1, dtype=np.int32)
        e_bin = energy.astype(np.float32, copy=False)

    avg_h = float(m) / float(k)
    min_h = max(1, int(math.floor(0.58 * avg_h)))
    max_h = max(min_h + 1, int(math.ceil(1.48 * avg_h)))
    # Ensure feasibility even for extreme aspect ratios
    if min_h * k > m:
        min_h = max(1, m // k)
    if max_h * k < m:
        max_h = m

    inf = 1e18
    # dp[s, j] = min cost to form `s` bands covering [0, j)
    dp = np.full((k + 1, m + 1), inf, dtype=np.float64)
    parent = np.full((k + 1, m + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0

    # Cut cost at boundary index j in [1, m-1]: energy at bin j (or min of j-1, j)
    cut_cost = np.zeros(m + 1, dtype=np.float64)
    for j in range(1, m):
        cut_cost[j] = float(min(e_bin[j - 1], e_bin[j]))

    for s in range(1, k + 1):
        j_min = s * min_h
        j_max = min(m, s * max_h) if s < k else m
        j_start = j_min if s < k else m
        for j in range(j_start, j_max + 1):
            i_lo = max((s - 1) * min_h, j - max_h)
            i_hi = min((s - 1) * max_h, j - min_h)
            if s == 1:
                i_lo = 0
                i_hi = 0
            if i_lo > i_hi:
                continue
            prev_costs = dp[s - 1, i_lo : i_hi + 1]
            if not np.any(prev_costs < inf * 0.5):
                continue
            lengths = (j - np.arange(i_lo, i_hi + 1, dtype=np.float64)) / max(1.0, avg_h)
            bal_pen = balance_weight * (lengths - 1.0) ** 2
            c_j = cut_cost[j] if s < k else 0.0
            total = prev_costs + bal_pen + c_j
            best_rel = int(np.argmin(total))
            best_val = float(total[best_rel])
            if best_val < dp[s, j]:
                dp[s, j] = best_val
                parent[s, j] = i_lo + best_rel

    # Fallback to even split if DP constraints were infeasible
    if parent[k, m] < 0:
        return [int(round(n * s / float(k))) for s in range(1, k)]

    cuts_bin: List[int] = []
    cur = m
    for s in range(k, 1, -1):
        prev = int(parent[s, cur])
        cuts_bin.append(prev)
        cur = prev
    cuts_bin.reverse()

    # Map bin boundaries back to exact local minima in `energy`
    cuts_orig: List[int] = []
    for b_idx in cuts_bin:
        approx_y = int(edges[min(b_idx, m)])
        if m < n:
            rad = max(1, int(math.ceil(n / float(m))))
            lo = max(1, approx_y - rad)
            hi = min(n - 1, approx_y + rad + 1)
            best_y = lo + int(np.argmin(energy[lo:hi]))
        else:
            best_y = approx_y
        cuts_orig.append(best_y)

    # Guarantee strictly increasing inside (0, n)
    for idx in range(len(cuts_orig)):
        lo_bound = 1 if idx == 0 else cuts_orig[idx - 1] + 1
        hi_bound = n - (len(cuts_orig) - idx)
        cuts_orig[idx] = max(lo_bound, min(hi_bound, cuts_orig[idx]))
    return cuts_orig


def segment_system_boxes(
    img_pil: Image.Image,
    expected_sys_count: Union[int, float],
    saliency_map: Optional[Union[torch.Tensor, np.ndarray]] = None,
    pad_frac: float = 0.12,
) -> List[Tuple[int, int]]:
    """Segment a full-page score image into ``K`` non-overlapping padded ``(y0, y1)`` system boxes.

    Combines an adaptive high-pass horizontal ink-projection profile (immune to
    warm parchment tint, uneven illumination, and dark archival borders) with an
    optional encoder ``saliency_map``, then solves exact 1D Dynamic Programming
    valley cutting for ``K = round(expected_sys_count)`` systems.

    Each band is tightened to its local ink extent and expanded by ``pad_frac``
    above/below, clamped strictly to its DP valley cut boundaries so adjacent
    boxes have **zero overlap and zero inversion** (``0 <= y0_0 < y1_0 <= y0_1
    < ... <= H``).

    Sanity fallback: if ``round(expected_sys_count) <= 1``, image height is too
    small to partition, or the page has no detectable ink signal, returns
    ``[(0, H)]`` (full page untouched).
    """
    orig_w, orig_h = img_pil.size
    if orig_h <= 0 or orig_w <= 0:
        return [(0, max(0, orig_h))]

    k = int(round(float(expected_sys_count)))
    if k <= 1 or orig_h < max(32, k * 16) or orig_w < 32:
        return [(0, orig_h)]

    pad_f = max(0.0, float(pad_frac))
    work_h = min(orig_h, 1024)
    prof_ink = _compute_highpass_ink_profile(img_pil, target_h=work_h, n_systems_hint=k)
    prof_sal = _normalize_saliency_1d(saliency_map, target_h=work_h) if saliency_map is not None else None

    if prof_sal is not None:
        if float(prof_ink.max()) > 1e-4:
            energy = (0.65 * prof_sal + 0.35 * prof_ink).astype(np.float32)
        else:
            energy = prof_sal
    else:
        energy = prof_ink

    e_max = float(energy.max()) if energy.size > 0 else 0.0
    if e_max <= 1e-4:
        return [(0, orig_h)]

    # Restrict DP to active vertical content span [y_top, y_bot] so large empty
    # title/footer margins don't distort the balanced-height prior.
    active = np.flatnonzero(energy >= 0.08 * e_max)
    if active.size < k * 4:
        return [(0, orig_h)]
    y_top = int(active[0])
    y_bot = int(active[-1]) + 1
    if (y_bot - y_top) < max(k * 4, int(round(work_h * 0.12))):
        return [(0, orig_h)]

    span_energy = energy[y_top:y_bot]
    rel_cuts = _dp_valley_cuts(span_energy, k_systems=k)
    if len(rel_cuts) != k - 1:
        return [(0, orig_h)]

    scale_y = float(orig_h) / float(work_h)
    cuts_orig = [int(round((y_top + c) * scale_y)) for c in rel_cuts]
    # Clamp cuts strictly inside (0, orig_h)
    for idx in range(len(cuts_orig)):
        lo_b = 1 if idx == 0 else cuts_orig[idx - 1] + 1
        hi_b = orig_h - (len(cuts_orig) - idx)
        cuts_orig[idx] = max(lo_b, min(hi_b, cuts_orig[idx]))

    band_bounds = [0] + cuts_orig + [orig_h]
    boxes: List[Tuple[int, int]] = []
    for idx in range(k):
        b_start = band_bounds[idx]
        b_end = band_bounds[idx + 1]
        # Map band back to work_h coordinates to find ink extent inside this band
        w_start = max(0, min(work_h - 1, int(math.floor(b_start / scale_y))))
        w_end = max(w_start + 1, min(work_h, int(math.ceil(b_end / scale_y))))
        band_e = energy[w_start:w_end]
        band_peak = float(band_e.max()) if band_e.size > 0 else 0.0
        if band_peak > 1e-4:
            band_act = np.flatnonzero(band_e >= 0.10 * band_peak)
            if band_act.size > 0:
                ink_top = int(round((w_start + int(band_act[0])) * scale_y))
                ink_bot = int(round((w_start + int(band_act[-1]) + 1) * scale_y))
                ink_top = max(b_start, min(b_end - 1, ink_top))
                ink_bot = max(ink_top + 1, min(b_end, ink_bot))
                ink_h = max(1, ink_bot - ink_top)
                pad_px = int(round(pad_f * ink_h))
                y0 = max(b_start, ink_top - pad_px)
                y1 = min(b_end, ink_bot + pad_px)
            else:
                y0, y1 = b_start, b_end
        else:
            y0, y1 = b_start, b_end

        if y1 <= y0:
            y0, y1 = b_start, max(b_start + 1, b_end)
        # Strict non-overlap with previous box
        if boxes and y0 < boxes[-1][1]:
            y0 = boxes[-1][1]
            if y1 <= y0:
                y1 = min(orig_h, y0 + 1)
        boxes.append((int(y0), int(y1)))

    return boxes


# ---------------------------------------------------------------------------
# 2. Token Cleaning & Multi-System Stitching
# ---------------------------------------------------------------------------


def clean_system_tokens(tokens: Sequence[str]) -> List[str]:
    """Strip ``<pad>/<bos>/<eos>`` (stopping at ``<eos>``) and outer ``<sys>`` tokens."""
    out: List[str] = []
    for tok in tokens:
        if tok == "<eos>":
            break
        if tok in SPECIAL_DROP_TOKENS:
            continue
        out.append(str(tok))

    # Strip leading/trailing <sys> tokens so stitched delimiters never double up.
    while out and out[0] == SYS_TOKEN:
        out.pop(0)
    while out and out[-1] == SYS_TOKEN:
        out.pop()

    # Collapse any internal consecutive duplicate <sys> tokens.
    dedup: List[str] = []
    for tok in out:
        if tok == SYS_TOKEN and dedup and dedup[-1] == SYS_TOKEN:
            continue
        dedup.append(tok)
    return dedup


def stitch_system_token_streams(
    system_streams: Sequence[Sequence[str]],
) -> List[str]:
    """Clean ``K`` per-system token streams and join them with ``<sys>`` delimiters."""
    cleaned_nonempty: List[List[str]] = []
    for stream in system_streams:
        cleaned = clean_system_tokens(stream)
        if cleaned:
            cleaned_nonempty.append(cleaned)

    if not cleaned_nonempty:
        return []

    stitched: List[str] = []
    for idx, chunk in enumerate(cleaned_nonempty):
        if idx > 0:
            stitched.append(SYS_TOKEN)
        stitched.extend(chunk)
    return stitched


# ---------------------------------------------------------------------------
# 3. 2-Pass Per-System Crop Decode & Stitch
# ---------------------------------------------------------------------------


def decode_twopass_crops(
    model: Any,
    cfg: Any,
    full_img_pil: Image.Image,
    *,
    expected_sys_count: Optional[float] = None,
    saliency_map: Optional[Union[torch.Tensor, np.ndarray]] = None,
    crop_max_dim: int = 1280,
    pass1_max_dim: int = 1408,
    pad_frac: float = 0.12,
    max_len_per_sys: int = 1024,
    device: Optional[torch.device] = None,
    use_bf16: bool = False,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    use_mtp_spec: bool = True,
    decode_guard_cfg: Optional[Any] = None,
    all_rest_gate: bool = False,
    decode_crop_fn: Optional[
        Callable[[Image.Image], Tuple[Sequence[str], bool, Optional[Dict[str, Any]]]]
    ] = None,
) -> Dict[str, Any]:
    """Run 2-pass coarse-to-fine per-system crop decoding on ``full_img_pil``.

    Pass 1 (if ``expected_sys_count`` or ``saliency_map`` is not supplied and
    ``model`` is provided): encodes the full page at ``pass1_max_dim`` to read
    ``sys_count_pred`` and ``saliency_logits``.

    Segmentation: calls ``segment_system_boxes(full_img_pil, expected_sys_count,
    saliency_map=saliency_map, pad_frac=pad_frac)``.

    Pass 2: crops each ``(y0, y1)`` band from the **original full-resolution**
    ``full_img_pil``, decodes each crop independently at ``crop_max_dim`` (or
    via ``decode_crop_fn``), strips special/outer ``<sys>`` tokens, and
    stitches the ``K`` streams with ``<sys>`` delimiters.
    """
    t0 = time.perf_counter()
    resolved_sys_count = expected_sys_count
    resolved_saliency = saliency_map

    if device is None:
        device = torch.device("cpu")

    # Pass 1: fast encoder-only pass to obtain sys_count_pred & saliency_logits
    if (resolved_sys_count is None or resolved_saliency is None) and model is not None and decode_crop_fn is None:
        import eval_uni_suite31 as eus  # noqa: PLC0415
        import uni_omr  # noqa: PLC0415

        p1_pil = uni_omr._resize_fullpage_pil(full_img_pil, int(pass1_max_dim))
        p1_t = uni_omr._pil_to_chw_tensor(p1_pil).unsqueeze(0).to(device)
        with torch.no_grad():
            ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if (use_bf16 and device.type == "cuda")
                else eus._nullcontext()
            )
            with ctx:
                _, aux_enc, router_info = model.encode_image(p1_t, return_aux=True)

        if resolved_sys_count is None:
            counts = eus._resolve_expected_sys_counts(p1_t, aux_enc)
            resolved_sys_count = float(counts[0]) if counts else 1.0
        if resolved_saliency is None and isinstance(router_info, dict):
            sal = router_info.get("saliency_logits")
            if sal is not None:
                resolved_saliency = sal.detach().float().cpu()

    if resolved_sys_count is None:
        resolved_sys_count = 1.0

    boxes = segment_system_boxes(
        full_img_pil,
        expected_sys_count=resolved_sys_count,
        saliency_map=resolved_saliency,
        pad_frac=pad_frac,
    )

    orig_w, orig_h = full_img_pil.size
    per_sys_tokens: List[List[str]] = []
    all_hit_eos = True
    total_draft_prop = 0
    total_draft_acc = 0
    has_mtp_stats = False

    for (y0, y1) in boxes:
        crop_pil = full_img_pil.crop((0, int(y0), orig_w, int(y1)))
        if decode_crop_fn is not None:
            raw_toks, hit_eos_k, mtp_k = decode_crop_fn(crop_pil)
            toks_k = list(raw_toks)
        else:
            import decode_flags as _dflags  # noqa: PLC0415
            import eval_uni_suite31 as eus  # noqa: PLC0415
            import uni_omr  # noqa: PLC0415

            _, _, eos_id, _, _, _ = eus._vocab_spec(int(cfg.vocab_size))
            resized_crop = uni_omr._resize_fullpage_pil(crop_pil, int(crop_max_dim))
            crop_t = uni_omr._pil_to_chw_tensor(resized_crop).unsqueeze(0).to(device)
            mtp_k = None
            with torch.no_grad():
                ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if (use_bf16 and device.type == "cuda")
                    else eus._nullcontext()
                )
                with ctx:
                    if use_mtp_spec:
                        seq_k, mtp_k = eus.generate_mtp_spec(
                            model,
                            crop_t,
                            max_len=int(max_len_per_sys),
                            use_grammar=bool(use_grammar),
                            strict_grammar=bool(strict_grammar),
                            return_stats=True,
                            decode_guard_cfg=decode_guard_cfg,
                            expected_sys_count=1.0,
                        )
                    elif use_grammar:
                        seq_k = eus.generate_constrained(
                            model,
                            crop_t,
                            max_len=int(max_len_per_sys),
                            strict=bool(strict_grammar),
                            decode_guard_cfg=decode_guard_cfg,
                            expected_sys_count=1.0,
                        )
                    else:
                        seq_k, mtp_k = eus.generate_mtp_spec(
                            model,
                            crop_t,
                            max_len=int(max_len_per_sys),
                            use_grammar=False,
                            return_stats=True,
                            decode_guard_cfg=decode_guard_cfg,
                            expected_sys_count=1.0,
                        )
            seq_ids = seq_k[0].detach().cpu().tolist()
            hit_eos_k = eos_id in seq_ids[1:]
            toks_k = eus.decode_uni_compat(
                seq_ids, vocab_size=int(cfg.vocab_size), skip_special=True
            )
            if not hit_eos_k:
                toks_k = eus.trim_truncated_tokens(toks_k)
            if all_rest_gate:
                toks_k, _ = _dflags.filter_all_rest_systems(toks_k)

        if not hit_eos_k:
            all_hit_eos = False
        if isinstance(mtp_k, dict) and "draft_proposed" in mtp_k:
            has_mtp_stats = True
            total_draft_prop += int(mtp_k.get("draft_proposed", 0) or 0)
            total_draft_acc += int(mtp_k.get("draft_accepted", 0) or 0)
        per_sys_tokens.append(toks_k)

    stitched_raw = stitch_system_token_streams(per_sys_tokens)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    agg_mtp_stats: Optional[Dict[str, Any]] = None
    if has_mtp_stats:
        agg_mtp_stats = {
            "draft_proposed": total_draft_prop,
            "draft_accepted": total_draft_acc,
            "acceptance_rate": round(total_draft_acc / max(1, total_draft_prop), 4),
            "measure_beam_triggers": 0,
            "measure_beam_repaired": 0,
        }

    return {
        "pred_raw_toks": stitched_raw,
        "hit_eos": bool(all_hit_eos),
        "boxes": boxes,
        "per_sys_tokens": per_sys_tokens,
        "expected_sys_count": float(resolved_sys_count),
        "elapsed_secs": elapsed,
        "mtp_stats": agg_mtp_stats,
    }
