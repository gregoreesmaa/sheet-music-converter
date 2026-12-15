#!/usr/bin/env python3
"""System-Level CutMix & Intra-Page Heterogeneity (VARIANCE.md G4).

Stitches the top ``k`` systems of ``page_a`` (image + ``bekerns`` + ``prose_gt_boxes``)
with the bottom ``m`` systems of ``page_b`` into a single training page with:
  - 0 duplicate ``<schema:full>`` tokens (appears ONLY as leading token of ``bekerns[0]``)
  - Visual system count == ``len(bekerns)``
  - ``prose_gt_boxes`` co-cropped and shifted accurately (dropping boxes outside
    each kept vertical region)
  - Optional intra-page mixed staff scale (``0.60-0.80x``) strictly guarded by
    ``min_sp_raw >= 6.5``
  - Optional per-system ink-weight / contrast non-stationarity (``>= 10%`` rate,
    residual contrast ``>= 8%``)
  - Strict token budget ``<= max_tokens`` (default ``3950``)

Emits ``intra_page_v6 = {
    "is_system_cutmix": bool,
    "scale_ratio_min": float,
    "min_sp_raw": float,
    "min_staves": int,
    "max_staves": int,
    "tok_per_sys_ratio": float,
    "ink_nonstationary": bool,
    "residual_contrast_min": float,
}``.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter

MIN_SP_RAW_GUARD: float = 6.5
MIN_RESIDUAL_CONTRAST: float = 0.08
MIXED_SCALE_RANGE: Tuple[float, float] = (0.60, 0.80)
DEFAULT_MAX_TOKENS: int = 3950

_SCHEMA_TOKENS = frozenset(("<schema:full>", "<schema:v2a>", "<schema:v1>"))


def _load_page_image(page: Dict[str, Any]) -> Image.Image:
    """Return an RGB PIL Image from ``page['img']`` or ``page['image_path']``."""
    img = page.get("img")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    img_path = page.get("image_path")
    if img_path:
        with Image.open(Path(img_path)) as im:
            return im.convert("RGB")
    raise ValueError("Page dict must provide 'img' (PIL.Image) or 'image_path'")


def _extract_bekerns_and_schema(page: Dict[str, Any]) -> Tuple[List[str], Optional[str]]:
    """Extract per-system bekern list (stripped of schema tokens) + detected schema token."""
    raw_list = page.get("bekerns")
    if isinstance(raw_list, (list, tuple)) and len(raw_list) > 0:
        systems = [str(s).strip() for s in raw_list if str(s).strip()]
    else:
        raw_str = str(page.get("bekern") or "").strip()
        if not raw_str:
            return [], None
        systems = [seg.strip() for seg in raw_str.split("<sys>") if seg.strip()]

    detected_schema: Optional[str] = None
    cleaned: List[str] = []
    for sys_str in systems:
        toks = sys_str.split()
        kept: List[str] = []
        for t in toks:
            if t in _SCHEMA_TOKENS:
                if detected_schema is None:
                    detected_schema = t
                continue
            kept.append(t)
        if kept:
            cleaned.append(" ".join(kept))
    return cleaned, detected_schema


def _assemble_bekerns(
    top_bekerns: Sequence[str],
    bot_bekerns: Sequence[str],
    schema_tok: Optional[str],
) -> List[str]:
    """Assemble stitched ``bekerns`` ensuring 0 duplicate ``<schema:*>`` tokens."""
    combined: List[str] = []
    for s in list(top_bekerns) + list(bot_bekerns):
        toks = [t for t in str(s).split() if t not in _SCHEMA_TOKENS]
        if toks:
            combined.append(" ".join(toks))
    if combined and schema_tok:
        combined[0] = f"{schema_tok} {combined[0]}"
    return combined


def _count_tokens(bekerns: Sequence[str]) -> int:
    """Count total sequence tokens (matching ``bekern_full.encode_bekern_full_sequence``)."""
    full_str = " <sys> ".join(bekerns)
    try:
        import bekern_full as bf  # type: ignore

        enc = bf.encode_bekern_full_sequence(full_str, add_bos_eos=True)
        return max(len(enc["music_ids"]), len(enc.get("text_ids", [])))
    except Exception:
        # Conservative whitespace + <bos>/<eos> fallback
        return len(full_str.split()) + 2


def _count_staves_in_system(sys_bekern: str) -> int:
    """Estimate number of staves in a single system's bekern string (min 1)."""
    toks = sys_bekern.split()
    # Count explicit `<staff>` transitions or `clef-*` header tokens before first barline
    staff_markers = sum(1 for t in toks if t == "<staff>")
    if staff_markers > 0:
        return staff_markers + 1
    header_clefs = 0
    for t in toks:
        if t.startswith("bar"):
            break
        if t.startswith("clef-"):
            header_clefs += 1
    return max(1, header_clefs)


def _estimate_sp_raw(page: Dict[str, Any], img_h: int, n_systems: int) -> float:
    """Read or estimate raw staff-space height in pixels."""
    for container in (page, page.get("meta") if isinstance(page.get("meta"), dict) else {}):
        for key in ("sp_raw", "staff_space_px", "staff_space_raw"):
            val = container.get(key)
            if val is not None:
                try:
                    fval = float(val)
                    if fval > 0.0:
                        return fval
                except (TypeError, ValueError):
                    pass
    # Heuristic fallback: ~18 staff spaces per system including inter-system whitespace
    return max(MIN_SP_RAW_GUARD, float(img_h) / max(1.0, float(n_systems) * 18.0))


def _detect_system_y_ranges(img: Image.Image, n_systems: int) -> List[Tuple[int, int]]:
    """Detect ``n_systems`` vertical pixel bands ``[(y0, y1), ...]`` via ink projection."""
    w, h = img.size
    if n_systems <= 0:
        return []
    if n_systems == 1:
        return [(0, h)]

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    bg = float(np.percentile(gray, 95))
    ink_mask = (bg - gray) > max(12.0, 0.12 * bg)
    row_ink = ink_mask.mean(axis=1)

    # Identify contiguous non-empty horizontal bands
    active = row_ink > 0.004
    bands: List[Tuple[int, int]] = []
    in_band = False
    start = 0
    min_gap = max(6, int(0.008 * h))

    for y in range(h):
        if active[y] and not in_band:
            if bands and (y - bands[-1][1]) < min_gap:
                # Merge close fragments into previous band
                start = bands[-1][0]
                bands.pop()
            else:
                start = y
            in_band = True
        elif not active[y] and in_band:
            bands.append((start, y))
            in_band = False
    if in_band:
        bands.append((start, h))

    # Filter tiny noise bands (< 0.8% of image height)
    min_band_h = max(4, int(0.008 * h))
    bands = [b for b in bands if (b[1] - b[0]) >= min_band_h]

    if len(bands) == n_systems:
        return bands

    # If we found more bands than systems (e.g. titles/lyrics/staves), merge closest pairs
    while len(bands) > n_systems:
        gaps = [bands[i + 1][0] - bands[i][1] for i in range(len(bands) - 1)]
        min_idx = int(np.argmin(gaps))
        merged = (bands[min_idx][0], bands[min_idx + 1][1])
        bands = bands[:min_idx] + [merged] + bands[min_idx + 2 :]

    if len(bands) == n_systems:
        return bands

    # Fallback: uniform partition across content vertical span (or full height)
    if bands:
        top_y = bands[0][0]
        bot_y = bands[-1][1]
    else:
        top_y, bot_y = 0, h
    span = max(n_systems, bot_y - top_y)
    out: List[Tuple[int, int]] = []
    for i in range(n_systems):
        y0 = top_y + int(round(i * span / n_systems))
        y1 = top_y + int(round((i + 1) * span / n_systems))
        out.append((y0, max(y0 + 1, y1)))
    return out


def _get_system_y_ranges(page: Dict[str, Any], img: Image.Image, n_systems: int) -> List[Tuple[int, int]]:
    """Use explicit ``system_y_ranges`` if valid, else auto-detect via ink projection."""
    explicit = page.get("system_y_ranges")
    if isinstance(explicit, (list, tuple)) and len(explicit) == n_systems:
        h = img.size[1]
        parsed: List[Tuple[int, int]] = []
        valid = True
        for item in explicit:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                valid = False
                break
            y0, y1 = int(item[0]), int(item[1])
            y0 = max(0, min(h - 1, y0))
            y1 = max(y0 + 1, min(h, y1))
            parsed.append((y0, y1))
        if valid:
            return parsed
    return _detect_system_y_ranges(img, n_systems)


def _measure_band_contrast(img: Image.Image, y0: int, y1: int) -> float:
    """Measure normalized ink-vs-paper contrast in ``[0, 1]`` for vertical band ``[y0, y1)``."""
    w, h = img.size
    y0c = max(0, min(h - 1, int(y0)))
    y1c = max(y0c + 1, min(h, int(y1)))
    crop = img.crop((0, y0c, w, y1c)).convert("L")
    arr = np.asarray(crop, dtype=np.float32)
    if arr.size == 0:
        return 1.0
    paper = float(np.percentile(arr, 95))
    ink = float(np.percentile(arr, 2))
    return max(0.0, min(1.0, (paper - ink) / 255.0))


def _apply_ink_weight_shift(
    img: Image.Image,
    rng: random.Random,
    paper_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Apply subtle ink-weight/contrast non-stationarity while preserving >= 8% contrast."""
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.45:
        # Slightly bolder/darker ink (erode bright background slightly + deepen dark strokes)
        darker = img.filter(ImageFilter.MinFilter(size=3))
        d_arr = np.asarray(darker, dtype=np.float32)
        blend = rng.uniform(0.35, 0.65)
        out = arr * (1.0 - blend) + d_arr * blend
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")

    # Fade ink toward paper tone, clamped so residual contrast stays >= 0.14 (well above 0.08)
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    orig_contrast = max(0.0, (float(np.percentile(gray, 95)) - float(np.percentile(gray, 2))) / 255.0)
    if orig_contrast <= MIN_RESIDUAL_CONTRAST + 0.04:
        return img
    # Fade factor f in (0, 1): new_contrast ~= (1 - f) * orig_contrast >= 0.12
    max_fade = min(0.75, 1.0 - (MIN_RESIDUAL_CONTRAST + 0.05) / max(orig_contrast, 1e-6))
    if max_fade <= 0.10:
        return img
    fade = rng.uniform(0.25, max(0.25, max_fade))
    paper = np.array(paper_rgb, dtype=np.float32).reshape(1, 1, 3)
    out = arr * (1.0 - fade) + paper * fade
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _transform_prose_boxes(
    boxes: Optional[Sequence[Dict[str, Any]]],
    orig_w: int,
    orig_h: int,
    crop_y0: int,
    crop_y1: int,
    scale: float,
    offset_x: int,
    offset_y: int,
    out_w: int,
    out_h: int,
) -> List[Dict[str, Any]]:
    """Co-crop, drop out-of-region, and shift/scale ``prose_gt_boxes`` to stitched canvas."""
    if not boxes:
        return []
    out: List[Dict[str, Any]] = []
    for box in boxes:
        if not isinstance(box, dict):
            continue
        if "bbox" in box and box["bbox"] is not None:
            bx0, by0, bx1, by1 = [float(v) for v in box["bbox"]]
            px0, py0, px1, py1 = bx0 * orig_w, by0 * orig_h, bx1 * orig_w, by1 * orig_h
        elif "bbox_px" in box and box["bbox_px"] is not None:
            px0, py0, px1, py1 = [float(v) for v in box["bbox_px"]]
        else:
            continue

        orig_box_h = py1 - py0
        orig_box_w = px1 - px0
        if orig_box_h <= 1e-3 or orig_box_w <= 1e-3:
            continue

        # Clip vertically to kept crop region [crop_y0, crop_y1]
        cy0 = max(py0, float(crop_y0))
        cy1 = min(py1, float(crop_y1))
        clipped_h = cy1 - cy0
        # Drop boxes outside kept vertical region (or < 25% vertical retention)
        if clipped_h < max(2.0, 0.25 * orig_box_h):
            continue

        nx0 = max(0.0, min(1.0, (px0 * scale + offset_x) / float(out_w)))
        ny0 = max(0.0, min(1.0, ((cy0 - crop_y0) * scale + offset_y) / float(out_h)))
        nx1 = max(0.0, min(1.0, (px1 * scale + offset_x) / float(out_w)))
        ny1 = max(0.0, min(1.0, ((cy1 - crop_y0) * scale + offset_y) / float(out_h)))
        if nx1 <= nx0 + 1e-6 or ny1 <= ny0 + 1e-6:
            continue

        new_box = copy.deepcopy(box)
        new_box["bbox"] = [round(nx0, 6), round(ny0, 6), round(nx1, 6), round(ny1, 6)]
        if "bbox_px" in new_box:
            new_box["bbox_px"] = [
                round(nx0 * out_w, 2),
                round(ny0 * out_h, 2),
                round(nx1 * out_w, 2),
                round(ny1 * out_h, 2),
            ]
        out.append(new_box)
    return out


def _estimate_paper_rgb(img: Image.Image) -> Tuple[int, int, int]:
    """Estimate background paper RGB from the 95th percentile of border pixels."""
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    margin = max(2, min(12, h // 20, w // 20))
    border = np.concatenate(
        [
            arr[:margin, :, :].reshape(-1, 3),
            arr[-margin:, :, :].reshape(-1, 3),
            arr[:, :margin, :].reshape(-1, 3),
            arr[:, -margin:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.percentile(border, 90, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def apply_system_cutmix(
    page_a: Dict[str, Any],
    page_b: Dict[str, Any],
    rng: random.Random,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    *,
    k: Optional[int] = None,
    m: Optional[int] = None,
    p_mixed_scale: float = 0.35,
    mixed_scale_factor: Optional[float] = None,
    p_ink_nonstationary: float = 0.35,
    force_ink_nonstationary: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Stitch top ``k`` systems of ``page_a`` with bottom ``m`` systems of ``page_b``.

    Args:
        page_a: Top donor page dict with ``img`` (or ``image_path``), ``bekerns``
            (or ``bekern``), and optional ``prose_gt_boxes``, ``system_y_ranges``,
            ``sp_raw``.
        page_b: Bottom donor page dict with the same schema.
        rng: Deterministic ``random.Random`` instance.
        max_tokens: Maximum allowed token budget for the stitched page (default ``3950``).
        k: Optional explicit count of top systems to take from ``page_a``.
        m: Optional explicit count of bottom systems to take from ``page_b``.
        p_mixed_scale: Probability of applying intra-page mixed staff scale
            (``0.60-0.80x`` guarded by ``min_sp_raw >= 6.5``).
        mixed_scale_factor: Optional explicit scale factor in ``[0.60, 0.80]``
            (still subject to ``min_sp_raw >= 6.5`` guard).
        p_ink_nonstationary: Probability of applying per-system ink-weight /
            contrast non-stationarity (``residual_contrast_min >= 0.08``).
        force_ink_nonstationary: Optional explicit boolean override for ink
            non-stationarity.

    Returns:
        Stitched page dict with ``img``, ``bekerns``, ``bekern``, ``prose_gt_boxes``,
        ``system_y_ranges``, ``intra_page_v6``, and ``meta``, or ``None`` if no valid
        ``(k >= 1, m >= 1)`` split fits within ``max_tokens``.
    """
    bekerns_a, schema_a = _extract_bekerns_and_schema(page_a)
    bekerns_b, schema_b = _extract_bekerns_and_schema(page_b)
    if not bekerns_a or not bekerns_b:
        return None

    schema_tok = schema_a or schema_b
    img_a = _load_page_image(page_a)
    img_b = _load_page_image(page_b)
    wa, ha = img_a.size
    wb, hb = img_b.size

    n_a = len(bekerns_a)
    n_b = len(bekerns_b)

    # Choose initial (k, m)
    if k is not None:
        k_val = max(1, min(n_a, int(k)))
    else:
        k_max = max(1, n_a - 1) if n_a > 1 else 1
        k_val = rng.randint(1, k_max)

    if m is not None:
        m_val = max(1, min(n_b, int(m)))
    else:
        m_max = max(1, n_b - 1) if n_b > 1 else 1
        m_val = rng.randint(1, m_max)

    # Enforce token budget <= max_tokens by trimming larger half first
    out_bekerns = _assemble_bekerns(bekerns_a[:k_val], bekerns_b[n_b - m_val :], schema_tok)
    tok_count = _count_tokens(out_bekerns)
    while tok_count > max_tokens and (k_val > 1 or m_val > 1):
        if k_val >= m_val and k_val > 1:
            k_val -= 1
        elif m_val > 1:
            m_val -= 1
        else:
            break
        out_bekerns = _assemble_bekerns(bekerns_a[:k_val], bekerns_b[n_b - m_val :], schema_tok)
        tok_count = _count_tokens(out_bekerns)

    if tok_count > max_tokens:
        return None

    # Compute exact vertical system boundaries & cut lines
    ranges_a = _get_system_y_ranges(page_a, img_a, n_a)
    ranges_b = _get_system_y_ranges(page_b, img_b, n_b)

    if k_val < n_a:
        cut_y_a = (ranges_a[k_val - 1][1] + ranges_a[k_val][0]) // 2
        cut_y_a = max(ranges_a[k_val - 1][1], min(ranges_a[k_val][0], cut_y_a))
    else:
        cut_y_a = ha

    start_idx_b = n_b - m_val
    if start_idx_b > 0:
        cut_y_b = (ranges_b[start_idx_b - 1][1] + ranges_b[start_idx_b][0]) // 2
        cut_y_b = max(ranges_b[start_idx_b - 1][1], min(ranges_b[start_idx_b][0], cut_y_b))
    else:
        cut_y_b = 0

    crop_a = img_a.crop((0, 0, wa, max(1, cut_y_a)))
    crop_b = img_b.crop((0, min(hb - 1, cut_y_b), wb, hb))

    # Staff-space raw estimates & intra-page mixed staff scale (with min_sp_raw >= 6.5 guard)
    sp_a = _estimate_sp_raw(page_a, ha, n_a)
    sp_b = _estimate_sp_raw(page_b, hb, n_b)

    scale_a = 1.0
    scale_b = 1.0

    # First ensure neither donor half starts below MIN_SP_RAW_GUARD
    if sp_a < MIN_SP_RAW_GUARD:
        scale_a = MIN_SP_RAW_GUARD / max(sp_a, 1e-3)
    if sp_b < MIN_SP_RAW_GUARD:
        scale_b = MIN_SP_RAW_GUARD / max(sp_b, 1e-3)

    do_mixed_scale = (
        mixed_scale_factor is not None
        or (p_mixed_scale > 0.0 and rng.random() < p_mixed_scale)
    )
    if do_mixed_scale:
        req_scale = (
            float(mixed_scale_factor)
            if mixed_scale_factor is not None
            else rng.uniform(MIXED_SCALE_RANGE[0], MIXED_SCALE_RANGE[1])
        )
        req_scale = max(MIXED_SCALE_RANGE[0], min(MIXED_SCALE_RANGE[1], req_scale))
        # Pick which half to downscale (prefer one that satisfies min_sp_raw >= 6.5)
        order = ["b", "a"] if rng.random() < 0.5 else ["a", "b"]
        for target_half in order:
            base_sp = sp_a * scale_a if target_half == "a" else sp_b * scale_b
            min_allowed_scale = MIN_SP_RAW_GUARD / max(base_sp, 1e-6)
            if min_allowed_scale <= MIXED_SCALE_RANGE[1]:
                eff_s = max(req_scale, min_allowed_scale)
                if eff_s < 0.999:
                    if target_half == "a":
                        scale_a *= eff_s
                    else:
                        scale_b *= eff_s
                    break

    sp_a_eff = sp_a * scale_a
    sp_b_eff = sp_b * scale_b

    # Resize halves if scaled
    if abs(scale_a - 1.0) > 1e-4:
        nw_a = max(16, int(round(crop_a.size[0] * scale_a)))
        nh_a = max(16, int(round(crop_a.size[1] * scale_a)))
        crop_a = crop_a.resize((nw_a, nh_a), Image.Resampling.LANCZOS)
    if abs(scale_b - 1.0) > 1e-4:
        nw_b = max(16, int(round(crop_b.size[0] * scale_b)))
        nh_b = max(16, int(round(crop_b.size[1] * scale_b)))
        crop_b = crop_b.resize((nw_b, nh_b), Image.Resampling.LANCZOS)

    # Optional per-system ink-weight non-stationarity
    paper_a = _estimate_paper_rgb(crop_a)
    paper_b = _estimate_paper_rgb(crop_b)
    bg_rgb = (
        (paper_a[0] + paper_b[0]) // 2,
        (paper_a[1] + paper_b[1]) // 2,
        (paper_a[2] + paper_b[2]) // 2,
    )

    do_ink_nonstat = (
        bool(force_ink_nonstationary)
        if force_ink_nonstationary is not None
        else (p_ink_nonstationary > 0.0 and rng.random() < p_ink_nonstationary)
    )
    ink_nonstationary = False
    if do_ink_nonstat:
        if rng.random() < 0.5:
            crop_a = _apply_ink_weight_shift(crop_a, rng, paper_a)
        else:
            crop_b = _apply_ink_weight_shift(crop_b, rng, paper_b)
        ink_nonstationary = True

    # Stitch onto unified canvas
    w_top, h_top = crop_a.size
    w_bot, h_bot = crop_b.size
    out_w = max(w_top, w_bot)
    out_h = h_top + h_bot

    offset_x_a = (out_w - w_top) // 2
    offset_x_b = (out_w - w_bot) // 2

    stitched = Image.new("RGB", (out_w, out_h), bg_rgb)
    stitched.paste(crop_a, (offset_x_a, 0))
    stitched.paste(crop_b, (offset_x_b, h_top))

    # Map kept system_y_ranges into stitched pixel coordinates
    out_sys_ranges: List[Tuple[int, int]] = []
    for y0, y1 in ranges_a[:k_val]:
        sy0 = max(0, min(h_top - 1, int(round(y0 * scale_a))))
        sy1 = max(sy0 + 1, min(h_top, int(round(y1 * scale_a))))
        out_sys_ranges.append((sy0, sy1))
    for y0, y1 in ranges_b[start_idx_b:]:
        sy0 = max(h_top, min(out_h - 1, h_top + int(round((y0 - cut_y_b) * scale_b))))
        sy1 = max(sy0 + 1, min(out_h, h_top + int(round((y1 - cut_y_b) * scale_b))))
        out_sys_ranges.append((sy0, sy1))

    # Measure residual contrast across all kept systems
    band_contrasts = [_measure_band_contrast(stitched, y0, y1) for y0, y1 in out_sys_ranges]
    residual_contrast_min = min(band_contrasts) if band_contrasts else 1.0

    # Co-crop and shift prose_gt_boxes
    boxes_a = _transform_prose_boxes(
        page_a.get("prose_gt_boxes"),
        orig_w=wa,
        orig_h=ha,
        crop_y0=0,
        crop_y1=cut_y_a,
        scale=scale_a,
        offset_x=offset_x_a,
        offset_y=0,
        out_w=out_w,
        out_h=out_h,
    )
    boxes_b = _transform_prose_boxes(
        page_b.get("prose_gt_boxes"),
        orig_w=wb,
        orig_h=hb,
        crop_y0=cut_y_b,
        crop_y1=hb,
        scale=scale_b,
        offset_x=offset_x_b,
        offset_y=h_top,
        out_w=out_w,
        out_h=out_h,
    )
    out_prose_boxes = boxes_a + boxes_b

    # Compute intra_page_v6 telemetry
    stave_counts = [_count_staves_in_system(s) for s in out_bekerns]
    tok_counts = [max(1, len(s.split())) for s in out_bekerns]
    scale_ratio_min = min(sp_a_eff, sp_b_eff) / max(sp_a_eff, sp_b_eff, 1e-6)
    min_sp_raw = min(sp_a_eff, sp_b_eff)

    intra_page_v6: Dict[str, Any] = {
        "is_system_cutmix": True,
        "scale_ratio_min": round(float(scale_ratio_min), 4),
        "min_sp_raw": round(float(min_sp_raw), 3),
        "min_staves": int(min(stave_counts)),
        "max_staves": int(max(stave_counts)),
        "tok_per_sys_ratio": round(float(max(tok_counts) / min(tok_counts)), 4),
        "ink_nonstationary": bool(ink_nonstationary),
        "residual_contrast_min": round(float(residual_contrast_min), 4),
    }

    return {
        "img": stitched,
        "bekerns": out_bekerns,
        "bekern": " <sys> ".join(out_bekerns),
        "prose_gt_boxes": out_prose_boxes,
        "system_y_ranges": out_sys_ranges,
        "intra_page_v6": intra_page_v6,
        "meta": {
            "intra_page_v6": intra_page_v6,
            "width_px": out_w,
            "height_px": out_h,
            "n_systems": len(out_bekerns),
            "token_count": int(tok_count),
            "cutmix_k": int(k_val),
            "cutmix_m": int(m_val),
            "sp_raw": round(float(min_sp_raw), 3),
        },
    }
