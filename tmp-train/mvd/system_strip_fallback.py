#!/usr/bin/env python3
"""Confidence-gated coarse-to-fine system-strip fallback for dense CFR pages.

CPU-only, deterministic, zero GPU/CUDA dependency.

When full-page autoregressive OMR decoding fails on dense multi-system pages
(e.g., ``mozart-k421``, ``debussy-lindaraja``) — either by truncating before
``<eos>`` or by severely under-emitting systems relative to ``sys_pred`` —
this module:

1. Gates activation via :func:`should_trigger_strip_fallback`.
2. Extracts non-overlapping / gently-padded horizontal system crop bands
   ``(y0, y1)`` via :func:`extract_system_bands`, using either ``SysYHead``
   predicted y-centers or purely visual staff-band detection
   (reusing ``filter_pseudo_hw_topo.estimate_visual_topology`` /
   ``modelfree_slicer.detect_staves_and_systems`` with a horizontal ink
   projection fallback).
3. Decodes each RGB system crop independently via a caller-supplied
   ``decode_strip_fn`` and stitches the resulting bekern token streams via
   :func:`stitch_strip_bekerns` with ``<sys>`` separators, header
   carry-forward (``clef-*``, ``key*``, ``time-*``), and ``<schema:full>``
   preserved on system 0 only.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    import filter_pseudo_hw_topo as _topo_mod
except Exception:  # pragma: no cover - optional if dependencies missing
    _topo_mod = None  # type: ignore[assignment]

try:
    import modelfree_slicer as _mfs_mod
except Exception:  # pragma: no cover - optional if dependencies missing
    _mfs_mod = None  # type: ignore[assignment]


SYS_TOKEN = "<sys>"
SPECIAL_DROP_TOKENS = frozenset({"<pad>", "<bos>", "<eos>"})

__all__ = [
    "SYS_TOKEN",
    "SPECIAL_DROP_TOKENS",
    "should_trigger_strip_fallback",
    "extract_system_bands",
    "stitch_strip_bekerns",
    "decode_with_strip_fallback",
]


# ---------------------------------------------------------------------------
# 1. Confidence Gate
# ---------------------------------------------------------------------------


def _count_emitted_systems(toks: Optional[Sequence[str]]) -> int:
    """Count non-empty systems in a bekern token sequence."""
    if not toks:
        return 0
    cleaned = [t for t in toks if t not in SPECIAL_DROP_TOKENS]
    if not cleaned:
        return 0
    return 1 + sum(1 for t in cleaned if t == SYS_TOKEN)


def should_trigger_strip_fallback(
    hit_eos: bool,
    emitted_sys: Optional[int],
    sys_pred: Optional[float],
    toks: Optional[Sequence[str]] = None,
) -> bool:
    """Return True ONLY when full-page decoding still fails.

    Trigger conditions (logical OR):
      1. ``not hit_eos`` (sequence truncated before reaching ``<eos>``).
      2. ``sys_pred is not None`` (finite, positive) and
         ``emitted_sys < round(sys_pred) - 1`` (severe system under-emission).
    """
    if not bool(hit_eos):
        return True

    if sys_pred is None:
        return False

    try:
        sp = float(sys_pred)
    except (TypeError, ValueError):
        return False

    if not math.isfinite(sp) or sp <= 0.0:
        return False

    if emitted_sys is None:
        n_emitted = _count_emitted_systems(toks)
    else:
        n_emitted = int(emitted_sys)

    return n_emitted < (int(round(sp)) - 1)


# ---------------------------------------------------------------------------
# 2. System-Band Extraction (SysYHead y-centers OR visual projection)
# ---------------------------------------------------------------------------


def _make_band_record(
    rgb: Image.Image,
    y0: int,
    y1: int,
    est_sp: float,
    source: str,
) -> Dict[str, Any]:
    """Clamp ``(y0, y1)`` to ``[0, H]`` and slice a valid RGB PIL crop."""
    w, h = rgb.size
    cy0 = max(0, min(h - 1, int(y0)))
    cy1 = max(cy0 + 1, min(h, int(y1)))
    crop = rgb.crop((0, cy0, w, cy1)).convert("RGB")
    return {
        "y0": cy0,
        "y1": cy1,
        "box": (cy0, cy1),
        "crop": crop,
        "est_sp": round(float(est_sp), 3),
        "source": str(source),
    }


def _bands_from_sys_y_centers(
    rgb: Image.Image,
    sys_y_centers: Sequence[float],
    pad_sp_mult: float,
) -> List[Dict[str, Any]]:
    """Convert ``SysYHead`` y-centers (normalized ``[0, 1]`` or pixels) into bands."""
    _, h = rgb.size
    raw_vals: List[float] = []
    for v in sys_y_centers:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            raw_vals.append(fv)
    if not raw_vals:
        return []

    raw_vals.sort()
    # Normalized [0, 1] convention (SysYHead target = (k + 0.5) / K)
    if h > 2 and min(raw_vals) >= 0.0 and max(raw_vals) <= 1.0:
        centers = [v * float(h) for v in raw_vals]
    else:
        centers = [max(0.0, min(float(h), v)) for v in raw_vals]

    # Deduplicate near-identical centers
    min_sep = max(4.0, 0.015 * float(h))
    dedup: List[float] = []
    for c in centers:
        if not dedup or (c - dedup[-1]) >= min_sep:
            dedup.append(c)
        else:
            dedup[-1] = 0.5 * (dedup[-1] + c)
    centers = dedup

    k = len(centers)
    if k >= 2:
        diffs = [centers[i + 1] - centers[i] for i in range(k - 1)]
        med_pitch = float(np.median(diffs))
        est_sp = max(2.0, med_pitch / 16.0)
    else:
        est_sp = max(2.0, float(h) / 40.0)

    pad_px = max(0.0, float(pad_sp_mult)) * est_sp
    bands: List[Dict[str, Any]] = []
    for i, c in enumerate(centers):
        top_mid = 0.0 if i == 0 else 0.5 * (centers[i - 1] + c)
        bot_mid = float(h) if i == k - 1 else 0.5 * (c + centers[i + 1])

        if k == 1:
            half_core = min(c, float(h) - c, 0.40 * float(h))
            half_core = max(half_core, 0.25 * float(h))
        else:
            half_core = 0.75 * min(c - top_mid, bot_mid - c)

        raw_y0 = c - half_core - pad_px
        raw_y1 = c + half_core + pad_px

        # Keep padding gentle so adjacent bands never swallow neighbor systems
        soft_top = 0.0 if i == 0 else max(0.0, top_mid - 0.5 * pad_px)
        soft_bot = float(h) if i == k - 1 else min(float(h), bot_mid + 0.5 * pad_px)

        y0 = int(round(max(soft_top, raw_y0)))
        y1 = int(round(min(soft_bot, raw_y1)))
        if y1 <= y0:
            y0 = int(round(top_mid))
            y1 = max(y0 + 1, int(round(bot_mid)))

        bands.append(_make_band_record(rgb, y0, y1, est_sp=est_sp, source="sys_y_centers"))
    return bands


def _bands_from_visual_topology(
    rgb: Image.Image,
    pad_sp_mult: float,
) -> List[Dict[str, Any]]:
    """Reuse ``filter_pseudo_hw_topo`` / ``modelfree_slicer`` to extract visual system bands."""
    if _mfs_mod is None:
        return []
    _, orig_h = rgb.size
    try:
        det = _mfs_mod.detect_staves_and_systems(rgb)
    except Exception:
        return []

    raw_crops = det.get("system_crops") or []
    if not raw_crops:
        return []

    # Collect all detected staves in working coordinates
    staves: List[Dict[str, Any]] = []
    for crop in raw_crops:
        staves.extend(crop.get("staves", []))
    if not staves:
        return []

    deskewed = det.get("deskewed")
    if deskewed is not None and hasattr(deskewed, "shape") and int(deskewed.shape[0]) > 0:
        work_h = float(deskewed.shape[0])
    else:
        work_h = float(orig_h)
    scale_y = float(orig_h) / max(1.0, work_h)

    raw_counts = [int(c) for c in det.get("system_staff_counts", [])]
    inter_gaps = [
        int(max(0, staves[i + 1]["y_top"] - staves[i]["y_bot"]))
        for i in range(len(staves) - 1)
    ]

    # Reuse filter_pseudo_hw_topo's gap-periodicity system refinement when available
    if _topo_mod is not None and hasattr(_topo_mod, "_refine_systems_with_gap_periodicity"):
        refined_counts, _ = _topo_mod._refine_systems_with_gap_periodicity(
            staves, raw_counts, inter_gaps
        )
    else:
        refined_counts = raw_counts

    # Group staves into systems using refined_counts if total matches
    grouped_staves: List[List[Dict[str, Any]]] = []
    if refined_counts and sum(refined_counts) == len(staves):
        cursor = 0
        for cnt in refined_counts:
            grouped_staves.append(staves[cursor : cursor + cnt])
            cursor += cnt
    else:
        for crop in raw_crops:
            s_list = crop.get("staves", [])
            if s_list:
                grouped_staves.append(s_list)

    if not grouped_staves:
        return []

    d_line_work = float(det.get("d_line", 0.0))
    med_sh_work = float(det.get("med_staff_h", 0.0))
    if d_line_work > 0.5:
        est_sp = max(2.0, d_line_work * scale_y)
    elif med_sh_work > 2.0:
        est_sp = max(2.0, (med_sh_work / 4.0) * scale_y)
    else:
        est_sp = max(2.0, float(orig_h) / (16.0 * max(1, len(grouped_staves))))

    pad_px = max(0.0, float(pad_sp_mult)) * est_sp

    # Convert each system's core staff span to original pixel coords
    core_spans: List[Tuple[float, float]] = []
    for s_list in grouped_staves:
        y_top = min(float(s["y_top"]) for s in s_list) * scale_y
        y_bot = max(float(s["y_bot"]) for s in s_list) * scale_y
        core_spans.append((y_top, y_bot))
    core_spans.sort(key=lambda ab: ab[0])

    return _pad_and_clamp_spans(
        rgb, core_spans, est_sp=est_sp, pad_px=pad_px, source="visual_topo"
    )


def _smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast 1D box smoothing with edge padding."""
    if radius <= 0 or arr.size <= 1:
        return arr.astype(np.float32, copy=False)
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.float32, copy=False), (radius, radius), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(padded, dtype=np.float64)])
    return ((cs[k:] - cs[:-k]) / float(k)).astype(np.float32)


def _pad_and_clamp_spans(
    rgb: Image.Image,
    core_spans: Sequence[Tuple[float, float]],
    *,
    est_sp: float,
    pad_px: float,
    source: str,
) -> List[Dict[str, Any]]:
    """Apply ``+pad_px`` vertical padding to core spans with gentle midpoint clamping."""
    _, h = rgb.size
    n = len(core_spans)
    bands: List[Dict[str, Any]] = []
    for i, (c0, c1) in enumerate(core_spans):
        y0 = c0 - pad_px
        y1 = c1 + pad_px

        if i > 0:
            prev_c1 = core_spans[i - 1][1]
            mid_prev = 0.5 * (prev_c1 + c0)
            # Allow gentle overlap up to half of pad_px, never intruding into prev core
            soft_top = max(prev_c1, mid_prev - 0.5 * pad_px)
            if c0 > prev_c1:
                y0 = max(y0, soft_top)
        if i + 1 < n:
            next_c0 = core_spans[i + 1][0]
            mid_next = 0.5 * (c1 + next_c0)
            soft_bot = min(next_c0, mid_next + 0.5 * pad_px)
            if next_c0 > c1:
                y1 = min(y1, soft_bot)

        bands.append(
            _make_band_record(
                rgb,
                int(round(y0)),
                int(round(y1)),
                est_sp=est_sp,
                source=source,
            )
        )
    return bands


def _bands_from_horiz_projection(
    rgb: Image.Image,
    pad_sp_mult: float,
) -> List[Dict[str, Any]]:
    """Purely visual horizontal ink projection fallback when 5-line detector yields 0 bands."""
    w, h = rgb.size
    if w < 2 or h < 2:
        return []

    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    # Trim 4% horizontal borders if wide enough
    mx = int(round(w * 0.04))
    inner = gray[:, mx : w - mx] if (w - 2 * mx) >= 8 else gray

    # Local vertical background subtraction handles warm/uneven lighting
    bg_rad = max(5, min(64, int(round(h * 0.05))))
    row_bg = _smooth_1d(np.percentile(inner, 85, axis=1).astype(np.float32), radius=bg_rad)
    dark = np.maximum(0.0, row_bg[:, None] - inner)
    prof = dark.mean(axis=1).astype(np.float32)

    smooth_rad = max(1, min(12, int(round(h * 0.004))))
    prof_sm = _smooth_1d(prof, radius=smooth_rad)
    peak = float(prof_sm.max())
    if peak < 1.5:
        return []

    bg_med = float(np.median(prof_sm))
    mad = float(np.median(np.abs(prof_sm - bg_med)))
    thr = max(bg_med + 2.5 * max(mad, 0.25), 0.14 * peak)
    active = prof_sm >= thr

    # Extract contiguous active Y runs
    runs: List[Tuple[int, int]] = []
    in_run = False
    start = 0
    for y in range(h):
        if active[y] and not in_run:
            start = y
            in_run = True
        elif not active[y] and in_run:
            runs.append((start, y))
            in_run = False
    if in_run:
        runs.append((start, h))

    # Drop tiny dust slivers
    min_h = max(3, int(round(h * 0.006)))
    runs = [(a, b) for a, b in runs if (b - a) >= min_h]
    if not runs:
        return []

    # Merge closely spaced runs that belong to the same staff (tiny inter-line gaps)
    heights = [b - a for a, b in runs]
    med_h = float(np.median(heights))
    merge_gap = max(2, int(round(min(med_h * 0.65, h * 0.015))))
    merged: List[Tuple[int, int]] = [runs[0]]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        if (a - pb) <= merge_gap:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))

    med_band_h = float(np.median([b - a for a, b in merged]))
    est_sp = max(2.0, med_band_h / 4.0)
    pad_px = max(0.0, float(pad_sp_mult)) * est_sp
    core_spans = [(float(a), float(b)) for a, b in merged]

    return _pad_and_clamp_spans(
        rgb, core_spans, est_sp=est_sp, pad_px=pad_px, source="horiz_proj"
    )


def extract_system_bands(
    img_pil: Image.Image,
    sys_y_centers: Optional[Sequence[float]] = None,
    pad_sp_mult: float = 2.5,
) -> List[Dict[str, Any]]:
    """Compute non-overlapping / gently-padded horizontal system crop bands.

    Resolution priority:
      1. ``sys_y_centers`` (predicted by ``SysYHead``, normalized ``[0, 1]`` or pixels).
      2. Purely visual staff-band detection via ``filter_pseudo_hw_topo`` /
         ``modelfree_slicer``.
      3. Horizontal ink projection fallback.
      4. Full-page single-band fallback (guarantees >= 1 valid RGB PIL crop for
         any non-degenerate image).

    Each returned band dict contains:
      - ``y0`` (int), ``y1`` (int), ``box`` ((y0, y1))
      - ``crop`` (:class:`PIL.Image.Image` in ``"RGB"`` mode)
      - ``est_sp`` (float, estimated staff space in pixels)
      - ``source`` (str)
    """
    rgb = img_pil.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return []

    if sys_y_centers is not None and len(sys_y_centers) > 0:
        bands = _bands_from_sys_y_centers(rgb, sys_y_centers, pad_sp_mult=pad_sp_mult)
        if bands:
            return bands

    bands = _bands_from_visual_topology(rgb, pad_sp_mult=pad_sp_mult)
    if bands:
        return bands

    bands = _bands_from_horiz_projection(rgb, pad_sp_mult=pad_sp_mult)
    if bands:
        return bands

    est_sp = max(2.0, float(h) / 40.0)
    return [_make_band_record(rgb, 0, h, est_sp=est_sp, source="full_page_fallback")]


# ---------------------------------------------------------------------------
# 3. Bekern Strip Stitching with Header Carry-Forward & <schema:full> Guard
# ---------------------------------------------------------------------------


def _is_schema_token(tok: str) -> bool:
    return tok.startswith("<schema:") and tok.endswith(">")


def _is_clef_token(tok: str) -> bool:
    return tok.startswith("clef-")


def _is_key_token(tok: str) -> bool:
    return tok.startswith("key") and len(tok) >= 5 and tok[3] in "+-"


def _is_time_token(tok: str) -> bool:
    return tok.startswith("time-")


def _is_header_token(tok: str) -> bool:
    return _is_clef_token(tok) or _is_key_token(tok) or _is_time_token(tok)


def stitch_strip_bekerns(strip_bekerns: Sequence[Sequence[str]]) -> List[str]:
    """Stitch per-system decoded bekern token streams with ``<sys>`` separators.

    Guarantees:
      - Strips ``<pad>``, ``<bos>``, ``<eos>`` from every strip.
      - Preserves ``<schema:full>`` (or any ``<schema:*>`` prefix) on system 0
        ONLY; strips it from all continuation systems.
      - Carries forward active ``clef-*``, ``key*``, and ``time-*`` headers
        cleanly whenever a continuation strip omits all or part of its leading
        header block.
      - Updates tracked active header state whenever a system explicitly states
        or changes its clef, key signature, or time signature.
    """
    stitched: List[str] = []
    active_header_seq: List[str] = []
    active_clefs: List[str] = []
    active_keys: List[str] = []
    active_times: List[str] = []
    sys_idx = 0

    for raw_strip in strip_bekerns:
        if not raw_strip:
            continue

        # Normalize: drop special control tokens
        toks = [str(t) for t in raw_strip if str(t) not in SPECIAL_DROP_TOKENS]
        # Trim leading/trailing stray <sys> tokens inside a single strip
        while toks and toks[0] == SYS_TOKEN:
            toks.pop(0)
        while toks and toks[-1] == SYS_TOKEN:
            toks.pop()
        if not toks:
            continue

        # Extract any <schema:*> tokens; keep ONLY on system 0
        schema_tok: Optional[str] = None
        body: List[str] = []
        for t in toks:
            if _is_schema_token(t):
                if sys_idx == 0 and schema_tok is None:
                    schema_tok = t
            else:
                body.append(t)

        if not body:
            continue

        # Identify leading header prefix of this strip
        hdr_end = 0
        while hdr_end < len(body) and _is_header_token(body[hdr_end]):
            hdr_end += 1
        lead_hdr = body[:hdr_end]
        rest = body[hdr_end:]

        has_clef = any(_is_clef_token(t) for t in lead_hdr)
        has_key = any(_is_key_token(t) for t in lead_hdr)
        has_time = any(_is_time_token(t) for t in lead_hdr)

        if sys_idx > 0:
            if hdr_end == 0 and active_header_seq:
                # Continuation strip omitted all headers: carry forward full active header
                final_hdr = list(active_header_seq)
            else:
                final_hdr = list(lead_hdr)
                if not has_clef and active_clefs:
                    # Clefs belong at the start of the header block
                    final_hdr = list(active_clefs) + final_hdr
                if not has_key and active_keys:
                    # Insert key after clefs (or before time if time is present)
                    insert_at = len(final_hdr)
                    for idx, t in enumerate(final_hdr):
                        if _is_time_token(t):
                            insert_at = idx
                            break
                    final_hdr = final_hdr[:insert_at] + list(active_keys) + final_hdr[insert_at:]
                if not has_time and active_times:
                    final_hdr = final_hdr + list(active_times)
        else:
            final_hdr = list(lead_hdr)

        # Update active header state from this system
        if final_hdr:
            active_header_seq = list(final_hdr)
            new_clefs = [t for t in final_hdr if _is_clef_token(t)]
            new_keys = [t for t in final_hdr if _is_key_token(t)]
            new_times = [t for t in final_hdr if _is_time_token(t)]
            if new_clefs:
                active_clefs = new_clefs
            if new_keys:
                active_keys = new_keys
            if new_times:
                active_times = new_times

        # Also track mid-system key/time changes for subsequent systems
        mid_keys = [t for t in rest if _is_key_token(t)]
        mid_times = [t for t in rest if _is_time_token(t)]
        if mid_keys:
            active_keys = [mid_keys[-1]]
        if mid_times:
            active_times = [mid_times[-1]]
        if mid_keys or mid_times:
            # Refresh active_header_seq so full carry-forward reflects mid-system changes
            rebuilt: List[str] = []
            rebuilt.extend(active_clefs)
            rebuilt.extend(active_keys)
            rebuilt.extend(active_times)
            if rebuilt:
                active_header_seq = rebuilt

        sys_tokens: List[str] = []
        if sys_idx == 0 and schema_tok is not None:
            sys_tokens.append(schema_tok)
        sys_tokens.extend(final_hdr)
        sys_tokens.extend(rest)

        if sys_idx > 0:
            stitched.append(SYS_TOKEN)
        stitched.extend(sys_tokens)
        sys_idx += 1

    return stitched


# ---------------------------------------------------------------------------
# 4. End-to-End Strip Fallback Orchestrator
# ---------------------------------------------------------------------------


def _coerce_strip_tokens(raw_out: Any) -> List[str]:
    """Normalize ``decode_strip_fn`` return value into ``List[str]``."""
    if raw_out is None:
        return []
    if isinstance(raw_out, str):
        return raw_out.split()
    if isinstance(raw_out, dict):
        if "toks" in raw_out and raw_out["toks"] is not None:
            return _coerce_strip_tokens(raw_out["toks"])
        if "tokens" in raw_out and raw_out["tokens"] is not None:
            return _coerce_strip_tokens(raw_out["tokens"])
        return []
    return [str(t) for t in raw_out]


def decode_with_strip_fallback(
    img_pil: Image.Image,
    decode_strip_fn: Callable[[Image.Image], Any],
    sys_y_centers: Optional[Sequence[float]] = None,
    *,
    pad_sp_mult: float = 2.5,
    hit_eos: Optional[bool] = None,
    emitted_sys: Optional[int] = None,
    sys_pred: Optional[float] = None,
    full_page_toks: Optional[Sequence[str]] = None,
    force: bool = False,
    min_bands: Optional[int] = None,
) -> Dict[str, Any]:
    """Run confidence-gated coarse-to-fine system-strip fallback decoding.

    If ``hit_eos`` is provided (and ``force=False``), checks
    :func:`should_trigger_strip_fallback` first; when the gate does not fire,
    returns ``used_strip_fallback=False`` and passes ``full_page_toks``
    through untouched without invoking ``decode_strip_fn``.

    Returns a telemetry dict with keys:
      - ``used_strip_fallback`` (bool)
      - ``n_bands`` (int)
      - ``band_boxes`` (List[Tuple[int, int]])
      - ``band_sources`` (List[str])
      - ``stitched_toks`` (List[str])
      - ``per_band_toks`` (List[List[str]])
      - ``trigger_reason`` (str)
    """
    if not force and hit_eos is not None:
        triggered = should_trigger_strip_fallback(
            hit_eos=hit_eos,
            emitted_sys=emitted_sys,
            sys_pred=sys_pred,
            toks=full_page_toks,
        )
        if not triggered:
            return {
                "used_strip_fallback": False,
                "n_bands": 0,
                "band_boxes": [],
                "band_sources": [],
                "stitched_toks": list(full_page_toks) if full_page_toks is not None else [],
                "per_band_toks": [],
                "trigger_reason": "skipped_full_page_ok",
            }
        trigger_reason = (
            "not_hit_eos"
            if not hit_eos
            else f"under_emitted_sys({emitted_sys}_vs_pred_{sys_pred})"
        )
    else:
        trigger_reason = "forced" if force else "direct_call"

    bands = extract_system_bands(
        img_pil,
        sys_y_centers=sys_y_centers,
        pad_sp_mult=pad_sp_mult,
    )
    band_boxes: List[Tuple[int, int]] = [b["box"] for b in bands]
    band_sources: List[str] = [b["source"] for b in bands]

    # Guard against visual under-segmentation (e.g. archival/photo page collapsing to 1-2 giant bands)
    if not force and full_page_toks is not None:
        if min_bands is not None:
            req_bands = max(1, int(min_bands))
        elif sys_pred is not None and math.isfinite(float(sys_pred)) and float(sys_pred) > 0.0:
            sp_i = int(round(float(sys_pred)))
            req_bands = max(3, sp_i - 1) if sp_i >= 3 else max(2, sp_i)
        else:
            req_bands = 3
        if len(bands) < req_bands:
            return {
                "used_strip_fallback": False,
                "n_bands": len(bands),
                "band_boxes": band_boxes,
                "band_sources": band_sources,
                "stitched_toks": list(full_page_toks),
                "per_band_toks": [],
                "trigger_reason": f"under_segmented_bands({len(bands)}_lt_{req_bands})",
            }

    per_band_toks: List[List[str]] = []
    for b in bands:
        raw_out = decode_strip_fn(b["crop"])
        per_band_toks.append(_coerce_strip_tokens(raw_out))

    stitched_toks = stitch_strip_bekerns(per_band_toks)
    if not stitched_toks and full_page_toks:
        return {
            "used_strip_fallback": False,
            "n_bands": len(bands),
            "band_boxes": band_boxes,
            "band_sources": band_sources,
            "stitched_toks": list(full_page_toks),
            "per_band_toks": per_band_toks,
            "trigger_reason": "empty_strip_decode_reverted",
        }

    return {
        "used_strip_fallback": True,
        "n_bands": len(bands),
        "band_boxes": band_boxes,
        "band_sources": band_sources,
        "stitched_toks": stitched_toks,
        "per_band_toks": per_band_toks,
        "trigger_reason": trigger_reason,
    }
