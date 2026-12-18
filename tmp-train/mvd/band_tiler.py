#!/usr/bin/env python3
"""Arch-V3-2: Global Thumbnail + Overlapping Native-DPI Band Tiler & Seam-Stitcher.

Implements zero-downscale arbitrary-size score tiling for ``iter27+`` / ``EXP-V3-02``:

  1. ``make_global_thumbnail(img, max_dim=512)``:
     Anti-aliased (``BOX``) aspect-preserving low-resolution thumbnail providing
     global page layout, part-list, and system-grouping context.

  2. ``plan_overlapping_bands(img_h, sp_px, staff_centers_y=None, staves_per_band=5,
     overlap_staves=1.5, max_band_h=1280)``:
     Plans soft overlapping horizontal bands ``(y0, y1, band_idx, is_last)``
     with generous ``>= 1``-staff overlap margins so slurs, dynamics, lyrics,
     and staves are never severed by hard crops. Automatically preserves
     single-pass full-page decoding whenever ``img_h <= max_band_h`` (e.g.,
     standard ``<= 6``-staff pages) or on empty / negative-control pages.

  3. ``stitch_band_bekern_streams(band_streams)``:
     Deduplicates overlapping boundary systems/measures across consecutive bands
     via token- and measure-level LCS similarity, while preserving Page-1
     ``<schema:full>`` and ``<score_meta>...</score_meta>`` headers cleanly.
"""

from __future__ import annotations

import math
from typing import List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

__all__ = [
    "BandSpec",
    "SystemRegion",
    "TwoModeBandSpec",
    "BandPlan",
    "make_global_thumbnail",
    "crop_band_image",
    "plan_overlapping_bands",
    "stitch_band_bekern_streams",
    "detect_left_edge_barline_continuity",
    "partition_systems_by_gutter",
    "plan_two_mode_bands",
    "slice_gt_for_band",
    "slice_prev_state_for_band",
    "stitch_mode_a_bands",
    "stitch_mode_b_bands",
]

SPECIAL_DROP_TOKENS = frozenset({"<pad>", "<bos>", "<eos>"})
SYS_TOKEN = "<sys>"
SCHEMA_PREFIX = "<schema:"
SCORE_META_OPEN = "<score_meta>"
SCORE_META_CLOSE = "</score_meta>"


class BandSpec(NamedTuple):
    """Horizontal band specification ``(y0, y1, band_idx, is_last)`` in pixel coordinates."""

    y0: int
    y1: int
    band_idx: int
    is_last: bool


# ---------------------------------------------------------------------------
# 1. Global Layout Thumbnail & Band Cropping
# ---------------------------------------------------------------------------


def make_global_thumbnail(
    img: Union[Image.Image, np.ndarray],
    max_dim: int = 512,
) -> Image.Image:
    """Create an aspect-preserving anti-aliased low-res global layout thumbnail.

    Uses ``Image.Resampling.BOX`` when downscaling (matching ``staff_unet2d.resize_page_image``)
    so thin 1-2 px staff lines do not alias or wash out. Never upscales images
    whose longest side is already ``<= max_dim``.

    Args:
        img: Input page image as ``PIL.Image.Image`` or ``np.ndarray`` (``H×W`` or ``H×W×C``).
        max_dim: Maximum output width or height in pixels (default ``512``).

    Returns:
        ``PIL.Image.Image`` thumbnail with ``max(width, height) <= max_dim``.
    """
    max_d = int(max_dim)
    if max_d < 1:
        raise ValueError(f"max_dim must be >= 1, got {max_dim}")

    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 and float(np.max(arr)) <= 1.0:
                arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
    elif isinstance(img, Image.Image):
        pil_img = img
    else:
        raise TypeError(f"Expected PIL.Image.Image or np.ndarray, got {type(img).__name__}")

    orig_w, orig_h = pil_img.size
    if orig_w <= 0 or orig_h <= 0:
        return pil_img.copy()

    longest = max(orig_w, orig_h)
    if longest <= max_d:
        return pil_img.copy()

    scale = float(max_d) / float(longest)
    new_w = max(1, min(max_d, int(round(orig_w * scale))))
    new_h = max(1, min(max_d, int(round(orig_h * scale))))
    return pil_img.resize((new_w, new_h), Image.Resampling.BOX)


def crop_band_image(img: Image.Image, band: Union[BandSpec, Tuple[int, int, int, bool]]) -> Image.Image:
    """Crop a horizontal band ``(y0, y1, ...)`` at native full width from ``img``."""
    w, h = img.size
    y0 = max(0, min(h, int(band[0])))
    y1 = max(y0, min(h, int(band[1])))
    return img.crop((0, y0, w, y1))


# ---------------------------------------------------------------------------
# 2. Soft Overlapping Native-DPI Band Planner
# ---------------------------------------------------------------------------


def plan_overlapping_bands(
    img_h: int,
    sp_px: float,
    staff_centers_y: Optional[Sequence[float]] = None,
    staves_per_band: int = 5,
    overlap_staves: float = 1.5,
    max_band_h: int = 1280,
) -> List[BandSpec]:
    """Plan soft overlapping horizontal bands ``(y0, y1, band_idx, is_last)``.

    Design guarantees:
      - Returns ``[]`` for degenerate ``img_h <= 0``.
      - Preserves 1-pass full-page mode (``[BandSpec(0, img_h, 0, True)]``)
        whenever ``img_h <= max_band_h`` (e.g., standard ``<= 6``-staff pages)
        OR when ``staff_centers_y`` is explicitly empty (blank / negative-control page).
      - Enforces a generous ``>= 1.0``-staff overlap margin between consecutive
        bands (``eff_overlap = max(1.0, overlap_staves)``) and generous outer
        vertical padding around boundary staves so slurs, ledger lines, lyrics,
        and staves are never severed by tight hard-crops.
      - Every band satisfies ``0 <= y0 < y1 <= img_h`` and ``y1 - y0 <= max_band_h``;
        Band 0 starts at ``y0 == 0`` and the last band ends at ``y1 == img_h``.

    Args:
        img_h: Native-DPI page image height in pixels.
        sp_px: Estimated interline staff-space height in pixels.
        staff_centers_y: Optional vertical center coordinates (in ``[0, img_h)``)
            of detected staves on the page. Pass ``None`` for geometric tiling
            or ``[]`` for a confirmed empty / non-music page.
        staves_per_band: Target number of staves per band (default ``5``).
        overlap_staves: Overlap between consecutive bands in staff units
            (clamped to ``>= 1.0``; default ``1.5``).
        max_band_h: Maximum height of a single band in pixels (default ``1280``).

    Returns:
        Ordered list of ``BandSpec(y0, y1, band_idx, is_last)`` 4-tuples.
    """
    h = int(img_h)
    if h <= 0:
        return []

    cap_h = max(1, int(max_band_h))
    if h <= cap_h:
        return [BandSpec(0, h, 0, True)]

    sp = max(1.0, float(sp_px))
    target_staves = max(1, int(staves_per_band))
    eff_overlap = max(1.0, float(overlap_staves))

    # Explicit empty staff list -> blank / negative-control page: single full-page pass.
    if staff_centers_y is not None:
        centers = sorted(float(y) for y in staff_centers_y if 0.0 <= float(y) < float(h))
        if len(centers) == 0:
            return [BandSpec(0, h, 0, True)]
        return _plan_staff_guided_bands(
            img_h=h,
            sp_px=sp,
            centers=centers,
            staves_per_band=target_staves,
            overlap_staves=eff_overlap,
            max_band_h=cap_h,
        )

    return _plan_geometric_bands(
        img_h=h,
        sp_px=sp,
        staves_per_band=target_staves,
        overlap_staves=eff_overlap,
        max_band_h=cap_h,
    )


def _plan_geometric_bands(
    img_h: int,
    sp_px: float,
    staves_per_band: int,
    overlap_staves: float,
    max_band_h: int,
) -> List[BandSpec]:
    """Uniform soft-overlapping horizontal tiling when staff centers are unavailable."""
    # Typical staff height is 4*sp + ~6*sp inter-staff whitespace = ~10*sp pitch.
    staff_pitch_px = max(10.0 * sp_px, 4.0 * sp_px)
    overlap_px = max(int(round(overlap_staves * staff_pitch_px)), int(round(4.0 * sp_px)))
    desired_band_h = int(round((staves_per_band + overlap_staves) * staff_pitch_px))
    band_h = min(max_band_h, max(desired_band_h, int(round(3.0 * staff_pitch_px)), 1))
    band_h = min(band_h, img_h)

    # Guarantee strictly positive forward stride while keeping generous overlap.
    overlap_px = min(overlap_px, max(1, band_h // 2))
    stride = max(1, band_h - overlap_px)

    raw_ranges: List[Tuple[int, int]] = []
    y0 = 0
    while True:
        y1 = y0 + band_h
        if y1 >= img_h:
            final_y0 = max(0, img_h - band_h)
            if raw_ranges and final_y0 <= raw_ranges[-1][0]:
                # Avoid duplicate starting y0; extend/clamp cleanly from last y0 if within cap
                final_y0 = min(raw_ranges[-1][1] - overlap_px, img_h - 1)
                final_y0 = max(raw_ranges[-1][0] + 1, final_y0)
                if img_h - final_y0 > max_band_h:
                    final_y0 = img_h - max_band_h
            raw_ranges.append((int(final_y0), int(img_h)))
            break
        raw_ranges.append((int(y0), int(y1)))
        y0 += stride

    n = len(raw_ranges)
    return [BandSpec(a, b, idx, idx == n - 1) for idx, (a, b) in enumerate(raw_ranges)]


def _plan_staff_guided_bands(
    img_h: int,
    sp_px: float,
    centers: List[float],
    staves_per_band: int,
    overlap_staves: float,
    max_band_h: int,
) -> List[BandSpec]:
    """Staff-aware soft-overlapping tiling that never cuts through staves or slurs."""
    if len(centers) >= 2:
        diffs = [centers[i + 1] - centers[i] for i in range(len(centers) - 1) if centers[i + 1] > centers[i]]
        staff_pitch_px = max(4.0 * sp_px, float(np.median(diffs))) if diffs else max(10.0 * sp_px, 40.0)
    else:
        staff_pitch_px = max(10.0 * sp_px, 40.0)

    # Generous vertical padding above top staff & below bottom staff of each band
    # so tall slurs, dynamics, lyrics, and ledger lines remain completely intact.
    margin_px = max(int(round(0.75 * staff_pitch_px)), int(round(5.0 * sp_px)))
    margin_px = min(margin_px, max(1, max_band_h // 4))

    min_overlap_px = max(int(round(overlap_staves * staff_pitch_px)), int(round(4.0 * sp_px)))
    min_overlap_px = min(min_overlap_px, max(1, max_band_h // 2))

    # Overlap by at least ceil(overlap_staves) full staves (minimum 1 full staff)
    overlap_count = max(1, int(math.ceil(overlap_staves)))
    if staves_per_band >= 2:
        overlap_count = min(overlap_count, staves_per_band - 1)
    else:
        overlap_count = 0

    raw_ranges: List[Tuple[int, int]] = []
    n_staves = len(centers)
    start_idx = 0

    while start_idx < n_staves:
        if not raw_ranges:
            y0 = 0
        else:
            y0 = max(0, int(math.floor(centers[start_idx] - margin_px)))
            prev_y1 = raw_ranges[-1][1]
            # Guarantee at least min_overlap_px vertical overlap with previous band
            if prev_y1 - y0 < min_overlap_px:
                y0 = max(0, prev_y1 - min_overlap_px)

        # Greedily pack up to `staves_per_band` staves into `max_band_h`
        max_end = min(n_staves - 1, start_idx + staves_per_band - 1)
        end_idx = start_idx
        for cand in range(start_idx, max_end + 1):
            cand_y1 = min(img_h, int(math.ceil(centers[cand] + margin_px)))
            if cand_y1 - y0 <= max_band_h:
                end_idx = cand
            else:
                break

        y1 = min(img_h, int(math.ceil(centers[end_idx] + margin_px)))
        if y1 - y0 > max_band_h:
            # Single staff + top header exceeded max_band_h: center around start_idx or clamp
            if not raw_ranges:
                y1 = min(img_h, y0 + max_band_h)
            else:
                y0 = max(0, y1 - max_band_h)
        if y1 <= y0:
            y1 = min(img_h, y0 + max_band_h)

        # If this band covers the final staff, extend to img_h when within max_band_h
        if end_idx == n_staves - 1:
            if img_h - y0 <= max_band_h:
                y1 = img_h
            else:
                # Try shifting y0 down slightly if it keeps overlap & covers start_idx
                shifted_y0 = img_h - max_band_h
                prev_ok = (not raw_ranges) or (raw_ranges[-1][1] - shifted_y0 >= min_overlap_px)
                staff_ok = shifted_y0 <= int(math.floor(centers[start_idx] - margin_px))
                if prev_ok and staff_ok:
                    y0 = shifted_y0
                    y1 = img_h

        raw_ranges.append((int(y0), int(y1)))

        if end_idx >= n_staves - 1:
            break

        # Step forward while preserving `overlap_count` shared staves
        if overlap_count > 0:
            next_start = max(start_idx + 1, end_idx - overlap_count + 1)
        else:
            next_start = end_idx + 1
        start_idx = next_start

    # Ensure the very bottom of the page is covered even with large empty footers
    while raw_ranges and raw_ranges[-1][1] < img_h:
        prev_y1 = raw_ranges[-1][1]
        tail_y0 = max(0, prev_y1 - min_overlap_px)
        tail_y1 = min(img_h, tail_y0 + max_band_h)
        if tail_y1 >= img_h:
            tail_y0 = max(0, img_h - max_band_h)
            tail_y1 = img_h
        if tail_y0 <= raw_ranges[-1][0] and tail_y1 <= raw_ranges[-1][1]:
            break
        raw_ranges.append((int(tail_y0), int(tail_y1)))

    n = len(raw_ranges)
    return [BandSpec(a, b, idx, idx == n - 1) for idx, (a, b) in enumerate(raw_ranges)]


# ---------------------------------------------------------------------------
# 3. Seam-Stitching & Overlapping System/Measure Deduplication
# ---------------------------------------------------------------------------


def _is_schema_token(tok: str) -> bool:
    return tok.startswith(SCHEMA_PREFIX) and tok.endswith(">")


def _is_barline_token(tok: str) -> bool:
    return tok == "bar" or tok.startswith("bar-") or tok.startswith("=")


def _clean_band_tokens(raw: Union[str, Sequence[str]]) -> List[str]:
    """Normalize a band stream to tokens, stopping at ``<eos>`` and dropping control tokens."""
    if isinstance(raw, str):
        toks_in = raw.strip().split()
    else:
        toks_in = [str(t) for t in raw]

    out: List[str] = []
    for tok in toks_in:
        if tok == "<eos>":
            break
        if tok in SPECIAL_DROP_TOKENS or not tok:
            continue
        out.append(tok)
    return out


def _extract_header_and_systems(
    toks: List[str],
) -> Tuple[List[str], List[List[str]]]:
    """Split a cleaned band token stream into ``(header_tokens, list_of_systems)``.

    Header tokens consist of an optional leading ``<schema:*>`` token and an
    optional leading ``<score_meta> ... </score_meta>`` block. Any stray
    duplicate ``<schema:*>`` or ``<score_meta>...</score_meta>`` blocks inside
    the body are stripped so they never corrupt continuation systems.
    """
    idx = 0
    n = len(toks)
    header: List[str] = []

    if idx < n and _is_schema_token(toks[idx]):
        header.append(toks[idx])
        idx += 1

    if idx < n and toks[idx] == SCORE_META_OPEN:
        try:
            end_meta = toks.index(SCORE_META_CLOSE, idx + 1)
            header.extend(toks[idx : end_meta + 1])
            idx = end_meta + 1
        except ValueError:
            # Unclosed <score_meta>: keep until first <sys> or end
            try:
                first_sys = toks.index(SYS_TOKEN, idx + 1)
                header.extend(toks[idx:first_sys])
                idx = first_sys
            except ValueError:
                header.extend(toks[idx:])
                idx = n

    # Split remaining body into non-empty systems on <sys>
    systems: List[List[str]] = []
    cur: List[str] = []
    i = idx
    while i < n:
        tok = toks[i]
        if tok == SYS_TOKEN:
            if cur:
                systems.append(cur)
                cur = []
            i += 1
            continue
        if _is_schema_token(tok):
            i += 1
            continue
        if tok == SCORE_META_OPEN:
            try:
                end_meta = toks.index(SCORE_META_CLOSE, i + 1)
                i = end_meta + 1
                continue
            except ValueError:
                i += 1
                continue
        cur.append(tok)
        i += 1
    if cur:
        systems.append(cur)

    return header, systems


def _split_measures(sys_toks: Sequence[str]) -> List[List[str]]:
    """Split a system token list into measure chunks delimited by barline tokens."""
    measures: List[List[str]] = []
    cur: List[str] = []
    for tok in sys_toks:
        if _is_barline_token(tok):
            if cur:
                measures.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        measures.append(cur)
    return measures


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Exact O(min(len(a), len(b))) space LCS length between two token sequences."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    # Guard against quadratic blowup on pathological ultra-long streams
    if len(a) * len(b) > 250_000:
        return _approx_multiset_overlap(a, b)

    prev = [0] * (len(b) + 1)
    curr = [0] * (len(b) + 1)
    for x in a:
        for j, y in enumerate(b, start=1):
            if x == y:
                curr[j] = prev[j - 1] + 1
            else:
                left = curr[j - 1]
                up = prev[j]
                curr[j] = left if left >= up else up
        prev, curr = curr, prev
    return prev[-1]


def _approx_multiset_overlap(a: Sequence[str], b: Sequence[str]) -> int:
    """Fast O(N) fallback token overlap for very long sequences."""
    counts: dict[str, int] = {}
    for tok in a:
        counts[tok] = counts.get(tok, 0) + 1
    matched = 0
    for tok in b:
        c = counts.get(tok, 0)
        if c > 0:
            matched += 1
            counts[tok] = c - 1
    return matched


def _token_lcs_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    """Dice-normalized LCS similarity in ``[0.0, 1.0]``."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    lcs = _lcs_length(a, b)
    return (2.0 * float(lcs)) / float(len(a) + len(b))


def _measure_lcs_similarity(sys_a: Sequence[str], sys_b: Sequence[str]) -> float:
    """Measure-aligned LCS similarity between two systems in ``[0.0, 1.0]``."""
    ma = _split_measures(sys_a)
    mb = _split_measures(sys_b)
    if not ma or not mb:
        return _token_lcs_similarity(sys_a, sys_b)

    na, nb = len(ma), len(mb)
    # DP aligning measures maximizing total pairwise token LCS similarity
    dp = [[0.0] * (nb + 1) for _ in range(na + 1)]
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            pair_sim = _token_lcs_similarity(ma[i - 1], mb[j - 1])
            best = dp[i - 1][j - 1] + pair_sim
            if dp[i - 1][j] > best:
                best = dp[i - 1][j]
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
            dp[i][j] = best

    return (2.0 * dp[na][nb]) / float(na + nb)


def _system_similarity(sys_a: Sequence[str], sys_b: Sequence[str]) -> float:
    """Combined token-LCS + measure-LCS similarity between two decoded systems."""
    tok_sim = _token_lcs_similarity(sys_a, sys_b)
    meas_sim = _measure_lcs_similarity(sys_a, sys_b)
    return max(tok_sim, 0.5 * (tok_sim + meas_sim))


def _partial_subsequence_match(short_sys: Sequence[str], long_sys: Sequence[str]) -> float:
    """Containment ratio ``LCS(short, long) / len(short)`` for clipped boundary systems."""
    if not short_sys or not long_sys:
        return 0.0
    if len(short_sys) > len(long_sys):
        short_sys, long_sys = long_sys, short_sys
    if len(short_sys) < 4:
        return 0.0
    return float(_lcs_length(short_sys, long_sys)) / float(len(short_sys))


def _find_system_overlap(
    accum_systems: List[List[str]],
    next_systems: List[List[str]],
    min_similarity: float,
    max_overlap_systems: int,
) -> int:
    """Find largest overlapping suffix/prefix count ``k`` between consecutive bands."""
    max_k = min(int(max_overlap_systems), len(accum_systems), len(next_systems))
    best_k = 0
    best_score = -1.0

    for k in range(max_k, 0, -1):
        sims: List[float] = []
        for j in range(k):
            sa = accum_systems[-k + j]
            sb = next_systems[j]
            sim = _system_similarity(sa, sb)
            # Allow clipped single-system boundary overlap if one is a strong subsequence
            if sim < min_similarity and k == 1:
                contain = _partial_subsequence_match(sa, sb)
                if contain >= max(0.85, min_similarity):
                    sim = contain
            sims.append(sim)

        mean_sim = sum(sims) / float(k)
        min_pair = min(sims)
        if mean_sim >= min_similarity and min_pair >= (min_similarity * 0.75):
            # Prefer larger k when clearly matching; break ties by mean similarity
            if k > best_k or (k == best_k and mean_sim > best_score):
                best_k = k
                best_score = mean_sim
                break

    return best_k


def stitch_band_bekern_streams(
    band_streams: Sequence[Union[str, Sequence[str]]],
    *,
    min_similarity: float = 0.65,
    max_overlap_systems: int = 4,
) -> Union[str, List[str]]:
    """Stitch overlapping band bekern streams into one deduplicated page stream.

    Features:
      - Preserves Page-1 ``<schema:full>`` (or any ``<schema:*>``) and
        ``<score_meta>...</score_meta>`` headers from the first non-empty band,
        stripping duplicate headers from continuation bands.
      - Deduplicates overlapping boundary systems between adjacent bands using
        token-level and measure-aligned LCS similarity.
      - For ``k >= 2`` overlapping systems, performs a midpoint handoff so the
        upper half comes from the upper band's interior and the lower half comes
        from the lower band's interior (avoiding cropped edge artifacts).
      - For ``k == 1`` overlapping system, keeps the more complete (longer)
        decoded version (breaking ties in favor of the earlier band).
      - Accepts either a sequence of space-delimited strings (returning ``str``)
        or a sequence of token lists (returning ``List[str]``).
      - Cleanly handles empty / negative-control streams.

    Args:
        band_streams: Sequence of per-band decoded bekern strings or token lists.
        min_similarity: Minimum LCS/measure similarity in ``[0, 1]`` to declare
            an overlapping boundary system duplicate (default ``0.65``).
        max_overlap_systems: Maximum number of overlapping systems checked at
            each seam (default ``4``).

    Returns:
        Deduplicated stitched stream as ``str`` (if inputs were ``str``) or
        ``List[str]`` (if inputs were token sequences).
    """
    if not band_streams:
        return []

    return_as_str = all(isinstance(b, str) for b in band_streams)

    preserved_header: List[str] = []
    accum_systems: List[List[str]] = []
    saw_first_nonempty = False

    for raw_band in band_streams:
        cleaned = _clean_band_tokens(raw_band)
        if not cleaned:
            continue

        header, systems = _extract_header_and_systems(cleaned)
        if not saw_first_nonempty:
            preserved_header = header
            saw_first_nonempty = True

        if not systems:
            continue

        if not accum_systems:
            accum_systems.extend(systems)
            continue

        k = _find_system_overlap(
            accum_systems,
            systems,
            min_similarity=float(min_similarity),
            max_overlap_systems=int(max_overlap_systems),
        )

        if k <= 0:
            accum_systems.extend(systems)
        elif k == 1:
            # Keep the more complete (longer) version of the shared boundary system
            if len(systems[0]) > len(accum_systems[-1]):
                accum_systems[-1] = systems[0]
            accum_systems.extend(systems[1:])
        else:
            # Midpoint handoff: keep upper band's interior systems, switch to lower band's
            # interior systems for the second half of the overlap region.
            keep_from_prev = k // 2
            drop_from_prev = k - keep_from_prev
            if drop_from_prev > 0:
                del accum_systems[-drop_from_prev:]
            accum_systems.extend(systems[keep_from_prev:])

    if not preserved_header and not accum_systems:
        return "" if return_as_str else []

    out_tokens: List[str] = list(preserved_header)
    for idx, sys_toks in enumerate(accum_systems):
        if idx > 0:
            out_tokens.append(SYS_TOKEN)
        out_tokens.extend(sys_toks)

    return " ".join(out_tokens) if return_as_str else out_tokens


# ---------------------------------------------------------------------------
# 4. Task 6 (Spec §5.1.3): Gutter-Partitioned Two-Mode Planner, Vertical GT
#    Slicer, Page-2+ <prev_state> Slicer, Mode-A DP Zipper & Mode-B Stitcher
# ---------------------------------------------------------------------------

_DUR_BEATS: dict[str, float] = {
    "breve": 8.0,
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
    "64th": 0.0625,
    "128th": 0.03125,
}
_BEATS_TO_DUR: List[Tuple[float, str]] = sorted(
    [(v, k) for k, v in _DUR_BEATS.items()], key=lambda x: -x[0]
)
_STEPS = frozenset({"C", "D", "E", "F", "G", "A", "B"})
_CLOSING_BARLINES = frozenset({"bar", "bar-double", "bar-light-heavy", "bar-repeat-right"})
_L3_SPAN_OPENS = frozenset({"<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>"})
_TEXT_SPAN_CLOSE = "</text_span>"
_GROUP_ARGS = frozenset({"brace", "bracket", "barline"})
_TAIL_EXACT = frozenset(
    {
        "dot",
        "a-2", "a-1", "a0", "a1", "a2",
        "q#", "qb", "3q#", "3qb", "acc-caut", "acc-paren",
        "slur-start", "slur-stop",
        "slur-1-open", "slur-1-close", "slur-2-open", "slur-2-close",
        "slur-3-open", "slur-3-close", "slur-4-open", "slur-4-close",
        "stacc", "accent", "tenuto", "fermata",
        "marcato", "mordent-up", "mordent-lo", "turn", "turn-inv",
        "tremolo-1", "tremolo-2", "tremolo-3", "tremolo-2n",
        "arp-up", "arp-down", "arp-non",
        "trill-line-open", "trill-line-close", "gliss-open", "gliss-close",
        "breath", "caesura", "harmonics", "cue",
        "tie-start", "tie-stop",
        "stem-up", "stem-down",
        "beam-start", "beam-cont", "beam-end", "beam-hook-l", "beam-hook-r",
        "nh-x", "nh-diamond", "nh-slash", "nh-triangle", "nh-circle-x", "nh-square",
        "str", "fret", "bend", "hopo",
    }
)


class SystemRegion(NamedTuple):
    """A gutter-partitioned system region on a page."""

    sys_idx: int
    staff_start: int
    staff_end: int
    y0: int
    y1: int
    mode: str  # "mode_a" (tall > max_band_h) or "mode_b" (<= max_band_h)


class TwoModeBandSpec(NamedTuple):
    """Planned Two-Mode band specification for Gear-2 decoding & GT slicing."""

    band_idx: int
    y0: int
    y1: int
    mode: str  # "single", "mode_a", or "mode_b"
    sys_indices: Tuple[int, ...]
    staff_start: int
    staff_end: int
    is_last: bool
    y0_norm: float
    y1_norm: float


class BandPlan(NamedTuple):
    """Complete pre-band gutter partition + Two-Mode band plan for a page."""

    systems: List[SystemRegion]
    bands: List[TwoModeBandSpec]
    img_h: int
    img_w: int
    sp_px: float


def _is_oct_tok(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] == "-":
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _is_signed_int_tok(tok: str) -> bool:
    if not tok:
        return False
    if tok[0] in ("-", "+"):
        return len(tok) > 1 and tok[1:].isdigit()
    return tok.isdigit()


def _is_note_tail_tok(tok: str) -> bool:
    return (
        tok in _TAIL_EXACT
        or tok.startswith("art-")
        or tok.startswith("xstaff-")
        or tok.startswith("fing-")
        or tok.startswith("str-")
        or tok.startswith("fret-")
    )


def _parse_time_beats(tok: str) -> Optional[float]:
    if not tok.startswith("time-"):
        return None
    body = tok[5:]
    if body in ("C", "C-cut", "cut"):
        return 4.0
    parts = body.replace("/", "-").split("-")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        num, den = int(parts[0]), int(parts[1])
        if num > 0 and den > 0:
            return float(num) * (4.0 / float(den))
    return None


def detect_left_edge_barline_continuity(
    gray_img: np.ndarray,
    staff_centers: Sequence[float],
    sp_px: float,
) -> List[Optional[bool]]:
    """Detect whether continuous left-edge barline/bracket ink bridges each inter-staff gap."""
    centers = sorted(float(y) for y in staff_centers)
    if len(centers) < 2:
        return []
    arr = np.asarray(gray_img)
    if arr.ndim == 3:
        arr = arr.mean(axis=2)
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return [None] * (len(centers) - 1)

    p90 = float(np.percentile(arr, 90)) if arr.size > 0 else 255.0
    dark_thr = min(180.0, 0.72 * p90)
    x0 = max(0, int(round(0.02 * w)))
    x1 = min(w, max(x0 + 3, int(round(0.22 * w))))
    sp = max(1.0, float(sp_px))

    out: List[Optional[bool]] = []
    for i in range(len(centers) - 1):
        y_top = max(0, min(h - 1, int(round(centers[i] + 2.0 * sp))))
        y_bot = max(y_top + 1, min(h, int(round(centers[i + 1] - 2.0 * sp))))
        gap_h = y_bot - y_top
        if gap_h <= 2:
            out.append(True)
            continue
        strip = arr[y_top:y_bot, x0:x1] < dark_thr
        # Check 3-px sliding vertical window for a continuous left-edge barline/bracket
        max_cov = 0.0
        sw = strip.shape[1]
        for col in range(0, max(1, sw - 2)):
            any_dark = strip[:, col : min(sw, col + 3)].any(axis=1)
            cov = float(any_dark.mean())
            if cov > max_cov:
                max_cov = cov
        if max_cov >= 0.75:
            out.append(True)
        elif max_cov <= 0.25:
            out.append(False)
        else:
            out.append(None)
    return out


def partition_systems_by_gutter(
    img_h: int,
    staff_centers: Sequence[float],
    sp_px: float,
    *,
    left_barline_ink: Optional[Sequence[Optional[bool]]] = None,
    gray_img: Optional[np.ndarray] = None,
    max_band_h: int = 1280,
) -> List[SystemRegion]:
    """Partition detected 5-line comb staff centers into systems ``S_1 .. S_R``.

    Splits any candidate inter-staff gutter whenever continuous left-edge
    multi-staff barline/bracket ink is absent across ``ws_gap > 2.5 * sp_px``,
    using ``pitch > 1.65 * median_intra_sys_staff_pitch`` as the fallback
    tie-breaker when left-edge ink continuity is ambiguous.
    """
    h = int(img_h)
    sp = max(1.0, float(sp_px))
    centers = sorted(float(y) for y in staff_centers if 0.0 <= float(y) < float(h))
    n = len(centers)
    if n == 0 or h <= 0:
        return []

    if left_barline_ink is None and gray_img is not None:
        left_barline_ink = detect_left_edge_barline_continuity(gray_img, centers, sp)

    pitches = [centers[i + 1] - centers[i] for i in range(n - 1)]
    if pitches:
        sorted_p = sorted(pitches)
        half = max(1, (len(sorted_p) + 1) // 2)
        median_intra_pitch = float(np.median(sorted_p[:half]))
    else:
        median_intra_pitch = max(10.0 * sp, 40.0)

    split_after: List[int] = []
    for i in range(n - 1):
        pitch = pitches[i]
        ws_gap = pitch - 4.0 * sp
        ink = (
            left_barline_ink[i]
            if left_barline_ink is not None and i < len(left_barline_ink)
            else None
        )
        if ink is False and ws_gap > 2.5 * sp:
            split_after.append(i)
        elif ink is True:
            continue
        else:
            # Ambiguous ink continuity -> fallback tie-breaker
            if pitch > 1.65 * median_intra_pitch and ws_gap > 2.5 * sp:
                split_after.append(i)

    # Build staff index intervals [s_start, s_end)
    intervals: List[Tuple[int, int]] = []
    cur_start = 0
    for idx in split_after:
        intervals.append((cur_start, idx + 1))
        cur_start = idx + 1
    intervals.append((cur_start, n))

    # Compute gutter-clipped [y0, y1] for each system
    default_pad = max(int(round(5.0 * sp)), int(round(0.5 * median_intra_pitch)))
    regions: List[SystemRegion] = []
    n_sys = len(intervals)
    for r, (sa, sb) in enumerate(intervals):
        if r == 0:
            y0 = 0 if centers[sa] <= 2.5 * default_pad else max(0, int(math.floor(centers[sa] - default_pad)))
        else:
            prev_bot = centers[intervals[r - 1][1] - 1]
            curr_top = centers[sa]
            y0 = max(0, int(round(0.5 * (prev_bot + curr_top))))
        if r == n_sys - 1:
            y1 = h if (h - centers[sb - 1]) <= 2.5 * default_pad else min(h, int(math.ceil(centers[sb - 1] + default_pad)))
        else:
            curr_bot = centers[sb - 1]
            next_top = centers[intervals[r + 1][0]]
            y1 = min(h, int(round(0.5 * (curr_bot + next_top))))
        y0 = max(0, min(y0, int(math.floor(centers[sa] - 2.0 * sp))))
        y1 = min(h, max(y1, int(math.ceil(centers[sb - 1] + 2.0 * sp))))
        if y1 <= y0:
            y1 = min(h, max(y0 + 1, int(math.ceil(centers[sb - 1] + default_pad))))
        mode = "mode_a" if (y1 - y0) > int(max_band_h) else "mode_b"
        regions.append(SystemRegion(r, sa, sb, int(y0), int(y1), mode))
    return regions


def plan_two_mode_bands(
    image_meta: Union[dict, Image.Image, np.ndarray],
    staff_centers: Sequence[float],
    sp_px: float,
    *,
    max_band_h: int = 1280,
    staves_per_band: int = 8,
    overlap_staves: int = 1,
    est_sp_px: Optional[float] = None,
    est_staves: Optional[int] = None,
) -> BandPlan:
    """Plan gutter-partitioned Two-Mode bands (Mode-A tall systems, Mode-B whole systems).

    Triggers Gear-2 band tiling whenever ``img_h > max_band_h``, OR when
    ``est_sp_px is not None and est_sp_px < 10.0`` (small staff-space dense pages
    such as Mozart T4 quartets), OR when ``est_staves is not None and est_staves >= 10``
    (dense multi-stave orchestral pages such as 26-stave scores under ``max_band_h``).
    Leaving ``est_sp_px=None`` and ``est_staves=None`` preserves legacy behavior.
    """
    left_ink: Optional[Sequence[Optional[bool]]] = None
    gray_img: Optional[np.ndarray] = None
    if isinstance(image_meta, dict):
        img_h = int(image_meta.get("height", image_meta.get("img_h", 0)))
        img_w = int(image_meta.get("width", image_meta.get("img_w", 0)))
        left_ink = image_meta.get("left_barline_ink", image_meta.get("leftBarlineInk"))
        gray_img = image_meta.get("gray_img")
    elif isinstance(image_meta, Image.Image):
        img_w, img_h = image_meta.size
        gray_img = np.asarray(image_meta.convert("L"))
    elif isinstance(image_meta, np.ndarray):
        img_h, img_w = int(image_meta.shape[0]), int(image_meta.shape[1])
        gray_img = image_meta
    else:
        raise TypeError(f"Unsupported image_meta type: {type(image_meta).__name__}")

    sp = max(1.0, float(sp_px))
    cap_h = max(1, int(max_band_h))
    centers = sorted(float(y) for y in staff_centers if 0.0 <= float(y) < float(img_h))

    if img_h <= 0:
        return BandPlan([], [], img_h, img_w, sp)

    systems = partition_systems_by_gutter(
        img_h,
        centers,
        sp,
        left_barline_ink=left_ink,
        gray_img=gray_img,
        max_band_h=cap_h,
    )

    force_gear2 = (est_sp_px is not None and float(est_sp_px) < 10.0) or (
        est_staves is not None and int(est_staves) >= 10
    )

    if (img_h <= cap_h and not force_gear2) or not systems:
        sys_ids = tuple(s.sys_idx for s in systems)
        s_start = systems[0].staff_start if systems else 0
        s_end = systems[-1].staff_end if systems else 0
        band = TwoModeBandSpec(
            band_idx=0,
            y0=0,
            y1=img_h,
            mode="single",
            sys_indices=sys_ids,
            staff_start=s_start,
            staff_end=s_end,
            is_last=True,
            y0_norm=0.0,
            y1_norm=1.0,
        )
        return BandPlan(systems, [band], img_h, img_w, sp)

    raw_bands: List[Tuple[int, int, str, Tuple[int, ...], int, int]] = []
    ov_st = max(1, int(overlap_staves))
    max_st = max(2, int(staves_per_band))
    pad_px = max(int(round(4.5 * sp)), 24)

    # When Gear-2 is forced on a dense short page (img_h <= cap_h), promote any
    # dense system with > staves_per_band staves to Mode-A so it tiles internally.
    if force_gear2:
        systems = [
            s._replace(mode="mode_a") if (s.mode == "mode_b" and (s.staff_end - s.staff_start) > max_st) else s
            for s in systems
        ]

    # When Gear-2 is forced on a multi-system page with img_h <= cap_h, cap Mode-B
    # band height so consecutive whole systems split into >= 2 overlapping bands.
    mode_b_cap_h = min(cap_h, max(1, int(round(img_h * 0.70)))) if (force_gear2 and img_h <= cap_h) else cap_h

    idx = 0
    n_sys = len(systems)
    while idx < n_sys:
        s = systems[idx]
        if s.mode == "mode_a":
            # Tile tall system internally, clipped strictly to [s.y0, s.y1]
            st_a = s.staff_start
            while st_a < s.staff_end:
                y0 = s.y0 if st_a == s.staff_start else max(s.y0, int(math.floor(centers[st_a] - pad_px)))
                max_end_idx = min(s.staff_end - 1, st_a + max_st - 1)
                end_idx = st_a
                for cand in range(st_a, max_end_idx + 1):
                    cand_y1 = s.y1 if cand == s.staff_end - 1 else min(s.y1, int(math.ceil(centers[cand] + pad_px)))
                    if cand_y1 - y0 <= cap_h:
                        end_idx = cand
                    else:
                        break
                y1 = s.y1 if end_idx == s.staff_end - 1 else min(s.y1, int(math.ceil(centers[end_idx] + pad_px)))
                if y1 - y0 > cap_h:
                    y1 = min(s.y1, y0 + cap_h)
                raw_bands.append((int(y0), int(y1), "mode_a", (s.sys_idx,), st_a, end_idx + 1))
                if end_idx >= s.staff_end - 1:
                    break
                eff_ov = min(ov_st, max(1, (end_idx - st_a)))
                st_a = max(st_a + 1, end_idx - eff_ov + 1)
            idx += 1
        else:
            # Collect contiguous run of mode_b whole systems
            run_end = idx
            while run_end < n_sys and systems[run_end].mode == "mode_b":
                run_end += 1
            run = systems[idx:run_end]
            r_pos = 0
            while r_pos < len(run):
                y0 = run[r_pos].y0
                end_r = r_pos
                for cand in range(r_pos, len(run)):
                    cand_h = run[cand].y1 - y0
                    cand_staves = run[cand].staff_end - run[r_pos].staff_start
                    if cand == r_pos or (
                        cand_h <= mode_b_cap_h and (not force_gear2 or cand_staves <= max_st)
                    ):
                        end_r = cand
                    else:
                        break
                y1 = run[end_r].y1
                sys_ids = tuple(run[k].sys_idx for k in range(r_pos, end_r + 1))
                raw_bands.append(
                    (int(y0), int(y1), "mode_b", sys_ids, run[r_pos].staff_start, run[end_r].staff_end)
                )
                if end_r >= len(run) - 1:
                    break
                # >= 1 system overlap when band holds >= 2 systems
                r_pos = max(r_pos + 1, end_r) if end_r > r_pos else end_r + 1
            idx = run_end

    n_b = len(raw_bands)
    bands = [
        TwoModeBandSpec(
            band_idx=b_i,
            y0=y0,
            y1=y1,
            mode=mode,
            sys_indices=s_ids,
            staff_start=sa,
            staff_end=sb,
            is_last=(b_i == n_b - 1),
            y0_norm=float(y0) / float(img_h),
            y1_norm=float(y1) / float(img_h),
        )
        for b_i, (y0, y1, mode, s_ids, sa, sb) in enumerate(raw_bands)
    ]
    return BandPlan(systems, bands, img_h, img_w, sp)


# ---------------------------------------------------------------------------
# Internal Token / Header / Notehead Parsers for Slicer & Mode-A Zipper
# ---------------------------------------------------------------------------


def _split_stream_wrappers(toks: List[str]) -> Tuple[List[str], List[str]]:
    """Return `(leading_wrappers, body)` preserving `<schema:*>` and `<score_meta>...</score_meta>`."""
    i = 0
    n = len(toks)
    hdr: List[str] = []
    while i < n:
        t = toks[i]
        if _is_schema_token(t):
            hdr.append(t)
            i += 1
        elif t == SCORE_META_OPEN:
            try:
                end_m = toks.index(SCORE_META_CLOSE, i + 1)
                hdr.extend(toks[i : end_m + 1])
                i = end_m + 1
            except ValueError:
                hdr.extend(toks[i:])
                i = n
        else:
            break
    return hdr, toks[i:]


def _split_system_header_and_body(
    sys_toks: List[str],
) -> Tuple[List[List[str]], List[str], List[List[str]]]:
    """Split a single system into `(per_staff_header_blocks, music_body, layer3_spans)`."""
    # First isolate Layer-3 spans (keeping <part_name>...</text_span> in headers)
    music: List[str] = []
    l3_spans: List[List[str]] = []
    i = 0
    n = len(sys_toks)
    while i < n:
        t = sys_toks[i]
        if t in _L3_SPAN_OPENS:
            sp = [t]
            i += 1
            while i < n:
                sp.append(sys_toks[i])
                if sys_toks[i] == _TEXT_SPAN_CLOSE:
                    i += 1
                    break
                i += 1
            l3_spans.append(sp)
        else:
            music.append(t)
            i += 1

    # Partition leading header tokens into per-staff blocks
    m_n = len(music)
    j = 0
    blocks: List[List[str]] = []
    cur: List[str] = []
    cur_has_core = False

    def flush_cur() -> None:
        nonlocal cur, cur_has_core
        if cur:
            blocks.append(cur)
            cur = []
            cur_has_core = False

    while j < m_n:
        t = music[j]
        if t == "<group>":
            if cur_has_core:
                flush_cur()
            cur.append(t)
            j += 1
            if j < m_n and music[j] in _GROUP_ARGS:
                cur.append(music[j])
                j += 1
            continue
        if t == "<part>":
            if cur_has_core:
                flush_cur()
            cur.append(t)
            j += 1
            continue
        if t == "<part_name>":
            if cur_has_core:
                flush_cur()
            cur.append(t)
            j += 1
            while j < m_n:
                cur.append(music[j])
                if music[j] == _TEXT_SPAN_CLOSE:
                    j += 1
                    break
                j += 1
            continue
        if t == "<staff-def>":
            if cur_has_core:
                flush_cur()
            cur.append(t)
            j += 1
            if j < m_n and music[j].startswith("lines-"):
                cur.append(music[j])
                j += 1
            continue
        if t.startswith("clef-"):
            if cur_has_core and any(x.startswith("clef-") for x in cur):
                flush_cur()
            cur.append(t)
            cur_has_core = True
            j += 1
            continue
        if t.startswith("key") or t.startswith("time-"):
            cur.append(t)
            cur_has_core = True
            j += 1
            continue
        if t == "<transpose>" and j + 2 < m_n and _is_signed_int_tok(music[j + 1]) and _is_signed_int_tok(music[j + 2]):
            cur.extend(music[j : j + 3])
            cur_has_core = True
            j += 3
            continue
        break

    if cur:
        blocks.append(cur)

    return blocks, music[j:], l3_spans


def _split_body_into_measures(body: List[str]) -> List[Tuple[List[List[str]], Optional[str]]]:
    """Split a system music body into `[(staff_segments, closing_barline), ...]`."""
    measures: List[Tuple[List[List[str]], Optional[str]]] = []
    cur_m: List[str] = []

    def push_m(toks: List[str], barline: Optional[str]) -> None:
        staves: List[List[str]] = []
        sc: List[str] = []
        for x in toks:
            if x == "<staff>":
                staves.append(sc)
                sc = []
            else:
                sc.append(x)
        staves.append(sc)
        measures.append((staves, barline))

    for t in body:
        if t in _CLOSING_BARLINES:
            push_m(cur_m, t)
            cur_m = []
        else:
            cur_m.append(t)
    if cur_m:
        push_m(cur_m, None)
    return measures


def _extract_time_tokens_from_headers(blocks: List[List[str]]) -> List[str]:
    """Return active `time-*` (1 or 2 tokens for alternating meter) from header blocks."""
    for blk in blocks:
        times = [t for t in blk if t.startswith("time-")]
        if times:
            if len(times) >= 2 and times[1] != times[0]:
                return [times[0], times[1]]
            return [times[0]]
    return []


def _scan_noteheads_in_staff(
    seg_toks: List[str],
    barlen: float = 4.0,
) -> List[dict]:
    """Scan noteheads in a single staff segment, returning onset, duration, and token span."""
    notes: List[dict] = []
    n = len(seg_toks)
    i = 0
    cursor = 0.0
    last_onset = 0.0
    cur_voice = 1
    voice_cursors: dict[int, float] = {1: 0.0}

    while i < n:
        tok = seg_toks[i]
        if tok.startswith("voice-") and tok[6:].isdigit():
            cur_voice = int(tok[6:])
            cursor = voice_cursors.get(cur_voice, 0.0)
            i += 1
            continue
        if tok == "<transpose>" and i + 2 < n:
            i += 3
            continue
        if tok == "<multirest>" and i + 1 < n:
            i += 2
            continue
        if tok == "bar-rest":
            cursor = barlen
            voice_cursors[cur_voice] = cursor
            i += 1
            continue
        if tok == "rest" and i + 1 < n and seg_toks[i + 1] in _DUR_BEATS:
            base = _DUR_BEATS[seg_toks[i + 1]]
            i += 2
            dots = 0
            while i < n and _is_note_tail_tok(seg_toks[i]):
                if seg_toks[i] == "dot":
                    dots += 1
                i += 1
            dur = base * (2.0 - (0.5 ** dots))
            cursor += dur
            voice_cursors[cur_voice] = cursor
            continue

        start_pos = i
        j = i
        is_grace = False
        is_chord = False
        if j < n and seg_toks[j] in ("grace", "grace-slash"):
            is_grace = True
            j += 1
        if j < n and seg_toks[j] in ("chord", "<chord>"):
            is_chord = True
            j += 1
        if j < n and seg_toks[j] == "unpitched":
            j += 1
        if j + 2 < n and seg_toks[j] in _DUR_BEATS and seg_toks[j + 1] in _STEPS and _is_oct_tok(seg_toks[j + 2]):
            dur_tok = seg_toks[j]
            base = _DUR_BEATS[dur_tok]
            step = seg_toks[j + 1]
            oct_s = seg_toks[j + 2]
            j += 3
            dots = 0
            tail: List[str] = []
            while j < n and _is_note_tail_tok(seg_toks[j]):
                if seg_toks[j] == "dot":
                    dots += 1
                tail.append(seg_toks[j])
                j += 1
            dur = 0.0 if is_grace else base * (2.0 - (0.5 ** dots))
            onset = last_onset if is_chord else cursor
            notes.append(
                {
                    "start_tok": start_pos,
                    "end_tok": j,
                    "onset": onset,
                    "dur": dur,
                    "dur_tok": dur_tok,
                    "step": step,
                    "oct": oct_s,
                    "tail": tail,
                    "is_grace": is_grace,
                    "is_chord": is_chord,
                    "voice": cur_voice,
                }
            )
            if not is_chord and not is_grace:
                last_onset = onset
                cursor += dur
                voice_cursors[cur_voice] = cursor
            i = j
            continue
        i += 1
    return notes


def slice_gt_for_band(
    full_bekern: Union[str, Sequence[str]],
    band_spec: TwoModeBandSpec,
) -> str:
    """Slice a full-page `<schema:full>` bekern stream vertically or temporally for `band_spec`.

    For Mode-A `[staff_start .. staff_end)`:
      - Injects active score `time-*` into `Band_m`'s opening header when
        `sys_idx > 0` or `staff_start > 0`.
      - Emits `<part> <staff-def>` if `staff_start` bisects a multi-staff
        `<group> brace <part>`.
      - Remaps Layer-3 `@i_global -> @i_band` strictly for notes owned by
        `[staff_start .. staff_end)`.
    """
    toks = _clean_band_tokens(full_bekern)
    if not toks:
        return ""
    wrappers, body = _split_stream_wrappers(toks)
    # Split body into systems
    systems: List[List[str]] = []
    cur: List[str] = []
    for t in body:
        if t == SYS_TOKEN:
            systems.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        systems.append(cur)

    # Track active score time-* across systems
    active_times: List[str] = []
    sys_active_times: List[List[str]] = []
    for s_toks in systems:
        hdr_blocks, _, _ = _split_system_header_and_body(s_toks)
        found_t = _extract_time_tokens_from_headers(hdr_blocks)
        if found_t:
            active_times = found_t
        sys_active_times.append(list(active_times))

    schema_hdr = [t for t in wrappers if _is_schema_token(t)]
    out_prefix = list(wrappers) if band_spec.band_idx == 0 else (schema_hdr or ["<schema:full>"])

    if band_spec.mode in ("single", "mode_b"):
        selected = [s_i for s_i in band_spec.sys_indices if 0 <= s_i < len(systems)]
        if not selected:
            return " ".join(out_prefix)
        out = list(out_prefix)
        for pos, s_i in enumerate(selected):
            if pos > 0:
                out.append(SYS_TOKEN)
            s_toks = list(systems[s_i])
            if pos == 0 and s_i > 0 and sys_active_times[s_i]:
                hdr_blocks, s_body, s_l3 = _split_system_header_and_body(s_toks)
                if hdr_blocks and not any(t.startswith("time-") for t in hdr_blocks[0]):
                    hdr_blocks[0] = list(hdr_blocks[0]) + list(sys_active_times[s_i])
                    s_toks = [x for blk in hdr_blocks for x in blk] + s_body + [x for sp in s_l3 for x in sp]
            out.extend(s_toks)
        return " ".join(out)

    # Mode-A vertical slice of system r for [staff_start, staff_end)
    r = band_spec.sys_indices[0] if band_spec.sys_indices else 0
    if r < 0 or r >= len(systems):
        return " ".join(out_prefix)

    hdr_blocks, sys_body, l3_spans = _split_system_header_and_body(systems[r])
    n_st = len(hdr_blocks)
    sa = max(0, min(n_st, int(band_spec.staff_start)))
    sb = max(sa, min(n_st, int(band_spec.staff_end)))

    # Detect if `sa` bisects a multi-staff `<group> brace <part>`
    bisects_brace = False
    if sa > 0 and sa < n_st:
        blk_sa = hdr_blocks[sa]
        if "<part>" not in blk_sa and "<staff-def>" in blk_sa:
            # Walk backward to find owning `<part>` and check if it had `<group> brace`
            for prev_i in range(sa - 1, -1, -1):
                pblk = hdr_blocks[prev_i]
                if "<part>" in pblk:
                    if "<group>" in pblk and "brace" in pblk:
                        bisects_brace = True
                    break

    sliced_hdrs: List[List[str]] = [list(hdr_blocks[k]) for k in range(sa, sb)]
    if sliced_hdrs:
        if bisects_brace and "<part>" not in sliced_hdrs[0]:
            # Emit `<part> <staff-def>` cleanly
            sd_pos = sliced_hdrs[0].index("<staff-def>")
            sliced_hdrs[0].insert(sd_pos, "<part>")
        if (r > 0 or sa > 0) and sys_active_times[r]:
            if not any(t.startswith("time-") for t in sliced_hdrs[0]):
                sliced_hdrs[0].extend(sys_active_times[r])

    measures = _split_body_into_measures(sys_body)
    global_to_band_nidx: dict[int, int] = {}
    g_nidx = 0
    b_nidx = 0
    out_body: List[str] = []
    for staves, barline in measures:
        for st_i, seg in enumerate(staves):
            notes = _scan_noteheads_in_staff(seg)
            if sa <= st_i < sb:
                if st_i > sa:
                    out_body.append("<staff>")
                out_body.extend(seg)
                for _ in notes:
                    global_to_band_nidx[g_nidx] = b_nidx
                    g_nidx += 1
                    b_nidx += 1
            else:
                g_nidx += len(notes)
        if barline is not None:
            out_body.append(barline)

    # Filter & remap Layer-3 spans
    out_l3: List[str] = []
    for sp in l3_spans:
        tag = sp[0]
        if tag == "<sys_lyr>":
            remapped_sp = _filter_and_remap_sys_lyr_span(sp, global_to_band_nidx)
            if remapped_sp:
                out_l3.extend(remapped_sp)
        else:
            anchors = [int(t[1:]) for t in sp if len(t) >= 2 and t[0] == "@" and t[1:].isdigit()]
            if not anchors:
                # Unanchored system-level mark (<tempo>/<reh>)
                if tag in ("<tempo>", "<reh>"):
                    out_l3.extend(sp)
            else:
                if any(a in global_to_band_nidx for a in anchors):
                    remapped = []
                    for t in sp:
                        if len(t) >= 2 and t[0] == "@" and t[1:].isdigit():
                            a = int(t[1:])
                            if a in global_to_band_nidx:
                                remapped.append(f"@{global_to_band_nidx[a]}")
                        else:
                            remapped.append(t)
                    out_l3.extend(remapped)

    out_tokens = list(out_prefix) + [t for blk in sliced_hdrs for t in blk] + out_body + out_l3
    return " ".join(out_tokens)


def _filter_and_remap_sys_lyr_span(
    span: List[str],
    anchor_map: dict[int, int],
) -> List[str]:
    """Keep only `<sys_lyr>` syllable items whose `@k` is in `anchor_map`, remapping `@k`."""
    if len(span) < 2 or span[0] != "<sys_lyr>":
        return []
    inner = span[1:-1] if span[-1] == _TEXT_SPAN_CLOSE else span[1:]
    verse_tok: Optional[str] = None
    idx = 0
    if idx < len(inner) and inner[idx].startswith("v=") and inner[idx][2:].isdigit():
        verse_tok = inner[idx]
        idx += 1

    # Parse (syllable_tokens, @anchor) items
    kept: List[str] = []
    cur_words: List[str] = []
    while idx < len(inner):
        t = inner[idx]
        if len(t) >= 2 and t[0] == "@" and t[1:].isdigit():
            a = int(t[1:])
            if a in anchor_map:
                kept.extend(cur_words)
                kept.append(f"@{anchor_map[a]}")
            cur_words = []
        else:
            cur_words.append(t)
        idx += 1

    if not kept:
        return []
    res = ["<sys_lyr>"]
    if verse_tok is not None:
        res.append(verse_tok)
    res.extend(kept)
    res.append(_TEXT_SPAN_CLOSE)
    return res


def slice_prev_state_for_band(
    prev_state: Union[str, Sequence[str]],
    staff_start: int,
    staff_end: int,
    active_time: Optional[Union[str, Sequence[str]]] = None,
) -> str:
    """Slice a Page-2+ `<staff>`-delimited `<prev_state>` down to `[staff_start .. staff_end)`.

    Broadcasts `active_time` into the sliced `<prev_state>` if missing so lower
    Mode-A/Mode-B bands always receive carried `time-*`/clef/key.
    """
    toks = prev_state.strip().split() if isinstance(prev_state, str) else [str(t) for t in prev_state]
    if not toks:
        return ""
    if toks and toks[0] == "<prev_state>":
        toks = toks[1:]
    if toks and toks[-1] == "</prev_state>":
        toks = toks[:-1]

    staves: List[List[str]] = []
    cur: List[str] = []
    for t in toks:
        if t == "<staff>":
            staves.append(cur)
            cur = []
        else:
            cur.append(t)
    staves.append(cur)

    # Extract fallback active_time from original prev_state if not explicitly provided
    time_toks: List[str] = []
    if active_time is not None:
        if isinstance(active_time, str):
            time_toks = [t for t in active_time.split() if t.startswith("time-")]
        else:
            time_toks = [str(t) for t in active_time if str(t).startswith("time-")]
    if not time_toks:
        for st in staves:
            found = [t for t in st if t.startswith("time-")]
            if found:
                time_toks = found[:2] if (len(found) >= 2 and found[1] != found[0]) else found[:1]
                break

    sa = max(0, min(len(staves), int(staff_start)))
    sb = max(sa, min(len(staves), int(staff_end)))
    sliced = [list(s) for s in staves[sa:sb]]
    if not sliced and staves:
        sliced = [list(staves[-1])]

    if sliced and time_toks and not any(t.startswith("time-") for t in sliced[0]):
        sliced[0].extend(time_toks)

    out = ["<prev_state>"]
    for i, st in enumerate(sliced):
        if i > 0:
            out.append("<staff>")
        out.extend(st)
    out.append("</prev_state>")
    return " ".join(out)


# ---------------------------------------------------------------------------
# Mode-A Intra-System Vertical <staff> Zipper
# ---------------------------------------------------------------------------


def _beats_to_duration_tokens(beats: float) -> Tuple[str, List[str]]:
    """Map a positive beat length to nearest `(dur_tok, dot_toks)`."""
    if beats <= 0.0:
        return "16th", []
    best_err = 1e9
    best_pair = ("quarter", [])
    for val, name in _BEATS_TO_DUR:
        for dots in (0, 1):
            d_val = val * (1.5 if dots == 1 else 1.0)
            err = abs(d_val - beats)
            if err < best_err - 1e-6:
                best_err = err
                best_pair = (name, ["dot"] if dots == 1 else [])
    return best_pair


def _split_staff_measure_at_beat(
    seg_toks: List[str],
    split_beat: float,
) -> Tuple[List[str], List[str], List[Tuple[int, int]]]:
    """Split a merged staff measure at `split_beat` into `(left_toks, right_toks, note_split_map)`.

    If a note crosses `split_beat`, splits it into `tie-start` (left) + `tie-stop` (right).
    Returns `note_split_map` with `(left_count, right_count)` info via per-original-note mapping:
    actually returns `left_note_orig_idxs` and `right_note_orig_idxs` where a synthetic `tie-stop`
    gets `-1` so `@i` remapping maps original `@k` to the tie-head while shifting subsequent
    noteheads by `+1`!
    """
    notes = _scan_noteheads_in_staff(seg_toks, barlen=split_beat * 2.0)
    if not notes:
        return list(seg_toks), ["bar-rest"], []

    left_toks: List[str] = []
    right_toks: List[str] = []
    # Map each emitted notehead in (left, right) to its original note index (or -1 for synthetic tie-stop)
    emitted_map: List[Tuple[int, int]] = []  # (side: 0=left/1=right, orig_note_idx_or_-1)

    n = len(seg_toks)
    note_by_start = {nd["start_tok"]: (idx, nd) for idx, nd in enumerate(notes)}
    i = 0
    cursor = 0.0
    while i < n:
        if i in note_by_start:
            orig_idx, nd = note_by_start[i]
            onset = nd["onset"]
            dur = nd["dur"]
            end_beat = onset + dur
            raw_toks = seg_toks[nd["start_tok"] : nd["end_tok"]]
            if end_beat <= split_beat + 1e-6:
                left_toks.extend(raw_toks)
                emitted_map.append((0, orig_idx))
            elif onset >= split_beat - 1e-6:
                right_toks.extend(raw_toks)
                emitted_map.append((1, orig_idx))
            else:
                # Note crosses split_beat -> tie-split!
                left_dur = split_beat - onset
                right_dur = end_beat - split_beat
                ld_tok, l_dots = _beats_to_duration_tokens(left_dur)
                rd_tok, r_dots = _beats_to_duration_tokens(right_dur)
                prefix: List[str] = []
                if nd["is_grace"]:
                    prefix.append("grace")
                if nd["is_chord"]:
                    prefix.append("<chord>")
                if "unpitched" in raw_toks[:3]:
                    prefix.append("unpitched")
                base_tail = [t for t in nd["tail"] if t not in ("dot", "tie-start", "tie-stop")]
                left_toks.extend(prefix + [ld_tok, nd["step"], nd["oct"]] + l_dots + base_tail + ["tie-start"])
                right_toks.extend(prefix + [rd_tok, nd["step"], nd["oct"]] + r_dots + base_tail + ["tie-stop"])
                emitted_map.append((0, orig_idx))
                emitted_map.append((1, -1))  # Synthetic tie-stop notehead increments global @i!
            cursor = max(cursor, end_beat)
            i = nd["end_tok"]
            continue

        tok = seg_toks[i]
        if tok == "rest" and i + 1 < n and seg_toks[i + 1] in _DUR_BEATS:
            base = _DUR_BEATS[seg_toks[i + 1]]
            j = i + 2
            dots = 0
            while j < n and _is_note_tail_tok(seg_toks[j]):
                if seg_toks[j] == "dot":
                    dots += 1
                j += 1
            dur = base * (2.0 - (0.5 ** dots))
            if cursor + dur <= split_beat + 1e-6:
                left_toks.extend(seg_toks[i:j])
            elif cursor >= split_beat - 1e-6:
                right_toks.extend(seg_toks[i:j])
            else:
                ld_tok, l_dots = _beats_to_duration_tokens(split_beat - cursor)
                rd_tok, r_dots = _beats_to_duration_tokens(cursor + dur - split_beat)
                left_toks.extend(["rest", ld_tok] + l_dots)
                right_toks.extend(["rest", rd_tok] + r_dots)
            cursor += dur
            i = j
            continue

        if cursor < split_beat - 1e-6:
            left_toks.append(tok)
        else:
            right_toks.append(tok)
        i += 1

    if not left_toks:
        left_toks = ["bar-rest"]
    if not right_toks:
        right_toks = ["bar-rest"]
    return left_toks, right_toks, emitted_map


def _normalize_measure_staves(
    staves_or_toks: Union[Sequence[str], Sequence[Sequence[str]]],
) -> List[List[str]]:
    """Normalize a measure descriptor into `List[List[str]]` across overlap staves."""
    if not staves_or_toks:
        return [[]]
    first = staves_or_toks[0]
    if isinstance(first, str):
        return [list(staves_or_toks)]  # type: ignore[arg-type]
    return [list(st) for st in staves_or_toks]  # type: ignore[arg-type]


def _estimate_bar_x_step(
    ref_measures: Sequence[Tuple[Any, Optional[float]]],
    cand_measures: Sequence[Tuple[Any, Optional[float]]],
    m: int,
    n: int,
) -> float:
    """Estimate typical normalized bar width for scaling `E[x]` distance."""
    diffs: List[float] = []
    for seq in (ref_measures, cand_measures):
        prev_ex: Optional[float] = None
        for _, ex in seq:
            if ex is not None:
                if prev_ex is not None and ex > prev_ex + 1e-4:
                    diffs.append(float(ex - prev_ex))
                prev_ex = float(ex)
    if diffs:
        diffs.sort()
        med = diffs[len(diffs) // 2]
        return min(0.25, max(0.06, med))
    return min(0.25, 1.0 / max(4.0, float(max(m, n, 1))))


def _align_measures_monotonic_dp(
    ref_measures: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]],
    cand_measures: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]],
) -> List[Tuple[List[int], List[int]]]:
    """Monotonic DP aligning `ref_measures` (0..M-1) and `cand_measures` (0..N-1).

    Supports `1 -> 1`, `1 -> 2` (2 ref bars matched to 1 merged cand bar), and
    `2 -> 1` alignments. Scores jointly across ALL overlap staves (upweighting
    staves with non-rest musical content) plus normalized `ca_xy_stats E[x]`
    barline distance (`0.5` weight when `ca_xy_stats` is present) so `bar-rest`-
    heavy brass/string staves cannot slide out of phase.
    Returns a list of `(ref_indices, cand_indices)` pairs covering `0..M-1` and `0..N-1`.
    """
    m = len(ref_measures)
    n = len(cand_measures)
    if m == 0 and n == 0:
        return []
    if m == 0:
        return [([], [j]) for j in range(n)]
    if n == 0:
        return [([i], []) for i in range(m)]

    x_step = _estimate_bar_x_step(ref_measures, cand_measures, m, n)
    if m == n:
        has_x_shift = False
        for i in range(m):
            rx = ref_measures[i][1]
            cx = cand_measures[i][1]
            if rx is not None and cx is not None and abs(rx - cx) > 0.5 * x_step:
                has_x_shift = True
                break
        if not has_x_shift:
            return [([i], [i]) for i in range(m)]

    ref_staves = [_normalize_measure_staves(item[0]) for item in ref_measures]
    cand_staves = [_normalize_measure_staves(item[0]) for item in cand_measures]
    n_ov = max(
        max((len(s) for s in ref_staves), default=1),
        max((len(s) for s in cand_staves), default=1),
        1,
    )

    def pair_components(r_idxs: List[int], c_idxs: List[int]) -> Tuple[float, float]:
        weighted_sim = 0.0
        total_w = 0.0
        for s in range(n_ov):
            r_toks = [t for ri in r_idxs for t in (ref_staves[ri][s] if s < len(ref_staves[ri]) else ())]
            c_toks = [t for ci in c_idxs for t in (cand_staves[ci][s] if s < len(cand_staves[ci]) else ())]
            sim_s = _token_lcs_similarity(r_toks, c_toks)
            has_non_rest = any(t != "bar-rest" for t in r_toks) or any(t != "bar-rest" for t in c_toks)
            w_s = 2.0 if has_non_rest else 1.0
            weighted_sim += w_s * sim_s
            total_w += w_s
        sim = (weighted_sim / total_w) if total_w > 0.0 else 0.0

        rx = ref_measures[r_idxs[-1]][1]
        cx = cand_measures[c_idxs[-1]][1]
        x_score = 0.0
        if rx is not None and cx is not None:
            x_score = 0.5 * max(-1.0, 1.0 - abs(rx - cx) / x_step)
        return sim, x_score

    neg_inf = -1e9
    dp = [[neg_inf] * (n + 1) for _ in range(m + 1)]
    back: List[List[Optional[Tuple[int, int]]]] = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    for i in range(m + 1):
        for j in range(n + 1):
            if dp[i][j] <= neg_inf / 2.0:
                continue
            # 1 -> 1
            if i + 1 <= m and j + 1 <= n:
                sim, x_sc = pair_components([i], [j])
                sc = dp[i][j] + sim + x_sc
                if sc > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = sc
                    back[i + 1][j + 1] = (i, j)
            # 2 ref -> 1 cand (cand merged two bars: 1 -> 2 split needed on cand)
            if i + 2 <= m and j + 1 <= n:
                sim, x_sc = pair_components([i, i + 1], [j])
                sim_l, _ = pair_components([i], [j])
                sim_r, _ = pair_components([i + 1], [j])
                mult = 1.05 if sim > max(sim_l, sim_r) + 1e-6 else 0.90
                sc = dp[i][j] + mult * sim + x_sc
                if sc > dp[i + 2][j + 1]:
                    dp[i + 2][j + 1] = sc
                    back[i + 2][j + 1] = (i, j)
            # 1 ref -> 2 cand
            if i + 1 <= m and j + 2 <= n:
                sim, x_sc = pair_components([i], [j, j + 1])
                sim_l, _ = pair_components([i], [j])
                sim_r, _ = pair_components([i], [j + 1])
                mult = 1.05 if sim > max(sim_l, sim_r) + 1e-6 else 0.90
                sc = dp[i][j] + mult * sim + x_sc
                if sc > dp[i + 1][j + 2]:
                    dp[i + 1][j + 2] = sc
                    back[i + 1][j + 2] = (i, j)
            # Skip penalties
            if i + 1 <= m:
                sc = dp[i][j] - 0.25
                if sc > dp[i + 1][j]:
                    dp[i + 1][j] = sc
                    back[i + 1][j] = (i, j)
            if j + 1 <= n:
                sc = dp[i][j] - 0.25
                if sc > dp[i][j + 1]:
                    dp[i][j + 1] = sc
                    back[i][j + 1] = (i, j)

    # Backtrack
    align: List[Tuple[List[int], List[int]]] = []
    ci, cj = m, n
    while ci > 0 or cj > 0:
        prev = back[ci][cj]
        if prev is None:
            break
        pi, pj = prev
        align.append((list(range(pi, ci)), list(range(pj, cj))))
        ci, cj = pi, pj
    align.reverse()
    return align


def _parse_l3_span_items(
    span: List[str],
    span_tok_start: int,
    ca_xy: Optional[Sequence[Sequence[float]]],
) -> List[dict]:
    """Parse a Layer-3 span into individual anchored or unanchored mark items."""
    if not span:
        return []
    tag = span[0]
    inner = span[1:-1] if span[-1] == _TEXT_SPAN_CLOSE else span[1:]
    items: List[dict] = []

    if tag == "<sys_lyr>":
        verse = "v=1"
        idx = 0
        if idx < len(inner) and inner[idx].startswith("v=") and inner[idx][2:].isdigit():
            verse = inner[idx]
            idx += 1
        words: List[str] = []
        while idx < len(inner):
            t = inner[idx]
            if len(t) >= 2 and t[0] == "@" and t[1:].isdigit():
                tok_pos = span_tok_start + 1 + idx
                ex = float(ca_xy[tok_pos][0]) if ca_xy is not None and tok_pos < len(ca_xy) else None
                items.append(
                    {
                        "tag": tag,
                        "verse": verse,
                        "words": list(words),
                        "anchor": int(t[1:]),
                        "e_x": ex,
                    }
                )
                words = []
            else:
                words.append(t)
            idx += 1
        return items

    # <tempo>, <reh>, <dir>, <harm>, <fb>: may contain `@k` before or after words
    cur_anchor: Optional[int] = None
    cur_words: List[str] = []
    cur_ex: Optional[float] = None
    for idx, t in enumerate(inner):
        tok_pos = span_tok_start + 1 + idx
        ex = float(ca_xy[tok_pos][0]) if ca_xy is not None and tok_pos < len(ca_xy) else None
        if len(t) >= 2 and t[0] == "@" and t[1:].isdigit():
            a_val = int(t[1:])
            if cur_words:
                # Anchor follows words (e.g., `<tempo> Largo @0 </text_span>`)
                items.append(
                    {
                        "tag": tag,
                        "verse": None,
                        "words": list(cur_words),
                        "anchor": a_val,
                        "e_x": cur_ex if cur_ex is not None else ex,
                    }
                )
                cur_words = []
                cur_anchor = None
                cur_ex = None
            else:
                cur_anchor = a_val
                if cur_ex is None:
                    cur_ex = ex
        else:
            cur_words.append(t)
            if cur_ex is None:
                cur_ex = ex
    if cur_words:
        items.append(
            {
                "tag": tag,
                "verse": None,
                "words": list(cur_words),
                "anchor": cur_anchor,
                "e_x": cur_ex,
            }
        )
    return items


def _band_consensus_weight(p: dict) -> float:
    """Quality/content vote weight for a parsed Mode-A band in cross-band consensus."""
    noteheads = p["noteheads"]
    measures = p["measures"]
    has_notes = len(noteheads) > 0
    non_rest_segs = sum(
        1 for staves, _ in measures for seg in staves if any(t != "bar-rest" for t in seg)
    )
    all_closed = bool(measures) and all(bl is not None for _, bl in measures)
    return (
        1.0
        + (1.0 if (has_notes or non_rest_segs > 0) else 0.0)
        + (0.15 if all_closed else 0.0)
    )


def _cluster_barline_ex(
    parsed: Sequence[dict],
    weights: Sequence[float],
) -> List[float]:
    """Cluster `ca_xy_stats` barline `E[x]` centroids across bands with cross-band support."""
    pts: List[Tuple[float, int, float]] = []
    bands_with_ex: set[int] = set()
    diffs: List[float] = []
    for b_idx, p in enumerate(parsed):
        prev_ex: Optional[float] = None
        for ex in p["bar_ex"]:
            if ex is not None:
                fex = float(ex)
                pts.append((fex, b_idx, float(weights[b_idx])))
                bands_with_ex.add(b_idx)
                if prev_ex is not None and fex > prev_ex + 1e-4:
                    diffs.append(fex - prev_ex)
                prev_ex = fex
    if len(bands_with_ex) < 2 or not pts:
        return []

    total_ex_w = sum(float(weights[b]) for b in bands_with_ex)
    if diffs:
        diffs.sort()
        x_step = min(0.25, max(0.06, diffs[len(diffs) // 2]))
    else:
        x_step = 0.20
    tol = max(0.035, min(0.08, 0.4 * x_step))

    pts.sort(key=lambda x: x[0])
    clusters: List[dict] = []
    for ex, b_idx, w in pts:
        if (
            clusters
            and (ex - clusters[-1]["exs"][0]) <= tol
            and b_idx not in clusters[-1]["bands"]
        ):
            clusters[-1]["exs"].append(ex)
            clusters[-1]["bands"].add(b_idx)
            clusters[-1]["w"] += w
        else:
            clusters.append({"exs": [ex], "bands": {b_idx}, "w": w})

    return [
        sum(c["exs"]) / float(len(c["exs"]))
        for c in clusters
        if c["w"] >= 0.45 * total_ex_w
    ]


def _bar_ex_error(bar_ex: Sequence[Optional[float]], cons_bar_ex: Sequence[Optional[float]]) -> float:
    errs = [
        abs(float(a) - float(b))
        for a, b in zip(bar_ex, cons_bar_ex)
        if a is not None and b is not None
    ]
    return (sum(errs) / float(len(errs))) if errs else 0.0


def _select_consensus_grid(
    parsed: Sequence[dict],
) -> Tuple[int, int, List[Optional[float]]]:
    """Compute cross-band consensus measure count `m_cons`, anchor band, and `E[x]` grid."""
    if len(parsed) == 1:
        return len(parsed[0]["measures"]), 0, list(parsed[0]["bar_ex"])

    weights = [_band_consensus_weight(p) for p in parsed]
    total_w = sum(weights)
    vote_w: dict[int, float] = {}
    non_rest_w: dict[int, float] = {}
    count_m: dict[int, int] = {}
    m_weight_pairs: List[Tuple[int, float]] = []

    for b_idx, p in enumerate(parsed):
        mv = len(p["measures"])
        w = weights[b_idx]
        vote_w[mv] = vote_w.get(mv, 0.0) + w
        non_rest_w[mv] = non_rest_w.get(mv, 0.0) + max(0.0, w - 1.0)
        count_m[mv] = count_m.get(mv, 0) + 1
        m_weight_pairs.append((mv, w))

    # Weighted median
    m_weight_pairs.sort(key=lambda x: x[0])
    cum_w = 0.0
    w_median = m_weight_pairs[0][0]
    for mv, w in m_weight_pairs:
        cum_w += w
        if cum_w > 0.5 * total_w + 1e-9:
            w_median = mv
            break

    cluster_exs = _cluster_barline_ex(parsed, weights)
    if cluster_exs:
        m_ex = len(cluster_exs)
        unclosed_w = sum(
            weights[b] for b, p in enumerate(parsed) if p["measures"] and p["measures"][-1][1] is None
        )
        m_ex_vote = (m_ex + 1) if unclosed_w > 0.5 * total_w else m_ex
        ex_bands_w = sum(
            weights[b] for b, p in enumerate(parsed) if any(x is not None for x in p["bar_ex"])
        )
        ex_nr_w = sum(
            max(0.0, weights[b] - 1.0)
            for b, p in enumerate(parsed)
            if any(x is not None for x in p["bar_ex"])
        )
        vote_w[m_ex_vote] = vote_w.get(m_ex_vote, 0.0) + 0.75 * ex_bands_w
        non_rest_w[m_ex_vote] = non_rest_w.get(m_ex_vote, 0.0) + 0.5 * ex_nr_w
        count_m.setdefault(m_ex_vote, 0)

    m_cons = max(
        vote_w.keys(),
        key=lambda mv: (
            round(vote_w[mv], 6),
            round(non_rest_w.get(mv, 0.0), 6),
            count_m.get(mv, 0),
            1 if mv == w_median else 0,
            mv,
        ),
    )

    cons_bar_ex: List[Optional[float]]
    if len(cluster_exs) == m_cons:
        cons_bar_ex = [float(x) for x in cluster_exs]
    elif len(cluster_exs) == m_cons - 1:
        cons_bar_ex = [float(x) for x in cluster_exs] + [None]
    else:
        cons_bar_ex = [None] * m_cons

    matching = [b for b, p in enumerate(parsed) if len(p["measures"]) == m_cons]
    if matching:
        anchor_b = max(
            matching,
            key=lambda b: (
                weights[b],
                -_bar_ex_error(parsed[b]["bar_ex"], cons_bar_ex),
                -b,
            ),
        )
        for mc in range(m_cons):
            if cons_bar_ex[mc] is None and mc < len(parsed[anchor_b]["bar_ex"]):
                cons_bar_ex[mc] = parsed[anchor_b]["bar_ex"][mc]
    else:
        anchor_b = max(range(len(parsed)), key=lambda b: (weights[b], len(parsed[b]["measures"]), -b))
        if len(cluster_exs) not in (m_cons, m_cons - 1):
            m_cons = len(parsed[anchor_b]["measures"])
            cons_bar_ex = list(parsed[anchor_b]["bar_ex"])

    return m_cons, anchor_b, cons_bar_ex


def _materialize_band_alignment(
    curr_p: dict,
    dp_align: Sequence[Tuple[List[int], List[int]]],
    m_cons: int,
    cons_barlen: float,
    cons_bar_ex: Sequence[Optional[float]],
) -> Tuple[
    List[dict[int, Tuple[List[str], List[int]]]],
    dict[int, int],
    List[Optional[float]],
    List[Optional[str]],
]:
    """Map all local staves, barline E[x], and closing barlines of `curr_p` onto `0..m_cons-1`."""
    n_st = len(curr_p["hdr_blocks"])
    curr_nh_map: dict[Tuple[int, int], List[int]] = {}
    for nh in curr_p["noteheads"]:
        curr_nh_map.setdefault((nh["measure_idx"], nh["band_staff_idx"]), []).append(nh["local_idx"])

    b_meas: List[dict[int, Tuple[List[str], List[int]]]] = [
        {s_loc: (["bar-rest"], []) for s_loc in range(n_st)} for _ in range(m_cons)
    ]
    b_m_map: dict[int, int] = {}
    b_bar_ex: List[Optional[float]] = [
        cons_bar_ex[mc] if mc < len(cons_bar_ex) else None for mc in range(m_cons)
    ]
    b_barlines: List[Optional[str]] = [None] * m_cons

    for r_idxs, c_idxs in dp_align:
        if len(r_idxs) == 1 and len(c_idxs) == 1:
            mc, mb = r_idxs[0], c_idxs[0]
            b_m_map[mb] = mc
            staves, bl = curr_p["measures"][mb]
            b_barlines[mc] = bl
            if curr_p["bar_ex"][mb] is not None:
                b_bar_ex[mc] = curr_p["bar_ex"][mb]
            for s_loc in range(n_st):
                seg = list(staves[s_loc]) if s_loc < len(staves) else ["bar-rest"]
                b_meas[mc][s_loc] = (seg, list(curr_nh_map.get((mb, s_loc), [])))
        elif len(r_idxs) == 2 and len(c_idxs) == 1:
            mc0, mc1 = r_idxs[0], r_idxs[1]
            mb = c_idxs[0]
            b_m_map[mb] = mc0
            staves, bl = curr_p["measures"][mb]
            b_barlines[mc0] = bl or "bar"
            b_barlines[mc1] = bl
            if curr_p["bar_ex"][mb] is not None:
                b_bar_ex[mc1] = curr_p["bar_ex"][mb]
            for s_loc in range(n_st):
                seg = list(staves[s_loc]) if s_loc < len(staves) else ["bar-rest"]
                orig_idxs = list(curr_nh_map.get((mb, s_loc), []))
                left_toks, right_toks, emitted_map = _split_staff_measure_at_beat(seg, cons_barlen)
                left_orig = [
                    orig_idxs[oid] if 0 <= oid < len(orig_idxs) else -1
                    for side, oid in emitted_map
                    if side == 0
                ]
                right_orig = [
                    orig_idxs[oid] if 0 <= oid < len(orig_idxs) else -1
                    for side, oid in emitted_map
                    if side == 1
                ]
                b_meas[mc0][s_loc] = (left_toks, left_orig)
                b_meas[mc1][s_loc] = (right_toks, right_orig)
        elif len(r_idxs) == 1 and len(c_idxs) >= 2:
            mc = r_idxs[0]
            for mb in c_idxs:
                b_m_map[mb] = mc
            last_mb = c_idxs[-1]
            b_barlines[mc] = curr_p["measures"][last_mb][1]
            if curr_p["bar_ex"][last_mb] is not None:
                b_bar_ex[mc] = curr_p["bar_ex"][last_mb]
            for s_loc in range(n_st):
                merged_toks: List[str] = []
                merged_orig: List[int] = []
                for mb in c_idxs:
                    staves = curr_p["measures"][mb][0]
                    if s_loc < len(staves):
                        merged_toks.extend(staves[s_loc])
                    merged_orig.extend(curr_nh_map.get((mb, s_loc), []))
                b_meas[mc][s_loc] = (merged_toks or ["bar-rest"], merged_orig)
        elif len(r_idxs) >= 1 and len(c_idxs) == 0:
            for mc in r_idxs:
                for s_loc in range(n_st):
                    b_meas[mc][s_loc] = (["bar-rest"], [])

    return b_meas, b_m_map, b_bar_ex, b_barlines


def _align_band_to_neighbor(
    curr_p: dict,
    ref_meas: Sequence[dict[int, Tuple[List[str], List[int]]]],
    ref_bar_ex: Sequence[Optional[float]],
    ref_ov_staves: Sequence[int],
    curr_ov_staves: Sequence[int],
    m_cons: int,
    cons_barlen: float,
    cons_bar_ex: Sequence[Optional[float]],
) -> Tuple[
    List[dict[int, Tuple[List[str], List[int]]]],
    dict[int, int],
    List[Optional[float]],
    List[Optional[str]],
]:
    """Align `curr_p` to an already-aligned neighbor across ALL shared overlap staves + `E[x]`."""
    ref_desc: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]] = []
    for m_c in range(m_cons):
        if ref_ov_staves:
            st_list = [ref_meas[m_c].get(s_loc, ([], []))[0] for s_loc in ref_ov_staves]
        else:
            st_list = [[]]
        ex_val = ref_bar_ex[m_c] if m_c < len(ref_bar_ex) and ref_bar_ex[m_c] is not None else (
            cons_bar_ex[m_c] if m_c < len(cons_bar_ex) else None
        )
        ref_desc.append((st_list, ex_val))

    cand_desc: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]] = []
    for m_b in range(len(curr_p["measures"])):
        staves = curr_p["measures"][m_b][0]
        if curr_ov_staves:
            st_list = [list(staves[s_loc]) if s_loc < len(staves) else [] for s_loc in curr_ov_staves]
        else:
            st_list = [[]]
        cand_desc.append((st_list, curr_p["bar_ex"][m_b]))

    dp_align = _align_measures_monotonic_dp(ref_desc, cand_desc)
    return _materialize_band_alignment(curr_p, dp_align, m_cons, cons_barlen, cons_bar_ex)


def stitch_mode_a_bands(
    bands: Sequence[dict],
    *,
    sys_start_measure: int = 0,
) -> str:
    """Mode-A Intra-System Vertical `<staff>` Zipper (Spec §5.1.3).

    Deduplicates `1-2` shared overlap staves, prunes Layer-3 `<sys_lyr>`/`<dir>`
    spans owned by discarded overlap staves BEFORE `@i_global` dedup, re-merges
    bisected braced `<staff-def>`s under one `<part>`, computes a cross-band
    consensus measure grid (breaking Band-0 bias via weighted votes, non-rest
    content tie-breaking, and `ca_xy_stats` barline `E[x]` clustering), aligns
    ALL bands `0..B-1` via joint multi-overlap-staff + `E[x]` monotonic DP
    (splitting `1 -> 2` merged bars at beat cursor `barlen(m_j)` with tie-split
    `@i` tracking), canonicalizes Measure-1 beat-0 x-zone `<tempo>`/`<reh>` into
    standalone unanchored blocks, and deduplicates `<tempo>`/`<reh>` by
    `(tag, text, resolved_measure_idx, round(onset_beat * 16))` and `<sys_lyr>`
    by `(verse, @i_global)`.
    """
    if not bands:
        return ""

    # 1. Parse each band
    parsed: List[dict] = []
    for b_idx, b in enumerate(bands):
        raw = b.get("tokens", b.get("bekern", []))
        toks = _clean_band_tokens(raw)
        ca_xy = b.get("ca_xy_stats", b.get("caXyStats"))
        wrappers, body = _split_stream_wrappers(toks)
        hdr_blocks, music_body, l3_spans = _split_system_header_and_body(body)
        measures = _split_body_into_measures(music_body)

        # Compute barlen from band headers
        barlen = 4.0
        for blk in hdr_blocks:
            for t in blk:
                bl = _parse_time_beats(t)
                if bl is not None:
                    barlen = bl
                    break

        # Build token offsets for ca_xy lookup
        wrapper_len = len(wrappers)
        hdr_len = sum(len(blk) for blk in hdr_blocks)
        body_offset = wrapper_len + hdr_len

        # Map barline e_x and per-notehead metadata
        bar_ex: List[Optional[float]] = []
        noteheads: List[dict] = []
        tok_cursor = body_offset
        first_m1_beat0_ex: Optional[float] = None
        for m_idx, (staves, barline) in enumerate(measures):
            for st_i, seg in enumerate(staves):
                if st_i > 0:
                    tok_cursor += 1  # <staff>
                seg_notes = _scan_noteheads_in_staff(seg, barlen=barlen)
                for nd in seg_notes:
                    n_tok_pos = tok_cursor + nd["start_tok"]
                    n_ex = float(ca_xy[n_tok_pos][0]) if ca_xy is not None and n_tok_pos < len(ca_xy) else None
                    if m_idx == 0 and abs(nd["onset"]) < 1e-6 and n_ex is not None:
                        if first_m1_beat0_ex is None or n_ex < first_m1_beat0_ex:
                            first_m1_beat0_ex = n_ex
                    noteheads.append(
                        {
                            "local_idx": len(noteheads),
                            "measure_idx": m_idx,
                            "band_staff_idx": st_i,
                            "onset": nd["onset"],
                            "dur": nd["dur"],
                            "e_x": n_ex,
                        }
                    )
                tok_cursor += len(seg)
            if barline is not None:
                b_ex = float(ca_xy[tok_cursor][0]) if ca_xy is not None and tok_cursor < len(ca_xy) else None
                bar_ex.append(b_ex)
                tok_cursor += 1
            else:
                bar_ex.append(None)

        # Parse Layer-3 spans with token positions
        l3_items: List[dict] = []
        l3_cursor = tok_cursor
        for sp in l3_spans:
            l3_items.extend(_parse_l3_span_items(sp, l3_cursor, ca_xy))
            l3_cursor += len(sp)

        n_st = len(hdr_blocks)
        staff_start = int(b.get("staff_start", b.get("staffStart", 0)))
        staff_end = int(b.get("staff_end", b.get("staffEnd", staff_start + n_st)))
        parsed.append(
            {
                "band_idx": b_idx,
                "wrappers": wrappers,
                "hdr_blocks": hdr_blocks,
                "measures": measures,
                "bar_ex": bar_ex,
                "barlen": barlen,
                "noteheads": noteheads,
                "first_m1_beat0_ex": first_m1_beat0_ex,
                "l3_items": l3_items,
                "staff_start": staff_start,
                "staff_end": staff_end,
                "bisected_brace": bool(b.get("bisected_brace", b.get("bisectedBrace", False))),
            }
        )

    # 2. Compute kept local staff ranges [keep_lo, keep_hi) per band
    #    For overlap ov between band b-1 and band b:
    #      keep_upper = ceil(ov / 2), discard_lower = keep_upper, discard_upper = ov - keep_upper
    n_bands = len(parsed)
    keep_lo = [0] * n_bands
    keep_hi = [len(p["hdr_blocks"]) for p in parsed]
    overlap_counts: List[int] = []  # overlap staff count between band b-1 and band b
    for b_idx in range(1, n_bands):
        prev = parsed[b_idx - 1]
        curr = parsed[b_idx]
        ov = max(0, prev["staff_end"] - curr["staff_start"])
        ov = min(ov, len(prev["hdr_blocks"]), len(curr["hdr_blocks"]))
        overlap_counts.append(ov)
        if ov > 0:
            keep_upper = (ov + 1) // 2
            discard_upper = ov - keep_upper
            keep_hi[b_idx - 1] = min(keep_hi[b_idx - 1], len(prev["hdr_blocks"]) - discard_upper)
            keep_lo[b_idx] = max(keep_lo[b_idx], keep_upper)

    # 3. PRUNE Layer-3 spans owned by DISCARDED overlap staves BEFORE @i_global dedup
    for b_idx, p in enumerate(parsed):
        kept_range = range(keep_lo[b_idx], keep_hi[b_idx])
        pruned_l3: List[dict] = []
        for item in p["l3_items"]:
            tag = item["tag"]
            anc = item["anchor"]
            # System-level <tempo>/<reh> are resolved & deduplicated globally, not pruned by overlap staff
            if tag in ("<tempo>", "<reh>"):
                pruned_l3.append(item)
                continue
            if anc is not None and 0 <= anc < len(p["noteheads"]):
                owner_st = p["noteheads"][anc]["band_staff_idx"]
                if owner_st not in kept_range:
                    continue  # Pruned! Belongs to discarded overlap copy
            pruned_l3.append(item)
        p["l3_items"] = pruned_l3

    # 4. Stitch kept staff headers & re-merge bisected braced `<staff-def>`s under one `<part>`
    stitched_headers: List[List[str]] = []
    for b_idx, p in enumerate(parsed):
        for s_loc in range(keep_lo[b_idx], keep_hi[b_idx]):
            blk = list(p["hdr_blocks"][s_loc])
            if b_idx > 0 and s_loc == keep_lo[b_idx] and stitched_headers:
                prev_blk = stitched_headers[-1]
                prev_has_brace = "<group>" in prev_blk and "brace" in prev_blk
                if (p["bisected_brace"] or prev_has_brace) and "<part>" in blk and "<staff-def>" in blk and "<group>" not in blk:
                    # Drop synthetic `<part>` before `<staff-def>` to re-merge braced staves
                    p_idx = blk.index("<part>")
                    sd_idx = blk.index("<staff-def>")
                    if p_idx < sd_idx:
                        blk.pop(p_idx)
            stitched_headers.append(blk)

    # 5. Cross-band consensus measure grid + outward multi-overlap-staff Monotonic DP
    m_cons, anchor_b, cons_bar_ex = _select_consensus_grid(parsed)
    cons_barlen = parsed[anchor_b]["barlen"]

    band_aligned: List[Optional[List[dict[int, Tuple[List[str], List[int]]]]]] = [None] * n_bands
    band_m_to_cons: List[dict[int, int]] = [{} for _ in range(n_bands)]
    band_cons_bar_ex: List[List[Optional[float]]] = [[] for _ in range(n_bands)]
    band_cons_barlines: List[List[Optional[str]]] = [[] for _ in range(n_bands)]

    anchor_p = parsed[anchor_b]
    if len(anchor_p["measures"]) == m_cons:
        anchor_dp = [([mc], [mc]) for mc in range(m_cons)]
    else:
        ref_ex_desc: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]] = [
            ([[]], cons_bar_ex[mc] if mc < len(cons_bar_ex) else None) for mc in range(m_cons)
        ]
        cand_ex_desc: List[Tuple[Union[List[str], List[List[str]]], Optional[float]]] = [
            ([[]], anchor_p["bar_ex"][mb]) for mb in range(len(anchor_p["measures"]))
        ]
        anchor_dp = _align_measures_monotonic_dp(ref_ex_desc, cand_ex_desc)

    a_meas, a_map, a_ex, a_bl = _materialize_band_alignment(
        anchor_p, anchor_dp, m_cons, cons_barlen, cons_bar_ex
    )
    band_aligned[anchor_b] = a_meas
    band_m_to_cons[anchor_b] = a_map
    band_cons_bar_ex[anchor_b] = a_ex
    band_cons_barlines[anchor_b] = a_bl

    # Align rightward from anchor_b
    for b_idx in range(anchor_b + 1, n_bands):
        prev_p = parsed[b_idx - 1]
        curr_p = parsed[b_idx]
        ov = overlap_counts[b_idx - 1]
        prev_n_st = len(prev_p["hdr_blocks"])
        ref_ov = list(range(prev_n_st - ov, prev_n_st)) if ov > 0 else []
        curr_ov = list(range(0, ov)) if ov > 0 else []
        prev_meas = band_aligned[b_idx - 1]
        assert prev_meas is not None
        b_meas, b_map, b_ex, b_bl = _align_band_to_neighbor(
            curr_p,
            prev_meas,
            band_cons_bar_ex[b_idx - 1],
            ref_ov,
            curr_ov,
            m_cons,
            cons_barlen,
            cons_bar_ex,
        )
        band_aligned[b_idx] = b_meas
        band_m_to_cons[b_idx] = b_map
        band_cons_bar_ex[b_idx] = b_ex
        band_cons_barlines[b_idx] = b_bl

    # Align leftward from anchor_b
    for b_idx in range(anchor_b - 1, -1, -1):
        curr_p = parsed[b_idx]
        nxt_p = parsed[b_idx + 1]
        ov = overlap_counts[b_idx]
        curr_n_st = len(curr_p["hdr_blocks"])
        ref_ov = list(range(0, ov)) if ov > 0 else []
        curr_ov = list(range(curr_n_st - ov, curr_n_st)) if ov > 0 else []
        nxt_meas = band_aligned[b_idx + 1]
        assert nxt_meas is not None
        b_meas, b_map, b_ex, b_bl = _align_band_to_neighbor(
            curr_p,
            nxt_meas,
            band_cons_bar_ex[b_idx + 1],
            ref_ov,
            curr_ov,
            m_cons,
            cons_barlen,
            cons_bar_ex,
        )
        band_aligned[b_idx] = b_meas
        band_m_to_cons[b_idx] = b_map
        band_cons_bar_ex[b_idx] = b_ex
        band_cons_barlines[b_idx] = b_bl

    # Consensus closing barlines across aligned bands (anchor preferred, fallback majority/non-None)
    cons_barlines: List[Optional[str]] = []
    for mc in range(m_cons):
        bl = band_cons_barlines[anchor_b][mc] if mc < len(band_cons_barlines[anchor_b]) else None
        if bl is None:
            for b_idx in range(n_bands):
                cand_bl = band_cons_barlines[b_idx][mc] if mc < len(band_cons_barlines[b_idx]) else None
                if cand_bl is not None:
                    bl = cand_bl
                    break
        cons_barlines.append(bl)

    # 6. Zip measures `m_c: staff_0 <staff> ... <staff> staff_{K-1} bar` & build global `@i` map
    zipped_body: List[str] = []
    band_to_global_nidx: dict[Tuple[int, int], int] = {}
    global_nidx = 0
    for m_c in range(m_cons):
        first_st = True
        for b_idx in range(n_bands):
            b_meas_arr = band_aligned[b_idx]
            assert b_meas_arr is not None
            for s_loc in range(keep_lo[b_idx], keep_hi[b_idx]):
                if not first_st:
                    zipped_body.append("<staff>")
                first_st = False
                seg_toks, orig_idxs = b_meas_arr[m_c].get(s_loc, (["bar-rest"], []))
                zipped_body.extend(seg_toks)
                for oid in orig_idxs:
                    if oid >= 0:
                        band_to_global_nidx[(b_idx, oid)] = global_nidx
                    global_nidx += 1
        if cons_barlines[m_c] is not None:
            zipped_body.append(cons_barlines[m_c])

    # 7. Canonicalize & deduplicate Layer-3 marks across bands
    #    - <tempo>/<reh>: Measure-1 beat-0 x-zone -> standalone unanchored block;
    #      dedup by (tag, norm_text, resolved_measure_idx, round(onset_beat * 16)).
    #    - <sys_lyr>: dedup by (verse, @i_global).
    #    - <dir>/<harm>/<fb>: dedup by (tag, norm_text, @i_global).
    seen_tempo_reh: set[Tuple[str, str, int, int]] = set()
    tempo_reh_spans: List[List[str]] = []

    seen_lyr: set[Tuple[str, int]] = set()
    lyr_by_verse: dict[str, List[Tuple[int, List[str]]]] = {}

    seen_other_l3: set[Tuple[str, str, Optional[int]]] = set()
    other_l3_spans: List[List[str]] = []

    for b_idx, p in enumerate(parsed):
        first_m1_ex = p["first_m1_beat0_ex"]
        for item in p["l3_items"]:
            tag = item["tag"]
            words = item["words"]
            norm_text = " ".join(words).strip()
            anc = item["anchor"]

            if tag in ("<tempo>", "<reh>"):
                is_beat0 = False
                res_m = sys_start_measure
                res_beat = 0.0
                if anc is None:
                    is_beat0 = True
                elif 0 <= anc < len(p["noteheads"]):
                    nh = p["noteheads"][anc]
                    mapped_m = band_m_to_cons[b_idx].get(nh["measure_idx"], nh["measure_idx"])
                    res_m = sys_start_measure + mapped_m
                    res_beat = nh["onset"]
                    mark_ex = item["e_x"]
                    # Measure-1 beat-0 start x-zone check (never pull mid-Measure-1 beat > 0 back to 0.0)
                    if mark_ex is not None and first_m1_ex is not None:
                        if mark_ex <= first_m1_ex + 0.03 and res_m == sys_start_measure and res_beat <= 1e-6:
                            is_beat0 = True
                        elif mark_ex <= first_m1_ex + 0.03 and nh["measure_idx"] == 0 and res_beat <= 1e-6:
                            is_beat0 = True
                    elif res_m == sys_start_measure and abs(res_beat) < 1e-6:
                        is_beat0 = True
                dedup_key = (tag, norm_text, res_m, int(round(res_beat * 16.0)))
                if dedup_key in seen_tempo_reh:
                    continue
                seen_tempo_reh.add(dedup_key)
                if is_beat0:
                    # Emit in its own standalone unanchored block
                    tempo_reh_spans.append([tag] + words + [_TEXT_SPAN_CLOSE])
                else:
                    g_anc = band_to_global_nidx.get((b_idx, anc)) if anc is not None else None
                    if g_anc is not None:
                        tempo_reh_spans.append([tag] + words + [f"@{g_anc}", _TEXT_SPAN_CLOSE])
                    else:
                        tempo_reh_spans.append([tag] + words + [_TEXT_SPAN_CLOSE])
            elif tag == "<sys_lyr>":
                if anc is None:
                    continue
                g_anc = band_to_global_nidx.get((b_idx, anc))
                if g_anc is None:
                    continue
                verse = item["verse"] or "v=1"
                lyr_key = (verse, g_anc)
                if lyr_key in seen_lyr:
                    continue
                seen_lyr.add(lyr_key)
                lyr_by_verse.setdefault(verse, []).append((g_anc, words))
            else:
                g_anc = band_to_global_nidx.get((b_idx, anc)) if anc is not None else None
                key = (tag, norm_text, g_anc)
                if key in seen_other_l3:
                    continue
                seen_other_l3.add(key)
                if g_anc is not None:
                    other_l3_spans.append([tag] + words + [f"@{g_anc}", _TEXT_SPAN_CLOSE])
                else:
                    other_l3_spans.append([tag] + words + [_TEXT_SPAN_CLOSE])

    # Assemble final stitched stream
    out_tokens: List[str] = list(parsed[0]["wrappers"])
    for blk in stitched_headers:
        out_tokens.extend(blk)
    out_tokens.extend(zipped_body)
    for sp in tempo_reh_spans:
        out_tokens.extend(sp)
    for verse in sorted(lyr_by_verse.keys(), key=lambda v: int(v[2:]) if v[2:].isdigit() else 99):
        entries = sorted(lyr_by_verse[verse], key=lambda x: x[0])
        out_tokens.append("<sys_lyr>")
        out_tokens.append(verse)
        for g_anc, words in entries:
            out_tokens.extend(words)
            out_tokens.append(f"@{g_anc}")
        out_tokens.append(_TEXT_SPAN_CLOSE)
    for sp in other_l3_spans:
        out_tokens.extend(sp)

    return " ".join(out_tokens)


# ---------------------------------------------------------------------------
# Mode-B Inter-System Temporal <sys> Stitcher (ca_xy_stats-bounded)
# ---------------------------------------------------------------------------


def _compute_band_sys_y_ranges(
    band: dict,
    cleaned_toks: List[str],
    systems: List[List[str]],
) -> List[Optional[Tuple[float, float]]]:
    """Compute each `<sys>` block's `[sys_y0, sys_y1]` in pixel coordinates from `ca_xy_stats` `[y_p10, y_p90]`."""
    explicit = band.get("sys_y_ranges", band.get("sysYRanges"))
    if explicit is not None and len(explicit) == len(systems):
        return [(float(r[0]), float(r[1])) for r in explicit]

    ca_xy = band.get("ca_xy_stats", band.get("caXyStats"))
    if ca_xy is None or not systems:
        return [None] * len(systems)

    page_h = float(band.get("page_h", band.get("pageH", 0.0)))
    y0_b = float(band.get("y0", 0.0))
    y1_b = float(band.get("y1", 0.0))
    scale_y = page_h if page_h > 0.0 else (y1_b if y1_b > 1.0 else 1.0)

    # Locate token index ranges for each system in cleaned_toks
    _, _ = _extract_header_and_systems(cleaned_toks)
    # Skip header tokens
    idx = 0
    n = len(cleaned_toks)
    if idx < n and _is_schema_token(cleaned_toks[idx]):
        idx += 1
    if idx < n and cleaned_toks[idx] == SCORE_META_OPEN:
        try:
            idx = cleaned_toks.index(SCORE_META_CLOSE, idx + 1) + 1
        except ValueError:
            idx = n

    ranges: List[Optional[Tuple[float, float]]] = []
    cur_ys: List[float] = []
    for pos in range(idx, n):
        tok = cleaned_toks[pos]
        if tok == SYS_TOKEN:
            if cur_ys:
                arr = np.asarray(cur_ys, dtype=np.float64)
                ranges.append((float(np.percentile(arr, 10)), float(np.percentile(arr, 90))))
                cur_ys = []
            continue
        if pos < len(ca_xy):
            y_val = float(ca_xy[pos][1])
            if 0.0 <= y_val <= 1.0 and scale_y > 1.0:
                y_val *= scale_y
            cur_ys.append(y_val)
    if cur_ys:
        arr = np.asarray(cur_ys, dtype=np.float64)
        ranges.append((float(np.percentile(arr, 10)), float(np.percentile(arr, 90))))

    while len(ranges) < len(systems):
        ranges.append(None)
    return ranges[: len(systems)]


def _y_interval_overlaps(a: Optional[Tuple[float, float]], b: Tuple[float, float], tol: float = 0.0) -> bool:
    if a is None:
        return True
    return (a[1] + tol) >= b[0] and (b[1] + tol) >= a[0]


def stitch_mode_b_bands(
    bands: Sequence[Union[dict, str, Sequence[str]]],
    *,
    min_similarity: float = 0.65,
) -> str:
    """Mode-B Inter-System Temporal `<sys>` Stitcher (Spec §5.1.3).

    Computes each `<sys>` block's `[sys_y0, sys_y1]` from `ca_xy_stats` `[y_p10, y_p90]`
    and bounds overlap `k in [max(0, k_geom - 1), k_geom + 1]` inside
    `[band_m.y0, band_{m-1}.y1]` so identical strophic/ostinato systems outside
    the geometric overlap window suffer ZERO deletions.
    """
    if not bands:
        return ""
    if not isinstance(bands[0], dict):
        res = stitch_band_bekern_streams(bands, min_similarity=min_similarity)
        return res if isinstance(res, str) else " ".join(res)

    preserved_header: List[str] = []
    accum_systems: List[List[str]] = []
    accum_y_ranges: List[Optional[Tuple[float, float]]] = []
    prev_band_y1: Optional[float] = None
    saw_first = False

    for b in bands:
        raw = b.get("tokens", b.get("bekern", []))
        cleaned = _clean_band_tokens(raw)
        if not cleaned:
            continue
        header, systems = _extract_header_and_systems(cleaned)
        if not saw_first:
            preserved_header = header
            saw_first = True
        if not systems:
            continue

        sys_ys = _compute_band_sys_y_ranges(b, cleaned, systems)
        curr_y0 = float(b.get("y0", 0.0))
        curr_y1 = float(b.get("y1", 0.0))

        if not accum_systems:
            accum_systems.extend(systems)
            accum_y_ranges.extend(sys_ys)
            prev_band_y1 = curr_y1
            continue

        # Geometric overlap window [band_m.y0, band_{m-1}.y1]
        has_geom = prev_band_y1 is not None and curr_y1 > curr_y0
        if has_geom and prev_band_y1 is not None:
            ov_win = (curr_y0, prev_band_y1)
            n_prev_in_ov = sum(
                1 for yr in accum_y_ranges if yr is not None and _y_interval_overlaps(yr, ov_win)
            )
            n_curr_in_ov = sum(
                1 for yr in sys_ys if yr is not None and _y_interval_overlaps(yr, ov_win)
            )
            has_y_stats = any(yr is not None for yr in accum_y_ranges) and any(yr is not None for yr in sys_ys)
            if has_y_stats:
                k_geom = min(n_prev_in_ov, n_curr_in_ov)
                if k_geom == 0:
                    # Zero systems occupy the geometric overlap window -> 0 strophic deletions
                    k = 0
                else:
                    k_lo = max(0, k_geom - 1)
                    k_hi = min(k_geom + 1, len(accum_systems), len(systems))
                    k = 0
                    for cand_k in range(k_hi, max(0, k_lo - 1), -1):
                        if cand_k == 0:
                            break
                        ok = True
                        sims: List[float] = []
                        for j in range(cand_k):
                            ya = accum_y_ranges[-cand_k + j]
                            yb = sys_ys[j]
                            if ya is not None and yb is not None:
                                # Paired systems must overlap in page-y (same physical system)
                                if not _y_interval_overlaps(ya, yb, tol=max(20.0, 0.1 * (ov_win[1] - ov_win[0]))):
                                    ok = False
                                    break
                            sims.append(_system_similarity(accum_systems[-cand_k + j], systems[j]))
                        if ok and sims and (sum(sims) / len(sims)) >= min_similarity and min(sims) >= min_similarity * 0.75:
                            k = cand_k
                            break
            else:
                k = _find_system_overlap(accum_systems, systems, min_similarity=min_similarity, max_overlap_systems=4)
        else:
            k = _find_system_overlap(accum_systems, systems, min_similarity=min_similarity, max_overlap_systems=4)

        if k <= 0:
            accum_systems.extend(systems)
            accum_y_ranges.extend(sys_ys)
        elif k == 1:
            if len(systems[0]) > len(accum_systems[-1]):
                accum_systems[-1] = systems[0]
                accum_y_ranges[-1] = sys_ys[0]
            accum_systems.extend(systems[1:])
            accum_y_ranges.extend(sys_ys[1:])
        else:
            keep_from_prev = k // 2
            drop_from_prev = k - keep_from_prev
            if drop_from_prev > 0:
                del accum_systems[-drop_from_prev:]
                del accum_y_ranges[-drop_from_prev:]
            accum_systems.extend(systems[keep_from_prev:])
            accum_y_ranges.extend(sys_ys[keep_from_prev:])

        prev_band_y1 = curr_y1

    if not preserved_header and not accum_systems:
        return ""
    out_tokens: List[str] = list(preserved_header)
    for idx, sys_toks in enumerate(accum_systems):
        if idx > 0:
            out_tokens.append(SYS_TOKEN)
        out_tokens.extend(sys_toks)
    return " ".join(out_tokens)

