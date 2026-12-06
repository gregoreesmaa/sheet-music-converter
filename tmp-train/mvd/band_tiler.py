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
    "make_global_thumbnail",
    "crop_band_image",
    "plan_overlapping_bands",
    "stitch_band_bekern_streams",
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
