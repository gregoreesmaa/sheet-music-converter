#!/usr/bin/env python3
"""Step 1: Zero-retrain high-res broken-bar repair (``bar_zoom_repair``).

Detects interior meter-broken bars (underfill / overfill, exempting valid
``<pickup>``, opening anacrusis, ``<multirest>``, and ``bar-light-heavy``
final bars) by reusing ``bar_kv_rewind.BarAnchorMonitor`` +
``BekernFullGrammarState`` / ``grammar.PrefixState``, crops ONLY the affected
system band(s) from the native high-resolution RGB image at ``~16 px/sp``
(within ``max_band_w * max_band_h``), re-decodes each affected system once
with ``scale_id=1`` and ``y_range_norm=[y0, y1]``, and splices ONLY the
individual repaired bar back into ``orig_tokens`` iff its beat sum is exact
within ``1e-4``, staff count is preserved, and no sibling bar is degraded.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image

import bar_kv_rewind
import bekern_full
import eval_uni_suite31
import grammar
import uni_omr

__all__ = [
    "BEAT_EXACT_TOL",
    "DEFAULT_TARGET_SP_PX",
    "DEFAULT_EST_SP_PX",
    "DEFAULT_MAX_BAND_W",
    "DEFAULT_MAX_BAND_H",
    "find_broken_meter_bars",
    "crop_system_band_highres",
    "splice_repaired_bar",
    "repair_broken_bars_highres",
]

BEAT_EXACT_TOL: float = 1e-4
DEFAULT_TARGET_SP_PX: float = 16.0
DEFAULT_EST_SP_PX: float = 10.0
DEFAULT_MAX_BAND_W: int = 2496
DEFAULT_MAX_BAND_H: int = 1024

_BAR_CLOSE_TOKENS: Set[str] = set(bar_kv_rewind._BAR_CLOSE_TOKENS)
_IGNORED_WRAPPER_TOKENS: Set[str] = {"<bos>", "<eos>", "<pad>"}


def _coerce_tokens(tokens: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(tokens, str):
        return tokens.split()
    return [str(t) for t in tokens]


def _step_grammar_token(gs: Any, tok: str) -> None:
    """Advance ``BekernFullGrammarState`` / ``PrefixState`` handling compact param tokens."""
    if not tok:
        return
    if getattr(gs, "in_text_span", False):
        if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
            try:
                gs.step(tok)
            except ValueError:
                pass
        return

    is_full = isinstance(gs, bekern_full.BekernFullGrammarState)
    try:
        if is_full:
            m_tup = bekern_full._TUP_OPEN_PARAM_RE.match(tok)
            m_mr = bekern_full._MULTIREST_PARAM_RE.match(tok) if m_tup is None else None
            if m_tup is not None:
                parts = (
                    ["tup-open"]
                    + bekern_full._decompose_uint_tokens(m_tup.group(1))
                    + [":"]
                    + bekern_full._decompose_uint_tokens(m_tup.group(2))
                )
                for p in parts:
                    gs.step(p)
            elif m_mr is not None:
                if gs.multirest_state == 0:
                    gs.step("<multirest>")
                for p in bekern_full._decompose_uint_tokens(m_mr.group(1)):
                    gs.step(p)
            else:
                gs.step(tok)
        else:
            gs.step(tok)
    except ValueError:
        pass


def _snapshot_tsig_state(monitor: bar_kv_rewind.BarAnchorMonitor) -> Dict[str, Any]:
    """Snapshot active time-signature and tab-staff state at system entry."""
    ms = getattr(monitor.grammar_state, "music_state", monitor.grammar_state)
    return {
        "tsig": getattr(ms, "tsig", None),
        "tsig_rat": getattr(ms, "tsig_rat", None),
        "tsig_by_staff": dict(getattr(ms, "tsig_by_staff", {})),
        "tsig_rat_by_staff": dict(getattr(ms, "tsig_rat_by_staff", {})),
        "tab_staves": set(monitor.tab_staves),
    }


def _apply_tsig_state(
    monitor: bar_kv_rewind.BarAnchorMonitor,
    tsig_state: Optional[Mapping[str, Any]],
) -> None:
    """Seed active time-signature state (used when decoding a cropped system band)."""
    if not tsig_state:
        return
    ms = getattr(monitor.grammar_state, "music_state", monitor.grammar_state)
    if tsig_state.get("tsig") is not None and getattr(ms, "tsig", None) is None:
        ms.tsig = tsig_state["tsig"]
    if tsig_state.get("tsig_rat") is not None and getattr(ms, "tsig_rat", None) is None:
        ms.tsig_rat = tsig_state["tsig_rat"]
    if tsig_state.get("tsig_by_staff"):
        for k, v in tsig_state["tsig_by_staff"].items():
            ms.tsig_by_staff.setdefault(k, v)
    if tsig_state.get("tsig_rat_by_staff"):
        for k, v in tsig_state["tsig_rat_by_staff"].items():
            ms.tsig_rat_by_staff.setdefault(k, v)
    if tsig_state.get("tab_staves"):
        monitor.tab_staves.update(tsig_state["tab_staves"])


def _evaluate_bar_staves(
    all_staves: Sequence[Tuple[Sequence[float], Optional[float]]],
    tab_staves: Set[int],
    *,
    tol: float = BEAT_EXACT_TOL,
) -> Dict[str, Any]:
    """Summarize exact beat-sum consistency across all non-tab staves/voices in a bar."""
    worst_abs_diff = 0.0
    worst_actual: Optional[float] = None
    worst_expected: Optional[float] = None
    worst_reason: Optional[str] = None
    has_checked_voice = False
    all_exact = True
    any_full_or_over = False

    for st_idx, (active_vcurs, tsig) in enumerate(all_staves):
        if st_idx in tab_staves:
            continue
        if not active_vcurs or tsig is None or float(tsig) <= 0.0:
            all_exact = False
            continue
        ts = float(tsig)
        has_checked_voice = True
        for vc in active_vcurs:
            vc_f = float(vc)
            diff = vc_f - ts
            if vc_f >= ts - tol:
                any_full_or_over = True
            if abs(diff) > tol:
                all_exact = False
                if abs(diff) > worst_abs_diff:
                    worst_abs_diff = abs(diff)
                    worst_actual = vc_f
                    worst_expected = ts
                    worst_reason = "underfill" if diff < 0.0 else "overfill"

    return {
        "has_checked_voice": has_checked_voice,
        "all_exact": bool(has_checked_voice and all_exact),
        "any_full_or_over": any_full_or_over,
        "worst_abs_diff": float(worst_abs_diff),
        "worst_actual": worst_actual,
        "worst_expected": worst_expected,
        "worst_reason": worst_reason,
    }


def _scan_bars(
    tokens: Sequence[str],
    *,
    initial_tsig_state: Optional[Mapping[str, Any]] = None,
    tol: float = BEAT_EXACT_TOL,
) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]]]:
    """Single-pass bar scanner reusing ``BarAnchorMonitor`` and ``_extract_staff_vcurs_tsig``.

    Returns ``(bars, sys_entry_tsig_states)``, where each entry in ``bars`` contains
    system/bar indices, token slice ``[tok_start, tok_end)``, staff counts, flags,
    and beat-sum evaluation.
    """
    tok_list = _coerce_tokens(tokens)
    if not tok_list:
        return [], {}

    monitor = bar_kv_rewind.BarAnchorMonitor(
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        strict=False,
        max_tuplet_depth=2,
    )
    _apply_tsig_state(monitor, initial_tsig_state)

    bars: List[Dict[str, Any]] = []
    sys_entry_tsig_states: Dict[int, Dict[str, Any]] = {0: _snapshot_tsig_state(monitor)}

    n = len(tok_list)
    idx = 0
    # Skip leading non-music wrapper tokens before System 0 (<bos>, <pad>, <prev_state>, <score_meta>)
    while idx < n:
        t = tok_list[idx]
        if t in ("<bos>", "<pad>"):
            idx += 1
        elif t == "<prev_state>":
            try:
                idx = tok_list.index("</prev_state>", idx + 1) + 1
            except ValueError:
                idx = n
        elif t == "<score_meta>":
            try:
                idx = tok_list.index("</score_meta>", idx + 1) + 1
            except ValueError:
                idx = n
        else:
            break

    cur_bar_start: Optional[int] = None
    cur_bar_has_partial = False
    in_score_meta = False

    while idx < n:
        tok = tok_list[idx]

        if tok == "<eos>":
            break
        if tok in _IGNORED_WRAPPER_TOKENS or not tok:
            idx += 1
            continue
        if in_score_meta:
            if tok == "</score_meta>":
                in_score_meta = False
            idx += 1
            continue
        if tok == "<score_meta>":
            in_score_meta = True
            idx += 1
            continue

        in_txt = monitor.in_text_span()

        # Leading system separator: close system state and record entry tsig for next system
        if not in_txt and tok == "<sys>":
            if monitor.cur_sys_toks:
                raw_sys = list(monitor.cur_sys_toks)
                monitor.prev_sys_toks = raw_sys
            monitor.cur_sys_toks = []
            monitor.cur_sys_note_count = 0
            monitor._active_text_tag = None
            monitor._active_text_payload_toks = []
            monitor._active_dual_text_payload = None
            monitor.grammar_state.reset_system()
            monitor.sys_idx += 1
            monitor.bar_idx = 0
            monitor.expected_sys_staves = None
            monitor.in_leading_bar_header = True
            monitor.header_staff_defs = 0
            monitor.header_clefs = 0
            monitor.cur_sys_has_final_bar = False
            monitor.post_final_bars_toks = []
            monitor._pending_transpose_args = 0
            monitor._in_part_name_span = False
            monitor._after_staff_def = False
            monitor._after_group = False
            monitor.reset_bar_buffers()
            cur_bar_start = None
            cur_bar_has_partial = False
            sys_entry_tsig_states[int(monitor.sys_idx)] = _snapshot_tsig_state(monitor)
            idx += 1
            continue

        # Ignore BAR_LIKES emitted while still inside the leading system/bar header
        if not in_txt and tok in _BAR_CLOSE_TOKENS and monitor.in_leading_bar_header:
            _step_grammar_token(monitor.grammar_state, tok)
            idx += 1
            continue

        was_in_header = bool(monitor.in_leading_bar_header)
        if not in_txt or (monitor._in_part_name_span and tok == "</text_span>"):
            monitor._advance_leading_header_state(tok, in_txt=in_txt)
        if was_in_header and not monitor.in_leading_bar_header and cur_bar_start is None:
            cur_bar_start = idx
        elif not monitor.in_leading_bar_header and cur_bar_start is None:
            cur_bar_start = idx

        # Handle <partial_bar> delimiter cleanly
        if not in_txt and tok == bekern_full.PARTIAL_BAR_TOKEN:
            cur_bar_has_partial = True
            monitor.cur_bar_has_pickup = True
            _step_grammar_token(monitor.grammar_state, tok)
            monitor.cur_bar_toks.append(tok)
            if cur_bar_start is not None:
                bars.append(
                    {
                        "sys_idx": int(monitor.sys_idx),
                        "bar_idx": int(monitor.bar_idx),
                        "tok_start": int(cur_bar_start),
                        "tok_end": int(idx + 1),
                        "bar_tok": tok,
                        "n_staves": 1,
                        "expected_sys_staves": monitor.expected_sys_staves,
                        "has_pickup": True,
                        "is_multirest": bool(monitor.cur_bar_is_multirest),
                        "is_final": False,
                        "is_first_page_bar": bool(monitor.total_bars == 0),
                        "beat_eval": {
                            "has_checked_voice": False,
                            "all_exact": False,
                            "any_full_or_over": False,
                            "worst_abs_diff": 0.0,
                            "worst_actual": None,
                            "worst_expected": None,
                            "worst_reason": None,
                        },
                    }
                )
            monitor.bar_idx += 1
            monitor.total_bars += 1
            monitor.reset_bar_buffers()
            cur_bar_start = idx + 1
            cur_bar_has_partial = False
            idx += 1
            continue

        # Track bar-level metadata mirroring BarAnchorMonitor.observe_token
        if in_txt:
            if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                monitor._active_text_tag = None
                monitor._active_text_payload_toks = []
                monitor._active_dual_text_payload = None
            elif tok:
                monitor._active_text_payload_toks.append(tok)
        else:
            if tok in bekern_full.TEXT_SPAN_OPEN_TOKENS:
                monitor._active_text_tag = tok
                monitor._active_text_payload_toks = []
            if tok == "<pickup>":
                monitor.cur_bar_has_pickup = True
            elif tok == "<multirest>" or tok.startswith("multirest-"):
                monitor.cur_bar_is_multirest = True
            elif tok.startswith("clef-"):
                ms = getattr(monitor.grammar_state, "music_state", monitor.grammar_state)
                st_idx = (
                    int(getattr(ms, "header_clefs", 0))
                    if (monitor.in_leading_bar_header or bool(getattr(ms, "header_open", False)))
                    else monitor.current_staff_idx()
                )
                if bar_kv_rewind._is_tab_clef_tok(tok):
                    monitor.tab_staves.add(st_idx)
                else:
                    monitor.tab_staves.discard(st_idx)

        monitor.cur_bar_toks.append(tok)
        monitor.cur_bar_ids.append(int(monitor.tok_to_id.get(tok, -1)))

        if not in_txt and tok in _BAR_CLOSE_TOKENS:
            ms = getattr(monitor.grammar_state, "music_state", monitor.grammar_state)
            n_staves = int(getattr(ms, "staves_in_bar", 0)) + 1
            all_staves = list(monitor.cur_bar_completed_staves) + [
                bar_kv_rewind._extract_staff_vcurs_tsig(monitor.grammar_state)
            ]
            beat_eval = _evaluate_bar_staves(all_staves, monitor.tab_staves, tol=tol)
            is_final = bool(tok == "bar-light-heavy" or monitor.cur_sys_has_final_bar)
            bar_start_eff = int(cur_bar_start) if cur_bar_start is not None else int(idx)
            bars.append(
                {
                    "sys_idx": int(monitor.sys_idx),
                    "bar_idx": int(monitor.bar_idx),
                    "tok_start": bar_start_eff,
                    "tok_end": int(idx + 1),
                    "bar_tok": tok,
                    "n_staves": int(n_staves),
                    "expected_sys_staves": monitor.expected_sys_staves,
                    "has_pickup": bool(monitor.cur_bar_has_pickup or cur_bar_has_partial),
                    "is_multirest": bool(monitor.cur_bar_is_multirest),
                    "is_final": is_final,
                    "is_first_page_bar": bool(monitor.total_bars == 0),
                    "beat_eval": beat_eval,
                }
            )
            monitor.cur_sys_toks.append(tok)
            monitor.emitted_barline_count += 1
            monitor.commit_bar_close(tok)
            cur_bar_start = idx + 1
            cur_bar_has_partial = False
            idx += 1
            continue

        monitor.cur_sys_toks.append(tok)
        if not in_txt and tok == "<staff>":
            monitor.cur_bar_completed_staves.append(
                bar_kv_rewind._extract_staff_vcurs_tsig(monitor.grammar_state)
            )
        _step_grammar_token(monitor.grammar_state, tok)
        idx += 1

    return bars, sys_entry_tsig_states


def _is_bar_genuinely_broken(bar: Mapping[str, Any]) -> bool:
    """Return True iff ``bar`` is a genuinely broken non-pickup, non-multirest, non-final bar."""
    if bar["has_pickup"] or bar["is_multirest"] or bar["is_final"]:
        return False
    be = bar["beat_eval"]
    if not be["has_checked_voice"] or be["worst_reason"] is None:
        return False
    # Exempt legitimate opening anacrusis underfill on bar 0 of the piece
    if (
        bar["is_first_page_bar"]
        and be["worst_reason"] == "underfill"
        and not be["any_full_or_over"]
    ):
        return False
    return True


def find_broken_meter_bars(tokens: Sequence[str]) -> List[Dict[str, Any]]:
    """Scan decoded ``beKern`` tokens system-by-system and bar-by-bar for broken meter bars.

    Reuses ``bar_kv_rewind.BarAnchorMonitor`` and ``_extract_staff_vcurs_tsig``
    (backed by ``BekernFullGrammarState`` / ``grammar.PrefixState`` exact
    rational beat tracking) and returns broken bars ONLY for non-pickup,
    non-multirest, non-final bars:

    ``[{"sys_idx": s, "bar_idx": b, "tok_start": i0, "tok_end": i1,
       "actual_beats": a, "expected_beats": e, "reason": "underfill"|"overfill"}]``
    """
    bars, _ = _scan_bars(tokens, tol=BEAT_EXACT_TOL)
    broken: List[Dict[str, Any]] = []
    for bar in bars:
        if not _is_bar_genuinely_broken(bar):
            continue
        be = bar["beat_eval"]
        broken.append(
            {
                "sys_idx": int(bar["sys_idx"]),
                "bar_idx": int(bar["bar_idx"]),
                "tok_start": int(bar["tok_start"]),
                "tok_end": int(bar["tok_end"]),
                "actual_beats": float(be["worst_actual"]),
                "expected_beats": float(be["worst_expected"]),
                "reason": str(be["worst_reason"]),
            }
        )
    return broken


def _to_rgb_uint8_array(rgb_native: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """Convert ``np.ndarray`` or ``PIL.Image.Image`` to ``(H, W, 3)`` ``uint8`` RGB array."""
    if isinstance(rgb_native, Image.Image):
        im = rgb_native if rgb_native.mode == "RGB" else rgb_native.convert("RGB")
        return np.asarray(im, dtype=np.uint8)
    if isinstance(rgb_native, np.ndarray):
        arr = rgb_native
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
        else:
            raise ValueError(f"Unsupported rgb_native shape: {arr.shape}")
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.size > 0 and float(np.max(arr)) <= 1.5:
                arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr
    raise TypeError(f"Expected np.ndarray or PIL.Image.Image, got {type(rgb_native).__name__}")


def _coerce_sys_y_bounds(
    sys_y_norm: Any,
    *,
    img_h: int,
    est_sp_px: float,
) -> Tuple[float, float]:
    """Normalize a single system's ``(y0, y1)`` pair or center float into ``(y0, y1)`` in ``[0, 1]``."""
    if isinstance(sys_y_norm, (list, tuple, np.ndarray)):
        vals = list(sys_y_norm)
        if len(vals) >= 2:
            y0 = max(0.0, min(1.0, float(vals[0])))
            y1 = max(y0 + 1e-4, min(1.0, float(vals[1])))
            return y0, y1
        if len(vals) == 1:
            yc = max(0.0, min(1.0, float(vals[0])))
        else:
            return 0.0, 1.0
    else:
        yc = max(0.0, min(1.0, float(sys_y_norm)))
    half_h = max(0.06, min(0.25, (4.0 * float(est_sp_px)) / float(max(1, img_h))))
    return max(0.0, yc - half_h), min(1.0, yc + half_h)


def _sys_y_norms_to_bounds_list(
    sys_y_norms: Sequence[Any],
    *,
    img_h: int,
    est_sp_px: float,
) -> List[Tuple[float, float]]:
    """Convert a sequence of ``(y0, y1)`` pairs or center floats into ``(y0, y1)`` bounds."""
    items = list(sys_y_norms)
    if not items:
        return []
    first = items[0]
    if isinstance(first, (list, tuple, np.ndarray)) and len(first) >= 2:
        return [
            _coerce_sys_y_bounds(item, img_h=img_h, est_sp_px=est_sp_px)
            for item in items
        ]
    centers = [max(0.0, min(1.0, float(item))) for item in items]
    n = len(centers)
    bounds: List[Tuple[float, float]] = []
    for k, yc in enumerate(centers):
        if n == 1:
            bounds.append(_coerce_sys_y_bounds(yc, img_h=img_h, est_sp_px=est_sp_px))
            continue
        prev_gap = (yc - centers[k - 1]) if k > 0 else (centers[1] - yc)
        next_gap = (centers[k + 1] - yc) if k + 1 < n else (yc - centers[k - 1])
        half_top = max(0.03, 0.45 * prev_gap)
        half_bot = max(0.03, 0.45 * next_gap)
        y0 = max(0.0, yc - half_top)
        y1 = min(1.0, max(y0 + 1e-4, yc + half_bot))
        bounds.append((y0, y1))
    return bounds


def _compute_highres_band_dims(
    crop_w: int,
    crop_h: int,
    *,
    target_sp_px: float,
    est_sp_px: float,
    max_band_w: int,
    max_band_h: int,
) -> Tuple[int, int]:
    """Compute multiple-of-16 target ``(w, h)`` targeting ``target_sp_px`` within ``max_band_w * max_band_h``."""
    w = max(1, int(crop_w))
    h = max(1, int(crop_h))
    eff_max_w = max(16, int(max_band_w))
    eff_max_h = max(16, int(max_band_h))
    area_budget = max(256, eff_max_w * eff_max_h)
    eff_sp = (
        float(est_sp_px)
        if (est_sp_px is not None and math.isfinite(float(est_sp_px)) and float(est_sp_px) > 0.0)
        else DEFAULT_EST_SP_PX
    )
    eff_target_sp = max(4.0, float(target_sp_px))

    s_sp = eff_target_sp / max(eff_sp, 1e-3)
    s_w = float(eff_max_w) / float(w)
    s_h = float(eff_max_h) / float(h)
    s_area = math.sqrt(float(area_budget) / float(w * h))
    scale = min(s_sp, s_w, s_h, s_area)

    raw_w = float(w) * scale
    raw_h = float(h) * scale
    target_w = uni_omr._round_mult16(raw_w, min_val=16, max_val=eff_max_w)
    target_h = uni_omr._round_mult16(raw_h, min_val=16, max_val=eff_max_h)

    while target_w * target_h > area_budget and (target_w > 16 or target_h > 16):
        err_w = target_w - raw_w
        err_h = target_h - raw_h
        if target_w > 16 and (target_h <= 16 or err_w > err_h or (err_w == err_h and target_w >= target_h)):
            target_w -= 16
        elif target_h > 16:
            target_h -= 16
        else:
            break

    return target_w, target_h


def crop_system_band_highres(
    rgb_native: Union[np.ndarray, Image.Image],
    sys_y_norm: Any,
    target_sp_px: float = DEFAULT_TARGET_SP_PX,
    est_sp_px: float = DEFAULT_EST_SP_PX,
    max_band_w: int = DEFAULT_MAX_BAND_W,
    max_band_h: int = DEFAULT_MAX_BAND_H,
) -> Tuple[np.ndarray, List[float]]:
    """Crop padded ``[y0 - pad, y1 + pad]`` system band from ``rgb_native`` at ``~16 px/sp``.

    Enforces ``band_w <= max_band_w``, ``band_h <= max_band_h``, and
    ``band_w * band_h <= max_band_w * max_band_h``.

    Returns:
        ``(band_rgb, y_range_norm)`` where ``band_rgb`` is ``uint8`` RGB ``(H, W, 3)``
        and ``y_range_norm`` is ``[y0_norm, y1_norm]`` in ``[0.0, 1.0]``.
    """
    arr = _to_rgb_uint8_array(rgb_native)
    h_nat, w_nat = int(arr.shape[0]), int(arr.shape[1])
    if h_nat <= 0 or w_nat <= 0:
        raise ValueError(f"Empty rgb_native image: {arr.shape}")

    eff_sp = (
        float(est_sp_px)
        if (est_sp_px is not None and math.isfinite(float(est_sp_px)) and float(est_sp_px) > 0.0)
        else DEFAULT_EST_SP_PX
    )
    y0_raw, y1_raw = _coerce_sys_y_bounds(sys_y_norm, img_h=h_nat, est_sp_px=eff_sp)

    band_px_h = max(1, int(round((y1_raw - y0_raw) * float(h_nat))))
    pad_px = max(int(round(2.5 * eff_sp)), int(round(0.10 * float(band_px_h))), 8)

    py0 = max(0, min(h_nat - 1, int(math.floor(y0_raw * float(h_nat))) - pad_px))
    py1 = max(py0 + 1, min(h_nat, int(math.ceil(y1_raw * float(h_nat))) + pad_px))
    y_range_norm = [float(py0) / float(h_nat), float(py1) / float(h_nat)]

    crop_arr = arr[py0:py1, :, :]
    crop_h, crop_w = int(crop_arr.shape[0]), int(crop_arr.shape[1])
    target_w, target_h = _compute_highres_band_dims(
        crop_w,
        crop_h,
        target_sp_px=float(target_sp_px),
        est_sp_px=eff_sp,
        max_band_w=int(max_band_w),
        max_band_h=int(max_band_h),
    )

    if (crop_w, crop_h) == (target_w, target_h):
        return np.ascontiguousarray(crop_arr, dtype=np.uint8), y_range_norm

    crop_pil = Image.fromarray(crop_arr, mode="RGB")
    if target_w > crop_w or target_h > crop_h:
        resized_pil = crop_pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
    else:
        resized_pil = uni_omr._fast_resize_rgb(crop_pil, (target_w, target_h))
    return np.asarray(resized_pil, dtype=np.uint8), y_range_norm


def splice_repaired_bar(
    orig_tokens: Sequence[str],
    sys_idx: int,
    bar_idx: int,
    repaired_sys_tokens: Sequence[str],
) -> Tuple[List[str], bool]:
    """Splice ONLY ``(sys_idx, bar_idx)`` from ``repaired_sys_tokens`` into ``orig_tokens``.

    Accepts the splice ONLY if:
      1. Matching ``bar_idx`` exists in ``repaired_sys_tokens`` (system 0 of the band).
      2. The candidate bar is non-pickup, non-multirest, and has checked voices.
      3. Every non-tab staff & voice in the repaired bar sums to ``expected_beats`` within ``1e-4``.
      4. Staff count (``n_staves``) matches the original bar's staff count (and declared system staff count if set).
      5. Post-splice page verification confirms ``(sys_idx, bar_idx)`` is exact within ``1e-4``
         and zero previously valid bars on the page become broken.
    """
    orig_list = _coerce_tokens(orig_tokens)
    rep_list = _coerce_tokens(repaired_sys_tokens)
    if not orig_list or not rep_list:
        return orig_list, False

    # Strip a stray leading <sys> on a single-system decoded band if present
    while rep_list and rep_list[0] == "<sys>":
        rep_list = rep_list[1:]
    if not rep_list:
        return orig_list, False

    orig_bars, sys_entry_tsig_states = _scan_bars(orig_list, tol=BEAT_EXACT_TOL)
    orig_target = next(
        (b for b in orig_bars if b["sys_idx"] == int(sys_idx) and b["bar_idx"] == int(bar_idx)),
        None,
    )
    if orig_target is None:
        return orig_list, False

    sys_tsig_state = sys_entry_tsig_states.get(int(sys_idx))
    rep_bars, _ = _scan_bars(
        rep_list,
        initial_tsig_state=sys_tsig_state,
        tol=BEAT_EXACT_TOL,
    )
    rep_target = next(
        (b for b in rep_bars if b["sys_idx"] == 0 and b["bar_idx"] == int(bar_idx)),
        None,
    )
    if rep_target is None:
        return orig_list, False

    if rep_target["has_pickup"] or rep_target["is_multirest"]:
        return orig_list, False

    rep_eval = rep_target["beat_eval"]
    if not rep_eval["all_exact"]:
        return orig_list, False

    expected_staves = int(orig_target["n_staves"])
    if int(rep_target["n_staves"]) != expected_staves:
        return orig_list, False
    if (
        orig_target["expected_sys_staves"] is not None
        and int(orig_target["expected_sys_staves"]) == expected_staves
        and int(rep_target["n_staves"]) != int(orig_target["expected_sys_staves"])
    ):
        return orig_list, False

    i0 = int(orig_target["tok_start"])
    i1 = int(orig_target["tok_end"])
    r0 = int(rep_target["tok_start"])
    r1 = int(rep_target["tok_end"])
    rep_bar_toks = rep_list[r0:r1]
    if not rep_bar_toks:
        return orig_list, False

    candidate = orig_list[:i0] + rep_bar_toks + orig_list[i1:]

    # Post-splice whole-page safety gate: target bar must be exact and no sibling valid bar may break.
    cand_bars, _ = _scan_bars(candidate, tol=BEAT_EXACT_TOL)
    cand_target = next(
        (b for b in cand_bars if b["sys_idx"] == int(sys_idx) and b["bar_idx"] == int(bar_idx)),
        None,
    )
    if cand_target is None or not cand_target["beat_eval"]["all_exact"]:
        return orig_list, False
    if int(cand_target["n_staves"]) != expected_staves:
        return orig_list, False

    orig_valid_keys = {
        (b["sys_idx"], b["bar_idx"])
        for b in orig_bars
        if b["beat_eval"]["all_exact"] and (b["sys_idx"], b["bar_idx"]) != (int(sys_idx), int(bar_idx))
    }
    cand_valid_keys = {
        (b["sys_idx"], b["bar_idx"])
        for b in cand_bars
        if b["beat_eval"]["all_exact"]
    }
    if not orig_valid_keys.issubset(cand_valid_keys):
        return orig_list, False

    return candidate, True


def _coerce_decoded_band_tokens(raw_res: Any) -> List[str]:
    if raw_res is None:
        return []
    if isinstance(raw_res, Mapping):
        raw_res = raw_res.get("tokens", [])
    if isinstance(raw_res, str):
        return raw_res.split()
    return [str(t) for t in raw_res]


def repair_broken_bars_highres(
    orig_tokens: Sequence[str],
    rgb_native: Union[np.ndarray, Image.Image, None],
    sys_y_norms: Optional[Sequence[Any]],
    decode_band_fn: Callable[..., Any],
    *,
    est_sp_px: float = DEFAULT_EST_SP_PX,
    target_sp_px: float = DEFAULT_TARGET_SP_PX,
    max_band_w: int = DEFAULT_MAX_BAND_W,
    max_band_h: int = DEFAULT_MAX_BAND_H,
    max_repairs_per_page: int = 3,
) -> Tuple[List[str], Dict[str, Any]]:
    """Repair broken-meter bars via targeted high-res (``scale_id=1``) single-system crops.

    Returns ``(tokens, stats)``. When ``0`` broken bars are detected, returns
    immediately in ``<1 ms`` without cropping or calling ``decode_band_fn``.
    """
    t0 = time.perf_counter()
    cur_tokens = _coerce_tokens(orig_tokens)
    broken_bars = find_broken_meter_bars(cur_tokens)

    stats: Dict[str, Any] = {
        "n_broken_found": len(broken_bars),
        "n_targeted": 0,
        "n_systems_cropped": 0,
        "n_decode_calls": 0,
        "n_repaired": 0,
        "n_rejected": 0,
        "repaired_bars": [],
        "rejected_bars": [],
        "elapsed_ms": 0.0,
    }

    cap = max(0, int(max_repairs_per_page))
    if not broken_bars or cap <= 0 or rgb_native is None or not sys_y_norms:
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return cur_tokens, stats

    rgb_arr = _to_rgb_uint8_array(rgb_native)
    h_nat = int(rgb_arr.shape[0])
    bounds_list = _sys_y_norms_to_bounds_list(
        sys_y_norms,
        img_h=h_nat,
        est_sp_px=float(est_sp_px),
    )

    eligible = [b for b in broken_bars if 0 <= int(b["sys_idx"]) < len(bounds_list)]
    target_bars = eligible[:cap]
    stats["n_targeted"] = len(target_bars)
    if not target_bars:
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return cur_tokens, stats

    bars_by_sys: OrderedDict[int, List[Dict[str, Any]]] = OrderedDict()
    for b in target_bars:
        bars_by_sys.setdefault(int(b["sys_idx"]), []).append(b)

    for s_idx, sys_bars in bars_by_sys.items():
        band_rgb, y_range_norm = crop_system_band_highres(
            rgb_arr,
            bounds_list[s_idx],
            target_sp_px=float(target_sp_px),
            est_sp_px=float(est_sp_px),
            max_band_w=int(max_band_w),
            max_band_h=int(max_band_h),
        )
        stats["n_systems_cropped"] += 1

        raw_band_out = decode_band_fn(
            band_rgb,
            y_range_norm=y_range_norm,
            scale_id=1,
        )
        stats["n_decode_calls"] += 1
        repaired_sys_tokens = _coerce_decoded_band_tokens(raw_band_out)

        for b in sys_bars:
            b_idx = int(b["bar_idx"])
            next_tokens, accepted = splice_repaired_bar(
                cur_tokens,
                s_idx,
                b_idx,
                repaired_sys_tokens,
            )
            bar_rec = {
                "sys_idx": s_idx,
                "bar_idx": b_idx,
                "reason": str(b["reason"]),
            }
            if accepted:
                cur_tokens = next_tokens
                stats["n_repaired"] += 1
                stats["repaired_bars"].append(bar_rec)
            else:
                stats["n_rejected"] += 1
                stats["rejected_bars"].append(bar_rec)

    stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return cur_tokens, stats
