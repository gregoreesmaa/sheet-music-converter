#!/usr/bin/env python3
"""EXP-V3-06: Bar-level verifier-triggered ``past_kvs`` rewind + per-measure Visual-KL.

Zero-training-cost inference decoding algorithm for ``UniOMRv2``:
  1. O(1) incremental ``BarAnchorMonitor`` wrapping ``BekernFullGrammarState``
     that snapshots ``(kv_len, out_len, grammar_state, guard_state, text_span_count)``
     at every ``bar`` / ``<sys>`` boundary.
  2. Dual trigger evaluated at bar close:
     - **Trigger A (Structural Invariant):** meter overflow/underfill (exempting
       valid ``<pickup>`` bars, opening anacrusis, and partial final bars),
       within-system staff-count mismatch, or extreme clef-relative register jump
       (``>= 24`` semitones without an intervening clef change).
     - **Trigger B (Optional Silent-Hallucination Visual-KL):** on suspicious
       high-confidence bars (``mean_prob >= 0.90`` with ``>= 4`` notes, or
       verbatim pitch-contour repeat), lazily catches up a blank-image decoder
       branch ``past_ref`` in one parallel chunk forward and triggers if
       ``mean D_KL(p(.|img) || p(.|blank)) < kl_thr``.
  3. Local rewind via ``UniOMRv2._slice_music_prefix_kvs(past_kvs, 0, anchor.kv_len)``
     and ``k=4`` remaining-beat-constrained bar beam (banning the failed greedy bar,
     capped at ``<= max_rewinds_per_page`` and ``max_bar_toks``), accepting the
     candidate ONLY if it resolves the violation within ``max_lp_drop``.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

import bekern_full
import decode_flags
import grammar
import text_decode_guards


_STEP_TO_SEMITONE: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_ALTER_TO_SEMITONE: Dict[str, int] = {
    "a-2": -2,
    "a-1": -1,
    "a1": 1,
    "a2": 2,
}

# Aligned strictly with grammar.BAR_LIKES (excludes opening "bar-repeat-left").
_BAR_CLOSE_TOKENS: Set[str] = set(grammar.BAR_LIKES)

_DUR_BASE_BEATS: Dict[str, float] = {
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


@dataclass
class BarRewindConfig:
    """Configuration for EXP-V3-06 bar-level KV rewind."""

    enabled: bool = False
    beam_k: int = 4
    max_rewinds_per_page: int = 3
    max_bar_toks: int = 64
    visual_kl_enabled: bool = False
    visual_kl_thr: float = 0.35
    visual_kl_conf_thr: float = 0.90
    max_lp_drop: float = 1.8
    bar_rest_to_pitched_max_lp_drop: float = 1.0
    register_jump_semitones: int = 24
    meter_w: float = 6.0
    voice_w: float = 4.0
    staff_w: float = 3.0
    loop_dice_thr: float = 0.90
    loop_min_toks: int = 8
    cross_sys_loop_enabled: bool = True
    sys_prefix_loop_dice_thr: float = 0.86
    sys_prefix_loop_min_toks: int = 128
    sys_prefix_loop_min_bars: int = 2
    sys_visual_cos_thr: float = 0.85
    zero_bar_eos_enabled: bool = True
    vcd_alpha: float = 0.0
    vcd_beta: float = 0.1
    max_consec_identical_text_spans: int = 8
    max_consec_same_tag_text_spans: int = 16
    max_consec_sys_lyr_text_spans: int = 6
    max_sys_lyr_spans_per_system: int = 6
    max_consec_total_text_spans: int = 24
    max_prior_sys_history: int = 8
    max_consec_identical_dir_spans: int = 6
    max_text_span_anchors_min: int = 32
    max_sys_lyr_anchors_min: int = 16


def _init_rewind_out_extra(
    model: Any,
    router_info: Optional[Dict[str, Any]],
    device: torch.device,
    *,
    aux_enc: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Build base ``out_extra`` dict for ``band_bias_alpha`` / ``eos_progress_gate`` / ``enc_valid_mask`` / ``use_query_spatial_bias``."""
    rinfo = router_info if isinstance(router_info, dict) else {}
    enc_vm = rinfo.get("enc_valid_mask")
    has_enc_vm = enc_vm is not None and not bool(enc_vm.all().item())
    use_qsb = bool(getattr(getattr(model, "cfg", None), "use_query_spatial_bias", False))
    has_ca_moments = rinfo.get("coord_moments_fg") is not None
    if (
        getattr(model, "band_bias_alpha", None) is None
        and getattr(model, "eos_progress_gate", None) is None
        and not has_enc_vm
        and not use_qsb
        and not has_ca_moments
    ):
        return None
    extra: Dict[str, Any] = {
        "sys_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
        "staves_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
    }
    if (
        rinfo.get("vprofile_sys_pred") is not None
        and rinfo.get("vprofile_staves_pred") is not None
    ):
        vp_sys = rinfo["vprofile_sys_pred"]
        vp_st = rinfo["vprofile_staves_pred"]
        extra["vprofile_struct"] = (vp_sys, vp_st)
        extra["band_n_sys_est"] = vp_sys.detach()
    else:
        sc = rinfo.get("sys_count_pred")
        if sc is None and isinstance(aux_enc, dict):
            sc = aux_enc.get("sys_count_pred")
        if sc is not None:
            if isinstance(sc, torch.Tensor):
                extra["band_n_sys_est"] = sc.detach()
            else:
                vals = sc if isinstance(sc, (list, tuple)) else [sc]
                extra["band_n_sys_est"] = torch.tensor(
                    [float(vals[0])], dtype=torch.float32, device=device
                )
    if rinfo.get("mem_y_norm") is not None:
        extra["mem_y_norm"] = rinfo["mem_y_norm"]
    if has_enc_vm and enc_vm is not None:
        extra["enc_valid_mask"] = enc_vm
    if has_ca_moments:
        extra["coord_moments_fg"] = rinfo["coord_moments_fg"]
    return extra


def _step_out_extra(
    base_extra: Optional[Dict[str, Any]],
    *,
    sys_count: int = 0,
    staff_def_count: int = 0,
    device: Optional[torch.device] = None,
    include_ca_stats: bool = True,
) -> Optional[Dict[str, Any]]:
    """Return a fresh shallow copy of ``base_extra`` with updated system/staff offsets."""
    if base_extra is None:
        return None
    out = dict(base_extra)
    out.pop("ca_xy_stats", None)
    if not include_ca_stats:
        out.pop("coord_moments_fg", None)
    dev = device if device is not None else out["sys_emitted_offset"].device
    out["sys_emitted_offset"] = torch.tensor([float(sys_count)], dtype=torch.float32, device=dev)
    out["staves_emitted_offset"] = torch.tensor(
        [float(staff_def_count)], dtype=torch.float32, device=dev
    )
    return out


_REWIND_KNOB_OVERRIDES: contextvars.ContextVar[Optional[Dict[str, float]]] = contextvars.ContextVar(
    "_REWIND_KNOB_OVERRIDES", default=None
)


@contextlib.contextmanager
def override_rewind_knobs(
    *,
    loop_dice_thr: Optional[float] = None,
    max_lp_drop: Optional[float] = None,
    vcd_alpha: Optional[float] = None,
) -> Iterator[None]:
    """Context-local override for ``BarRewindConfig`` knobs (used by eval runners)."""
    overrides: Dict[str, float] = {}
    if loop_dice_thr is not None:
        overrides["loop_dice_thr"] = float(loop_dice_thr)
    if max_lp_drop is not None:
        overrides["max_lp_drop"] = float(max_lp_drop)
    if vcd_alpha is not None:
        overrides["vcd_alpha"] = float(vcd_alpha)
    if not overrides:
        yield
        return
    token = _REWIND_KNOB_OVERRIDES.set(overrides)
    try:
        yield
    finally:
        _REWIND_KNOB_OVERRIDES.reset(token)


def apply_selective_vcd_logits(
    img_logits: torch.Tensor,
    blank_logits: torch.Tensor,
    *,
    alpha: float = 0.4,
    beta: float = 0.1,
    eos_id: Optional[int] = None,
) -> torch.Tensor:
    """Apply Selective Visual Contrastive Decoding (VCD) with APC mask and strict ``eos_id`` exemption.

    Computes ``(1 + alpha) * img_logits - alpha * blank_logits`` restricted to the Adaptive
    Plausibility Constraint (APC) head ``P_img >= beta * max(P_img)``. Tokens outside the
    APC head are masked to ``-inf`` so contrastive subtraction never boosts implausible tail
    tokens. ``eos_id`` is strictly exempt (``vcd_logits[..., eos_id] = img_logits[..., eos_id]``)
    so negative controls and valid ``<eos>`` termination are never suppressed.
    """
    alpha_f = float(alpha)
    if alpha_f <= 0.0:
        return img_logits
    img_f = img_logits.float()
    if not bool(torch.isfinite(img_f).any()):
        return img_logits
    blk_f = blank_logits.float()
    safe_blk = torch.where(torch.isfinite(blk_f), blk_f, img_f)

    probs = F.softmax(img_f, dim=-1)
    max_p = probs.max(dim=-1, keepdim=True).values
    apc_mask = torch.isfinite(img_f) & (probs >= (float(beta) * max_p))

    raw_vcd = (1.0 + alpha_f) * img_f - alpha_f * safe_blk
    vcd_logits = torch.where(apc_mask, raw_vcd, torch.full_like(img_f, float("-inf")))

    if eos_id is not None:
        eid = int(eos_id)
        if 0 <= eid < int(img_f.shape[-1]):
            vcd_logits = vcd_logits.clone()
            vcd_logits[..., eid] = img_f[..., eid]

    return vcd_logits.to(dtype=img_logits.dtype)


def _compute_sys_band_visual_cos_pair(
    images: torch.Tensor,
    prev_sys_idx: int,
    cur_sys_idx: int,
    total_sys_est: Optional[float] = None,
) -> Optional[float]:
    """Compute lightweight cosine similarity between two system image bands."""
    if (
        prev_sys_idx < 0
        or cur_sys_idx <= prev_sys_idx
        or images.ndim != 4
        or int(images.shape[2]) < 16
        or int(images.shape[3]) < 8
    ):
        return None
    gray = images[0].float().mean(dim=0)  # [H, W]
    if float(gray.std().item()) < 1e-4:
        return None
    h_px = int(gray.shape[0])
    n_bands = max(
        int(cur_sys_idx) + 1,
        int(round(float(total_sys_est))) if (total_sys_est is not None and float(total_sys_est) >= 2.0) else (int(cur_sys_idx) + 1),
    )
    band_h = max(4, h_px // n_bands)
    y0_prev = max(0, min(h_px - 4, int(prev_sys_idx) * band_h))
    y1_prev = max(y0_prev + 4, min(h_px, (int(prev_sys_idx) + 1) * band_h))
    y0_cur = max(0, min(h_px - 4, int(cur_sys_idx) * band_h))
    y1_cur = max(y0_cur + 4, min(h_px, (int(cur_sys_idx) + 1) * band_h))

    b_prev = (1.0 - gray[y0_prev:y1_prev, :]).unsqueeze(0).unsqueeze(0)
    b_cur = (1.0 - gray[y0_cur:y1_cur, :]).unsqueeze(0).unsqueeze(0)
    v_prev = F.interpolate(b_prev, size=(16, 64), mode="bilinear", align_corners=False).reshape(-1)
    v_cur = F.interpolate(b_cur, size=(16, 64), mode="bilinear", align_corners=False).reshape(-1)
    n_prev = float(v_prev.norm().item())
    n_cur = float(v_cur.norm().item())
    if n_prev < 1e-6 or n_cur < 1e-6:
        return None
    cos = float(torch.dot(v_prev, v_cur).item()) / (n_prev * n_cur)
    return max(-1.0, min(1.0, cos))


def _compute_sys_band_visual_cos(
    images: torch.Tensor,
    sys_idx: int,
    total_sys_est: Optional[float] = None,
) -> Optional[float]:
    """Compute lightweight cosine similarity between current and previous system image bands.

    Returns ``None`` if ``sys_idx < 1`` or if the input image has near-zero spatial variance
    (e.g. synthetic blank/constant test tensors).
    """
    if sys_idx < 1:
        return None
    return _compute_sys_band_visual_cos_pair(images, int(sys_idx) - 1, int(sys_idx), total_sys_est=total_sys_est)


def effective_max_bar_toks(base_max_bar_toks: int, n_staves: int) -> int:
    """Scale bar beam token budget by staff count for dense T4/T5 orchestral bars."""
    return max(8, int(base_max_bar_toks), 48 * max(1, int(n_staves)))


def _token_sequence_dice(a: Sequence[str], b: Sequence[str]) -> float:
    """Exact order-preserving Dice-normalized LCS similarity in ``[0.0, 1.0]``."""
    if not a or not b:
        return 0.0
    if len(a) == len(b) and list(a) == list(b):
        return 1.0
    if len(a) < len(b):
        a, b = b, a
    if len(a) * len(b) > 250_000:
        counts: Dict[str, int] = {}
        for tok in a:
            counts[tok] = counts.get(tok, 0) + 1
        matched = 0
        for tok in b:
            c = counts.get(tok, 0)
            if c > 0:
                matched += 1
                counts[tok] = c - 1
        return (2.0 * float(matched)) / float(len(a) + len(b))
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
    return (2.0 * float(prev[-1])) / float(len(a) + len(b))


def _has_note_content(toks: Sequence[str]) -> bool:
    """Return True iff sequence contains at least one pitched or unpitched note event."""
    for tok in toks:
        if tok in _STEP_TO_SEMITONE or tok == "unpitched" or tok.startswith("nh-"):
            return True
    return False


def _has_unpitched_content(toks: Sequence[str]) -> bool:
    """Return True iff sequence contains unpitched/percussion note content."""
    for tok in toks:
        if tok == "unpitched" or tok.startswith("nh-"):
            return True
    return False


def _is_tab_clef_tok(tok: str) -> bool:
    """Return True iff ``tok`` declares a TAB staff clef."""
    return tok in grammar.TAB_CLEFS or tok.startswith("clef-TAB") or tok.startswith("clef-T-")


_MUSICAL_HEADER_EXACT: Set[str] = {"<part>", "<staff-def>", "<group>", "<part_name>", "<transpose>"}


def _is_musical_header_tok(tok: str) -> bool:
    return (
        tok in _MUSICAL_HEADER_EXACT
        or tok.startswith("clef-")
        or tok.startswith("key")
        or tok.startswith("time-")
    )


def _is_non_header_musical_tok(tok: str) -> bool:
    """Return True iff ``tok`` is a musical body token (never part of a Layer-0 header)."""
    if not tok:
        return False
    return (
        tok in _DUR_BASE_BEATS
        or tok in _STEP_TO_SEMITONE
        or tok in (
            "rest",
            "bar-rest",
            "chord",
            "<chord>",
            "unpitched",
            "grace",
            "grace-slash",
            "cue",
            "<pickup>",
            "<multirest>",
            "<staff>",
            "tup-open",
        )
        or tok.endswith("-rest")
        or tok.startswith("voice-")
        or tok.startswith("nh-")
        or tok.startswith("multirest-")
        or tok.startswith("tuplet-start")
    )


_SYS_NORM_STRIP_EXACT: Set[str] = {
    "<part>",
    "<staff-def>",
    "<group>",
    "<staff-hidden>",
    "tuning-guitar-std",
    "tuning-lute-ren",
    "brace",
    "bracket",
    "barline",
    "square",
    "line",
    "none",
} | set(bekern_full.TEXT_SPAN_OPEN_TOKENS) | {bekern_full.TEXT_SPAN_CLOSE_TOKEN}


def _normalize_sys_bar_note_toks(toks: Sequence[str]) -> List[str]:
    """Normalize a system token sequence to its bar/note musical body for cross-system loop matching."""
    out: List[str] = []
    skip_n = 0
    after_staff_def = False
    for tok in toks:
        if skip_n > 0:
            skip_n -= 1
            continue
        if tok == "<transpose>":
            skip_n = 2
            after_staff_def = False
            continue
        if tok == "<staff-def>":
            after_staff_def = True
            continue
        if after_staff_def and (tok.startswith("lines-") or tok in ("tuning-guitar-std", "tuning-lute-ren")):
            after_staff_def = False
            continue
        after_staff_def = False
        if (
            tok in _SYS_NORM_STRIP_EXACT
            or tok.startswith("<schema:")
            or tok.startswith("clef-")
            or tok.startswith("key")
            or tok.startswith("time-")
            or tok.startswith("lines-")
        ):
            continue
        if tok in _BAR_CLOSE_TOKENS:
            out.append("bar")
        else:
            out.append(tok)
    return out


def _normalize_bar_note_rhythm_toks(toks: Sequence[str]) -> List[str]:
    """Normalize a single bar's tokens to its musical/rhythm body (stripping headers & text spans)."""
    out: List[str] = []
    skip_n = 0
    after_staff_def = False
    in_txt = False
    for tok in toks:
        if in_txt:
            if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                in_txt = False
            continue
        if tok in bekern_full.TEXT_SPAN_OPEN_TOKENS:
            in_txt = True
            after_staff_def = False
            continue
        if skip_n > 0:
            skip_n -= 1
            continue
        if tok == "<transpose>":
            skip_n = 2
            after_staff_def = False
            continue
        if tok == "<staff-def>":
            after_staff_def = True
            continue
        if after_staff_def and (tok.startswith("lines-") or tok in ("tuning-guitar-std", "tuning-lute-ren")):
            after_staff_def = False
            continue
        after_staff_def = False
        if (
            tok in _SYS_NORM_STRIP_EXACT
            or tok.startswith("<schema:")
            or tok.startswith("clef-")
            or tok.startswith("key")
            or tok.startswith("time-")
            or tok.startswith("lines-")
        ):
            continue
        if tok in _BAR_CLOSE_TOKENS:
            out.append("bar")
        else:
            out.append(tok)
    return out


def _first_n_bars_prefix(norm_toks: Sequence[str], n_bars: int = 2) -> Optional[List[str]]:
    """Return normalized prefix ending at the ``n_bars``-th ``bar`` token, or None if fewer bars."""
    if n_bars <= 0:
        return None
    bars_seen = 0
    for idx, tok in enumerate(norm_toks):
        if tok == "bar":
            bars_seen += 1
            if bars_seen >= n_bars:
                return list(norm_toks[: idx + 1])
    return None


def _is_sys_lyr_open_tag(tok: Optional[str]) -> bool:
    if not tok:
        return False
    return tok == "<sys_lyr>" or (tok.startswith("<sys_lyr:") and tok.endswith(">"))


def _parse_sys_lyr_tag_verse(open_tok: Optional[str]) -> Optional[int]:
    if not open_tok:
        return None
    if open_tok.startswith("<sys_lyr:") and open_tok.endswith(">"):
        inner = open_tok[len("<sys_lyr:") : -1].strip()
        if inner.startswith("v="):
            inner = inner[2:]
        elif inner.startswith("v"):
            inner = inner[1:]
        if inner.isdigit() and int(inner) >= 1:
            return int(inner)
    return None


def _extract_sys_lyr_verse(open_tok: Optional[str], words: Sequence[str]) -> Optional[int]:
    v_tag = _parse_sys_lyr_tag_verse(open_tok)
    if v_tag is not None:
        return v_tag
    for w in words:
        if w.startswith("v=") and w[2:].isdigit():
            return int(w[2:])
        if w.startswith("v") and len(w) >= 2 and w[1:].isdigit():
            return int(w[1:])
        if w.startswith("@"):
            break
    return None


def _trim_excess_text_span_anchors(
    span_bytes: List[int],
    max_anchors: int,
    *,
    max_note_count: Optional[int] = None,
    is_sys_lyr: bool = False,
    max_bare_monotonic_run: int = 8,
) -> Tuple[List[int], bool]:
    """Trim UTF-8 text-span bytes if ``@N`` anchors exceed ``max_anchors`` / ``max_note_count`` or loop monotonically."""
    cap = max(1, int(max_anchors))
    has_bos = bool(span_bytes and int(span_bytes[0]) == bekern_full.TEXT_BOS_ID)
    has_eos = bool(span_bytes and int(span_bytes[-1]) == bekern_full.TEXT_EOS_ID)
    raw = [int(b) for b in span_bytes if 0 <= int(b) < 256]
    if not raw:
        return span_bytes, False
    body_str = bytes(raw).decode("utf-8", errors="ignore")
    words = body_str.split()
    if is_sys_lyr:
        keep_words, trimmed, _ = text_decode_guards.trim_sys_lyr_counting_loop_and_oob(
            words,
            max_note_count=max_note_count,
            max_anchors=cap,
            max_bare_monotonic_run=max_bare_monotonic_run,
        )
    else:
        n_lim = int(max_note_count) if (max_note_count is not None and int(max_note_count) > 0) else None
        anchor_cnt = 0
        keep_words = []
        trimmed = False
        for w in words:
            if w.startswith("@") and len(w) >= 2 and w[1:].isdigit():
                n_val = int(w[1:])
                if anchor_cnt >= cap or n_val >= cap or (n_lim is not None and n_val >= n_lim):
                    trimmed = True
                    break
                anchor_cnt += 1
            keep_words.append(w)
    if not trimmed:
        return span_bytes, False
    new_raw = list(" ".join(keep_words).encode("utf-8"))
    out: List[int] = []
    if has_bos:
        out.append(bekern_full.TEXT_BOS_ID)
    out.extend(new_raw)
    if has_eos:
        out.append(bekern_full.TEXT_EOS_ID)
    return out, True


@dataclass
class BarAnchor:
    """Lightweight O(1) snapshot at a ``bar`` / ``<sys>`` / ``<bos>`` boundary."""

    kv_len: int
    out_len: int
    trigger_id: int
    grammar_state: Any
    guard_state: Optional[Any]
    text_span_count: int
    pending_close: bool
    bar_idx: int
    total_bars: int
    sys_idx: int
    expected_sys_staves: Optional[int]
    prev_bar_median_midi_by_staff: Dict[int, float]
    prev_bar_pitch_contour: Optional[Tuple[int, ...]]
    recent_bars_toks: List[List[str]] = field(default_factory=list)
    cur_sys_toks: List[str] = field(default_factory=list)
    prev_sys_toks: Optional[List[str]] = None
    header_tok_count: int = 0
    tab_staves: Set[int] = field(default_factory=set)
    in_leading_bar_header: bool = False
    consec_text_spans_by_tag: Dict[int, int] = field(default_factory=dict)
    consec_text_spans_total: int = 0
    consec_identical_span_count: int = 0
    last_text_span_sig: Optional[Tuple[int, bytes]] = None
    prior_sys_toks: List[List[str]] = field(default_factory=list)
    prior_sys_norm_toks: List[List[str]] = field(default_factory=list)
    prior_sys_indices: List[int] = field(default_factory=list)
    in_part_name_span: bool = False
    emitted_barline_count: int = 0
    cur_sys_note_count: int = 0
    consec_identical_dir_count: int = 0
    last_closed_dir_payload: Optional[bytes] = None
    cur_text_span_anchor_count: int = 0
    cur_text_span_max_onset: int = -1
    active_text_tag: Optional[str] = None
    active_text_payload_toks: List[str] = field(default_factory=list)
    active_dual_text_payload: Optional[bytes] = None
    header_staff_defs: int = 0
    header_clefs: int = 0
    cur_sys_has_final_bar: bool = False
    post_final_bars_toks: List[List[str]] = field(default_factory=list)
    sys_lyr_spans_in_sys: int = 0
    sys_lyr_verses_seen: Set[int] = field(default_factory=set)
    cur_sys_sys_lyr_payloads: Set[bytes] = field(default_factory=set)
    prev_sys_sys_lyr_payloads: Set[bytes] = field(default_factory=set)
    active_text_verse: Optional[int] = None


def _extract_staff_vcurs_tsig(gs: Any) -> Tuple[List[float], Optional[float]]:
    """Extract active voice durations and active time signature for the current staff in ``gs``."""
    ms = getattr(gs, "music_state", gs)
    tsig = ms._active_tsig() if hasattr(ms, "_active_tsig") else getattr(gs, "tsig", None)
    vcurs = list(getattr(gs, "vcurs", []))
    opened = set(getattr(gs, "opened", set()))
    vcurs_eff = [float(v) for v in vcurs]
    seg_idx = int(getattr(gs, "seg", 0))
    pend_val = float(gs._pending_value()) if hasattr(gs, "_pending_value") else 0.0
    eff_opened = {int(v) - 1 for v in opened if int(v) >= 1}
    if pend_val > 1e-4:
        while len(vcurs_eff) <= seg_idx:
            vcurs_eff.append(0.0)
        vcurs_eff[seg_idx] += pend_val
        eff_opened.add(seg_idx)
    if vcurs_eff and float(vcurs_eff[0]) > 1e-4:
        eff_opened.add(0)
    active_vcurs = [
        float(vcurs_eff[v])
        for v in sorted(eff_opened)
        if 0 <= v < len(vcurs_eff) and float(vcurs_eff[v]) > 1e-4
    ]
    return active_vcurs, (None if tsig is None else float(tsig))


_GROUP_SYMBOLS: Set[str] = {"brace", "bracket", "barline", "square", "line", "none"}


class BarAnchorMonitor:
    """O(1) incremental bar/system monitor wrapping ``BekernFullGrammarState``."""

    def __init__(
        self,
        vocab_size: int = bekern_full.FULL_VOCAB_SIZE,
        strict: bool = False,
        max_tuplet_depth: int = 2,
        cfg: Optional[BarRewindConfig] = None,
        vocab: Optional[Sequence[str]] = None,
    ) -> None:
        if vocab is not None:
            vocab_list = list(vocab)
            self.vocab_size = len(vocab_list)
        else:
            vocab_list = None
            self.vocab_size = int(vocab_size)
        self.cfg = cfg or BarRewindConfig()
        self.is_full = bekern_full.is_bekern_full_vocab_size(self.vocab_size)
        if self.is_full:
            self.grammar_state: Any = bekern_full.BekernFullGrammarState(
                strict=strict,
                max_tuplet_depth=max_tuplet_depth,
                vocab_size=self.vocab_size,
                allow_percussion_tab=True,
            )
            if vocab_list is not None:
                self.id_to_tok = {i: t for i, t in enumerate(vocab_list)}
                self.tok_to_id = {t: i for i, t in enumerate(vocab_list)}
            else:
                self.id_to_tok = bekern_full.FULL_ID_TO_TOKEN
                self.tok_to_id = bekern_full.FULL_TOKEN_TO_ID
        else:
            self.grammar_state = grammar.PrefixState(
                strict=strict,
                max_tuplet_depth=max_tuplet_depth,
                allow_percussion_tab=True,
            )
            if vocab_list is not None:
                self.id_to_tok = {i: t for i, t in enumerate(vocab_list)}
                self.tok_to_id = {t: i for i, t in enumerate(vocab_list)}
            else:
                self.id_to_tok = getattr(grammar, "ID_TO_TOKEN", bekern_full.FULL_ID_TO_TOKEN)
                self.tok_to_id = getattr(grammar, "TOKEN_TO_ID", bekern_full.FULL_TOKEN_TO_ID)

        self.bar_idx: int = 0
        self.total_bars: int = 0
        self.sys_idx: int = 0
        self.expected_sys_staves: Optional[int] = None
        self.prev_bar_median_midi_by_staff: Dict[int, float] = {}
        self.prev_bar_pitch_contour: Optional[Tuple[int, ...]] = None
        self.recent_bars_toks: List[List[str]] = []
        self.cur_sys_toks: List[str] = []
        self.prev_sys_toks: Optional[List[str]] = None
        self.prior_sys_toks: List[List[str]] = []
        self.prior_sys_norm_toks: List[List[str]] = []
        self.prior_sys_indices: List[int] = []
        self.header_tok_count: int = 0
        self.emitted_barline_count: int = 0
        self.cur_sys_note_count: int = 0
        self.last_sys_loop_flagged: bool = False
        self.last_sys_loop_dice: float = 0.0
        self.tab_staves: Set[int] = set()
        self.consec_text_spans_by_tag: Dict[int, int] = {}
        self.consec_text_spans_total: int = 0
        self.consec_identical_span_count: int = 0
        self.last_text_span_sig: Optional[Tuple[int, bytes]] = None
        self.consec_identical_dir_count: int = 0
        self.last_closed_dir_payload: Optional[bytes] = None
        self.cur_text_span_anchor_count: int = 0
        self.cur_text_span_max_onset: int = -1
        self._active_text_tag: Optional[str] = None
        self._active_text_payload_toks: List[str] = []
        self._active_dual_text_payload: Optional[bytes] = None
        self.sys_lyr_spans_in_sys: int = 0
        self.sys_lyr_verses_seen: Set[int] = set()
        self.cur_sys_sys_lyr_payloads: Set[bytes] = set()
        self.prev_sys_sys_lyr_payloads: Set[bytes] = set()
        self._active_text_verse: Optional[int] = None

        # Leading Layer-0 bar header tracking (set True at <bos>/<sys>, cleared permanently on any non-header token)
        self.in_leading_bar_header: bool = True
        self.header_staff_defs: int = 0
        self.header_clefs: int = 0
        self.cur_sys_has_final_bar: bool = False
        self.post_final_bars_toks: List[List[str]] = []
        self.anchor: Optional[BarAnchor] = None
        self._pending_transpose_args: int = 0
        self._in_part_name_span: bool = False
        self._after_staff_def: bool = False
        self._after_group: bool = False

        # Current-bar scratch buffers (cleared on every bar close / rewind)
        self.cur_bar_has_pickup: bool = False
        self.cur_bar_is_multirest: bool = False
        self.conflicting_staves: Set[int] = set()
        self.cur_bar_clef_changed: Set[int] = set()
        self.cur_bar_pitches_by_staff: Dict[int, List[int]] = {}
        self.cur_bar_all_pitches: List[int] = []
        self.cur_bar_completed_staves: List[Tuple[List[float], Optional[float]]] = []
        self.cur_bar_ids: List[int] = []
        self.cur_bar_toks: List[str] = []
        self.cur_bar_probs: List[float] = []
        self.cur_bar_logprobs: List[float] = []
        self.cur_bar_note_positions: List[int] = []  # indices within cur_bar_ids
        self.cur_bar_step_logits: List[torch.Tensor] = []  # kept only when visual_kl_enabled
        self._pending_step: Optional[str] = None
        self._pending_acc: int = 0
        self._last_pitch_staff: Optional[int] = None

    def tok_str(self, tok_id: int) -> str:
        return self.id_to_tok.get(int(tok_id), "")

    def in_text_span(self) -> bool:
        return bool(
            getattr(self.grammar_state, "in_text_span", False)
            or self._active_text_tag is not None
        )

    def current_staff_idx(self) -> int:
        ms = getattr(self.grammar_state, "music_state", self.grammar_state)
        return int(getattr(ms, "staves_in_bar", 0))

    @property
    def staves_in_cur_bar(self) -> int:
        """Number of ``<staff>`` separators already emitted in the current in-progress bar."""
        return max(self.current_staff_idx(), len(self.cur_bar_completed_staves))

    def current_tsig(self) -> Optional[float]:
        return getattr(self.grammar_state, "tsig", None)

    def reset_bar_buffers(self) -> None:
        self.cur_bar_has_pickup = False
        self.cur_bar_is_multirest = False
        self.conflicting_staves.clear()
        self.cur_bar_clef_changed.clear()
        self.cur_bar_pitches_by_staff.clear()
        self.cur_bar_all_pitches.clear()
        self.cur_bar_completed_staves.clear()
        self.cur_bar_ids.clear()
        self.cur_bar_toks.clear()
        self.cur_bar_probs.clear()
        self.cur_bar_logprobs.clear()
        self.cur_bar_note_positions.clear()
        self.cur_bar_step_logits.clear()
        self._pending_step = None
        self._pending_acc = 0
        self._last_pitch_staff = None

    def snapshot_anchor(
        self,
        *,
        kv_len: int,
        out_len: int,
        trigger_id: int,
        guard_state: Optional[Any],
        text_span_count: int,
        pending_close: bool,
    ) -> BarAnchor:
        return BarAnchor(
            kv_len=int(kv_len),
            out_len=int(out_len),
            trigger_id=int(trigger_id),
            grammar_state=self.grammar_state.copy(),
            guard_state=copy.deepcopy(guard_state) if guard_state is not None else None,
            text_span_count=int(text_span_count),
            pending_close=bool(pending_close),
            bar_idx=int(self.bar_idx),
            total_bars=int(self.total_bars),
            sys_idx=int(self.sys_idx),
            expected_sys_staves=self.expected_sys_staves,
            prev_bar_median_midi_by_staff=dict(self.prev_bar_median_midi_by_staff),
            prev_bar_pitch_contour=self.prev_bar_pitch_contour,
            recent_bars_toks=[list(b) for b in self.recent_bars_toks],
            cur_sys_toks=list(self.cur_sys_toks),
            prev_sys_toks=list(self.prev_sys_toks) if self.prev_sys_toks is not None else None,
            header_tok_count=int(self.header_tok_count),
            tab_staves=set(self.tab_staves),
            in_leading_bar_header=bool(self.in_leading_bar_header),
            consec_text_spans_by_tag=dict(self.consec_text_spans_by_tag),
            consec_text_spans_total=int(self.consec_text_spans_total),
            consec_identical_span_count=int(self.consec_identical_span_count),
            last_text_span_sig=self.last_text_span_sig,
            prior_sys_toks=[list(s) for s in self.prior_sys_toks],
            prior_sys_norm_toks=[list(s) for s in self.prior_sys_norm_toks],
            prior_sys_indices=list(self.prior_sys_indices),
            in_part_name_span=bool(self._in_part_name_span),
            emitted_barline_count=int(self.emitted_barline_count),
            cur_sys_note_count=int(self.cur_sys_note_count),
            consec_identical_dir_count=int(self.consec_identical_dir_count),
            last_closed_dir_payload=self.last_closed_dir_payload,
            cur_text_span_anchor_count=int(self.cur_text_span_anchor_count),
            cur_text_span_max_onset=int(self.cur_text_span_max_onset),
            active_text_tag=self._active_text_tag,
            active_text_payload_toks=list(self._active_text_payload_toks),
            active_dual_text_payload=self._active_dual_text_payload,
            header_staff_defs=int(self.header_staff_defs),
            header_clefs=int(self.header_clefs),
            cur_sys_has_final_bar=bool(self.cur_sys_has_final_bar),
            post_final_bars_toks=[list(b) for b in self.post_final_bars_toks],
            sys_lyr_spans_in_sys=int(self.sys_lyr_spans_in_sys),
            sys_lyr_verses_seen=set(self.sys_lyr_verses_seen),
            cur_sys_sys_lyr_payloads=set(self.cur_sys_sys_lyr_payloads),
            prev_sys_sys_lyr_payloads=set(self.prev_sys_sys_lyr_payloads),
            active_text_verse=self._active_text_verse,
        )

    def restore_anchor(self, anchor: BarAnchor) -> Optional[Any]:
        self.grammar_state = anchor.grammar_state.copy()
        self.bar_idx = int(anchor.bar_idx)
        self.total_bars = int(anchor.total_bars)
        self.sys_idx = int(anchor.sys_idx)
        self.expected_sys_staves = anchor.expected_sys_staves
        self.prev_bar_median_midi_by_staff = dict(anchor.prev_bar_median_midi_by_staff)
        self.prev_bar_pitch_contour = anchor.prev_bar_pitch_contour
        self.recent_bars_toks = [list(b) for b in anchor.recent_bars_toks]
        self.cur_sys_toks = list(anchor.cur_sys_toks)
        self.prev_sys_toks = list(anchor.prev_sys_toks) if anchor.prev_sys_toks is not None else None
        self.prior_sys_toks = [list(s) for s in anchor.prior_sys_toks]
        self.prior_sys_norm_toks = [list(s) for s in anchor.prior_sys_norm_toks]
        self.prior_sys_indices = list(anchor.prior_sys_indices)
        self.header_tok_count = int(anchor.header_tok_count)
        self.tab_staves = set(anchor.tab_staves)
        self.in_leading_bar_header = bool(anchor.in_leading_bar_header)
        self._in_part_name_span = bool(anchor.in_part_name_span)
        self.emitted_barline_count = int(anchor.emitted_barline_count)
        self.cur_sys_note_count = int(anchor.cur_sys_note_count)
        self.consec_text_spans_by_tag = dict(anchor.consec_text_spans_by_tag)
        self.consec_text_spans_total = int(anchor.consec_text_spans_total)
        self.consec_identical_span_count = int(anchor.consec_identical_span_count)
        self.last_text_span_sig = anchor.last_text_span_sig
        self.consec_identical_dir_count = int(anchor.consec_identical_dir_count)
        self.last_closed_dir_payload = anchor.last_closed_dir_payload
        self.cur_text_span_anchor_count = int(anchor.cur_text_span_anchor_count)
        self.cur_text_span_max_onset = int(anchor.cur_text_span_max_onset)
        self._active_text_tag = anchor.active_text_tag
        self._active_text_payload_toks = list(anchor.active_text_payload_toks)
        self._active_dual_text_payload = anchor.active_dual_text_payload
        self.header_staff_defs = int(anchor.header_staff_defs)
        self.header_clefs = int(anchor.header_clefs)
        self.cur_sys_has_final_bar = bool(anchor.cur_sys_has_final_bar)
        self.post_final_bars_toks = [list(b) for b in anchor.post_final_bars_toks]
        self.sys_lyr_spans_in_sys = int(anchor.sys_lyr_spans_in_sys)
        self.sys_lyr_verses_seen = set(anchor.sys_lyr_verses_seen)
        self.cur_sys_sys_lyr_payloads = set(anchor.cur_sys_sys_lyr_payloads)
        self.prev_sys_sys_lyr_payloads = set(anchor.prev_sys_sys_lyr_payloads)
        self._active_text_verse = anchor.active_text_verse
        self.reset_bar_buffers()
        return copy.deepcopy(anchor.guard_state) if anchor.guard_state is not None else None

    def reset_consec_text_spans(self) -> None:
        self.consec_text_spans_by_tag.clear()
        self.consec_text_spans_total = 0
        self.consec_identical_span_count = 0
        self.last_text_span_sig = None

    def record_text_span_open(self, open_tid: int, payload: bytes = b"") -> None:
        tid = int(open_tid)
        self.consec_text_spans_by_tag[tid] = self.consec_text_spans_by_tag.get(tid, 0) + 1
        self.consec_text_spans_total += 1
        sig = (tid, bytes(payload))
        self._active_dual_text_payload = bytes(payload)
        if self.last_text_span_sig == sig:
            self.consec_identical_span_count += 1
        else:
            self.last_text_span_sig = sig
            self.consec_identical_span_count = 1
        tok = self.tok_str(tid)
        if _is_sys_lyr_open_tag(tok) and payload:
            words = bytes(payload).decode("utf-8", errors="ignore").split()
            v = _extract_sys_lyr_verse(tok, words)
            if v is not None:
                self.sys_lyr_verses_seen.add(v)
            if words:
                norm_p = " ".join(words).encode("utf-8")
                self.cur_sys_sys_lyr_payloads.add(norm_p)

    def text_span_anchor_cap(self, tag: Optional[str] = None) -> int:
        eff_tag = tag if tag is not None else self._active_text_tag
        if _is_sys_lyr_open_tag(eff_tag):
            base = min(
                max(1, int(self.cfg.max_text_span_anchors_min)),
                max(1, int(self.cfg.max_sys_lyr_anchors_min)),
            )
            return max(base, int(self.cur_sys_note_count))
        base = max(1, int(self.cfg.max_text_span_anchors_min))
        return max(base, 2 * int(self.cur_sys_note_count))

    def should_force_close_text_span(self) -> bool:
        if not self.in_text_span():
            return False
        cap = self.text_span_anchor_cap(self._active_text_tag)
        if self.cur_text_span_anchor_count >= cap or self.cur_text_span_max_onset >= cap:
            return True
        if _is_sys_lyr_open_tag(self._active_text_tag):
            if self.cur_sys_note_count > 0 and self.cur_text_span_max_onset >= int(self.cur_sys_note_count):
                return True
            if self._active_text_verse is not None and self._active_text_verse in self.sys_lyr_verses_seen:
                return True
            if self._active_text_payload_toks and text_decode_guards.has_bare_monotonic_onset_loop(
                self._active_text_payload_toks, min_run=8
            ):
                return True
        return False

    def _sys_lyr_open_ids(self) -> Set[int]:
        out: Set[int] = set()
        for tid in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
            itid = int(tid)
            if 0 <= itid < self.vocab_size and _is_sys_lyr_open_tag(self.tok_str(itid)):
                out.add(itid)
        return out

    def should_suppress_sys_lyr_span(
        self,
        open_tok: str,
        span_words: Sequence[str],
        *,
        stripped_all_anchors: bool = False,
    ) -> bool:
        """Return True iff a decoded ``<sys_lyr>`` span is OOB-empty, duplicate-verse, or cross-system loop."""
        if not _is_sys_lyr_open_tag(open_tok):
            return False
        if stripped_all_anchors:
            return True
        v = _extract_sys_lyr_verse(open_tok, span_words)
        if v is not None and v in self.sys_lyr_verses_seen:
            return True
        has_anchor = any(w.startswith("@") and len(w) >= 2 and w[1:].isdigit() for w in span_words)
        norm_p = " ".join(span_words).encode("utf-8") if span_words else b""
        if norm_p and has_anchor and norm_p in self.cur_sys_sys_lyr_payloads:
            return True
        if (
            norm_p
            and norm_p in self.prev_sys_sys_lyr_payloads
            and text_decode_guards.is_monotonic_sys_lyr_counting_loop(span_words, min_run=4)
        ):
            return True
        return False

    def suppressed_text_span_open_ids(self) -> Set[int]:
        """Return text-span open token IDs to suppress due to consecutive/per-system text-span loops."""
        if not self.is_full:
            return set()
        max_total = int(self.cfg.max_consec_total_text_spans)
        if max_total > 0 and self.consec_text_spans_total >= max_total:
            return {
                int(t)
                for t in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS
                if 0 <= int(t) < self.vocab_size
            }
        out: Set[int] = set()
        max_same = int(self.cfg.max_consec_same_tag_text_spans)
        max_consec_lyr = int(self.cfg.max_consec_sys_lyr_text_spans)
        eff_max_lyr = (
            min(max_same, max_consec_lyr)
            if (max_same > 0 and max_consec_lyr > 0)
            else (max_consec_lyr if max_consec_lyr > 0 else max_same)
        )
        consec_lyr_total = 0
        for tid, cnt in self.consec_text_spans_by_tag.items():
            itid = int(tid)
            if not (0 <= itid < self.vocab_size):
                continue
            if _is_sys_lyr_open_tag(self.tok_str(itid)):
                consec_lyr_total += cnt
            elif max_same > 0 and cnt >= max_same:
                out.add(itid)
        if eff_max_lyr > 0 and consec_lyr_total >= eff_max_lyr:
            out.update(self._sys_lyr_open_ids())
        max_sys_lyr = int(self.cfg.max_sys_lyr_spans_per_system)
        if max_sys_lyr > 0 and self.sys_lyr_spans_in_sys >= max_sys_lyr:
            out.update(self._sys_lyr_open_ids())
        if self.sys_lyr_verses_seen:
            for ltid in self._sys_lyr_open_ids():
                lv = _parse_sys_lyr_tag_verse(self.tok_str(ltid))
                if lv is not None and lv in self.sys_lyr_verses_seen:
                    out.add(ltid)
        max_ident = int(self.cfg.max_consec_identical_text_spans)
        if (
            max_ident > 0
            and self.last_text_span_sig is not None
            and self.consec_identical_span_count >= max_ident
        ):
            tid = int(self.last_text_span_sig[0])
            if 0 <= tid < self.vocab_size:
                out.add(tid)
        dir_tid = self.tok_to_id.get("<dir>")
        max_ident_dir = int(self.cfg.max_consec_identical_dir_spans)
        if (
            dir_tid is not None
            and 0 <= int(dir_tid) < self.vocab_size
            and max_ident_dir > 0
            and self.consec_identical_dir_count >= max_ident_dir
        ):
            out.add(int(dir_tid))
        return out

    def compute_bar_errors(
        self,
        bar_tok: str = "bar",
        *,
        grammar_state_override: Optional[Any] = None,
        has_pickup_override: Optional[bool] = None,
        pitches_by_staff_override: Optional[Dict[int, List[int]]] = None,
        clef_changed_override: Optional[Set[int]] = None,
        completed_staves_override: Optional[Sequence[Tuple[Sequence[float], Optional[float]]]] = None,
        extra_prior_staves: int = 0,
    ) -> Dict[str, float]:
        """Compute structural invariant errors at bar close BEFORE stepping ``bar_tok``."""
        gs = grammar_state_override if grammar_state_override is not None else self.grammar_state
        ms = getattr(gs, "music_state", gs)
        staves_in_bar = int(getattr(ms, "staves_in_bar", 0))
        has_pickup = self.cur_bar_has_pickup if has_pickup_override is None else bool(has_pickup_override)

        # 1. Meter error & voice mismatch across ALL staves (completed staves 0..K-2 + current staff K-1).
        # Note: PrefixState holds the final note's duration in _pending_value() until
        # `bar`/`<staff>` is stepped, and PrefixState.opened is 1-based while vcurs/seg are 0-based.
        if completed_staves_override is not None:
            prev_staves: List[Tuple[Sequence[float], Optional[float]]] = list(completed_staves_override)
        elif grammar_state_override is not None:
            prev_staves = []
        else:
            prev_staves = list(self.cur_bar_completed_staves)
        all_staves = prev_staves + [_extract_staff_vcurs_tsig(gs)]

        meter_err = 0.0
        voice_err = 0.0
        conflicting_staves: Set[int] = set()
        for st_idx, (active_vcurs, tsig) in enumerate(all_staves):
            if st_idx in self.tab_staves:
                continue
            if active_vcurs and tsig is not None and float(tsig) > 0.0:
                ts = float(tsig)
                # Exempt legitimate underfilled pickup / opening anacrusis / partial final bar
                is_exempt_underfill = (
                    has_pickup
                    or (self.total_bars == 0 and max(active_vcurs) < ts - 1e-3)
                    or (bar_tok == "bar-light-heavy" and max(active_vcurs) < ts - 1e-3)
                )
                st_meter_err = 0.0
                for vc in active_vcurs:
                    diff = float(vc) - ts
                    if diff > 0.05:
                        st_meter_err += abs(diff)
                    elif diff < -0.05 and not is_exempt_underfill:
                        st_meter_err += abs(diff)
                if st_meter_err > 1e-3:
                    conflicting_staves.add(st_idx)
                    meter_err += st_meter_err
                if len(active_vcurs) > 1:
                    st_voice_err = float(max(active_vcurs) - min(active_vcurs))
                    if st_voice_err > 0.05:
                        voice_err += st_voice_err

        if grammar_state_override is None:
            self.conflicting_staves = conflicting_staves

        # 2. Within-system staff-count mismatch (exempt collapsed <multirest> bars!)
        n_staves = staves_in_bar + max(0, int(extra_prior_staves)) + 1
        staff_err = 0.0
        if (
            not self.cur_bar_is_multirest
            and self.expected_sys_staves is not None
            and n_staves != self.expected_sys_staves
        ):
            staff_err = float(abs(n_staves - self.expected_sys_staves))

        # 3. Clef-relative register jump (>= register_jump_semitones without intervening clef change)
        pitches_map = (
            self.cur_bar_pitches_by_staff
            if pitches_by_staff_override is None
            else pitches_by_staff_override
        )
        clef_chg = self.cur_bar_clef_changed if clef_changed_override is None else clef_changed_override
        max_reg_jump = 0.0
        for st_idx, plist in pitches_map.items():
            if st_idx in clef_chg or len(plist) < 2:
                continue
            prev_med = self.prev_bar_median_midi_by_staff.get(st_idx)
            if prev_med is None:
                continue
            cur_med = float(sorted(plist)[len(plist) // 2])
            jump = abs(cur_med - prev_med)
            if jump > max_reg_jump:
                max_reg_jump = jump

        return {
            "meter_err": float(meter_err),
            "voice_err": float(voice_err),
            "staff_err": float(staff_err),
            "max_reg_jump": float(max_reg_jump),
            "n_staves": float(n_staves),
        }

    def evaluate_sys_loop(
        self,
        sys_visual_cos: Optional[float] = None,
        sys_visual_cos_pair_fn: Optional[Any] = None,
    ) -> Tuple[bool, float]:
        """Check whether current ``<sys>`` block has token-sequence Dice >= ``loop_dice_thr`` with any prior ``<sys>``.

        Compares both raw and normalized bar/note token sequences against up to
        ``cfg.max_prior_sys_history`` prior systems. When ``sys_visual_cos`` (or
        ``sys_visual_cos_pair_fn``) is provided, applies the visual-band cosine gate
        (``cfg.sys_visual_cos_thr``, default ``0.85``): visually identical system bands
        (``cos >= 0.85``, real musical repeats) are NOT flagged as copy-loops, while
        visually distinct bands emitting identical tokens ARE flagged.
        """
        if not self.cfg.cross_sys_loop_enabled:
            return False, 0.0
        min_toks = max(1, int(self.cfg.loop_min_toks))
        cur_raw = self.cur_sys_toks
        if not _has_note_content(cur_raw):
            return False, 0.0
        cur_norm = _normalize_sys_bar_note_toks(cur_raw)

        if self.prior_sys_toks:
            priors = list(zip(self.prior_sys_toks, self.prior_sys_norm_toks, self.prior_sys_indices))
        elif self.prev_sys_toks is not None:
            priors = [
                (
                    self.prev_sys_toks,
                    _normalize_sys_bar_note_toks(self.prev_sys_toks),
                    max(0, int(self.sys_idx) - 1),
                )
            ]
        else:
            return False, 0.0

        thr = float(self.cfg.loop_dice_thr)
        pref_thr = float(self.cfg.sys_prefix_loop_dice_thr)
        pref_min_toks = max(1, int(self.cfg.sys_prefix_loop_min_toks))
        pref_min_bars = max(1, int(self.cfg.sys_prefix_loop_min_bars))
        cur_2b = _first_n_bars_prefix(cur_norm, pref_min_bars)
        best_dice = 0.0
        n_priors = len(priors)
        for idx in range(n_priors - 1, -1, -1):
            prev_raw, prev_norm, prev_sys_idx = priors[idx]
            dice_raw = (
                _token_sequence_dice(cur_raw, prev_raw)
                if (len(cur_raw) >= min_toks and len(prev_raw) >= min_toks)
                else 0.0
            )
            dice_norm = (
                _token_sequence_dice(cur_norm, prev_norm)
                if (len(cur_norm) >= min_toks and len(prev_norm) >= min_toks)
                else 0.0
            )
            dice_whole = max(dice_raw, dice_norm)
            dice_pref = 0.0
            if cur_2b is not None and len(cur_norm) >= pref_min_toks and len(prev_norm) >= pref_min_toks:
                dice_pref = max(
                    dice_pref,
                    _token_sequence_dice(cur_norm[:pref_min_toks], prev_norm[:pref_min_toks]),
                )
                k_cmp = min(len(cur_norm), len(prev_norm))
                if k_cmp > pref_min_toks:
                    dice_pref = max(
                        dice_pref,
                        _token_sequence_dice(cur_norm[:k_cmp], prev_norm[:k_cmp]),
                    )
            if cur_2b is not None and len(cur_2b) >= max(min_toks, 16) and _has_note_content(cur_2b):
                prev_2b = _first_n_bars_prefix(prev_norm, pref_min_bars)
                if prev_2b is not None and len(prev_2b) >= max(min_toks, 16):
                    dice_pref = max(dice_pref, _token_sequence_dice(cur_2b, prev_2b))

            dice = max(dice_whole, dice_pref)
            if dice > best_dice:
                best_dice = dice
            hit_whole = dice_whole >= thr
            hit_pref = dice_pref >= pref_thr
            if not (hit_whole or hit_pref):
                continue
            pair_cos: Optional[float] = None
            if idx == n_priors - 1 and sys_visual_cos is not None:
                pair_cos = sys_visual_cos
            elif sys_visual_cos_pair_fn is not None:
                pair_cos = sys_visual_cos_pair_fn(int(prev_sys_idx), int(self.sys_idx))
            if pair_cos is not None and math.isfinite(float(pair_cos)):
                if float(pair_cos) >= float(self.cfg.sys_visual_cos_thr):
                    continue
            return True, float(dice_whole if hit_whole else dice_pref)
        return False, float(best_dice)

    def consecutive_identical_bars(self) -> int:
        """Count trailing consecutive identical normalized non-rest bars including ``cur_bar_toks``."""
        all_bars = list(self.recent_bars_toks) + ([list(self.cur_bar_toks)] if self.cur_bar_toks else [])
        if not all_bars:
            return 0
        cur_norm = _normalize_bar_note_rhythm_toks(all_bars[-1])
        if len(cur_norm) < 2 or not _has_note_content(cur_norm):
            return 0
        cnt = 1
        for prev_b in reversed(all_bars[:-1]):
            if _normalize_bar_note_rhythm_toks(prev_b) == cur_norm:
                cnt += 1
            else:
                break
        return cnt

    def evaluate_bar_loop(self) -> Tuple[Optional[str], float]:
        """Check post-final-bar continuation, 1-bar/2-bar verbatim loop, or 4-bar unpitched percussion cycle."""
        if not self.cfg.cross_sys_loop_enabled:
            return None, 0.0
        thr = float(self.cfg.loop_dice_thr)
        min_toks = max(1, int(self.cfg.loop_min_toks))
        # (a0) Post-`bar-light-heavy` continuation loop: >= 2 identical or rest bars without <sys>
        if self.cur_sys_has_final_bar and self.cur_bar_toks:
            post_bars = list(self.post_final_bars_toks) + [list(self.cur_bar_toks)]
            if len(post_bars) >= 2:
                n_rest_bars = sum(1 for b in post_bars if not _has_note_content(b))
                if not _has_note_content(self.cur_bar_toks) and n_rest_bars >= 2:
                    return "post_final_bar_loop", 1.0
                norm_post = [_normalize_bar_note_rhythm_toks(b) for b in post_bars]
                cur_np = norm_post[-1]
                if len(cur_np) >= 2 and any(cur_np == prev_np for prev_np in norm_post[:-1]):
                    return "post_final_bar_loop", 1.0
        # (a0b) 1-bar verbatim repetition loop: >= 3 consecutive identical non-rest bars
        all_bars = list(self.recent_bars_toks) + ([list(self.cur_bar_toks)] if self.cur_bar_toks else [])
        if len(all_bars) >= 3:
            b0 = _normalize_bar_note_rhythm_toks(all_bars[-3])
            b1 = _normalize_bar_note_rhythm_toks(all_bars[-2])
            b2 = _normalize_bar_note_rhythm_toks(all_bars[-1])
            if len(b2) >= 2 and _has_note_content(b2) and b0 == b1 == b2:
                return "loop_1bar", 1.0
        # (a1) Last 2 bars vs immediately preceding 2-bar window
        if len(self.recent_bars_toks) >= 3:
            cur_2bar = self.recent_bars_toks[-1] + list(self.cur_bar_toks)
            prev_2bar = self.recent_bars_toks[-3] + self.recent_bars_toks[-2]
            if (
                len(cur_2bar) >= min_toks
                and len(prev_2bar) >= min_toks
                and _has_note_content(cur_2bar)
            ):
                dice_2bar = _token_sequence_dice(cur_2bar, prev_2bar)
                if dice_2bar >= thr:
                    return "loop_2bar", float(dice_2bar)
        # (a1b) 4-bar unpitched percussion cycle repeated >= 3 times (12 consecutive bars)
        if len(all_bars) >= 12:
            blk0 = [t for b in all_bars[-12:-8] for t in b]
            blk1 = [t for b in all_bars[-8:-4] for t in b]
            blk2 = [t for b in all_bars[-4:] for t in b]
            if (
                len(blk0) >= min_toks
                and len(blk1) >= min_toks
                and len(blk2) >= min_toks
                and _has_unpitched_content(blk2)
            ):
                d01 = _token_sequence_dice(blk0, blk1)
                d12 = _token_sequence_dice(blk1, blk2)
                if d01 >= thr and d12 >= thr:
                    return "loop_4bar", float(min(d01, d12))
        return None, 0.0

    def evaluate_loop_trigger(
        self,
        sys_visual_cos: Optional[float] = None,
        sys_visual_cos_pair_fn: Optional[Any] = None,
    ) -> Tuple[Optional[str], float]:
        """Check 2-bar/4-bar verbatim loop or cross-system verbatim loop (Dice >= ``loop_dice_thr``)."""
        if not self.cfg.cross_sys_loop_enabled:
            return None, 0.0
        bar_reason, bar_dice = self.evaluate_bar_loop()
        if bar_reason is not None:
            return bar_reason, bar_dice
        # (a2) Current <sys> block vs prior <sys> blocks
        sys_flagged, dice_sys = self.evaluate_sys_loop(
            sys_visual_cos=sys_visual_cos,
            sys_visual_cos_pair_fn=sys_visual_cos_pair_fn,
        )
        if sys_flagged:
            return "cross_sys_loop", float(dice_sys)
        return None, 0.0

    def evaluate_zero_bar_eos(self, decoded_toks: Optional[Sequence[str]] = None) -> bool:
        """Return True when ``<eos>`` is proposed with 0 emitted bars after a non-empty musical header."""
        if not self.cfg.zero_bar_eos_enabled:
            return False
        if self.total_bars > 0 or self.emitted_barline_count > 0:
            return False
        if any(t in _BAR_CLOSE_TOKENS for t in self.cur_sys_toks):
            return False
        if any(t in _BAR_CLOSE_TOKENS for t in self.cur_bar_toks):
            return False
        if any(t in _BAR_CLOSE_TOKENS for s in self.prior_sys_toks for t in s):
            return False
        if decoded_toks is not None and any(t in _BAR_CLOSE_TOKENS for t in decoded_toks):
            return False
        return self.header_tok_count > 0

    def evaluate_trigger_a(
        self,
        bar_tok: str = "bar",
        sys_visual_cos: Optional[float] = None,
        sys_visual_cos_pair_fn: Optional[Any] = None,
    ) -> Tuple[Optional[str], Dict[str, float]]:
        errs = self.compute_bar_errors(bar_tok=bar_tok)
        if errs["meter_err"] > 1e-3:
            return "meter", errs
        if errs["staff_err"] > 0.0:
            return "staff", errs
        if errs["max_reg_jump"] >= float(self.cfg.register_jump_semitones):
            return "register", errs
        loop_reason, loop_dice = self.evaluate_loop_trigger(
            sys_visual_cos=sys_visual_cos,
            sys_visual_cos_pair_fn=sys_visual_cos_pair_fn,
        )
        if loop_reason is not None:
            errs["loop_dice"] = float(loop_dice)
            return loop_reason, errs
        return None, errs

    def should_check_visual_kl(self) -> bool:
        if not self.cfg.visual_kl_enabled or float(self.cfg.visual_kl_thr) <= 0.0:
            return False
        if self.tab_staves:
            return False
        if len(self.cur_bar_all_pitches) < 4 or not self.cur_bar_probs:
            return False
        mean_prob = sum(self.cur_bar_probs) / max(1, len(self.cur_bar_probs))
        if mean_prob >= float(self.cfg.visual_kl_conf_thr):
            return True
        if (
            self.prev_bar_pitch_contour is not None
            and len(self.cur_bar_all_pitches) == len(self.prev_bar_pitch_contour)
            and tuple(self.cur_bar_all_pitches) == self.prev_bar_pitch_contour
        ):
            return True
        return False

    def _close_leading_header(self) -> None:
        """Close the leading Layer-0 header and lock ``expected_sys_staves`` when ``>= 2`` staves were declared."""
        self.in_leading_bar_header = False
        self._in_part_name_span = False
        self._pending_transpose_args = 0
        self._after_staff_def = False
        self._after_group = False
        declared_staves = max(int(self.header_staff_defs), int(self.header_clefs))
        if declared_staves >= 2 and self.expected_sys_staves is None:
            self.expected_sys_staves = declared_staves

    def _advance_leading_header_state(self, tok: str, *, in_txt: Optional[bool] = None) -> bool:
        """Advance leading Layer-0 header tracking on ``tok``; return True if a header unit completed."""
        should_snapshot_hdr = False
        if not self.in_leading_bar_header:
            return False
        if tok in ("<bos>", "<pad>", "<eos>"):
            return False
        if tok in _BAR_CLOSE_TOKENS:
            return False
        eff_in_txt = self.in_text_span() if in_txt is None else bool(in_txt)
        if not eff_in_txt and _is_non_header_musical_tok(tok):
            self._close_leading_header()
            return False
        if self._in_part_name_span:
            if tok == "</text_span>":
                self._in_part_name_span = False
                should_snapshot_hdr = True
        elif self._pending_transpose_args > 0:
            self._pending_transpose_args -= 1
            if self._pending_transpose_args == 0:
                should_snapshot_hdr = True
        elif tok == "<part_name>":
            self._in_part_name_span = True
            self._after_staff_def = False
            self._after_group = False
        elif tok == "<transpose>":
            self._pending_transpose_args = 2
            self._after_staff_def = False
            self._after_group = False
        elif tok.startswith("<schema:") or tok.startswith("clef-") or tok.startswith("key") or tok.startswith("time-") or tok == "<part>":
            if tok.startswith("clef-"):
                self.header_clefs += 1
            self._after_staff_def = False
            self._after_group = False
            should_snapshot_hdr = True
        elif tok == "<staff-def>":
            self._after_staff_def = True
            self._after_group = False
            self.header_staff_defs += 1
            should_snapshot_hdr = True
        elif self._after_staff_def and (tok.startswith("lines-") or tok in ("tuning-guitar-std", "tuning-lute-ren")):
            self._after_staff_def = False
            should_snapshot_hdr = True
        elif tok == "<group>":
            self._after_group = True
            self._after_staff_def = False
            should_snapshot_hdr = True
        elif self._after_group and tok in _GROUP_SYMBOLS:
            self._after_group = False
            should_snapshot_hdr = True
        elif tok == "<sys>":
            should_snapshot_hdr = True
        else:
            self._close_leading_header()
        return should_snapshot_hdr

    def observe_token(
        self,
        tok_id: int,
        *,
        prob: float = 1.0,
        logprob: float = 0.0,
        step_logits: Optional[torch.Tensor] = None,
        sys_visual_cos: Optional[float] = None,
        sys_visual_cos_pair_fn: Optional[Any] = None,
        _header_already_advanced: bool = False,
    ) -> str:
        """Advance monitor & grammar state on one emitted token.

        Returns event kind: ``"bar_close"``, ``"sys"``, or ``"normal"``.
        """
        tok = self.tok_str(tok_id)
        in_txt = self.in_text_span()

        # Ignore BAR_LIKES emitted while still inside the leading system/bar header
        if not in_txt and tok in _BAR_CLOSE_TOKENS and self.in_leading_bar_header:
            if tok:
                try:
                    self.grammar_state.step(tok)
                except ValueError:
                    pass
            return "normal"

        if (
            not _header_already_advanced
            and tok != "<sys>"
            and (not in_txt or (self._in_part_name_span and tok == "</text_span>"))
        ):
            self._advance_leading_header_state(tok, in_txt=in_txt)
        elif not in_txt and _is_non_header_musical_tok(tok):
            if self.in_leading_bar_header:
                self._close_leading_header()
            else:
                self.in_leading_bar_header = False
                self._in_part_name_span = False
                self._pending_transpose_args = 0
                self._after_staff_def = False
                self._after_group = False

        # Track bar-level & text-span metadata before stepping
        if in_txt:
            if tok == "</text_span>":
                if self._active_text_tag == "<dir>":
                    if self._active_text_payload_toks:
                        dir_payload = " ".join(self._active_text_payload_toks).encode("utf-8")
                    else:
                        dir_payload = self._active_dual_text_payload or b""
                    if self.last_closed_dir_payload == dir_payload:
                        self.consec_identical_dir_count += 1
                    else:
                        self.last_closed_dir_payload = dir_payload
                        self.consec_identical_dir_count = 1
                elif _is_sys_lyr_open_tag(self._active_text_tag):
                    if self._active_text_verse is not None:
                        self.sys_lyr_verses_seen.add(self._active_text_verse)
                    if self._active_text_payload_toks:
                        lyr_payload = " ".join(self._active_text_payload_toks).encode("utf-8")
                        self.cur_sys_sys_lyr_payloads.add(lyr_payload)
                    elif self._active_dual_text_payload:
                        lyr_words = self._active_dual_text_payload.decode("utf-8", errors="ignore").split()
                        if lyr_words:
                            self.cur_sys_sys_lyr_payloads.add(" ".join(lyr_words).encode("utf-8"))
                self._active_text_tag = None
                self._active_text_payload_toks = []
                self._active_dual_text_payload = None
                self._active_text_verse = None
                self.cur_text_span_anchor_count = 0
                self.cur_text_span_max_onset = -1
            elif tok:
                self._active_text_payload_toks.append(tok)
                if tok.startswith("@") and len(tok) >= 2 and tok[1:].isdigit():
                    self.cur_text_span_anchor_count += 1
                    self.cur_text_span_max_onset = max(self.cur_text_span_max_onset, int(tok[1:]))
                elif _is_sys_lyr_open_tag(self._active_text_tag) and self._active_text_verse is None:
                    if tok.startswith("v=") and tok[2:].isdigit():
                        self._active_text_verse = int(tok[2:])
                    elif tok.startswith("v") and len(tok) >= 2 and tok[1:].isdigit():
                        self._active_text_verse = int(tok[1:])
        else:
            if self.is_full and tok in bekern_full.TEXT_SPAN_OPEN_TOKENS:
                self._active_text_tag = tok
                self._active_text_payload_toks = []
                self.cur_text_span_anchor_count = 0
                self.cur_text_span_max_onset = -1
                if _is_sys_lyr_open_tag(tok):
                    self.sys_lyr_spans_in_sys += 1
                    self._active_text_verse = _parse_sys_lyr_tag_verse(tok)
                else:
                    self._active_text_verse = None
            if tok in _STEP_TO_SEMITONE or tok == "unpitched":
                self.cur_sys_note_count += 1
            if (
                tok in _BAR_CLOSE_TOKENS
                or tok == "<sys>"
                or tok in _STEP_TO_SEMITONE
                or tok in ("unpitched", "rest", "bar-rest", "whole-rest", "half-rest", "quarter-rest", "<multirest>")
                or tok.startswith("nh-")
                or tok.startswith("multirest-")
            ):
                self.reset_consec_text_spans()
            if _is_musical_header_tok(tok):
                self.header_tok_count += 1
            if tok == "<pickup>":
                self.cur_bar_has_pickup = True
                self._last_pitch_staff = None
            elif tok == "<multirest>" or tok.startswith("multirest-"):
                self.cur_bar_is_multirest = True
                self._last_pitch_staff = None
            elif tok.startswith("clef-"):
                ms = getattr(self.grammar_state, "music_state", self.grammar_state)
                st_idx = (
                    int(getattr(ms, "header_clefs", 0))
                    if (self.in_leading_bar_header or bool(getattr(ms, "header_open", False)))
                    else self.current_staff_idx()
                )
                if _is_tab_clef_tok(tok):
                    self.tab_staves.add(st_idx)
                else:
                    self.tab_staves.discard(st_idx)
                self.cur_bar_clef_changed.add(self.current_staff_idx())
                self._last_pitch_staff = None
            elif tok in _STEP_TO_SEMITONE:
                self._pending_step = tok
                self._pending_acc = 0
                self._last_pitch_staff = None
            elif tok in ("#", "##", "b", "bb", "n") and self._pending_step is not None:
                acc_map = {"#": 1, "##": 2, "b": -1, "bb": -2, "n": 0}
                self._pending_acc = acc_map.get(tok, 0)
            elif (len(tok) == 1 and tok.isdigit() or tok == "-1") and self._pending_step is not None:
                octv = int(tok)
                midi = 12 * (octv + 1) + _STEP_TO_SEMITONE[self._pending_step] + self._pending_acc
                st_idx = self.current_staff_idx()
                self.cur_bar_pitches_by_staff.setdefault(st_idx, []).append(midi)
                self.cur_bar_all_pitches.append(midi)
                self.cur_bar_note_positions.append(len(self.cur_bar_ids))
                self._pending_step = None
                self._pending_acc = 0
                self._last_pitch_staff = st_idx
            elif tok in _ALTER_TO_SEMITONE and self._last_pitch_staff is not None:
                delta = _ALTER_TO_SEMITONE[tok]
                st_pitches = self.cur_bar_pitches_by_staff.get(self._last_pitch_staff)
                if st_pitches:
                    st_pitches[-1] += delta
                if self.cur_bar_all_pitches:
                    self.cur_bar_all_pitches[-1] += delta
                self._last_pitch_staff = None
            else:
                self._last_pitch_staff = None

        self.cur_bar_ids.append(int(tok_id))
        self.cur_bar_toks.append(tok)
        self.cur_bar_probs.append(float(prob))
        self.cur_bar_logprobs.append(float(logprob))
        if self.cfg.visual_kl_enabled and step_logits is not None:
            self.cur_bar_step_logits.append(step_logits.detach())

        if not in_txt and tok in _BAR_CLOSE_TOKENS:
            self.cur_sys_toks.append(tok)
            self.emitted_barline_count += 1
            return "bar_close"
        if not in_txt and tok == "<sys>":
            self.last_sys_loop_flagged, self.last_sys_loop_dice = self.evaluate_sys_loop(
                sys_visual_cos=sys_visual_cos,
                sys_visual_cos_pair_fn=sys_visual_cos_pair_fn,
            )
            if self.cur_sys_toks:
                raw_sys = list(self.cur_sys_toks)
                norm_sys = _normalize_sys_bar_note_toks(raw_sys)
                self.prev_sys_toks = raw_sys
                max_hist = max(1, int(self.cfg.max_prior_sys_history))
                self.prior_sys_toks.append(raw_sys)
                self.prior_sys_norm_toks.append(norm_sys)
                self.prior_sys_indices.append(int(self.sys_idx))
                if len(self.prior_sys_toks) > max_hist:
                    self.prior_sys_toks = self.prior_sys_toks[-max_hist:]
                    self.prior_sys_norm_toks = self.prior_sys_norm_toks[-max_hist:]
                    self.prior_sys_indices = self.prior_sys_indices[-max_hist:]
            self.cur_sys_toks = []
            self.cur_sys_note_count = 0
            self.consec_identical_dir_count = 0
            self.last_closed_dir_payload = None
            self.cur_text_span_anchor_count = 0
            self.cur_text_span_max_onset = -1
            self._active_text_tag = None
            self._active_text_payload_toks = []
            self._active_dual_text_payload = None
            self.prev_sys_sys_lyr_payloads = set(self.cur_sys_sys_lyr_payloads)
            self.cur_sys_sys_lyr_payloads.clear()
            self.sys_lyr_verses_seen.clear()
            self.sys_lyr_spans_in_sys = 0
            self._active_text_verse = None
            self.grammar_state.reset_system()
            self.sys_idx += 1
            self.bar_idx = 0
            self.expected_sys_staves = None
            self.in_leading_bar_header = True
            self.header_staff_defs = 0
            self.header_clefs = 0
            self.cur_sys_has_final_bar = False
            self.post_final_bars_toks = []
            self._pending_transpose_args = 0
            self._in_part_name_span = False
            self._after_staff_def = False
            self._after_group = False
            self.reset_bar_buffers()
            return "sys"

        if tok and tok not in ("<bos>", "<eos>", "<pad>"):
            self.cur_sys_toks.append(tok)

        if not in_txt and tok == "<staff>":
            self.cur_bar_completed_staves.append(_extract_staff_vcurs_tsig(self.grammar_state))

        if tok:
            try:
                self.grammar_state.step(tok)
            except ValueError:
                pass
        return "normal"

    def update(
        self,
        tok_id: int,
        tok_str: Optional[str] = None,
        kv_len: Optional[int] = None,
        *,
        out_len: Optional[int] = None,
        guard_state: Optional[Any] = None,
        text_span_count: int = 0,
        pending_close: bool = False,
        prob: float = 1.0,
        logprob: float = 0.0,
        step_logits: Optional[torch.Tensor] = None,
    ) -> str:
        """Incremental Layer-0 header anchor update + token observation.

        Updates ``self.anchor`` at each complete Layer-0 header unit boundary while
        ``self.in_leading_bar_header`` is True (set True only at ``<bos>`` and ``<sys>``;
        cleared False permanently on any non-Layer-0-header token until the next ``<sys>``).
        """
        tok = tok_str if tok_str is not None else self.tok_str(tok_id)
        in_txt = self.in_text_span()
        eff_kv = int(kv_len) if kv_len is not None else 0
        eff_out = int(out_len) if out_len is not None else eff_kv

        if tok == "<bos>":
            self.in_leading_bar_header = True
            self.header_staff_defs = 0
            self.header_clefs = 0
            self._pending_transpose_args = 0
            self._in_part_name_span = False
            self._after_staff_def = False
            self._after_group = False
            if kv_len is not None:
                self.anchor = self.snapshot_anchor(
                    kv_len=eff_kv,
                    out_len=eff_out,
                    trigger_id=int(tok_id),
                    guard_state=guard_state,
                    text_span_count=text_span_count,
                    pending_close=pending_close,
                )
            return "normal"

        should_snapshot_hdr = False
        if not in_txt and tok in _BAR_CLOSE_TOKENS and self.in_leading_bar_header:
            should_snapshot_hdr = False
        elif tok != "<sys>" and (not in_txt or (self._in_part_name_span and tok == "</text_span>")):
            should_snapshot_hdr = self._advance_leading_header_state(tok, in_txt=in_txt)

        ev = self.observe_token(
            int(tok_id),
            prob=prob,
            logprob=logprob,
            step_logits=step_logits,
            _header_already_advanced=True,
        )
        if ev == "sys" or should_snapshot_hdr:
            if kv_len is not None:
                self.anchor = self.snapshot_anchor(
                    kv_len=eff_kv,
                    out_len=eff_out,
                    trigger_id=int(tok_id),
                    guard_state=guard_state,
                    text_span_count=text_span_count,
                    pending_close=pending_close,
                )
        return ev

    def commit_bar_close(self, bar_tok: str) -> None:
        """Finalize a closed bar after Trigger A/B check (accepted or kept)."""
        ms = getattr(self.grammar_state, "music_state", self.grammar_state)
        n_staves = int(getattr(ms, "staves_in_bar", 0)) + 1
        if (
            not self.cur_bar_is_multirest
            and self.expected_sys_staves is None
            and len(self.cur_bar_ids) > 1
        ):
            self.expected_sys_staves = n_staves
        for st_idx, plist in self.cur_bar_pitches_by_staff.items():
            if len(plist) >= 2:
                self.prev_bar_median_midi_by_staff[st_idx] = float(sorted(plist)[len(plist) // 2])
        if len(self.cur_bar_all_pitches) >= 4:
            self.prev_bar_pitch_contour = tuple(self.cur_bar_all_pitches)
        if self.cur_bar_toks:
            self.recent_bars_toks.append(list(self.cur_bar_toks))
            if len(self.recent_bars_toks) > 16:
                self.recent_bars_toks = self.recent_bars_toks[-16:]
            if self.cur_sys_has_final_bar:
                self.post_final_bars_toks.append(list(self.cur_bar_toks))
                if len(self.post_final_bars_toks) > 16:
                    self.post_final_bars_toks = self.post_final_bars_toks[-16:]
        if bar_tok == "bar-light-heavy":
            self.cur_sys_has_final_bar = True
        try:
            self.grammar_state.step(bar_tok)
        except ValueError:
            pass
        self.bar_idx += 1
        self.total_bars += 1
        self.reset_bar_buffers()


# Backward/spec-friendly alias
BarKvRewindController = BarAnchorMonitor


def _allowed_id_set(gs: Any, eos_id: Optional[int] = None) -> Set[int]:
    """Normalize ``gs.allowed()`` (which returns ``(id_set, allow_eos)`` on BekernFull/PrefixState).

    CRITICAL: ``BekernFullGrammarState.allowed()`` returns ``(allowed_ids, allow_eos)``
    where ``EOS_ID`` is NOT included in ``allowed_ids``; when ``allow_eos`` is True
    we MUST add ``eos_id`` so the model is allowed to terminate cleanly!
    """
    res = gs.allowed()
    if isinstance(res, tuple):
        ids = set(res[0]) if len(res) > 0 and isinstance(res[0], (set, frozenset, list, tuple)) else set()
        allow_eos = bool(res[1]) if len(res) > 1 else False
        if allow_eos and eos_id is not None:
            ids.add(int(eos_id))
        return ids
    return set(res) if res is not None else set()


def _build_allowed_mask(
    allowed_ids: Set[int],
    vocab_size: int,
    device: torch.device,
    forb_ids: Optional[Set[int]] = None,
) -> torch.Tensor:
    """Build a ``(vocab_size,)`` additive logit mask via single vectorized ``index_fill_``."""
    mask = torch.full((vocab_size,), float("-inf"), device=device, dtype=torch.float32)
    if forb_ids:
        valid = [tid for tid in allowed_ids if 0 <= tid < vocab_size and tid not in forb_ids]
    else:
        valid = [tid for tid in allowed_ids if 0 <= tid < vocab_size]
    if valid:
        idx = torch.tensor(valid, dtype=torch.long, device=device)
        mask.index_fill_(0, idx, 0.0)
    return mask


def _remaining_beat_forbidden_ids(
    gs: Any = None,
    tok_to_id: Optional[Dict[str, int]] = None,
    *,
    ms_mode: Optional[str] = None,
    rem: Optional[float] = None,
    base_beats: Optional[Dict[str, float]] = None,
) -> Set[int]:
    """Return duration/rest/unpitched token IDs that would overflow remaining beats in the active bar.

    When ``ms_mode in ("chord", "grace", "rest", "unpitched")``, returns empty set so
    ``allowed \\ forb`` never deadlocks on the duration token following ``rest`` / ``unpitched``.
    When ``ms_mode not in ("chord", "grace", "rest", "unpitched")`` and ``rem < 0.03125 - 1e-4``,
    forbids ``"rest"`` and ``"unpitched"`` alongside all base durations.
    """
    t2i = tok_to_id if tok_to_id is not None else bekern_full.FULL_TOKEN_TO_ID
    beats_map = base_beats if base_beats is not None else _DUR_BASE_BEATS

    if ms_mode is not None or rem is not None:
        eff_mode = ms_mode
        eff_rem = float(rem) if rem is not None else 0.0
        if eff_mode in ("chord", "grace", "rest", "unpitched"):
            return set()
        forb: Set[int] = set()
        if eff_rem < 0.03125 - 1e-4:
            for d_tok in beats_map:
                if d_tok in t2i:
                    forb.add(t2i[d_tok])
            for extra in ("rest", "unpitched"):
                if extra in t2i:
                    forb.add(t2i[extra])
            return forb
        for d_tok, beats in beats_map.items():
            if beats > eff_rem + 1e-4 and d_tok in t2i:
                forb.add(t2i[d_tok])
        return forb

    if gs is None or getattr(gs, "in_text_span", False):
        return set()
    ms = getattr(gs, "music_state", gs)
    cur_mode = getattr(ms, "mode", None)
    if cur_mode in ("chord", "grace", "rest", "unpitched") or getattr(ms, "ev_grace", False):
        return set()
    tsig = ms._active_tsig() if hasattr(ms, "_active_tsig") else getattr(ms, "tsig", None)
    if tsig is None or float(tsig) <= 0.0:
        return set()
    if hasattr(ms, "has_open_tuplet") and ms.has_open_tuplet():
        return set()
    vcurs = getattr(ms, "vcurs", None)
    seg = int(getattr(ms, "seg", 0))
    if not vcurs or seg >= len(vcurs):
        return set()
    pend = float(ms._pending_value()) if hasattr(ms, "_pending_value") else 0.0
    eff_rem = float(tsig) - (float(vcurs[seg]) + pend)
    forb = set()
    if eff_rem < 0.03125 - 1e-4:
        for d_tok in beats_map:
            if d_tok in t2i:
                forb.add(t2i[d_tok])
        for extra in ("rest", "unpitched"):
            if extra in t2i:
                forb.add(t2i[extra])
        return forb
    for d_tok, beats in beats_map.items():
        if beats > eff_rem + 1e-4 and d_tok in t2i:
            forb.add(t2i[d_tok])
    return forb


def _compute_bar_visual_kl(
    *,
    model: Any,
    mem_blank: torch.Tensor,
    coord_blank: Optional[torch.Tensor],
    past_ref: Any,
    ref_synced_len: int,
    out_ids: List[int],
    bar_start_out_idx: int,
    note_rel_positions: List[int],
    bar_step_logits: List[torch.Tensor],
    device: torch.device,
    out_extra: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Any, int]:
    """Lazily catch up ``past_ref`` on blank memory and return mean note-token ``D_KL(p_img || p_blank)``."""
    if past_ref is None:
        past_ref = model.precompute_cross_kv(mem_blank, coord_feat=coord_blank)
        ref_synced_len = 0

    # We need blank logits predicting out_ids[bar_start_out_idx + rel_pos] for each rel_pos in note_rel_positions.
    # Logit predicting out_ids[p] comes from feeding out_ids[p - 1] at KV position p - 1.
    target_end_in_pos = len(out_ids) - 1  # inclusive of last input token fed before bar end
    if target_end_in_pos <= ref_synced_len:
        return 1.0, past_ref, ref_synced_len

    chunk_ids = torch.tensor(
        [out_ids[ref_synced_len:target_end_in_pos]], dtype=torch.long, device=device
    )
    blank_logits, _, _, _, past_ref = model._decode_tokens_impl(
        chunk_ids,
        memory=None,
        return_mtp=False,
        return_aux=False,
        past_kvs=past_ref,
        use_cache=True,
        apply_tok_dropout=False,
        out_extra=(dict(out_extra) if out_extra is not None else None),
    )
    old_sync = ref_synced_len
    ref_synced_len = target_end_in_pos

    kls: List[float] = []
    for rel_pos in note_rel_positions:
        if rel_pos >= len(bar_step_logits):
            continue
        # Input index that produced bar_step_logits[rel_pos] is (bar_start_out_idx + rel_pos - 1)
        in_idx = bar_start_out_idx + rel_pos - 1
        chunk_offset = in_idx - old_sync
        if chunk_offset < 0 or chunk_offset >= blank_logits.shape[1]:
            continue
        lg_img = bar_step_logits[rel_pos].float()
        lg_blk = blank_logits[0, chunk_offset, :].float()
        lg_blk = lg_blk.masked_fill(~torch.isfinite(lg_img), float("-inf"))
        if not bool(torch.isfinite(lg_img).any()):
            continue
        log_p_img = F.log_softmax(lg_img, dim=-1)
        log_p_blk = F.log_softmax(lg_blk, dim=-1)
        p_img = log_p_img.exp()
        valid = torch.isfinite(log_p_img) & torch.isfinite(log_p_blk) & (p_img > 0.0)
        if bool(valid.any()):
            kl = float(torch.sum(p_img[valid] * (log_p_img[valid] - log_p_blk[valid])).clamp(min=0.0).item())
            kls.append(kl)

    mean_kl = sum(kls) / len(kls) if kls else 1.0
    return mean_kl, past_ref, ref_synced_len


def _beam_redecode_bar(
    *,
    model: Any,
    past_kvs_anchor: Any,
    anchor: BarAnchor,
    monitor: BarAnchorMonitor,
    failed_bar_ids: List[int],
    failed_raw_lp: float,
    eos_id: int,
    cfg: BarRewindConfig,
    device: torch.device,
    ignore_lp_drop: bool = False,
    past_ref_anchor: Any = None,
    vcd_alpha: float = 0.0,
    trig_reason: Optional[str] = None,
    failed_errs: Optional[Dict[str, float]] = None,
    out_extra: Optional[Dict[str, Any]] = None,
    blank_out_extra: Optional[Dict[str, Any]] = None,
    already_emitted_staves: int = 0,
) -> Optional[Tuple[List[int], float, Dict[str, float]]]:
    """Run a ``k <= beam_k`` remaining-beat-constrained beam from ``anchor`` for a single bar.

    Bans the exact failed greedy bar sequence so the beam explores valid distinct
    continuations, and returns ``(win_ids, win_lp, win_errs)`` iff a valid bar
    strictly resolves Trigger A within ``cfg.max_lp_drop``.
    """
    beam_k = max(2, int(cfg.beam_k))
    staff_tid = monitor.tok_to_id.get("<staff>")
    failed_staves = (
        sum(1 for tid in failed_bar_ids if tid == staff_tid) + 1
        if staff_tid is not None
        else 1
    )
    ms_anchor = getattr(anchor.grammar_state, "music_state", anchor.grammar_state)
    declared_staves = (
        int(ms_anchor._declared_staff_count())
        if hasattr(ms_anchor, "_declared_staff_count")
        else int(getattr(ms_anchor, "header_clefs", 0) or 0)
    )
    header_staves = max(
        declared_staves,
        int(monitor.expected_sys_staves or 0),
        int(anchor.expected_sys_staves or 0),
    )
    failed_is_zero_err = (
        trig_reason == "visual_kl"
        or (
            failed_errs is not None
            and float(failed_errs.get("meter_err", 0.0)) <= 1e-3
            and float(failed_errs.get("staff_err", 0.0)) <= 0.0
            and float(failed_errs.get("max_reg_jump", 0.0)) < float(cfg.register_jump_semitones)
        )
    )
    anchor_staves = int(getattr(ms_anchor, "staves_in_bar", 0))
    eff_already_emitted = max(int(already_emitted_staves), anchor_staves)
    extra_prior_staves = max(0, eff_already_emitted - anchor_staves)
    prior_bar_has_notes = eff_already_emitted > 0 and _has_note_content(monitor.cur_bar_toks)
    init_has_pickup = bool(monitor.cur_bar_has_pickup) if (trig_reason == "zero_bar_eos" and eff_already_emitted > 0) else False
    remaining_staves = max(1, int(header_staves) - int(eff_already_emitted))
    n_staves = max(
        1,
        int(header_staves),
        int(remaining_staves),
        int(monitor.expected_sys_staves or 1),
        int(anchor.expected_sys_staves or 1),
        int(failed_staves),
    )
    max_bar_toks = effective_max_bar_toks(cfg.max_bar_toks, n_staves)
    vocab_size = monitor.vocab_size

    # Step 0: feed anchor.trigger_id once to get initial logits + KV of len anchor.kv_len + 1
    trig_t = torch.tensor([[int(anchor.trigger_id)]], dtype=torch.long, device=device)
    logits0, _, _, _, kv0 = model._decode_tokens_impl(
        trig_t,
        memory=None,
        return_mtp=False,
        return_aux=False,
        past_kvs=past_kvs_anchor,
        use_cache=True,
        apply_tok_dropout=False,
        out_extra=(dict(out_extra) if out_extra is not None else None),
    )
    step_lg0 = logits0[0, -1, :].float()
    use_vcd = float(vcd_alpha) > 0.0 and past_ref_anchor is not None
    kv_ref0: Any = None
    if use_vcd:
        blk_logits0, _, _, _, kv_ref0 = model._decode_tokens_impl(
            trig_t,
            memory=None,
            return_mtp=False,
            return_aux=False,
            past_kvs=past_ref_anchor,
            use_cache=True,
            apply_tok_dropout=False,
            out_extra=(dict(blank_out_extra) if blank_out_extra is not None else None),
        )
        step_lg0 = apply_selective_vcd_logits(
            step_lg0,
            blk_logits0[0, -1, :].float(),
            alpha=float(vcd_alpha),
            beta=float(cfg.vcd_beta),
            eos_id=eos_id,
        )

    # Never allow Layer-3 text-span open/close tokens, EOS, or <sys> inside beam
    # re-decoding: beam rewind replays music tokens for a single bar and must never
    # truncate a page (eos_id), wipe system state (<sys>), or corrupt text_spans.
    beam_forb_ids: Set[int] = {int(eos_id)}
    sys_tid = monitor.tok_to_id.get("<sys>")
    if sys_tid is not None:
        beam_forb_ids.add(int(sys_tid))
    if monitor.is_full:
        beam_forb_ids.update(int(t) for t in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS)
        beam_forb_ids.add(int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID))
    bar_close_ids: Set[int] = {
        int(monitor.tok_to_id[t]) for t in _BAR_CLOSE_TOKENS if t in monitor.tok_to_id
    }

    # Each beam state: (raw_lp, tok_ids, grammar_state, past_kvs, has_pickup, pitches_by_staff, clef_changed, pend_step, pend_acc, last_pitch_staff)
    gs0 = anchor.grammar_state.copy()
    allowed0 = _allowed_id_set(gs0, eos_id=eos_id)
    # Also forbid immediate bar-close at step 0 so re-decode never emits an empty 1-token [bar],
    # unless mid-measure-1 zero_bar_eos already emitted musical content on prior staves.
    allow_step0_bar_close = bool(trig_reason == "zero_bar_eos" and prior_bar_has_notes)
    forb0 = _remaining_beat_forbidden_ids(gs0, monitor.tok_to_id) | beam_forb_ids | (
        set() if allow_step0_bar_close else bar_close_ids
    )
    mask0 = _build_allowed_mask(allowed0, vocab_size, device, forb_ids=forb0)
    # Ban exact 1-token failed bar immediately
    if len(failed_bar_ids) == 1 and failed_bar_ids[0] < vocab_size:
        mask0[failed_bar_ids[0]] = float("-inf")
    masked0 = step_lg0 + mask0
    if not torch.isfinite(masked0).any():
        return None
    lprobs0 = F.log_softmax(masked0, dim=-1)
    top_lp, top_id = torch.topk(lprobs0, k=min(beam_k, vocab_size))

    beams: List[Dict[str, Any]] = []
    finished: List[Tuple[float, float, List[int], Dict[str, float]]] = []

    def _advance_beam_meta(
        tok: str,
        gs_b: Any,
        has_pickup: bool,
        pitches_map: Dict[int, List[int]],
        clef_chg: Set[int],
        p_step: Optional[str],
        p_acc: int,
        last_pitch_staff: Optional[int],
        completed_staves: List[Tuple[List[float], Optional[float]]],
    ) -> Tuple[
        bool,
        Dict[int, List[int]],
        Set[int],
        Optional[str],
        int,
        Optional[int],
        List[Tuple[List[float], Optional[float]]],
    ]:
        if getattr(gs_b, "in_text_span", False):
            return has_pickup, pitches_map, clef_chg, p_step, p_acc, last_pitch_staff, completed_staves
        ms = getattr(gs_b, "music_state", gs_b)
        st_idx = int(getattr(ms, "staves_in_bar", 0))
        if tok == "<staff>":
            completed_staves = list(completed_staves)
            completed_staves.append(_extract_staff_vcurs_tsig(gs_b))
            last_pitch_staff = None
        elif tok == "<pickup>":
            has_pickup = True
            last_pitch_staff = None
        elif tok.startswith("clef-"):
            clef_chg = set(clef_chg)
            clef_chg.add(st_idx)
            last_pitch_staff = None
        elif tok in _STEP_TO_SEMITONE:
            p_step = tok
            p_acc = 0
            last_pitch_staff = None
        elif tok in ("#", "##", "b", "bb", "n") and p_step is not None:
            p_acc = {"#": 1, "##": 2, "b": -1, "bb": -2, "n": 0}.get(tok, 0)
        elif (len(tok) == 1 and tok.isdigit() or tok == "-1") and p_step is not None:
            midi = 12 * (int(tok) + 1) + _STEP_TO_SEMITONE[p_step] + p_acc
            pitches_map = {k: list(v) for k, v in pitches_map.items()}
            pitches_map.setdefault(st_idx, []).append(midi)
            p_step = None
            p_acc = 0
            last_pitch_staff = st_idx
        elif tok in _ALTER_TO_SEMITONE and last_pitch_staff is not None:
            if pitches_map.get(last_pitch_staff):
                pitches_map = {k: list(v) for k, v in pitches_map.items()}
                pitches_map[last_pitch_staff][-1] += _ALTER_TO_SEMITONE[tok]
            last_pitch_staff = None
        else:
            last_pitch_staff = None
        return has_pickup, pitches_map, clef_chg, p_step, p_acc, last_pitch_staff, completed_staves

    for lp_val, tid_val in zip(top_lp.tolist(), top_id.tolist()):
        if not math.isfinite(lp_val):
            continue
        tok = monitor.tok_str(tid_val)
        gs_b = gs0.copy()
        if not getattr(gs_b, "in_text_span", False) and (
            tid_val == eos_id or tok == "<sys>"
        ):
            continue
        if not getattr(gs_b, "in_text_span", False) and tok in _BAR_CLOSE_TOKENS:
            if not allow_step0_bar_close:
                continue
            errs0 = monitor.compute_bar_errors(
                bar_tok=tok,
                grammar_state_override=gs_b,
                has_pickup_override=init_has_pickup,
                pitches_by_staff_override={},
                clef_changed_override=set(),
                completed_staves_override=[],
                extra_prior_staves=extra_prior_staves,
            )
            score0 = (
                float(lp_val)
                - cfg.meter_w * errs0["meter_err"]
                - cfg.voice_w * errs0["voice_err"]
                - cfg.staff_w * errs0["staff_err"]
            )
            finished.append((score0, float(lp_val), [int(tid_val)], errs0))
            continue
        hp, pm, cc, ps, pa, lps, cs = _advance_beam_meta(
            tok, gs_b, init_has_pickup, {}, set(), None, 0, None, []
        )
        if tok:
            gs_b.step(tok)
        beams.append(
            {
                "lp": float(lp_val),
                "ids": [int(tid_val)],
                "gs": gs_b,
                "kv": kv0,
                "kv_ref": kv_ref0,
                "has_pickup": hp,
                "pitches": pm,
                "clef_chg": cc,
                "p_step": ps,
                "p_acc": pa,
                "last_pitch_staff": lps,
                "completed_staves": cs,
            }
        )

    for _step in range(1, max_bar_toks):
        if not beams:
            break
        # Early branch-and-bound stop if best finished bar already beats all active beams' upper bound
        if finished:
            best_fin_score = max(f[0] for f in finished)
            if max(b["lp"] for b in beams) < best_fin_score - 0.5:
                break

        next_candidates: List[Dict[str, Any]] = []
        for b in beams:
            last_t = torch.tensor([[b["ids"][-1]]], dtype=torch.long, device=device)
            lg_b, _, _, _, kv_b = model._decode_tokens_impl(
                last_t,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=b["kv"],
                use_cache=True,
                apply_tok_dropout=False,
                out_extra=(dict(out_extra) if out_extra is not None else None),
            )
            step_lg = lg_b[0, -1, :].float()
            kv_ref_b: Any = None
            if use_vcd and b.get("kv_ref") is not None:
                blk_lg_b, _, _, _, kv_ref_b = model._decode_tokens_impl(
                    last_t,
                    memory=None,
                    return_mtp=False,
                    return_aux=False,
                    past_kvs=b["kv_ref"],
                    use_cache=True,
                    apply_tok_dropout=False,
                    out_extra=(dict(blank_out_extra) if blank_out_extra is not None else None),
                )
                step_lg = apply_selective_vcd_logits(
                    step_lg,
                    blk_lg_b[0, -1, :].float(),
                    alpha=float(vcd_alpha),
                    beta=float(cfg.vcd_beta),
                    eos_id=eos_id,
                )
            gs_cur = b["gs"]
            allowed = _allowed_id_set(gs_cur, eos_id=eos_id)
            forb = _remaining_beat_forbidden_ids(gs_cur, monitor.tok_to_id) | beam_forb_ids
            mask = _build_allowed_mask(allowed, vocab_size, device, forb_ids=forb)
            # Ban completing the exact failed greedy bar sequence (and any barline-only swap on 0-err bars)
            if (
                len(b["ids"]) + 1 == len(failed_bar_ids)
                and b["ids"] == failed_bar_ids[:-1]
                and failed_bar_ids[-1] < vocab_size
            ):
                mask[failed_bar_ids[-1]] = float("-inf")
                if failed_is_zero_err:
                    for _bc_id in bar_close_ids:
                        if 0 <= _bc_id < vocab_size:
                            mask[_bc_id] = float("-inf")
            masked = step_lg + mask
            if not torch.isfinite(masked).any():
                continue
            lprobs = F.log_softmax(masked, dim=-1)
            tk_lp, tk_id = torch.topk(lprobs, k=min(beam_k, vocab_size))
            for dlp, tid_val in zip(tk_lp.tolist(), tk_id.tolist()):
                if not math.isfinite(dlp):
                    continue
                new_lp = b["lp"] + float(dlp)
                if not ignore_lp_drop and new_lp < failed_raw_lp - float(cfg.max_lp_drop) - 2.0:
                    continue
                new_ids = b["ids"] + [int(tid_val)]
                tok = monitor.tok_str(tid_val)
                in_txt = bool(getattr(gs_cur, "in_text_span", False))
                if not in_txt and tok in _BAR_CLOSE_TOKENS:
                    if new_ids == failed_bar_ids:
                        continue
                    if (
                        failed_is_zero_err
                        and len(failed_bar_ids) >= 2
                        and len(new_ids) >= 2
                        and new_ids[:-1] == failed_bar_ids[:-1]
                    ):
                        continue
                    errs = monitor.compute_bar_errors(
                        bar_tok=tok,
                        grammar_state_override=gs_cur,
                        has_pickup_override=b["has_pickup"],
                        pitches_by_staff_override=b["pitches"],
                        clef_changed_override=b["clef_chg"],
                        completed_staves_override=b["completed_staves"],
                        extra_prior_staves=extra_prior_staves,
                    )
                    score = (
                        new_lp
                        - cfg.meter_w * errs["meter_err"]
                        - cfg.voice_w * errs["voice_err"]
                        - cfg.staff_w * errs["staff_err"]
                    )
                    finished.append((score, new_lp, new_ids, errs))
                else:
                    gs_nxt = gs_cur.copy()
                    hp, pm, cc, ps, pa, lps, cs = _advance_beam_meta(
                        tok,
                        gs_nxt,
                        b["has_pickup"],
                        b["pitches"],
                        b["clef_chg"],
                        b["p_step"],
                        b["p_acc"],
                        b["last_pitch_staff"],
                        b["completed_staves"],
                    )
                    if tok:
                        gs_nxt.step(tok)
                    next_candidates.append(
                        {
                            "lp": new_lp,
                            "ids": new_ids,
                            "gs": gs_nxt,
                            "kv": kv_b,
                            "kv_ref": kv_ref_b,
                            "has_pickup": hp,
                            "pitches": pm,
                            "clef_chg": cc,
                            "p_step": ps,
                            "p_acc": pa,
                            "last_pitch_staff": lps,
                            "completed_staves": cs,
                        }
                    )
        next_candidates.sort(key=lambda x: x["lp"], reverse=True)
        beams = next_candidates[:beam_k]

    if not finished:
        return None
    finished.sort(key=lambda x: x[0], reverse=True)
    failed_has_bar_rest = any(monitor.tok_str(t) == "bar-rest" for t in failed_bar_ids)
    conflicting_staves = set(getattr(monitor, "conflicting_staves", set()))
    bar_rest_tid = monitor.tok_to_id.get("bar-rest")
    failed_norm_bar = (
        _normalize_bar_note_rhythm_toks([monitor.tok_str(t) for t in failed_bar_ids])
        if trig_reason == "loop_1bar"
        else None
    )
    post_final_norm_set = (
        {tuple(_normalize_bar_note_rhythm_toks(b)) for b in monitor.post_final_bars_toks}
        if trig_reason == "post_final_bar_loop"
        else None
    )
    for _score, win_lp, win_ids, win_errs in finished:
        # Fix A: on 0-error bars (e.g. pure visual_kl trigger), never accept a barline-only swap
        # and require 0 errors + non-degrading logprob without barline-only swap.
        if failed_is_zero_err:
            if len(failed_bar_ids) >= 2 and len(win_ids) >= 2 and win_ids[:-1] == failed_bar_ids[:-1]:
                continue
            if float(win_errs.get("voice_err", 0.0)) > 1e-3:
                continue
            if not ignore_lp_drop and win_lp < failed_raw_lp:
                continue
        # Fix B: reject candidates whose |staves_in_bar - header_staves| worsens or
        # creates a partial-staff fragment bar on 8+st conductor scores.
        win_staves = int(round(win_errs.get("n_staves", 1.0)))
        if header_staves >= 2 and failed_bar_ids != [int(eos_id)]:
            if abs(win_staves - header_staves) > abs(failed_staves - header_staves):
                continue
            if header_staves >= 8 and failed_staves == header_staves and 0 < win_staves < header_staves:
                continue
        win_has_pitched = any(monitor.tok_str(t) in _STEP_TO_SEMITONE for t in win_ids)
        eff_max_drop = (
            float(cfg.bar_rest_to_pitched_max_lp_drop)
            if (failed_has_bar_rest and win_has_pitched and not conflicting_staves)
            else float(cfg.max_lp_drop)
        )
        if not ignore_lp_drop and win_lp < failed_raw_lp - eff_max_drop:
            continue
        # On zero_bar_eos, never accept a content-free bar (e.g., `<staff> bar` or
        # `voice-1 bar-rest bar` after a trailing `</text_span>`), which would kick
        # the decoder out of `<eos>` into hallucinating trailing empty bars.
        # When recovering mid-measure-1 (`already_emitted_staves > 0`), notes emitted
        # on earlier staves of the same measure satisfy note-content presence even if
        # the remaining lower staves are `bar-rest`.
        if trig_reason == "zero_bar_eos" and not (
            _has_note_content([monitor.tok_str(t) for t in win_ids])
            or prior_bar_has_notes
        ):
            continue
        if trig_reason == "loop_1bar" and failed_norm_bar is not None:
            cand_norm = _normalize_bar_note_rhythm_toks([monitor.tok_str(t) for t in win_ids])
            if cand_norm == failed_norm_bar:
                continue
        if trig_reason == "post_final_bar_loop" and post_final_norm_set is not None:
            cand_norm = _normalize_bar_note_rhythm_toks([monitor.tok_str(t) for t in win_ids])
            if not _has_note_content(cand_norm) or tuple(cand_norm) in post_final_norm_set:
                continue
        # Candidate must resolve Trigger A cleanly
        if (
            win_errs["meter_err"] <= 1e-3
            and win_errs["staff_err"] <= 0.0
            and win_errs["max_reg_jump"] < float(cfg.register_jump_semitones)
        ):
            return win_ids, float(win_lp), win_errs
    return None


@torch.no_grad()
def generate_with_bar_kv_rewind(
    model: Any,
    images: torch.Tensor,
    *,
    max_len: int = 256,
    cfg: Optional[BarRewindConfig] = None,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    decode_guard_cfg: Optional[decode_flags.DecodeGuardConfig] = None,
    disable_cycle_guard: bool = False,
    mem_blank: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    use_mtp_spec: bool = True,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
    encode_fn: Optional[Callable[..., Any]] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """KV-cached greedy decoding with bar-level verifier-triggered ``past_kvs`` rewind.

    Supports ``B == 1`` full-page decoding on ``UniOMRv2``. When ``use_mtp_spec=True``
    and ``model`` exposes non-empty ``mtp_heads``, uses intra-batch MTP self-speculative
    drafting (verifying ``1 + m`` tokens in one batched decoder forward pass and
    stepping grammar/guard/bar-anchor monitors sequentially across the accepted prefix,
    breaking immediately to rewind ``past_kvs`` on any bar-close failure) while
    preserving 100% exact equivalence with 1-token stepping.
    """
    if images.shape[0] != 1:
        raise ValueError(f"generate_with_bar_kv_rewind requires batch size 1, got {images.shape[0]}")

    t_start = time.perf_counter()
    rw_cfg = copy.copy(cfg) if cfg is not None else BarRewindConfig(enabled=True)
    _knob_ov = _REWIND_KNOB_OVERRIDES.get()
    if _knob_ov:
        for _k, _v in _knob_ov.items():
            if hasattr(rw_cfg, _k):
                setattr(rw_cfg, _k, _v)
    device = images.device
    vocab_size = int(model.cfg.vocab_size)
    bos_id = model.cfg.resolved_bos_id()
    eos_id = model.cfg.resolved_eos_id()

    enc_kwargs: Dict[str, Any] = {"return_aux": True}
    blank_enc_kwargs: Dict[str, Any] = {"return_aux": False}
    if want_ca_xy_stats:
        enc_kwargs["want_ca_xy_stats"] = True
    if scale_id is not None:
        _scale_id_t = (
            scale_id.to(device=images.device, dtype=torch.long)
            if isinstance(scale_id, torch.Tensor)
            else torch.as_tensor(scale_id, device=images.device, dtype=torch.long)
        )
        enc_kwargs["scale_id"] = _scale_id_t
        blank_enc_kwargs["scale_id"] = _scale_id_t
    if y_range_norm is not None:
        _y_range_t = (
            y_range_norm.to(device=images.device, dtype=torch.float32)
            if isinstance(y_range_norm, torch.Tensor)
            else torch.as_tensor(y_range_norm, device=images.device, dtype=torch.float32)
        )
        enc_kwargs["y_range_norm"] = _y_range_t
        blank_enc_kwargs["y_range_norm"] = _y_range_t
    _enc_fn = encode_fn if encode_fn is not None else model.encode_image
    mem, aux_enc, router_info = _enc_fn(images, **enc_kwargs)
    coord_feat = router_info.get("coord_feat")
    past_kvs: Any = model.precompute_cross_kv(mem, coord_feat=coord_feat)
    base_out_extra = _init_rewind_out_extra(model, router_info, device, aux_enc=aux_enc)

    monitor = BarAnchorMonitor(
        vocab_size=vocab_size,
        strict=strict_grammar,
        max_tuplet_depth=2,
        cfg=rw_cfg,
    )
    _sys_cnt_pred: Optional[float] = None
    if isinstance(aux_enc, dict) and aux_enc.get("sys_count_pred") is not None:
        try:
            _sys_cnt_pred = float(aux_enc["sys_count_pred"][0].item())
        except Exception:
            _sys_cnt_pred = None
    guard_state: Optional[decode_flags.DecodeGuardState] = (
        decode_flags.DecodeGuardState(
            decode_guard_cfg,
            expected_sys_count=_sys_cnt_pred,
            expected_from_sys_count_pred=(_sys_cnt_pred is not None),
            max_len=max_len,
        )
        if decode_guard_cfg is not None
        else None
    )
    _tok_to_id = {monitor.tok_str(i): i for i in range(vocab_size)}
    _guard_rest_ids = tuple(
        _tok_to_id[t] for t in ("bar-rest", "rest", "whole-rest", "half-rest", "quarter-rest") if t in _tok_to_id
    )
    _guard_bar_rest_id = _tok_to_id.get("bar-rest")
    _guard_barline_ids = tuple(
        int(tid) for tok, tid in _tok_to_id.items() if decode_flags.is_barline_token(tok)
    )
    _guard_sys_id = _tok_to_id.get("<sys>")
    _guard_staff_id = _tok_to_id.get("<staff>")
    _guard_lyric_open_ids = tuple(
        tid for tid in (_tok_to_id.get("<sys_lyr>"), _tok_to_id.get("<lyr>")) if tid is not None
    )
    _guard_text_span_close_id = _tok_to_id.get("</text_span>")
    _staff_def_id = _tok_to_id.get("<staff-def>")

    can_decode_text = (
        bool(getattr(model.cfg, "bekern_full", False))
        and (getattr(model, "tok_emb_text", None) is not None)
        and (getattr(model, "lm_head_text", None) is not None)
    )
    _valid_text_open_ids = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < vocab_size]
        if (getattr(model.cfg, "bekern_full", False) and getattr(model, "text_mode_gate", None) is not None)
        else []
    )
    text_open_ids = (
        torch.tensor(_valid_text_open_ids, dtype=torch.long, device=device)
        if _valid_text_open_ids
        else None
    )

    out_ids: List[int] = [int(bos_id)]
    want_sys_y = getattr(model, "sys_y_head", None) is not None
    sys_y_by_pos: List[Optional[float]] = []
    want_ca = bool(want_ca_xy_stats and isinstance(router_info, dict) and router_info.get("coord_moments_fg") is not None)
    ca_by_pos: Optional[List[List[float]]] = [] if want_ca else None
    text_spans: List[List[int]] = []
    pending_close = False
    kv_len = 0

    # Anchor starts at <bos> (kv_len=0, out_len=1, trigger_id=bos_id)
    anchor: Optional[BarAnchor] = monitor.snapshot_anchor(
        kv_len=0,
        out_len=1,
        trigger_id=bos_id,
        guard_state=guard_state,
        text_span_count=0,
        pending_close=False,
    )

    # Lazy blank-memory state for Trigger B and Selective VCD re-decode
    cached_mem_blank: Optional[torch.Tensor] = mem_blank[0] if mem_blank is not None else None
    cached_coord_blank: Optional[torch.Tensor] = mem_blank[1] if mem_blank is not None else None
    cached_blank_out_extra: Optional[Dict[str, Any]] = None
    if mem_blank is not None and len(mem_blank) >= 3 and isinstance(mem_blank[2], dict):
        cached_blank_out_extra = _init_rewind_out_extra(model, mem_blank[2], device)
    elif (
        cached_mem_blank is not None
        and base_out_extra is not None
        and base_out_extra.get("mem_y_norm") is not None
        and isinstance(cached_mem_blank, torch.Tensor)
        and cached_mem_blank.ndim >= 2
        and int(base_out_extra["mem_y_norm"].shape[1]) == int(cached_mem_blank.shape[1])
    ):
        cached_blank_out_extra = {
            "sys_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
            "staves_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
            "mem_y_norm": base_out_extra["mem_y_norm"],
        }
    past_ref: Any = None
    ref_synced_len: int = 0

    def _make_extra_at(
        base_ex: Optional[Dict[str, Any]],
        prefix_len: int,
        *,
        include_ca_stats: bool = True,
    ) -> Optional[Dict[str, Any]]:
        if base_ex is None:
            return None
        pref = out_ids[:prefix_len]
        s_cnt = sum(1 for t in pref if _guard_sys_id is not None and t == _guard_sys_id)
        sd_cnt = sum(1 for t in pref if _staff_def_id is not None and t == _staff_def_id)
        return _step_out_extra(
            base_ex,
            sys_count=s_cnt,
            staff_def_count=sd_cnt,
            device=device,
            include_ca_stats=include_ca_stats,
        )

    def _prepare_past_ref_anchor(anchor_kv_len: int) -> Any:
        nonlocal cached_mem_blank, cached_coord_blank, cached_blank_out_extra, past_ref, ref_synced_len
        if cached_mem_blank is None:
            blank_img = torch.ones_like(images)
            cached_mem_blank, _, b_rinfo = model.encode_image(blank_img, **blank_enc_kwargs)
            cached_coord_blank = b_rinfo.get("coord_feat")
            cached_blank_out_extra = _init_rewind_out_extra(model, b_rinfo, device)
        if past_ref is None:
            past_ref = model.precompute_cross_kv(cached_mem_blank, coord_feat=cached_coord_blank)
            ref_synced_len = 0
        if anchor_kv_len > ref_synced_len:
            sync_ids = torch.tensor(
                [out_ids[ref_synced_len:anchor_kv_len]], dtype=torch.long, device=device
            )
            _, _, _, _, past_ref = model._decode_tokens_impl(
                sync_ids,
                memory=None,
                return_mtp=False,
                return_aux=False,
                past_kvs=past_ref,
                use_cache=True,
                apply_tok_dropout=False,
                out_extra=_make_extra_at(cached_blank_out_extra, ref_synced_len),
            )
            ref_synced_len = anchor_kv_len
        if ref_synced_len > anchor_kv_len:
            return model._slice_music_prefix_kvs(past_ref, 0, anchor_kv_len)
        return past_ref

    _mtp_heads = getattr(model, "mtp_heads", None)
    n_mtp = len(_mtp_heads) if (use_mtp_spec and _mtp_heads is not None) else 0

    n_triggered = 0
    n_general_triggered = 0
    n_accepted = 0
    bars_checked = 0
    visual_kl_checks = 0
    verify_passes = 0
    draft_proposed = 0
    draft_accepted = 0
    last_csl_rejected_sys_idx = -1
    hard_loop_breaks = 0
    trigger_reasons: Dict[str, int] = {
        "meter": 0,
        "staff": 0,
        "register": 0,
        "visual_kl": 0,
        "loop_1bar": 0,
        "loop_2bar": 0,
        "loop_4bar": 0,
        "loop_hard_break": 0,
        "post_final_bar_loop": 0,
        "cross_sys_loop": 0,
        "zero_bar_eos": 0,
        "text_span_loop": 0,
    }
    flagged_measures: List[Dict[str, Any]] = []
    rewind_ms = 0.0
    final_bar_anchor: Optional[BarAnchor] = None

    def _extract_drafts(mtp_logits_list: Any, pos_idx: int) -> List[int]:
        if n_mtp <= 0 or not mtp_logits_list or pending_close or monitor.in_text_span():
            return []
        drafts_out: List[int] = []
        for m_logits in mtp_logits_list:
            tid = int(m_logits[0, pos_idx, :].argmax(dim=-1).item())
            if tid == eos_id:
                drafts_out.append(tid)
                break
            if monitor.is_full and bekern_full.is_mode_switch_token(tid):
                break
            drafts_out.append(tid)
        return drafts_out

    cur_id = int(bos_id)
    drafts: List[int] = []
    steps_taken = 0
    done = False
    while (len(out_ids) - 1) < int(max_len) and steps_taken < int(max_len) * 2 and not done:
        rem_toks = min(int(max_len) - (len(out_ids) - 1), int(max_len) * 2 - steps_taken)
        can_spec = (n_mtp > 0) and (not pending_close) and (not monitor.in_text_span())
        m = min(len(drafts), rem_toks - 1) if can_spec else 0
        past_len = kv_len

        if m > 0:
            verify_ids = torch.tensor([[cur_id] + drafts[:m]], dtype=torch.long, device=device)
        else:
            verify_ids = torch.tensor([[cur_id]], dtype=torch.long, device=device)

        step_extra = _make_extra_at(base_out_extra, past_len, include_ca_stats=want_ca)
        v_logits, v_mtp, v_sys_y, _, new_past_kvs = model._decode_tokens_impl(
            verify_ids,
            memory=None,
            return_mtp=(n_mtp > 0),
            return_aux=want_sys_y,
            past_kvs=past_kvs,
            use_cache=True,
            apply_tok_dropout=False,
            out_extra=step_extra,
        )
        verify_passes += 1
        draft_proposed += m

        v_ca_rows: Optional[List[List[float]]] = (
            step_extra["ca_xy_stats"][0].detach().float().cpu().tolist()
            if (ca_by_pos is not None and step_extra is not None and isinstance(step_extra.get("ca_xy_stats"), torch.Tensor))
            else None
        )

        v_sys_y_row: Optional[List[float]] = (
            [float(x) for x in v_sys_y[0].detach().float().cpu().tolist()]
            if (want_sys_y and isinstance(v_sys_y, torch.Tensor) and v_sys_y.ndim == 2 and int(v_sys_y.shape[0]) >= 1)
            else None
        )
        v_gate_seq = getattr(model, "_last_text_gate_probs_seq", None) if text_open_ids is not None else None
        v_gate_last = getattr(model, "_last_text_gate_prob", None) if text_open_ids is not None else None

        for j in range(m + 1):
            step_kv_len = past_len + 1 + j
            step_logits = v_logits[0, j, :].float()

            # Layer-3 text mode gate
            if text_open_ids is not None:
                gate_prob_j: Optional[float] = None
                if isinstance(v_gate_seq, torch.Tensor) and v_gate_seq.ndim == 2 and j < int(v_gate_seq.shape[1]):
                    gate_prob_j = float(v_gate_seq[0, j].item())
                elif j == m and isinstance(v_gate_last, torch.Tensor):
                    gate_prob_j = float(v_gate_last[0].item())
                if gate_prob_j is not None and gate_prob_j < float(model.cfg.mode_gate_conf_thresh):
                    step_logits = step_logits.clone()
                    step_logits[text_open_ids] = float("-inf")

            if can_decode_text and pending_close:
                next_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
                pending_close = False
                tok_prob = 1.0
                tok_lp = 0.0
            elif (
                rw_cfg.enabled
                and monitor.is_full
                and monitor.in_text_span()
                and monitor.should_force_close_text_span()
            ):
                next_id = int(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
                tok_prob = 1.0
                tok_lp = 0.0
                trigger_reasons["text_span_loop"] = trigger_reasons.get("text_span_loop", 0) + 1
            else:
                if use_grammar:
                    allowed = _allowed_id_set(monitor.grammar_state, eos_id=eos_id)
                    if allowed:
                        mask = _build_allowed_mask(allowed, vocab_size, device)
                        cand_logits = step_logits + mask
                        if torch.isfinite(cand_logits).any():
                            step_logits = cand_logits
                if guard_state is not None:
                    _allow_sys = (
                        monitor.grammar_state.can_emit_sys()
                        if (use_grammar and monitor.grammar_state is not None)
                        else True
                    )
                    _pens = guard_state.logit_penalties(
                        eos_id=eos_id,
                        rest_ids=_guard_rest_ids,
                        bar_rest_id=_guard_bar_rest_id,
                        barline_ids=_guard_barline_ids,
                        sys_id=_guard_sys_id,
                        staff_id=_guard_staff_id,
                        allow_sys=_allow_sys,
                        lyric_open_ids=_guard_lyric_open_ids,
                        text_span_close_id=_guard_text_span_close_id,
                    )
                    if _pens:
                        step_logits = step_logits.clone()
                        for _pid, _pen in _pens.items():
                            if 0 <= _pid < vocab_size:
                                step_logits[_pid] = step_logits[_pid] - float(_pen)
                if rw_cfg.enabled and monitor.is_full and not monitor.in_text_span():
                    _supp_txt = monitor.suppressed_text_span_open_ids()
                    if _supp_txt:
                        _pre_top = int(step_logits.argmax(dim=-1).item())
                        _cand_txt = step_logits.clone()
                        for _stid in _supp_txt:
                            _cand_txt[_stid] = float("-inf")
                        if torch.isfinite(_cand_txt).any():
                            step_logits = _cand_txt
                            if _pre_top in _supp_txt:
                                trigger_reasons["text_span_loop"] = (
                                    trigger_reasons.get("text_span_loop", 0) + 1
                                )
                log_probs = F.log_softmax(step_logits, dim=-1)
                next_id = int(step_logits.argmax(dim=-1).item())
                tok_lp = float(log_probs[next_id].item())
                tok_prob = float(math.exp(tok_lp)) if math.isfinite(tok_lp) else 0.0

            predecoded_span_bytes: Optional[List[int]] = None
            predecoded_trimmed = False
            if (
                rw_cfg.enabled
                and can_decode_text
                and not (can_decode_text and pending_close)
                and next_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS
            ):
                _kv_pre = (
                    model._slice_music_prefix_kvs(new_past_kvs, 0, step_kv_len)
                    if j < m
                    else new_past_kvs
                )
                _mem_b_pre = model._slice_mem_batch(mem, 0)
                _coord_b_pre = coord_feat[0:1] if coord_feat is not None else None
                _past_b_pre = model._slice_past_kvs_batch(_kv_pre, 0)
                for _retry_txt in range(4):
                    if next_id not in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                        break
                    _open_tok_s = monitor.tok_str(next_id)
                    _is_lyr_open = _is_sys_lyr_open_tag(_open_tok_s)
                    _cand_bytes = model._decode_utf8_text_span(
                        _mem_b_pre,
                        _coord_b_pre,
                        past_kvs_b=_past_b_pre,
                        open_tok_id=next_id,
                        disable_cycle_guard=disable_cycle_guard,
                    )
                    _cand_trimmed = False
                    _stripped_all_anc = False
                    if _is_lyr_open:
                        _raw_b = [int(b) for b in _cand_bytes if 0 <= int(b) < 256]
                        _raw_words = bytes(_raw_b).decode("utf-8", errors="ignore").split()
                        _had_anc = any(w.startswith("@") and len(w) >= 2 and w[1:].isdigit() for w in _raw_words)
                        _cand_bytes, _cand_trimmed = _trim_excess_text_span_anchors(
                            _cand_bytes,
                            max_anchors=monitor.text_span_anchor_cap(_open_tok_s),
                            max_note_count=(monitor.cur_sys_note_count if monitor.cur_sys_note_count > 0 else None),
                            is_sys_lyr=True,
                        )
                        _trim_b = [int(b) for b in _cand_bytes if 0 <= int(b) < 256]
                        _trim_words = bytes(_trim_b).decode("utf-8", errors="ignore").split()
                        _has_kept_anc = any(w.startswith("@") and len(w) >= 2 and w[1:].isdigit() for w in _trim_words)
                        _stripped_all_anc = bool(_had_anc and not _has_kept_anc)
                        if monitor.should_suppress_sys_lyr_span(
                            _open_tok_s,
                            _trim_words,
                            stripped_all_anchors=_stripped_all_anc,
                        ):
                            _alt_logits = step_logits.clone()
                            _alt_logits[next_id] = float("-inf")
                            if torch.isfinite(_alt_logits).any():
                                step_logits = _alt_logits
                                log_probs = F.log_softmax(step_logits, dim=-1)
                                next_id = int(step_logits.argmax(dim=-1).item())
                                tok_lp = float(log_probs[next_id].item())
                                tok_prob = float(math.exp(tok_lp)) if math.isfinite(tok_lp) else 0.0
                                trigger_reasons["text_span_loop"] = (
                                    trigger_reasons.get("text_span_loop", 0) + 1
                                )
                                continue
                    predecoded_span_bytes = _cand_bytes
                    predecoded_trimmed = _cand_trimmed
                    break

            out_ids.append(next_id)
            if want_sys_y:
                sy_j: Optional[float] = (
                    v_sys_y_row[j] if (v_sys_y_row is not None and j < len(v_sys_y_row)) else None
                )
                pos_j = past_len + j
                if pos_j < len(sys_y_by_pos):
                    sys_y_by_pos[pos_j] = sy_j
                else:
                    sys_y_by_pos.append(sy_j)
            if ca_by_pos is not None:
                ca_j: List[float] = (
                    v_ca_rows[j] if (v_ca_rows is not None and j < len(v_ca_rows)) else [0.0, 0.0, 0.0, 0.0]
                )
                pos_ca_j = past_len + j
                if pos_ca_j < len(ca_by_pos):
                    ca_by_pos[pos_ca_j] = ca_j
                else:
                    ca_by_pos.append(ca_j)
            steps_taken += 1

            is_draft_pos = j < m
            matched_draft = is_draft_pos and (next_id == drafts[j])
            if matched_draft:
                draft_accepted += 1

            # Dual-head UTF-8 text span decoding
            opened_text_span = False
            kv_for_text: Any = None
            _span_payload_bytes = b""
            if can_decode_text and next_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                if predecoded_span_bytes is not None:
                    span_bytes = predecoded_span_bytes
                    if predecoded_trimmed:
                        trigger_reasons["text_span_loop"] = trigger_reasons.get("text_span_loop", 0) + 1
                else:
                    kv_for_text = (
                        model._slice_music_prefix_kvs(new_past_kvs, 0, step_kv_len)
                        if j < m
                        else new_past_kvs
                    )
                    mem_b = model._slice_mem_batch(mem, 0)
                    coord_b = coord_feat[0:1] if coord_feat is not None else None
                    past_kvs_b = model._slice_past_kvs_batch(kv_for_text, 0)
                    span_bytes = model._decode_utf8_text_span(
                        mem_b,
                        coord_b,
                        past_kvs_b=past_kvs_b,
                        open_tok_id=next_id,
                        disable_cycle_guard=disable_cycle_guard,
                    )
                    if rw_cfg.enabled:
                        _open_s2 = monitor.tok_str(next_id)
                        _is_lyr2 = _is_sys_lyr_open_tag(_open_s2)
                        span_bytes, _trimmed_anchors = _trim_excess_text_span_anchors(
                            span_bytes,
                            max_anchors=monitor.text_span_anchor_cap(_open_s2),
                            max_note_count=(monitor.cur_sys_note_count if (_is_lyr2 and monitor.cur_sys_note_count > 0) else None),
                            is_sys_lyr=_is_lyr2,
                        )
                        if _trimmed_anchors:
                            trigger_reasons["text_span_loop"] = trigger_reasons.get("text_span_loop", 0) + 1
                text_spans.append(span_bytes)
                _span_payload_bytes = bytes(int(b) for b in span_bytes if 0 <= int(b) < 256)
                pending_close = True
                opened_text_span = True
            if monitor.is_full and next_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                monitor.record_text_span_open(next_id, _span_payload_bytes)

            if next_id == eos_id:
                _reserved_csl_eos = (
                    1
                    if (
                        rw_cfg.cross_sys_loop_enabled
                        and int(rw_cfg.max_rewinds_per_page) >= 2
                        and trigger_reasons.get("cross_sys_loop", 0) == 0
                    )
                    else 0
                )
                if (
                    rw_cfg.enabled
                    and n_general_triggered < int(rw_cfg.max_rewinds_per_page) - _reserved_csl_eos
                    and len(out_ids) >= 2
                    and monitor.evaluate_zero_bar_eos(
                        decoded_toks=[monitor.tok_str(tid) for tid in out_ids[:-1]]
                    )
                ):
                    t_rw = time.perf_counter()
                    n_triggered += 1
                    n_general_triggered += 1
                    trigger_reasons["zero_bar_eos"] = trigger_reasons.get("zero_bar_eos", 0) + 1
                    eos_kv_len = step_kv_len - 1
                    eos_anchor = monitor.snapshot_anchor(
                        kv_len=eos_kv_len,
                        out_len=len(out_ids) - 1,
                        trigger_id=out_ids[-2],
                        guard_state=guard_state,
                        text_span_count=len(text_spans),
                        pending_close=pending_close,
                    )
                    sliced_kv = model._slice_music_prefix_kvs(new_past_kvs, 0, eos_anchor.kv_len)
                    eos_vcd_alpha = float(rw_cfg.vcd_alpha) if float(rw_cfg.vcd_alpha) > 0.0 else 0.0
                    eos_past_ref = _prepare_past_ref_anchor(eos_anchor.kv_len) if eos_vcd_alpha > 0.0 else None
                    win = _beam_redecode_bar(
                        model=model,
                        past_kvs_anchor=sliced_kv,
                        anchor=eos_anchor,
                        monitor=monitor,
                        failed_bar_ids=[int(eos_id)],
                        failed_raw_lp=float("-inf"),
                        eos_id=eos_id,
                        cfg=rw_cfg,
                        device=device,
                        ignore_lp_drop=True,
                        past_ref_anchor=eos_past_ref,
                        vcd_alpha=eos_vcd_alpha,
                        trig_reason="zero_bar_eos",
                        out_extra=_make_extra_at(base_out_extra, eos_anchor.kv_len, include_ca_stats=False),
                        blank_out_extra=_make_extra_at(cached_blank_out_extra, eos_anchor.kv_len, include_ca_stats=False),
                        already_emitted_staves=monitor.staves_in_cur_bar,
                    )
                    if win is not None:
                        win_ids, _win_lp, _win_errs = win
                        rem_budget = int(max_len) - (eos_anchor.out_len - 1)
                        if len(win_ids) > rem_budget:
                            win = None
                    if win is not None:
                        win_ids, _win_lp, _win_errs = win
                        guard_state = monitor.restore_anchor(eos_anchor)
                        out_ids = out_ids[: eos_anchor.out_len]
                        if want_sys_y:
                            sys_y_by_pos = sys_y_by_pos[: eos_anchor.kv_len]
                        if ca_by_pos is not None:
                            ca_by_pos = ca_by_pos[: eos_anchor.kv_len]
                        text_spans = text_spans[: eos_anchor.text_span_count]
                        pending_close = eos_anchor.pending_close
                        past_kvs = model._slice_music_prefix_kvs(new_past_kvs, 0, eos_anchor.kv_len)
                        kv_len = eos_anchor.kv_len
                        if past_ref is not None and ref_synced_len > eos_anchor.kv_len:
                            past_ref = model._slice_music_prefix_kvs(past_ref, 0, eos_anchor.kv_len)
                            ref_synced_len = eos_anchor.kv_len
                        replay_in = [eos_anchor.trigger_id] + win_ids[:-1]
                        if replay_in:
                            rep_t = torch.tensor([replay_in], dtype=torch.long, device=device)
                            rep_extra = _make_extra_at(base_out_extra, kv_len, include_ca_stats=want_ca)
                            _, _, rep_sys_y, _, past_kvs = model._decode_tokens_impl(
                                rep_t,
                                memory=None,
                                return_mtp=False,
                                return_aux=want_sys_y,
                                past_kvs=past_kvs,
                                use_cache=True,
                                apply_tok_dropout=False,
                                out_extra=rep_extra,
                            )
                            if want_sys_y:
                                if isinstance(rep_sys_y, torch.Tensor) and rep_sys_y.ndim == 2 and int(rep_sys_y.shape[0]) >= 1:
                                    sys_y_by_pos.extend(float(x) for x in rep_sys_y[0].detach().float().cpu().tolist())
                                else:
                                    sys_y_by_pos.extend([None] * len(replay_in))
                            if ca_by_pos is not None:
                                if rep_extra is not None and isinstance(rep_extra.get("ca_xy_stats"), torch.Tensor):
                                    ca_by_pos.extend(rep_extra["ca_xy_stats"][0].detach().float().cpu().tolist())
                                else:
                                    ca_by_pos.extend([[0.0, 0.0, 0.0, 0.0]] * len(replay_in))
                            kv_len += len(replay_in)
                        out_ids.extend(win_ids)
                        for wid in win_ids[:-1]:
                            monitor.observe_token(wid)
                            if guard_state is not None:
                                guard_state.update(monitor.tok_str(wid))
                        last_win_id = win_ids[-1]
                        last_win_tok = monitor.tok_str(last_win_id)
                        n_accepted += 1
                        rewind_ms += (time.perf_counter() - t_rw) * 1000.0
                        if last_win_id == eos_id:
                            done = True
                            break
                        monitor.commit_bar_close(last_win_tok if last_win_tok in _BAR_CLOSE_TOKENS else "bar")
                        if guard_state is not None:
                            guard_state.update(last_win_tok)
                        anchor = monitor.snapshot_anchor(
                            kv_len=kv_len,
                            out_len=len(out_ids),
                            trigger_id=last_win_id,
                            guard_state=guard_state,
                            text_span_count=len(text_spans),
                            pending_close=pending_close,
                        )
                        cur_id = last_win_id
                        drafts = []
                        break
                    flagged_measures.append(
                        {
                            "system_index": int(monitor.sys_idx),
                            "bar_in_system": int(monitor.bar_idx),
                            "measure": 0,
                            "flags": ["zero_bar_eos"],
                        }
                    )
                    rewind_ms += (time.perf_counter() - t_rw) * 1000.0

                kv_len = step_kv_len
                past_kvs = new_past_kvs
                done = True
                break

            _cur_sys_cos = (
                _compute_sys_band_visual_cos(images, monitor.sys_idx, _sys_cnt_pred)
                if monitor.sys_idx >= 1 and monitor.tok_str(next_id) in ("<sys>", *_BAR_CLOSE_TOKENS)
                else None
            )
            _sys_cos_pair_fn = (
                (lambda p_idx, c_idx: _compute_sys_band_visual_cos_pair(images, p_idx, c_idx, _sys_cnt_pred))
                if monitor.sys_idx >= 1
                else None
            )
            ev = monitor.observe_token(
                next_id,
                prob=tok_prob,
                logprob=tok_lp,
                step_logits=step_logits if rw_cfg.visual_kl_enabled else None,
                sys_visual_cos=_cur_sys_cos,
                sys_visual_cos_pair_fn=_sys_cos_pair_fn,
            )
            if guard_state is not None:
                guard_state.update(monitor.tok_str(next_id))

            if ev == "sys":
                if rw_cfg.enabled and monitor.last_sys_loop_flagged:
                    trigger_reasons["cross_sys_loop"] = trigger_reasons.get("cross_sys_loop", 0) + 1
                    flagged_measures.append(
                        {
                            "system_index": int(max(0, monitor.sys_idx - 1)),
                            "bar_in_system": 0,
                            "measure": int(monitor.total_bars),
                            "loop_dice": round(float(monitor.last_sys_loop_dice), 4),
                            "flags": ["cross_sys_loop"],
                        }
                    )
                final_bar_anchor = None
                anchor = monitor.snapshot_anchor(
                    kv_len=step_kv_len,
                    out_len=len(out_ids),
                    trigger_id=next_id,
                    guard_state=guard_state,
                    text_span_count=len(text_spans),
                    pending_close=pending_close,
                )
            elif ev == "bar_close":
                bar_tok = monitor.tok_str(next_id)
                bars_checked += 1
                trig_reason: Optional[str] = None
                failed_errs: Dict[str, float] = {"meter_err": 0.0, "voice_err": 0.0, "staff_err": 0.0, "max_reg_jump": 0.0}
                _VERBATIM_BAR_LOOP_REASONS = ("loop_1bar", "loop_2bar", "post_final_bar_loop")
                if rw_cfg.enabled and anchor is not None:
                    if n_general_triggered < int(rw_cfg.max_rewinds_per_page):
                        _reserved_csl = (
                            1
                            if (
                                rw_cfg.cross_sys_loop_enabled
                                and int(rw_cfg.max_rewinds_per_page) >= 2
                                and trigger_reasons.get("cross_sys_loop", 0) == 0
                            )
                            else 0
                        )
                        _non_csl_budget = int(rw_cfg.max_rewinds_per_page) - _reserved_csl
                        trig_reason, failed_errs = monitor.evaluate_trigger_a(
                            bar_tok=bar_tok,
                            sys_visual_cos=_cur_sys_cos,
                            sys_visual_cos_pair_fn=_sys_cos_pair_fn,
                        )
                        if trig_reason == "cross_sys_loop" and monitor.sys_idx == last_csl_rejected_sys_idx:
                            trig_reason = None
                        if (
                            trig_reason is not None
                            and trig_reason not in ("cross_sys_loop", *_VERBATIM_BAR_LOOP_REASONS)
                            and n_general_triggered >= _non_csl_budget
                        ):
                            trig_reason = None
                        if (
                            trig_reason is None
                            and n_general_triggered < _non_csl_budget
                            and monitor.should_check_visual_kl()
                        ):
                            visual_kl_checks += 1
                            if cached_mem_blank is None:
                                blank_img = torch.ones_like(images)
                                cached_mem_blank, _, b_rinfo = model.encode_image(blank_img, **blank_enc_kwargs)
                                cached_coord_blank = b_rinfo.get("coord_feat")
                                cached_blank_out_extra = _init_rewind_out_extra(model, b_rinfo, device)
                            mean_kl, past_ref, ref_synced_len = _compute_bar_visual_kl(
                                model=model,
                                mem_blank=cached_mem_blank,
                                coord_blank=cached_coord_blank,
                                past_ref=past_ref,
                                ref_synced_len=ref_synced_len,
                                out_ids=out_ids,
                                bar_start_out_idx=anchor.out_len,
                                note_rel_positions=monitor.cur_bar_note_positions,
                                bar_step_logits=monitor.cur_bar_step_logits,
                                device=device,
                                out_extra=_make_extra_at(cached_blank_out_extra, ref_synced_len),
                            )
                            if mean_kl < float(rw_cfg.visual_kl_thr):
                                trig_reason = "visual_kl"
                    if trig_reason is None:
                        # Dedicated non-exhaustible verbatim bar-loop guard (independent of
                        # max_rewinds_per_page so prior cross_sys_loop/meter rewinds can never
                        # mask a 3+ verbatim bar hallucination loop).
                        _loop_r, _loop_d = monitor.evaluate_bar_loop()
                        if _loop_r in _VERBATIM_BAR_LOOP_REASONS:
                            trig_reason = _loop_r
                            failed_errs = monitor.compute_bar_errors(bar_tok=bar_tok)
                            failed_errs["loop_dice"] = float(_loop_d)

                if trig_reason is not None and anchor is not None:
                    t_rw = time.perf_counter()
                    n_triggered += 1
                    if trig_reason not in _VERBATIM_BAR_LOOP_REASONS:
                        n_general_triggered += 1
                    trigger_reasons[trig_reason] = trigger_reasons.get(trig_reason, 0) + 1
                    failed_bar_ids = list(monitor.cur_bar_ids)
                    failed_raw_lp = float(sum(monitor.cur_bar_logprobs))

                    sliced_kv = model._slice_music_prefix_kvs(new_past_kvs, 0, anchor.kv_len)
                    bar_vcd_alpha = (
                        float(rw_cfg.vcd_alpha)
                        if (
                            float(rw_cfg.vcd_alpha) > 0.0
                            and trig_reason in ("loop_1bar", "loop_2bar", "loop_4bar", "cross_sys_loop", "visual_kl", "zero_bar_eos")
                        )
                        else 0.0
                    )
                    bar_past_ref = _prepare_past_ref_anchor(anchor.kv_len) if bar_vcd_alpha > 0.0 else None
                    win = _beam_redecode_bar(
                        model=model,
                        past_kvs_anchor=sliced_kv,
                        anchor=anchor,
                        monitor=monitor,
                        failed_bar_ids=failed_bar_ids,
                        failed_raw_lp=failed_raw_lp,
                        eos_id=eos_id,
                        cfg=rw_cfg,
                        device=device,
                        past_ref_anchor=bar_past_ref,
                        vcd_alpha=bar_vcd_alpha,
                        trig_reason=trig_reason,
                        failed_errs=failed_errs,
                        out_extra=_make_extra_at(base_out_extra, anchor.kv_len, include_ca_stats=False),
                        blank_out_extra=_make_extra_at(cached_blank_out_extra, anchor.kv_len, include_ca_stats=False),
                    )
                    if win is not None:
                        win_ids, _win_lp, _win_errs = win
                        rem_budget = int(max_len) - (anchor.out_len - 1)
                        if len(win_ids) > rem_budget:
                            win = None
                    if win is not None:
                        win_ids, _win_lp, _win_errs = win
                        # Accept: restore anchor, replay winning bar in one chunk forward
                        guard_state = monitor.restore_anchor(anchor)
                        out_ids = out_ids[: anchor.out_len]
                        if want_sys_y:
                            sys_y_by_pos = sys_y_by_pos[: anchor.kv_len]
                        if ca_by_pos is not None:
                            ca_by_pos = ca_by_pos[: anchor.kv_len]
                        text_spans = text_spans[: anchor.text_span_count]
                        pending_close = anchor.pending_close
                        past_kvs = model._slice_music_prefix_kvs(new_past_kvs, 0, anchor.kv_len)
                        kv_len = anchor.kv_len
                        # Reset blank KV cache if it synced past anchor.kv_len
                        if past_ref is not None and ref_synced_len > anchor.kv_len:
                            past_ref = model._slice_music_prefix_kvs(past_ref, 0, anchor.kv_len)
                            ref_synced_len = anchor.kv_len

                        # Feed [anchor.trigger_id, *win_ids[:-1]] in one chunk so kv_len advances cleanly
                        replay_in = [anchor.trigger_id] + win_ids[:-1]
                        if replay_in:
                            rep_t = torch.tensor([replay_in], dtype=torch.long, device=device)
                            rep_extra = _make_extra_at(base_out_extra, kv_len, include_ca_stats=want_ca)
                            _, _, rep_sys_y, _, past_kvs = model._decode_tokens_impl(
                                rep_t,
                                memory=None,
                                return_mtp=False,
                                return_aux=want_sys_y,
                                past_kvs=past_kvs,
                                use_cache=True,
                                apply_tok_dropout=False,
                                out_extra=rep_extra,
                            )
                            if want_sys_y:
                                if isinstance(rep_sys_y, torch.Tensor) and rep_sys_y.ndim == 2 and int(rep_sys_y.shape[0]) >= 1:
                                    sys_y_by_pos.extend(float(x) for x in rep_sys_y[0].detach().float().cpu().tolist())
                                else:
                                    sys_y_by_pos.extend([None] * len(replay_in))
                            if ca_by_pos is not None:
                                if rep_extra is not None and isinstance(rep_extra.get("ca_xy_stats"), torch.Tensor):
                                    ca_by_pos.extend(rep_extra["ca_xy_stats"][0].detach().float().cpu().tolist())
                                else:
                                    ca_by_pos.extend([[0.0, 0.0, 0.0, 0.0]] * len(replay_in))
                            kv_len += len(replay_in)

                        out_ids.extend(win_ids)
                        for wid in win_ids[:-1]:
                            monitor.observe_token(wid)
                            if guard_state is not None:
                                guard_state.update(monitor.tok_str(wid))
                        last_win_id = win_ids[-1]
                        last_win_tok = monitor.tok_str(last_win_id)
                        n_accepted += 1
                        rewind_ms += (time.perf_counter() - t_rw) * 1000.0
                        if last_win_id == eos_id:
                            done = True
                            break
                        monitor.commit_bar_close(last_win_tok if last_win_tok in _BAR_CLOSE_TOKENS else "bar")
                        if guard_state is not None:
                            guard_state.update(last_win_tok)
                        anchor = monitor.snapshot_anchor(
                            kv_len=kv_len,
                            out_len=len(out_ids),
                            trigger_id=last_win_id,
                            guard_state=guard_state,
                            text_span_count=len(text_spans),
                            pending_close=pending_close,
                        )
                        if last_win_tok == "bar-light-heavy":
                            final_bar_anchor = anchor
                        cur_id = last_win_id
                        drafts = []
                        break
                    if trig_reason == "cross_sys_loop":
                        last_csl_rejected_sys_idx = int(monitor.sys_idx)
                    if trig_reason == "post_final_bar_loop":
                        cut_anchor = (
                            final_bar_anchor
                            if (final_bar_anchor is not None and final_bar_anchor.sys_idx == monitor.sys_idx)
                            else anchor
                        )
                        guard_state = monitor.restore_anchor(cut_anchor)
                        out_ids = out_ids[: cut_anchor.out_len] + [int(eos_id)]
                        if want_sys_y:
                            sys_y_by_pos = sys_y_by_pos[: cut_anchor.kv_len]
                        if ca_by_pos is not None:
                            ca_by_pos = ca_by_pos[: cut_anchor.kv_len]
                        text_spans = text_spans[: cut_anchor.text_span_count]
                        flagged_measures.append(
                            {
                                "system_index": int(monitor.sys_idx),
                                "bar_in_system": int(monitor.bar_idx),
                                "measure": int(monitor.total_bars),
                                "flags": ["post_final_bar_loop"],
                            }
                        )
                        kv_len = cut_anchor.kv_len
                        rewind_ms += (time.perf_counter() - t_rw) * 1000.0
                        done = True
                        break
                    # Hard Loop-Break Fallback: if beam redecode returned None on >= 3 consecutive
                    # verbatim identical bars (length >= loop_min_toks, or >= 4 of any length) or
                    # verbatim 2-bar repeat (loop_2bar with dice >= 0.999), deterministically
                    # truncate the repeated tail at `anchor` and force `<sys>` (if more systems
                    # are expected and allowed) or `<eos>`.
                    _cur_bar_norm_len = (
                        len(_normalize_bar_note_rhythm_toks(monitor.cur_bar_toks))
                        if trig_reason == "loop_1bar"
                        else 0
                    )
                    _consec_ident = monitor.consecutive_identical_bars() if trig_reason == "loop_1bar" else 0
                    _should_hard_break = (
                        (
                            trig_reason == "loop_1bar"
                            and (
                                _consec_ident >= 4
                                or (
                                    _consec_ident >= 3
                                    and _cur_bar_norm_len >= max(1, int(rw_cfg.loop_min_toks))
                                )
                            )
                        )
                        or (
                            trig_reason == "loop_2bar"
                            and float(failed_errs.get("loop_dice", 0.0)) >= 0.999
                        )
                    )
                    if _should_hard_break:
                        hard_loop_breaks += 1
                        trigger_reasons["loop_hard_break"] = trigger_reasons.get("loop_hard_break", 0) + 1
                        guard_state = monitor.restore_anchor(anchor)
                        out_ids = out_ids[: anchor.out_len]
                        if want_sys_y:
                            sys_y_by_pos = sys_y_by_pos[: anchor.kv_len]
                        if ca_by_pos is not None:
                            ca_by_pos = ca_by_pos[: anchor.kv_len]
                        text_spans = text_spans[: anchor.text_span_count]
                        pending_close = anchor.pending_close
                        past_kvs = model._slice_music_prefix_kvs(new_past_kvs, 0, anchor.kv_len)
                        kv_len = anchor.kv_len
                        if past_ref is not None and ref_synced_len > anchor.kv_len:
                            past_ref = model._slice_music_prefix_kvs(past_ref, 0, anchor.kv_len)
                            ref_synced_len = anchor.kv_len
                        _want_sys_break = (
                            _guard_sys_id is not None
                            and len(out_ids) < int(max_len)
                            and hard_loop_breaks <= 2
                            and _sys_cnt_pred is not None
                            and (monitor.sys_idx + 1) < int(round(float(_sys_cnt_pred)))
                            and (
                                guard_state is None
                                or (
                                    not guard_state.should_suppress_sys()
                                    and not guard_state.should_suppress_single_sys_orchestral()
                                )
                            )
                        )
                        flagged_measures.append(
                            {
                                "system_index": int(monitor.sys_idx),
                                "bar_in_system": int(monitor.bar_idx),
                                "measure": int(monitor.total_bars),
                                "flags": [f"{trig_reason}_hard_break"],
                            }
                        )
                        if _want_sys_break and _guard_sys_id is not None:
                            rep_t = torch.tensor([[int(anchor.trigger_id)]], dtype=torch.long, device=device)
                            rep_extra = _make_extra_at(base_out_extra, kv_len, include_ca_stats=want_ca)
                            _, _, rep_sys_y, _, past_kvs = model._decode_tokens_impl(
                                rep_t,
                                memory=None,
                                return_mtp=False,
                                return_aux=want_sys_y,
                                past_kvs=past_kvs,
                                use_cache=True,
                                apply_tok_dropout=False,
                                out_extra=rep_extra,
                            )
                            if want_sys_y:
                                if isinstance(rep_sys_y, torch.Tensor) and rep_sys_y.ndim == 2 and int(rep_sys_y.shape[0]) >= 1:
                                    sys_y_by_pos.append(float(rep_sys_y[0, 0].detach().float().cpu().item()))
                                else:
                                    sys_y_by_pos.append(None)
                            if ca_by_pos is not None:
                                if rep_extra is not None and isinstance(rep_extra.get("ca_xy_stats"), torch.Tensor):
                                    ca_by_pos.append(rep_extra["ca_xy_stats"][0, 0].detach().float().cpu().tolist())
                                else:
                                    ca_by_pos.append([0.0, 0.0, 0.0, 0.0])
                            kv_len += 1
                            out_ids.append(int(_guard_sys_id))
                            monitor.observe_token(int(_guard_sys_id))
                            if guard_state is not None:
                                guard_state.update("<sys>")
                            final_bar_anchor = None
                            anchor = monitor.snapshot_anchor(
                                kv_len=kv_len,
                                out_len=len(out_ids),
                                trigger_id=int(_guard_sys_id),
                                guard_state=guard_state,
                                text_span_count=len(text_spans),
                                pending_close=pending_close,
                            )
                            cur_id = int(_guard_sys_id)
                            drafts = []
                            rewind_ms += (time.perf_counter() - t_rw) * 1000.0
                            break
                        out_ids.append(int(eos_id))
                        rewind_ms += (time.perf_counter() - t_rw) * 1000.0
                        done = True
                        break
                    # Rejected rewind: preserve literal failed_bar_ids and flag "printed_meter_mismatch"
                    # iff failed_errs["meter_err"] > 1e-3.
                    if float(failed_errs.get("meter_err", 0.0)) > 1e-3:
                        flagged_measures.append(
                            {
                                "system_index": int(monitor.sys_idx),
                                "bar_in_system": int(monitor.bar_idx),
                                "measure": int(monitor.total_bars + 1),
                                "meter_err": round(float(failed_errs["meter_err"]), 4),
                                "flags": ["printed_meter_mismatch"],
                            }
                        )
                    rewind_ms += (time.perf_counter() - t_rw) * 1000.0

                monitor.commit_bar_close(bar_tok)
                anchor = monitor.snapshot_anchor(
                    kv_len=step_kv_len,
                    out_len=len(out_ids),
                    trigger_id=next_id,
                    guard_state=guard_state,
                    text_span_count=len(text_spans),
                    pending_close=pending_close,
                )
                if bar_tok == "bar-light-heavy":
                    final_bar_anchor = anchor

            if opened_text_span or pending_close or monitor.in_text_span():
                past_kvs = (
                    kv_for_text
                    if kv_for_text is not None
                    else (model._slice_music_prefix_kvs(new_past_kvs, 0, step_kv_len) if j < m else new_past_kvs)
                )
                kv_len = step_kv_len
                cur_id = next_id
                drafts = []
                break

            if is_draft_pos:
                if matched_draft:
                    continue
                # First draft mismatch at j: truncate KV to step_kv_len and draft from position j
                past_kvs = model._slice_music_prefix_kvs(new_past_kvs, 0, step_kv_len)
                kv_len = step_kv_len
                cur_id = next_id
                _is_msw = monitor.is_full and bekern_full.is_mode_switch_token(next_id)
                drafts = _extract_drafts(v_mtp, j) if (n_mtp > 0 and not _is_msw) else []
                break

            # Bonus token (j == m, all m drafts matched) or 1-token step (m == 0)
            past_kvs = new_past_kvs
            kv_len = step_kv_len
            cur_id = next_id
            _is_msw = monitor.is_full and bekern_full.is_mode_switch_token(next_id)
            drafts = _extract_drafts(v_mtp, m) if (n_mtp > 0 and not _is_msw) else []

    total_ms = (time.perf_counter() - t_start) * 1000.0
    seq = torch.tensor([out_ids], dtype=torch.long, device=device)
    sys_y_norms: Optional[List[float]] = None
    if want_sys_y and sys_y_by_pos:
        _pad_id = int(getattr(model.cfg, "resolved_pad_id", lambda: bekern_full.PAD_ID)())
        _cps_id = bekern_full.PREV_STATE_CLOSE_ID if monitor.is_full else None
        sys_y_norms = decode_flags.extract_sys_y_norms_from_trace(
            out_ids,
            sys_y_by_pos,
            id_to_tok={tid: monitor.tok_str(tid) for tid in range(vocab_size)},
            bos_id=int(bos_id),
            eos_id=int(eos_id),
            pad_id=_pad_id,
            sys_id=int(_guard_sys_id if _guard_sys_id is not None else -1),
            close_prev_state_id=_cps_id,
        )
        if sys_y_norms is not None:
            router_info["sys_y_norms"] = sys_y_norms
    if ca_by_pos is not None:
        ca_t = (
            torch.tensor(ca_by_pos, dtype=torch.float32).unsqueeze(0)
            if ca_by_pos
            else torch.zeros((1, 0, 4), dtype=torch.float32)
        )
        router_info["ca_xy_stats"] = ca_t
    stats: Dict[str, Any] = {
        "router_info": router_info,
        "sys_y_norms": sys_y_norms,
        "ca_xy_stats": router_info.get("ca_xy_stats"),
        "text_spans": text_spans,
        "flagged_measures": flagged_measures,
        "rewind_telemetry": {
            "n_triggered": int(n_triggered),
            "n_accepted": int(n_accepted),
            "trigger_reasons": trigger_reasons,
            "bars_checked": int(bars_checked),
            "visual_kl_checks": int(visual_kl_checks),
            "rewind_ms": round(float(rewind_ms), 2),
            "latency_ms": round(float(total_ms), 2),
            "mtp_k": int(1 + n_mtp),
            "verify_passes": int(verify_passes),
            "draft_proposed": int(draft_proposed),
            "draft_accepted": int(draft_accepted),
            "acceptance_rate": round(draft_accepted / draft_proposed, 6) if draft_proposed > 0 else None,
        },
    }
    return seq, stats


def run_bar_kv_rewind(
    model: Any,
    images: torch.Tensor,
    **kwargs: Any,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Task-2 canonical wrapper returning ``(tokens, flagged_measures)`` with Visual-KL disabled by default."""
    cfg = kwargs.pop("cfg", None) or BarRewindConfig(enabled=True, visual_kl_enabled=False)
    seq, stats = generate_with_bar_kv_rewind(model, images, cfg=cfg, **kwargs)
    vocab_size = int(model.cfg.vocab_size)
    id_to_tok = (
        bekern_full.FULL_ID_TO_TOKEN
        if bekern_full.is_bekern_full_vocab_size(vocab_size)
        else getattr(grammar, "ID_TO_TOKEN", bekern_full.FULL_ID_TO_TOKEN)
    )
    toks = [id_to_tok.get(int(i), "") for i in seq[0].tolist() if id_to_tok.get(int(i), "") not in ("<bos>", "<eos>", "<pad>", "")]
    return toks, list(stats.get("flagged_measures", []))
