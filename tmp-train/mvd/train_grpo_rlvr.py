#!/usr/bin/env python3
"""Sequence-Level GRPO / RLVR Post-Training for UniOMR v2 (NorthStar Verifier v2 + Dr. GRPO).

Directly optimizes free-run sequence ordering (``tok_lcs``), bar/voice structure
(``bar_note_f1``), system completeness (``sys_completeness``), beat conservation
(``r_meter``), expressive/Layer-3 token accuracy (``expr_l3_f1`` when
``bekern_full`` / ``layer_mask == 15``), rest-bar excess (steepened
``rbe_penalty``), multi-staff consistency (``staff_drop_penalty``), dropped-system
cliffs (``dropped_system_penalty``), clean ``<eos>`` termination
(``no_eos_penalty``), anti-looping (``loop_penalty``), and blank-page abstention
(``neg_control``) using Dr. GRPO / GRPO anchored to a frozen EMA reference policy
(``--kl-beta 0.04``).

Supports BOTH ``265``-vocab (``v2a``) and ``746``-vocab (``bekern-full``)
``UniOMRv2Net`` checkpoints, including ``--aniso-patch-merger`` (``PatchMerger1x2``),
``--max-mem-tokens 6144``, ``CoordKey-CA``, and ``YOCO-CLA`` KV caches.

Reuses existing utilities from ``rlvr_verifier.py``, ``rlvr_grpo.py``,
``eval_uni_suite31.py``, ``train_uni_v2.py``, ``bekern_full.py``, and
``uni_omr_v2.py`` without duplicating core logic.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
import copy
from dataclasses import asdict, dataclass
import inspect
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full  # noqa: E402
import eval_uni_suite31 as eval_s31  # noqa: E402
import rlvr_clean_verifier  # noqa: E402
import rlvr_grpo  # noqa: E402
import rlvr_verifier  # noqa: E402
import train_uni_v2  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


# ---------------------------------------------------------------------------
# Composite Sequence Reward Weights (NorthStar-Aligned Verifier v2)
# ---------------------------------------------------------------------------

# Positive weights (standard / non-full rows, sum = 1.00)
W_TOK_LCS: float = 0.40
W_BAR_NOTE_F1: float = 0.30
W_SYS_COMPLETENESS: float = 0.20
W_METER: float = 0.10

# Positive weights (bekern-full / layer_mask == 15 rows, sum = 1.00)
W_TOK_LCS_FULL: float = 0.30
W_BAR_NOTE_F1_FULL: float = 0.25
W_EXPR_L3: float = 0.15

# Penalty weights (NorthStar-Aligned Verifier v2)
W_REST_BAR_EXCESS: float = 0.30
RBE_SATURATION: float = 5.0
W_STAFF_DROP: float = 0.25
W_DROPPED_SYS: float = 0.35
W_NO_EOS: float = 0.30
W_LOOP: float = 0.35

# EXP-L3 (v23) Structural & Staff-Consistency Penalty Weights (LearnS31-03 + LearnNS-03)
W_SCHEMA_STAFF_DEF: float = 0.50
W_HEADER_BODY_STAFF: float = 0.40
W_VOICE_OVERFLOW_COLLAPSE: float = 0.15
_LEGACY_SCHEMA_TOKENS = frozenset(("<schema:v1>", "<schema:v2>", "<schema:v2a>"))

# Unlabeled structural reward weights (for --unlabeled-hw-manifest)
W_UNLABELED_BASE_WITH_SYS: float = 0.65
W_UNLABELED_SYS_CONSIST: float = 0.20
W_UNLABELED_DENSITY_WITH_SYS: float = 0.15
W_UNLABELED_BASE_NO_SYS: float = 0.80
W_UNLABELED_DENSITY_NO_SYS: float = 0.20
UNLABELED_NO_EOS_MULT: float = 0.70

_SPECIAL_SKIP = frozenset(("<pad>", "<bos>", "PAD", "BOS"))
_SPECIAL_EOS = frozenset(("<eos>", "EOS"))
_SCHEMA_TOKENS = frozenset(bekern_full.SCHEMA_TOKENS)
_TEXT_SPAN_OPENS = frozenset(bekern_full.TEXT_SPAN_OPEN_TOKENS)
_TEXT_SPAN_CLOSE = str(bekern_full.TEXT_SPAN_CLOSE_TOKEN)
_LEGACY_FSA_VOCAB = frozenset(
    tok
    for tok in bekern_full.FULL_VOCAB[: bekern_full.LEGACY_VOCAB_SIZE]
    if tok not in _SPECIAL_SKIP and tok not in _SPECIAL_EOS
) | {"<pickup>"}
_EXPR_L23_TOKENS = frozenset(
    tok
    for tok, tid in bekern_full.FULL_TOKEN_TO_ID.items()
    if bekern_full.TOKEN_LAYER_ID[tid] in (2, 3)
)

Id2Tok = Union[Mapping[int, str], Sequence[str]]


# ---------------------------------------------------------------------------
# Fast Pure-Python Composite OMR Sequence Reward (< 5 ms / sample on CPU)
# ---------------------------------------------------------------------------

def _lookup_tok(tid: int, id2tok: Optional[Id2Tok]) -> str:
    if id2tok is None:
        return bekern_full.FULL_ID_TO_TOKEN.get(tid, "")
    if isinstance(id2tok, Mapping):
        return str(id2tok.get(tid, ""))
    if 0 <= tid < len(id2tok):
        return str(id2tok[tid])
    return ""


def _normalize_tokens(
    seq: Union[str, Sequence[str], Sequence[int]],
    id2tok: Optional[Id2Tok] = None,
) -> List[str]:
    """Normalize string, token-list, or token-ID sequence into cleaned token strings."""
    if seq is None:
        return []
    if isinstance(seq, str):
        raw: List[str] = seq.split()
    else:
        items = seq.tolist() if hasattr(seq, "tolist") else list(seq)
        if not items:
            return []
        if isinstance(items[0], (int, np.integer)):
            raw = [_lookup_tok(int(t), id2tok) for t in items]
        else:
            raw = [str(t) for t in items]

    out: List[str] = []
    for tok in raw:
        if not tok:
            continue
        if tok in _SPECIAL_EOS:
            break
        if tok in _SPECIAL_SKIP:
            continue
        out.append(tok)
    return out


def _strip_layer3_and_schema(toks: Sequence[str]) -> List[str]:
    """Return music-layer tokens only (strips ``<schema:*>`` and Layer-3 text spans).

    Prevents free-text lyric/tempo payloads inside ``<open> ... </text_span>``
    from corrupting pitched-note extraction, rest counts, or ``<staff>`` checks.
    """
    music: List[str] = []
    in_text_span = False
    for tok in toks:
        if in_text_span:
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            continue
        if tok in _SCHEMA_TOKENS or tok == _TEXT_SPAN_CLOSE:
            continue
        music.append(tok)
    return music


def _extract_expr_layer3_tokens(toks: Sequence[str]) -> List[str]:
    """Extract Layer-2 expressive music tokens and Layer-3 text-span tokens."""
    out: List[str] = []
    in_text_span = False
    for tok in toks:
        if in_text_span:
            out.append(tok)
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            out.append(tok)
            continue
        if tok in _EXPR_L23_TOKENS:
            out.append(tok)
    return out


def _compute_r_meter(music_toks: Sequence[str]) -> Tuple[bool, float, int, int]:
    """Compute beat-conservation score ``r_meter`` via ``rlvr_grpo._walk_parse_and_meter``."""
    needs_bf = not rlvr_grpo._BF_METER_TOKENS.isdisjoint(music_toks)
    if needs_bf:
        fsa_toks = [
            t for t in music_toks
            if t in bekern_full.FULL_TOKEN_TO_ID and t not in _SPECIAL_SKIP and t not in _SPECIAL_EOS
        ]
    else:
        fsa_toks = [t for t in music_toks if t in _LEGACY_FSA_VOCAB]
    if not fsa_toks:
        return False, 0.0, 0, 0
    parse_ok, _n_notes, n_valid_bars, n_checked_bars = rlvr_grpo._walk_parse_and_meter(
        fsa_toks, tol=rlvr_grpo.METER_TOL, use_bekern_full=needs_bf
    )
    if not parse_ok:
        return False, 0.0, 0, 0
    if n_checked_bars > 0:
        return (
            True,
            float(n_valid_bars) / float(n_checked_bars),
            int(n_valid_bars),
            int(n_checked_bars),
        )
    return True, 1.0, 0, 0


def _fast_tok_lcs_f1(pred_toks: Sequence[str], ref_toks: Sequence[str]) -> float:
    """Exact bit-parallel token LCS F1 (``2 * LCS / (|pred| + |ref|)``) in O(|b|*|a|/64)."""
    n_p = len(pred_toks)
    n_r = len(ref_toks)
    if n_p == 0 and n_r == 0:
        return 1.0
    if n_p == 0 or n_r == 0:
        return 0.0
    sym_map: Dict[str, int] = {}
    pred_ids: List[int] = []
    for t in pred_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        pred_ids.append(sid)
    ref_ids: List[int] = []
    for t in ref_toks:
        sid = sym_map.get(t)
        if sid is None:
            sid = len(sym_map)
            sym_map[t] = sid
        ref_ids.append(sid)
    lcs_len = rlvr_verifier._bit_parallel_lcs_len(pred_ids, ref_ids)
    return (2.0 * float(lcs_len)) / float(n_p + n_r)


@dataclass
class _ParsedRef:
    """Pre-parsed reference sequence reused across all ``G`` rollouts of a page."""

    ref_clean: List[str]
    ref_music: List[str]
    ref_expr: List[str]
    is_neg_control: bool
    use_expr_weight: bool
    ref_meter_parse_ok: bool
    n_sys_ref: int
    ref_bars: List[Any]
    rest_ref: int
    max_voice_ref: int
    n_staff_ref: int


def _prepare_ref(
    ref_toks: Union[str, Sequence[str], Sequence[int]],
    *,
    id2tok: Optional[Id2Tok] = None,
    is_neg_control: Optional[bool] = None,
    is_bekern_full: Optional[bool] = None,
    layer_mask: Optional[int] = None,
) -> _ParsedRef:
    """Normalize and structurally parse a reference sequence once per page."""
    ref_clean = _normalize_tokens(ref_toks, id2tok=id2tok)
    ref_music = _strip_layer3_and_schema(ref_clean)
    has_no_music = len(ref_music) == 0 and all(t in _SCHEMA_TOKENS for t in ref_clean)
    neg_ctrl = has_no_music if is_neg_control is None else bool(is_neg_control)
    if layer_mask is not None:
        use_expr = (int(layer_mask) & 0b1111) == 15
    elif is_bekern_full is not None:
        use_expr = bool(is_bekern_full)
    else:
        use_expr = bool(ref_clean) and (ref_clean[0] == "<schema:full>")
    if neg_ctrl:
        return _ParsedRef(
            ref_clean=ref_clean,
            ref_music=[],
            ref_expr=[],
            is_neg_control=True,
            use_expr_weight=use_expr,
            ref_meter_parse_ok=False,
            n_sys_ref=0,
            ref_bars=[],
            rest_ref=0,
            max_voice_ref=0,
            n_staff_ref=0,
        )
    n_sys_ref, ref_bars, rest_ref, max_voice_ref = rlvr_verifier._parse_bekern_structure(ref_music)
    n_staff_ref = sum(1 for t in ref_music if t == "<staff>")
    ref_meter_parse_ok, _, _, _ = _compute_r_meter(ref_music)
    ref_expr = _extract_expr_layer3_tokens(ref_clean) if use_expr else []
    return _ParsedRef(
        ref_clean=ref_clean,
        ref_music=ref_music,
        ref_expr=ref_expr,
        is_neg_control=False,
        use_expr_weight=use_expr,
        ref_meter_parse_ok=ref_meter_parse_ok,
        n_sys_ref=n_sys_ref,
        ref_bars=ref_bars,
        rest_ref=rest_ref,
        max_voice_ref=max_voice_ref,
        n_staff_ref=n_staff_ref,
    )


def _analyze_header_and_body_staves(toks: Sequence[str]) -> Dict[str, Any]:
    """Parse system-0 header staff definitions/clefs and modal body staff count."""
    if not toks:
        return {
            "has_schema_full": False,
            "has_legacy_schema": False,
            "has_music": False,
            "n_header_staff_defs": 0,
            "n_header_clefs": 0,
            "n_header_staves": 0,
            "modal_body_staves": 0,
            "has_any_staff_sep": False,
            "has_voice_overflow": False,
        }
    has_schema_full = "<schema:full>" in toks
    has_legacy_schema = any(t in _LEGACY_SCHEMA_TOKENS for t in toks)

    # Locate boundary between system-0 header and body (skipping text spans in header)
    n = len(toks)
    in_text = False
    body_start = n
    hdr_staff_defs = 0
    hdr_clefs = 0
    for i, t in enumerate(toks):
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t == "<staff-def>":
            hdr_staff_defs += 1
            continue
        if t.startswith("clef-"):
            hdr_clefs += 1
            continue
        if (
            t in _SCHEMA_TOKENS
            or t in ("<part>", "<group>", "</group>")
            or t.startswith("key")
            or t.startswith("time-")
            or t.startswith("bar-repeat")
        ):
            continue
        body_start = i
        break

    body_toks = toks[body_start:]
    has_music = any(t not in _SCHEMA_TOKENS for t in toks)
    n_header_staves = hdr_staff_defs if hdr_staff_defs > 0 else hdr_clefs

    # Count staves per musical measure in body (1 + number of <staff> separators per bar)
    measure_staves: List[int] = []
    cur_staves = 1
    cur_has_tok = False
    has_any_staff_sep = False
    has_voice_overflow = False
    in_text = False
    for t in body_toks:
        if in_text:
            if t == _TEXT_SPAN_CLOSE:
                in_text = False
            continue
        if t in _TEXT_SPAN_OPENS:
            in_text = True
            continue
        if t == "<sys>":
            if cur_has_tok:
                measure_staves.append(cur_staves)
            cur_staves = 1
            cur_has_tok = False
            continue
        if t == "bar" or t == "=" or (t.startswith("bar-") and t != "bar-rest"):
            if cur_has_tok:
                measure_staves.append(cur_staves)
            cur_staves = 1
            cur_has_tok = False
            continue
        if t == "<staff>":
            cur_staves += 1
            has_any_staff_sep = True
            cur_has_tok = True
            continue
        if t in ("voice-3", "voice-4"):
            has_voice_overflow = True
        if t not in _SCHEMA_TOKENS:
            cur_has_tok = True
    if cur_has_tok:
        measure_staves.append(cur_staves)

    modal_body_staves = 0
    if measure_staves:
        counts: Dict[int, int] = {}
        for s in measure_staves:
            counts[s] = counts.get(s, 0) + 1
        # Mode with tie-break toward larger staff count
        modal_body_staves = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    return {
        "has_schema_full": bool(has_schema_full),
        "has_legacy_schema": bool(has_legacy_schema),
        "has_music": bool(has_music),
        "n_header_staff_defs": int(hdr_staff_defs),
        "n_header_clefs": int(hdr_clefs),
        "n_header_staves": int(n_header_staves),
        "modal_body_staves": int(modal_body_staves),
        "has_any_staff_sep": bool(has_any_staff_sep),
        "has_voice_overflow": bool(has_voice_overflow),
    }


def compute_v23_structural_penalties(
    pred_clean: Sequence[str],
    *,
    ref_clean: Optional[Sequence[str]] = None,
    expected_staves: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute EXP-L3 (LearnS31-03 + LearnNS-03) structural & staff-consistency penalties.

    Returns a dict with:
      - ``schema_staff_def_penalty`` (1.0 -> -0.50): non-empty ``<schema:full>`` missing
        ``<staff-def>`` in header OR emitting any legacy ``<schema:v1|v2|v2a>`` token.
      - ``header_body_staff_penalty`` (1.0 -> -0.40): ``n_header_staves != modal_body_staves``
        or multi-staff header with zero ``<staff>`` delimiters in body.
      - ``voice_overflow_collapse_penalty`` (1.0 -> -0.15): ``voice-3``/``voice-4`` overflow
        while ``n_header_staves < 3`` on a ``>= 3``-staff page (from ``expected_staves`` or
        ``ref_clean``), OR in unlabeled mode (no ``ref_clean`` and no ``expected_staves``)
        when ``voice-3``/``voice-4`` overflow occurs on a single-staff collapse
        (``n_header_staves <= 1`` or ``modal_body_staves <= 1``).
      - ``total_v23_penalty``: weighted sum to subtract from reward.
    """
    pred_info = _analyze_header_and_body_staves(pred_clean)

    # 1. Strict <staff-def> under <schema:full> & zero legacy schema tokens
    schema_staff_def_pen = (
        1.0
        if pred_info["has_music"]
        and (
            pred_info["has_legacy_schema"]
            or (pred_info["has_schema_full"] and pred_info["n_header_staff_defs"] == 0)
        )
        else 0.0
    )

    # 2. Header-vs-body staff-count consistency
    n_hdr = pred_info["n_header_staves"]
    modal_body = pred_info["modal_body_staves"]
    header_body_mismatch = False
    if n_hdr > 0 and modal_body > 0:
        if n_hdr != modal_body:
            header_body_mismatch = True
        elif n_hdr > 1 and not pred_info["has_any_staff_sep"]:
            header_body_mismatch = True
    header_body_staff_pen = 1.0 if header_body_mismatch else 0.0

    # 3. Duplicate-clef collapse / voice-3,4 overflow guard
    eff_exp_staves = expected_staves
    if eff_exp_staves is None and ref_clean:
        ref_info = _analyze_header_and_body_staves(ref_clean)
        eff_exp_staves = max(ref_info["n_header_staves"], ref_info["modal_body_staves"])
    if eff_exp_staves is not None:
        voice_overflow_pen = (
            1.0
            if (
                pred_info["has_voice_overflow"]
                and n_hdr < 3
                and int(eff_exp_staves) >= 3
            )
            else 0.0
        )
    else:
        # Unlabeled mode without staff metadata: guard against single-staff collapse
        # squeezing multi-staff polyphony into voice-3/voice-4 on 1 staff.
        voice_overflow_pen = (
            1.0
            if (pred_info["has_voice_overflow"] and (n_hdr <= 1 or modal_body <= 1))
            else 0.0
        )

    total_pen = (
        W_SCHEMA_STAFF_DEF * schema_staff_def_pen
        + W_HEADER_BODY_STAFF * header_body_staff_pen
        + W_VOICE_OVERFLOW_COLLAPSE * voice_overflow_pen
    )
    return {
        "schema_staff_def_penalty": float(schema_staff_def_pen),
        "header_body_staff_penalty": float(header_body_staff_pen),
        "voice_overflow_collapse_penalty": float(voice_overflow_pen),
        "total_v23_penalty": float(total_pen),
        "n_header_staff_defs": int(pred_info["n_header_staff_defs"]),
        "modal_body_staves": int(modal_body),
    }


def compute_omr_sequence_reward(
    pred_toks: Union[str, Sequence[str], Sequence[int]],
    ref_toks: Union[str, Sequence[str], Sequence[int]],
    *,
    id2tok: Optional[Id2Tok] = None,
    is_neg_control: Optional[bool] = None,
    terminated_eos: bool = True,
    is_bekern_full: Optional[bool] = None,
    layer_mask: Optional[int] = None,
    _parsed_ref: Optional[_ParsedRef] = None,
    enable_v23_struct_rewards: bool = False,
    expected_staves: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute NorthStar-Aligned Verifier v2 sequence-level OMR reward (< 5 ms/sample on CPU).

    Normal music rows (``ref_toks != []``):
      Standard (non-full):
        ``pos = 0.40 * tok_lcs + 0.30 * bar_note_f1 + 0.20 * sys_completeness + 0.10 * r_meter``
      Full-layer (``bekern_full`` / ``layer_mask == 15``):
        ``pos = 0.30 * tok_lcs + 0.25 * bar_note_f1 + 0.20 * sys_completeness
                + 0.10 * r_meter + 0.15 * expr_l3_f1``
      Penalties:
        ``- 0.30 * min(1.0, rest_bar_excess / 5.0)``
        ``- 0.25 * staff_drop_penalty``
        ``- 0.35 * dropped_system_penalty``  (when ``pred_sys < ref_sys - 1`` or ``pred_sys/ref_sys < 0.75``)
        ``- 0.30 * no_eos_penalty``          (when ``not terminated_eos``)
        ``- 0.35 * loop_penalty``            (when ``rlvr_grpo.has_repetition_loop(pred_clean)``)

    Negative-control rows (``ref_toks == []``):
      ``R = +1.0`` iff ``pred_toks == []`` (clean abstention),
      else ``-0.50 - 0.50 * min(1.0, len(pred_toks) / 10.0)`` (step-floor penalty in ``[-1.0, -0.5]``).
    """
    pred_clean = _normalize_tokens(pred_toks, id2tok=id2tok)
    pr = (
        _parsed_ref
        if _parsed_ref is not None
        else _prepare_ref(
            ref_toks,
            id2tok=id2tok,
            is_neg_control=is_neg_control,
            is_bekern_full=is_bekern_full,
            layer_mask=layer_mask,
        )
    )
    ref_clean = pr.ref_clean

    if pr.is_neg_control:
        pred_non_schema = [t for t in pred_clean if t not in _SCHEMA_TOKENS]
        if len(pred_non_schema) == 0:
            return {
                "reward": 1.0,
                "tok_lcs": 1.0,
                "bar_note_f1": 1.0,
                "sys_completeness": 1.0,
                "r_meter": 1.0,
                "expr_l3_f1": 0.0,
                "use_expr_weight": False,
                "rest_bar_excess": 0,
                "rbe_penalty": 0.0,
                "staff_drop_penalty": 0.0,
                "dropped_system_penalty": 0.0,
                "no_eos_penalty": 0.0,
                "loop_penalty": 0.0,
                "has_loop": False,
                "terminated_eos": bool(terminated_eos),
                "nc_fp_penalty": 0.0,
                "schema_staff_def_penalty": 0.0,
                "header_body_staff_penalty": 0.0,
                "voice_overflow_collapse_penalty": 0.0,
                "is_neg_control": True,
                "n_sys_pred": 0,
                "n_sys_ref": 0,
                "n_bars_pred": 0,
                "n_bars_ref": 0,
                "n_staff_pred": 0,
                "n_staff_ref": 0,
            }
        nc_fp = (
            1.0
            if enable_v23_struct_rewards
            else (0.50 + 0.50 * min(1.0, float(len(pred_non_schema)) / 10.0))
        )
        return {
            "reward": float(-nc_fp),
            "tok_lcs": 0.0,
            "bar_note_f1": 0.0,
            "sys_completeness": 0.0,
            "r_meter": 0.0,
            "expr_l3_f1": 0.0,
            "use_expr_weight": False,
            "rest_bar_excess": 0,
            "rbe_penalty": 0.0,
            "staff_drop_penalty": 0.0,
            "dropped_system_penalty": 0.0,
            "no_eos_penalty": 0.0,
            "loop_penalty": 0.0,
            "has_loop": False,
            "terminated_eos": bool(terminated_eos),
            "nc_fp_penalty": float(nc_fp),
            "schema_staff_def_penalty": 0.0,
            "header_body_staff_penalty": 0.0,
            "voice_overflow_collapse_penalty": 0.0,
            "is_neg_control": True,
            "n_sys_pred": 0,
            "n_sys_ref": 0,
            "n_bars_pred": 0,
            "n_bars_ref": 0,
            "n_staff_pred": 0,
            "n_staff_ref": 0,
        }

    # 1. Exact bit-parallel token LCS F1 (includes all layers & Layer-3 spans)
    tok_lcs = _fast_tok_lcs_f1(pred_clean, ref_clean)

    # 2. Music-layer structural parse (strip <schema:*> & Layer-3 text spans)
    pred_music = _strip_layer3_and_schema(pred_clean)

    n_sys_pred, pred_bars, rest_pred, max_voice_pred = rlvr_verifier._parse_bekern_structure(pred_music)
    n_sys_ref = pr.n_sys_ref
    ref_bars = pr.ref_bars
    rest_ref = pr.rest_ref
    max_voice_ref = pr.max_voice_ref

    # 3. Per-bar pitched-note multiset F1
    bar_note_f1 = rlvr_verifier._compute_bar_note_f1(pred_bars, ref_bars)

    # 4. System & measure completeness
    m_pred = len(pred_bars)
    m_ref = len(ref_bars)
    if n_sys_pred == 0 and n_sys_ref > 0:
        sys_completeness = 0.0
    else:
        sys_match = max(0.0, 1.0 - abs(n_sys_pred - n_sys_ref) / float(max(n_sys_ref, 1)))
        bar_match = max(0.0, 1.0 - abs(m_pred - m_ref) / float(max(m_ref, 1)))
        sys_completeness = float(sys_match * bar_match)

    # 5. Beat-conservation score (r_meter via rlvr_grpo._walk_parse_and_meter)
    if pr.ref_meter_parse_ok:
        _meter_ok, r_meter, _, _ = _compute_r_meter(pred_music)
    else:
        r_meter = 1.0 if pred_music == pr.ref_music else 0.0

    # 6. Expressive (Layer-2) & Layer-3 token F1 when bekern_full / layer_mask == 15
    use_expr = pr.use_expr_weight
    if layer_mask is not None:
        use_expr = (int(layer_mask) & 0b1111) == 15
    elif is_bekern_full is not None:
        use_expr = bool(is_bekern_full)
    if use_expr:
        pred_expr = _extract_expr_layer3_tokens(pred_clean)
        ref_expr = pr.ref_expr if pr.use_expr_weight else _extract_expr_layer3_tokens(ref_clean)
        expr_l3_f1 = _fast_tok_lcs_f1(pred_expr, ref_expr)
    else:
        expr_l3_f1 = 0.0

    # 7. Steepened rest-bar excess penalty: -0.30 * min(1.0, rbe / 5.0)
    rest_bar_excess = max(0, int(rest_pred) - int(rest_ref))
    rbe_penalty = min(1.0, float(rest_bar_excess) / RBE_SATURATION)

    # 8. <staff> and multi-voice drop consistency penalty
    n_staff_pred = sum(1 for t in pred_music if t == "<staff>")
    n_staff_ref = pr.n_staff_ref
    staff_sep_drop = (
        max(0.0, float(n_staff_ref - n_staff_pred) / float(n_staff_ref))
        if n_staff_ref > 0
        else 0.0
    )
    voice_drop = (
        max(0.0, float(max_voice_ref - max_voice_pred) / float(max_voice_ref))
        if max_voice_ref > 1
        else 0.0
    )
    staff_drop_penalty = min(1.0, max(staff_sep_drop, voice_drop))

    # 9. Dropped-system cliff penalty (-0.35 when pred_sys < ref_sys - 1 or pred_sys/ref_sys < 0.75)
    dropped_system = (
        n_sys_ref > 0
        and (
            n_sys_pred < n_sys_ref - 1
            or (float(n_sys_pred) / float(max(1, n_sys_ref))) < 0.75
        )
    )
    dropped_system_penalty = 1.0 if dropped_system else 0.0

    # 10. Truncation / no-EOS penalty (-0.30 when rollout did not emit <eos>)
    no_eos_penalty = 0.0 if bool(terminated_eos) else 1.0

    # 11. Repetition-loop penalty (-0.35 via rlvr_grpo.has_repetition_loop)
    has_loop = bool(rlvr_grpo.has_repetition_loop(pred_clean))
    loop_penalty = 1.0 if has_loop else 0.0

    # 12. Negative-control false-positive penalty (0.0 on normal music rows)
    nc_fp_penalty = 0.0

    if use_expr:
        pos_reward = (
            W_TOK_LCS_FULL * tok_lcs
            + W_BAR_NOTE_F1_FULL * bar_note_f1
            + W_SYS_COMPLETENESS * sys_completeness
            + W_METER * r_meter
            + W_EXPR_L3 * expr_l3_f1
        )
    else:
        pos_reward = (
            W_TOK_LCS * tok_lcs
            + W_BAR_NOTE_F1 * bar_note_f1
            + W_SYS_COMPLETENESS * sys_completeness
            + W_METER * r_meter
        )

    v23_pen = (
        compute_v23_structural_penalties(
            pred_clean,
            ref_clean=ref_clean,
            expected_staves=expected_staves,
        )
        if enable_v23_struct_rewards
        else {
            "schema_staff_def_penalty": 0.0,
            "header_body_staff_penalty": 0.0,
            "voice_overflow_collapse_penalty": 0.0,
            "total_v23_penalty": 0.0,
        }
    )

    reward = (
        pos_reward
        - W_REST_BAR_EXCESS * rbe_penalty
        - W_STAFF_DROP * staff_drop_penalty
        - W_DROPPED_SYS * dropped_system_penalty
        - W_NO_EOS * no_eos_penalty
        - W_LOOP * loop_penalty
        - float(v23_pen["total_v23_penalty"])
    )

    return {
        "reward": float(reward),
        "tok_lcs": float(tok_lcs),
        "bar_note_f1": float(bar_note_f1),
        "sys_completeness": float(sys_completeness),
        "r_meter": float(r_meter),
        "expr_l3_f1": float(expr_l3_f1),
        "use_expr_weight": bool(use_expr),
        "rest_bar_excess": int(rest_bar_excess),
        "rbe_penalty": float(rbe_penalty),
        "staff_drop_penalty": float(staff_drop_penalty),
        "dropped_system_penalty": float(dropped_system_penalty),
        "no_eos_penalty": float(no_eos_penalty),
        "loop_penalty": float(loop_penalty),
        "has_loop": bool(has_loop),
        "terminated_eos": bool(terminated_eos),
        "nc_fp_penalty": float(nc_fp_penalty),
        "schema_staff_def_penalty": float(v23_pen["schema_staff_def_penalty"]),
        "header_body_staff_penalty": float(v23_pen["header_body_staff_penalty"]),
        "voice_overflow_collapse_penalty": float(v23_pen["voice_overflow_collapse_penalty"]),
        "is_neg_control": False,
        "n_sys_pred": int(n_sys_pred),
        "n_sys_ref": int(n_sys_ref),
        "n_bars_pred": int(m_pred),
        "n_bars_ref": int(m_ref),
        "n_staff_pred": int(n_staff_pred),
        "n_staff_ref": int(n_staff_ref),
    }


def estimate_visual_system_count(image: torch.Tensor) -> Optional[float]:
    """Fast horizontal ink-projection fallback to estimate visual system bands on a ``(3, H, W)`` page.

    Used only when neither manifest metadata nor ``SysCountHead`` is available on an
    unlabeled real-HW page. Returns ``None`` on blank / near-uniform pages.
    """
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        return None
    with torch.no_grad():
        gray = image.detach().float().mean(dim=0)  # (H, W) in [0, 1]
        h = int(gray.shape[0])
        if h < 16:
            return None
        row_ink = (1.0 - gray).mean(dim=1)  # (H,)
        spread = float((row_ink.max() - row_ink.min()).item())
        if spread < 0.03:
            return None
        k = max(3, min(31, (h // 64) | 1))
        smoothed = F.avg_pool1d(
            row_ink.view(1, 1, h), kernel_size=k, stride=1, padding=k // 2
        ).view(-1)
        thr = float(smoothed.mean().item()) + 0.5 * float(smoothed.std(unbiased=False).item())
        active = (smoothed > thr).tolist()
        min_band = max(2, h // 100)
        bands = 0
        run = 0
        for flag in active:
            if flag:
                run += 1
            else:
                if run >= min_band:
                    bands += 1
                run = 0
        if run >= min_band:
            bands += 1
        if bands <= 0:
            return None
        return float(min(16, bands))


def compute_unlabeled_omr_sequence_reward(
    pred_toks: Union[str, Sequence[str], Sequence[int]],
    *,
    id2tok: Optional[Id2Tok] = None,
    terminated_eos: bool = True,
    expected_sys_count: Optional[float] = None,
    enable_v23_struct_rewards: bool = False,
    expected_staves: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute label-free structural RLVR reward in ``[0, 1]`` for unlabeled real-HW pages.

    Wraps ``rlvr_grpo.compute_unlabeled_structural_reward`` (supporting both 265-vocab
    ``v2a`` and 746-vocab ``bekern-full`` with Layer-3 spans) and augments it with:
      1. Non-degenerate note density & anti-rest-collapse (``r_density``).
      2. ``SysCountHead`` / visual staff-count consistency (``r_sys_consist``) when
         ``expected_sys_count > 0.5`` is available.
      3. Full-sequence repetition-loop guard (including Layer-3 text spans) and
         clean ``<eos>`` termination penalty.
    """
    pred_clean = _normalize_tokens(pred_toks, id2tok=id2tok)
    pred_music = _strip_layer3_and_schema(pred_clean)
    needs_bf = not rlvr_grpo._BF_METER_TOKENS.isdisjoint(pred_music)
    if needs_bf:
        fsa_toks = [
            t for t in pred_music
            if t in bekern_full.FULL_TOKEN_TO_ID and t not in _SPECIAL_SKIP and t not in _SPECIAL_EOS
        ]
    else:
        fsa_toks = [t for t in pred_music if t in _LEGACY_FSA_VOCAB]

    base = rlvr_grpo.compute_unlabeled_structural_reward(
        fsa_toks, terminated_eos=bool(terminated_eos)
    )
    n_sys_pred, pred_bars, rest_pred, _ = rlvr_verifier._parse_bekern_structure(pred_music)
    n_bars_pred = len(pred_bars)
    n_notes = int(base["n_notes"])
    parse_ok = bool(base["parse_ok"])

    # Detect loops on both FSA-filtered tokens and raw full-vocab tokens (e.g. Layer-3 text loops)
    has_loop_full = bool(base["has_loop"]) or bool(rlvr_grpo.has_repetition_loop(pred_clean))

    # Non-degenerate note density & anti-rest-bar collapse
    if parse_ok and n_notes > 0:
        notes_per_sys = float(n_notes) / float(max(1, n_sys_pred))
        note_density = min(1.0, notes_per_sys / 4.0) * min(1.0, float(n_notes) / 4.0)
        rest_ratio = float(rest_pred) / float(max(1, n_bars_pred)) if n_bars_pred >= 2 else 0.0
        non_rest_factor = (
            1.0 if rest_ratio <= 0.50 else max(0.0, 1.0 - (rest_ratio - 0.50) / 0.50)
        )
        r_density = float(note_density * non_rest_factor)
    else:
        r_density = 0.0

    # SysCountHead / visual staff-count consistency
    has_exp_sys = expected_sys_count is not None and float(expected_sys_count) > 0.5
    if has_exp_sys:
        exp_sys = float(expected_sys_count)
        r_sys_consist = max(
            0.0, 1.0 - abs(float(n_sys_pred) - exp_sys) / max(exp_sys, 1.0)
        )
    else:
        exp_sys = 0.0
        r_sys_consist = 1.0 if n_sys_pred >= 1 else 0.0

    if not parse_ok or n_notes == 0:
        reward = 0.0
    else:
        base_rew = float(base["reward"])
        if has_exp_sys:
            reward = (
                W_UNLABELED_BASE_WITH_SYS * base_rew
                + W_UNLABELED_SYS_CONSIST * r_sys_consist
                + W_UNLABELED_DENSITY_WITH_SYS * r_density
            )
        else:
            reward = (
                W_UNLABELED_BASE_NO_SYS * base_rew
                + W_UNLABELED_DENSITY_NO_SYS * r_density
            )
        if has_loop_full and not bool(base["has_loop"]):
            reward *= float(rlvr_grpo.UNLABELED_LOOP_MULT)
        if not bool(terminated_eos):
            reward *= UNLABELED_NO_EOS_MULT
        reward = float(max(0.0, min(1.0, reward)))

    no_eos_penalty = 0.0 if bool(terminated_eos) else 1.0
    loop_penalty = 1.0 if has_loop_full else 0.0
    dropped_system_penalty = (
        1.0
        if (
            has_exp_sys
            and exp_sys >= 2.0
            and (
                float(n_sys_pred) < exp_sys - 1.0
                or (float(n_sys_pred) / max(1.0, exp_sys)) < 0.75
            )
        )
        else 0.0
    )

    v23_pen = (
        compute_v23_structural_penalties(
            pred_clean,
            ref_clean=None,
            expected_staves=expected_staves,
        )
        if enable_v23_struct_rewards
        else {
            "schema_staff_def_penalty": 0.0,
            "header_body_staff_penalty": 0.0,
            "voice_overflow_collapse_penalty": 0.0,
            "total_v23_penalty": 0.0,
        }
    )
    if enable_v23_struct_rewards:
        reward = float(max(-1.0, min(1.0, reward - float(v23_pen["total_v23_penalty"]))))

    return {
        "reward": float(reward),
        "tok_lcs": 0.0,
        "bar_note_f1": 0.0,
        "sys_completeness": float(r_sys_consist),
        "r_meter": float(base["r_meter"]),
        "expr_l3_f1": 0.0,
        "use_expr_weight": False,
        "rest_bar_excess": 0,
        "rbe_penalty": 0.0,
        "staff_drop_penalty": 0.0,
        "dropped_system_penalty": float(dropped_system_penalty),
        "no_eos_penalty": float(no_eos_penalty),
        "loop_penalty": float(loop_penalty),
        "has_loop": bool(has_loop_full),
        "terminated_eos": bool(terminated_eos),
        "nc_fp_penalty": 0.0,
        "schema_staff_def_penalty": float(v23_pen["schema_staff_def_penalty"]),
        "header_body_staff_penalty": float(v23_pen["header_body_staff_penalty"]),
        "voice_overflow_collapse_penalty": float(v23_pen["voice_overflow_collapse_penalty"]),
        "is_neg_control": False,
        "is_unlabeled": True,
        "r_parse": float(base["r_parse"]),
        "r_rhythm": float(base["r_rhythm"]),
        "r_completeness": float(base["r_completeness"]),
        "r_sys_consist": float(r_sys_consist),
        "r_density": float(r_density),
        "expected_sys_count": float(exp_sys) if has_exp_sys else None,
        "parse_ok": bool(parse_ok),
        "n_notes": int(n_notes),
        "n_sys_pred": int(n_sys_pred),
        "n_sys_ref": int(round(exp_sys)) if has_exp_sys else 0,
        "n_bars_pred": int(n_bars_pred),
        "n_bars_ref": 0,
        "n_staff_pred": sum(1 for t in pred_music if t == "<staff>"),
        "n_staff_ref": 0,
    }


# ---------------------------------------------------------------------------
# UniOMR v2 Rollout Sampling & Log-Prob Helpers (265-vocab & 746-vocab)
# ---------------------------------------------------------------------------

def _model_vocab_size(model: nn.Module) -> int:
    cfg = getattr(model, "cfg", None)
    if cfg is not None and hasattr(cfg, "vocab_size"):
        return int(cfg.vocab_size)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and hasattr(lm_head, "out_features"):
        return int(lm_head.out_features)
    return int(bekern_full.LEGACY_VOCAB_SIZE)


_SUPPORTS_KWARG_CACHE: Dict[Tuple[Any, str], bool] = {}


def _supports_kwarg(fn: Any, name: str) -> bool:
    key = (getattr(fn, "__func__", fn), name)
    cached = _SUPPORTS_KWARG_CACHE.get(key)
    if cached is not None:
        return cached
    res = name in inspect.signature(fn).parameters
    _SUPPORTS_KWARG_CACHE[key] = res
    return res


def _encode_v2_with_coord(
    model: nn.Module,
    images: torch.Tensor,
    keep_ratio_override: Optional[float] = None,
) -> Tuple[Any, Optional[torch.Tensor]]:
    """Encode images and return ``(mem_levels, coord_feat)``."""
    out = model.encode_image(
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=False,
    )
    mem_levels = out[0]
    router_info = out[2] if len(out) >= 3 and isinstance(out[2], dict) else {}
    coord_feat = router_info.get("coord_feat", None)
    return mem_levels, coord_feat


def _repeat_optional_tensor(t: Optional[torch.Tensor], repeats: int) -> Optional[torch.Tensor]:
    if t is None:
        return None
    return t.repeat_interleave(repeats, dim=0)


def _repeat_past_kvs(past_kvs: Any, repeats: int) -> Any:
    """Repeat precomputed cross-attention K/V banks along the batch dim by ``repeats``."""
    if past_kvs is None or repeats == 1:
        return past_kvs
    if isinstance(past_kvs, dict):
        return {
            "self_banks": list(past_kvs["self_banks"]),
            "cross_banks": [
                (k.repeat_interleave(repeats, dim=0), v.repeat_interleave(repeats, dim=0))
                for k, v in past_kvs["cross_banks"]
            ],
        }
    return [
        (
            self_kv,
            (
                cross_kv[0].repeat_interleave(repeats, dim=0),
                cross_kv[1].repeat_interleave(repeats, dim=0),
            )
            if cross_kv is not None
            else None,
        )
        for self_kv, cross_kv in past_kvs
    ]


def _decode_v2_step(
    model: nn.Module,
    cur_ids: torch.Tensor,
    memory: Optional[Any],
    past_kvs: Optional[Any],
    coord_feat: Optional[torch.Tensor] = None,
    *,
    has_return_aux: Optional[bool] = None,
    has_coord_feat: Optional[bool] = None,
) -> Tuple[torch.Tensor, Any]:
    """Run one KV-cached decoder step on ``UniOMRv2Net`` (supports CoordKey-CA & YOCO-CLA)."""
    kwargs: Dict[str, Any] = dict(
        memory=memory,
        return_mtp=False,
        past_kvs=past_kvs,
        use_cache=True,
        apply_tok_dropout=False,
    )
    if has_return_aux is None:
        has_return_aux = _supports_kwarg(model.decode_tokens, "return_aux")
    if has_return_aux:
        kwargs["return_aux"] = False
    if coord_feat is not None:
        if has_coord_feat is None:
            has_coord_feat = _supports_kwarg(model.decode_tokens, "coord_feat")
        if has_coord_feat:
            kwargs["coord_feat"] = coord_feat
    out = model.decode_tokens(cur_ids, **kwargs)
    return out[0], out[2]


def _decode_v2_full(
    model: nn.Module,
    inp_ids: torch.Tensor,
    memory: Any,
    coord_feat: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run full teacher-forced decoder pass on ``UniOMRv2Net``."""
    kwargs: Dict[str, Any] = dict(
        memory=memory,
        return_mtp=False,
        use_cache=False,
        apply_tok_dropout=False,
    )
    if _supports_kwarg(model.decode_tokens, "return_aux"):
        kwargs["return_aux"] = False
    if coord_feat is not None and _supports_kwarg(model.decode_tokens, "coord_feat"):
        kwargs["coord_feat"] = coord_feat
    out = model.decode_tokens(inp_ids, **kwargs)
    return out[0]


def resolve_rollout_temperatures(
    temperature: float,
    group_size: int,
    *,
    temp_spread: float = 0.0,
    stratified_temps: Optional[Sequence[float]] = None,
    temp_offset: float = 0.0,
) -> List[float]:
    """Compute per-rollout sampling temperatures for a group of size ``G``.

    - If ``stratified_temps`` is explicitly supplied, cycles/slices it to length ``G``.
    - Else if ``temp_spread > 0`` and ``G > 1``, linearly spans
      ``[max(0.05, T - spread/2), T + spread/2]`` (e.g., ``T=0.85, spread=0.30, G=4``
      -> ``[0.70, 0.80, 0.90, 1.00]``).
    - Otherwise returns ``[T] * G`` (100% identical to legacy uniform sampling).
    """
    G = max(1, int(group_size))
    off = float(temp_offset)
    if stratified_temps is not None and len(stratified_temps) > 0:
        base = [float(stratified_temps[g % len(stratified_temps)]) for g in range(G)]
    elif float(temp_spread) > 0.0 and G > 1:
        lo = float(temperature) - 0.5 * float(temp_spread)
        hi = float(temperature) + 0.5 * float(temp_spread)
        base = [lo + (hi - lo) * (float(g) / float(G - 1)) for g in range(G)]
    else:
        base = [float(temperature)] * G
    return [0.0 if (t + off) <= 0.0 else max(0.05, t + off) for t in base]


@torch.no_grad()
def sample_v2_rollouts(
    model: nn.Module,
    images: torch.Tensor,
    *,
    group_size: int = 4,
    max_len: int = 1536,
    temperature: float = 0.7,
    temperatures: Optional[Sequence[float]] = None,
    top_p: float = 0.95,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    keep_ratio_override: Optional[float] = None,
    amp_dtype: Optional[torch.dtype] = None,
    view_images: Optional[torch.Tensor] = None,
) -> rlvr_grpo.RolloutBatch:
    """Sample ``G`` rollouts per page under ``BekernFullGrammarState`` (746) or ``PrefixState`` (265).

    Uses ``@torch.no_grad()`` (rather than ``torch.inference_mode()``) because the
    trainable ``model`` lazily populates RoPE caches (``rope1d``, ``encoder.rope2d``,
    ``encoder.axial_rope``) on unseen ``(H, W, L)`` shapes; allocating those caches
    under ``inference_mode()`` would poison the subsequent autograd backward pass.
    """
    G = int(group_size)
    if G < 1:
        raise ValueError(f"group_size must be >= 1, got {G}")
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")

    was_training = model.training
    model.eval()
    use_amp = (amp_dtype is not None) and (images.device.type == "cuda")
    try:
        B = int(images.shape[0])
        device = images.device
        vocab_size = _model_vocab_size(model)
        pad_id, bos_id, eos_id, _, tok_to_id, _ = eval_s31._vocab_spec(vocab_size)

        # Hoist signature checks once outside the decode loop
        has_return_aux = _supports_kwarg(model.decode_tokens, "return_aux")
        has_coord_feat = _supports_kwarg(model.decode_tokens, "coord_feat")

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if view_images is not None:
                mem_v, coord_v = _encode_v2_with_coord(
                    model, view_images, keep_ratio_override=keep_ratio_override
                )
                if hasattr(model, "precompute_cross_kv"):
                    past_kvs: Optional[Any] = model.precompute_cross_kv(mem_v, coord_feat=coord_v)
                    mem_exp: Optional[Any] = None
                    coord_exp: Optional[torch.Tensor] = None
                else:
                    mem_exp = mem_v
                    coord_exp = coord_v
                    past_kvs = None
            else:
                mem, coord_feat = _encode_v2_with_coord(
                    model, images, keep_ratio_override=keep_ratio_override
                )
                if hasattr(model, "precompute_cross_kv"):
                    past_kvs = _repeat_past_kvs(
                        model.precompute_cross_kv(mem, coord_feat=coord_feat), G
                    )
                    mem_exp = None
                    coord_exp = None
                else:
                    mem_exp = rlvr_grpo._repeat_memory(mem, G)
                    coord_exp = _repeat_optional_tensor(coord_feat, G)
                    past_kvs = None

        N = B * G
        cur_ids = torch.full((N, 1), bos_id, dtype=torch.long, device=device)
        finished_cpu: List[bool] = [False] * N

        states: Optional[List[Any]] = None
        allowed_idx_cache: Dict[Tuple[int, ...], torch.Tensor] = {}
        if use_grammar:
            states = [
                eval_s31._make_grammar_state(
                    vocab_size, strict=strict_grammar, vocab_map=tok_to_id
                )
                for _ in range(N)
            ]

        out_tokens_cpu: List[torch.Tensor] = [torch.full((N, 1), bos_id, dtype=torch.long)]
        old_lp_steps_cpu: List[torch.Tensor] = []
        mask_steps_cpu: List[torch.Tensor] = []

        for _ in range(int(max_len)):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, past_kvs = _decode_v2_step(
                    model,
                    cur_ids,
                    memory=mem_exp if past_kvs is None else None,
                    past_kvs=past_kvs,
                    coord_feat=coord_exp if past_kvs is None else None,
                    has_return_aux=has_return_aux,
                    has_coord_feat=has_coord_feat,
                )
            # Single D2H transfer per step; all FSA masking, top-p sampling & EOS checks run on CPU
            raw_step_cpu = logits[:, -1, :].float().cpu()  # (N, V)
            raw_log_probs_cpu = F.log_softmax(raw_step_cpu, dim=-1)

            if states is not None:
                masked_step_cpu = torch.full_like(raw_step_cpu, float("-inf"))
                for idx in range(N):
                    if finished_cpu[idx]:
                        masked_step_cpu[idx, pad_id] = 0.0
                        continue
                    allowed = eval_s31._allowed_ids_for_state(states[idx], vocab_size)
                    if allowed:
                        key = tuple(allowed)
                        idx_t = allowed_idx_cache.get(key)
                        if idx_t is None:
                            idx_t = torch.tensor(allowed, dtype=torch.long)
                            allowed_idx_cache[key] = idx_t
                        masked_step_cpu[idx, idx_t] = raw_step_cpu[idx, idx_t]
                    else:
                        masked_step_cpu[idx] = raw_step_cpu[idx]
                sample_logits_cpu = masked_step_cpu
            else:
                sample_logits_cpu = raw_step_cpu.clone()
                sample_logits_cpu[:, pad_id] = float("-inf")
                sample_logits_cpu[:, bos_id] = float("-inf")

            if temperatures is not None and len(temperatures) >= G and len({round(float(t), 6) for t in temperatures[:G]}) > 1:
                # Per-rollout stratified temperatures: scale each row's logits by 1 / T_g then sample at T=1.0
                temp_vec = torch.tensor(
                    [max(1e-5, float(temperatures[idx % G])) for idx in range(N)],
                    dtype=sample_logits_cpu.dtype,
                ).unsqueeze(-1)
                next_tok_cpu = rlvr_grpo.sample_top_p(
                    sample_logits_cpu / temp_vec, temperature=1.0, top_p=top_p
                )
            else:
                eff_temp = float(temperatures[0]) if (temperatures is not None and len(temperatures) > 0) else float(temperature)
                next_tok_cpu = rlvr_grpo.sample_top_p(
                    sample_logits_cpu, temperature=eff_temp, top_p=top_p
                )
            active_cpu = [not f for f in finished_cpu]
            next_tok_list = next_tok_cpu.tolist()
            for idx in range(N):
                if not active_cpu[idx]:
                    next_tok_list[idx] = pad_id

            next_tok_cpu = torch.tensor(next_tok_list, dtype=torch.long)
            active_mask_cpu = torch.tensor(active_cpu, dtype=torch.float32)

            step_lp_cpu = raw_log_probs_cpu.gather(-1, next_tok_cpu.unsqueeze(-1)).squeeze(-1)
            step_lp_cpu = step_lp_cpu * active_mask_cpu

            out_tokens_cpu.append(next_tok_cpu.unsqueeze(1))
            old_lp_steps_cpu.append(step_lp_cpu.unsqueeze(1))
            mask_steps_cpu.append(active_mask_cpu.unsqueeze(1))

            if states is not None:
                for idx in range(N):
                    if active_cpu[idx]:
                        states[idx] = eval_s31._advance_grammar_state(
                            states[idx],
                            next_tok_list[idx],
                            strict=strict_grammar,
                            vocab_size=vocab_size,
                        )

            for idx in range(N):
                if not finished_cpu[idx] and next_tok_list[idx] == eos_id:
                    finished_cpu[idx] = True
            if all(finished_cpu):
                break
            cur_ids = next_tok_cpu.unsqueeze(1).to(device, non_blocking=True)

        seq_flat_cpu = torch.cat(out_tokens_cpu, dim=1)       # (B*G, L)
        old_lp_flat_cpu = torch.cat(old_lp_steps_cpu, dim=1)  # (B*G, L-1)
        mask_flat_cpu = torch.cat(mask_steps_cpu, dim=1)      # (B*G, L-1)

        L = int(seq_flat_cpu.shape[1])
        seq_ids_cpu = seq_flat_cpu.view(B, G, L)

        decoded: List[List[List[str]]] = []
        for b in range(B):
            row: List[List[str]] = []
            for g in range(G):
                ids_list = seq_ids_cpu[b, g].tolist()
                row.append(
                    eval_s31.decode_uni_compat(
                        ids_list, vocab_size=vocab_size, skip_special=True
                    )
                )
            decoded.append(row)

        seq_ids = seq_ids_cpu.to(device, non_blocking=True)
        old_log_probs = old_lp_flat_cpu.view(B, G, L - 1).to(device, non_blocking=True)
        action_mask = mask_flat_cpu.view(B, G, L - 1).to(device, non_blocking=True)
        terminated_eos = torch.tensor(finished_cpu, dtype=torch.bool, device=device).view(B, G)

        return rlvr_grpo.RolloutBatch(
            seq_ids=seq_ids,
            old_log_probs=old_log_probs,
            action_mask=action_mask,
            decoded_tokens=decoded,
            terminated_eos=terminated_eos,
        )
    finally:
        if was_training:
            model.train()


def compute_v2_sequence_logprobs(
    model: nn.Module,
    images: Optional[torch.Tensor],
    seq_ids: torch.Tensor,
    *,
    keep_ratio_override: Optional[float] = None,
    amp_dtype: Optional[torch.dtype] = None,
    view_images: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute per-token policy log-probs ``(B, G, L-1)`` for ``seq_ids`` ``(B, G, L)``."""
    if seq_ids.ndim != 3:
        raise ValueError(f"Expected seq_ids of shape (B, G, L), got {tuple(seq_ids.shape)}")
    B, G, L = seq_ids.shape
    if L < 2:
        raise ValueError(f"seq_ids length must be >= 2 (BOS + >=1 token), got {L}")

    src_imgs = view_images if view_images is not None else images
    if src_imgs is None:
        raise ValueError("compute_v2_sequence_logprobs requires either images or view_images")
    use_amp = (amp_dtype is not None) and (src_imgs.device.type == "cuda")
    first_param = next(model.parameters(), None)
    img_in = (
        src_imgs.to(dtype=first_param.dtype)
        if (first_param is not None and first_param.dtype != src_imgs.dtype and not use_amp)
        else src_imgs
    )
    # Run deterministic eval-mode forward (autograd remains active when grad is enabled)
    # so dropout, RoPE jitter, and MixStyle never create train/eval log-prob mismatch
    # against sample_v2_rollouts() or the frozen eval-mode reference policy.
    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem, coord_feat = _encode_v2_with_coord(
                model, img_in, keep_ratio_override=keep_ratio_override
            )
            if view_images is not None:
                mem_exp = mem
                coord_exp = coord_feat
            else:
                mem_exp = rlvr_grpo._repeat_memory(mem, G)
                coord_exp = _repeat_optional_tensor(coord_feat, G)

            flat_seq = seq_ids.reshape(B * G, L)
            inp_ids = flat_seq[:, :-1]
            tgt_ids = flat_seq[:, 1:]

            logits = _decode_v2_full(model, inp_ids, mem_exp, coord_feat=coord_exp)
    finally:
        if was_training:
            model.train()
    V = int(logits.shape[-1])
    tok_lp = -F.cross_entropy(
        logits.float().reshape(-1, V),
        tgt_ids.reshape(-1),
        reduction="none",
    )
    return tok_lp.view(B, G, L - 1)


# ---------------------------------------------------------------------------
# EXP-L6-MVSC: Multi-View Symbolic Self-Consistency + Rust Compile Gate
# ---------------------------------------------------------------------------

def _rotate_chw_tensor(img: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Fast small-angle affine rotation (±1.5 deg) on a (C, H, W) tensor in [0, 1] with white fill."""
    if abs(float(angle_deg)) < 1e-4:
        return img
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[[c, -s, 0.0], [s, c, 0.0]]], dtype=torch.float32, device=img.device)
    x = img.float().unsqueeze(0)
    # Invert so 0-padding corresponds to white paper (1.0)
    inv_x = 1.0 - x
    grid = F.affine_grid(theta, inv_x.size(), align_corners=False)
    rot_inv = F.grid_sample(inv_x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return (1.0 - rot_inv.squeeze(0)).clamp(0.0, 1.0).to(dtype=img.dtype)


def _make_zoomed_anchor_view(
    img: torch.Tensor,
    *,
    zoom_scale: float = 2.0,
    max_dim_zoom: int = 2048,
) -> torch.Tensor:
    """Build a deterministic high-acuity zoomed anchor view (EXP-V3-07) preserving ``(C, H, W)``.

    Trims blank page margins / dark outer borders around the full music ink bbox
    (retaining 100% of systems with a 2% safety margin so full-page DP_Note_F1/LCS
    stays apples-to-apples), upscales by ``zoom_scale`` (capped at ``max_dim_zoom``)
    with bicubic interpolation + mild unsharp enhancement, and resizes cleanly back
    to ``(H, W)`` for zero-overhead ``torch.stack`` compatibility.
    """
    c, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])
    if h < 16 or w < 16:
        return img.clone()

    x = img.float()
    gray = x.mean(dim=0)  # (H, W)
    ink = (1.0 - gray) > 0.15

    # Ignore extreme outer 2% border when finding the music ink bbox so dark desk
    # frames do not defeat margin trimming.
    by = max(1, int(round(0.02 * h))) if h >= 64 else 0
    bx = max(1, int(round(0.02 * w))) if w >= 64 else 0
    inner = ink[by : h - by, bx : w - bx] if (by > 0 and bx > 0) else ink

    row_has = inner.float().mean(dim=1) > 0.005
    col_has = inner.float().mean(dim=0) > 0.005
    y0, y1, x0, x1 = 0, h, 0, w
    if bool(row_has.any()) and bool(col_has.any()):
        ry = torch.nonzero(row_has, as_tuple=False).view(-1)
        rx = torch.nonzero(col_has, as_tuple=False).view(-1)
        iy0 = int(ry[0].item()) + by
        iy1 = int(ry[-1].item()) + 1 + by
        ix0 = int(rx[0].item()) + bx
        ix1 = int(rx[-1].item()) + 1 + bx
        # Keep crop only when it spans a plausible music region (>=25% of H and W).
        if (iy1 - iy0) >= max(8, int(0.25 * h)) and (ix1 - ix0) >= max(8, int(0.25 * w)):
            pad_y = max(2, int(round(0.02 * h)))
            pad_x = max(2, int(round(0.02 * w)))
            y0 = max(0, iy0 - pad_y)
            y1 = min(h, iy1 + pad_y)
            x0 = max(0, ix0 - pad_x)
            x1 = min(w, ix1 + pad_x)

    crop = x[:, y0:y1, x0:x1].unsqueeze(0)  # (1, C, ch, cw)
    ch, cw = int(crop.shape[2]), int(crop.shape[3])
    eff_zoom = max(1.0, float(zoom_scale))
    max_z = max(64, int(max_dim_zoom))
    cap_scale = float(max_z) / float(max(1, max(ch, cw)))
    s = max(1.0, min(eff_zoom, cap_scale))

    zh = max(1, int(round(ch * s)))
    zw = max(1, int(round(cw * s)))
    if zh != ch or zw != cw:
        up = F.interpolate(crop, size=(zh, zw), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
    else:
        up = crop

    # Mild unsharp mask scaled by zoom_scale so thin staff lines & accidentals pop.
    alpha = min(0.30, 0.15 * max(0.0, eff_zoom - 1.0))
    if alpha > 1e-4 and zh >= 4 and zw >= 4:
        blur = F.avg_pool2d(up, kernel_size=3, stride=1, padding=1)
        up = (up + alpha * (up - blur)).clamp(0.0, 1.0)

    if zh != h or zw != w:
        out = F.interpolate(up, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    else:
        out = up
    return out.squeeze(0).clamp(0.0, 1.0).to(dtype=img.dtype)


def make_multiview_image_batch(
    images: torch.Tensor,
    group_size: int,
    unlabeled_flags: Sequence[bool],
    *,
    strong_rot_deg: float = 1.5,
    rng: Optional[random.Random] = None,
    mvsc_zoomed_anchor: bool = False,
    mvsc_zoom_scale: float = 2.0,
    max_dim_zoom: int = 2048,
) -> Tuple[torch.Tensor, List[int]]:
    """Build exact view-matched ``(B*G, C, H, W)`` batch for EXP-L6-MVSC / EXP-V3-07.

    - Standard mode (``mvsc_zoomed_anchor=False``): ``G // 2`` weak views (tier 0)
      + ``G - G // 2`` strong views (tier 1, photo aug + ``±strong_rot_deg`` rotation).
    - Zoomed anchor mode (``mvsc_zoomed_anchor=True``): View 0 is a deterministic
      high-resolution ink-cropped zoomed anchor view (tier 2), while Views ``1..G-1``
      remain standard global weak/strong jittered views.
    - For labeled rows in a mixed batch: repeats the clean image ``G`` times identically.
    """
    r = rng if rng is not None else random.Random()
    B = int(images.shape[0])
    G = int(group_size)
    n_weak = max(1, G // 2) if G >= 2 else G
    if mvsc_zoomed_anchor and G >= 2:
        view_tiers = [2] + [0 if g < n_weak else 1 for g in range(1, G)]
    else:
        view_tiers = [0 if g < n_weak else 1 for g in range(G)]
    views: List[torch.Tensor] = []
    for b in range(B):
        base = images[b]
        if not unlabeled_flags[b]:
            for _ in range(G):
                views.append(base)
            continue
        for g in range(G):
            if view_tiers[g] == 2:
                views.append(
                    _make_zoomed_anchor_view(
                        base,
                        zoom_scale=float(mvsc_zoom_scale),
                        max_dim_zoom=int(max_dim_zoom),
                    )
                )
            elif view_tiers[g] == 0:
                # Weak view: tiny brightness/contrast jitter (±3%)
                gain = 1.0 + r.uniform(-0.03, 0.03)
                bias = r.uniform(-0.02, 0.02)
                v = (base.float() * gain + bias).clamp(0.0, 1.0).to(dtype=base.dtype)
                views.append(v)
            else:
                # Strong photo view: photo aug + ±strong_rot_deg rotation
                v_cpu = apply_online_photo_aug(base.detach().cpu(), r).to(device=base.device, dtype=base.dtype)
                ang = r.uniform(-abs(float(strong_rot_deg)), abs(float(strong_rot_deg)))
                if abs(ang) < 0.25 * abs(float(strong_rot_deg)):
                    ang = abs(float(strong_rot_deg)) * (1.0 if r.random() >= 0.5 else -1.0)
                views.append(_rotate_chw_tensor(v_cpu, ang))
    return torch.stack(views, dim=0), view_tiers


_UNSET = object()
_RUST_ASSEM_BIN_CACHE: Any = _UNSET


def _find_assembly_serialize_bin() -> Optional[Path]:
    global _RUST_ASSEM_BIN_CACHE
    if _RUST_ASSEM_BIN_CACHE is not _UNSET:
        return _RUST_ASSEM_BIN_CACHE
    repo_root = Path(__file__).resolve().parents[2]
    cands = [
        repo_root / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe",
        repo_root / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize",
        repo_root / "target" / "release" / "assembly-serialize.exe",
        repo_root / "target" / "release" / "assembly-serialize",
    ]
    for p in cands:
        if p.is_file():
            _RUST_ASSEM_BIN_CACHE = p
            return p
    _RUST_ASSEM_BIN_CACHE = None
    return None


def check_bekern_rust_compile(
    tokens: Sequence[str],
    *,
    bin_path: Optional[Path] = None,
    timeout_s: float = 3.0,
) -> bool:
    """Validate a bekern rollout through Rust ``assembly-serialize bekern2musicxml``.

    Falls back to ``PrefixState`` parse validation if the Rust binary is unavailable.
    """
    if not tokens:
        return False
    exe = bin_path if bin_path is not None else _find_assembly_serialize_bin()
    if exe is None or not exe.is_file():
        music = _strip_layer3_and_schema(tokens)
        needs_bf = not rlvr_grpo._BF_METER_TOKENS.isdisjoint(music)
        ok, n_notes, _, _ = rlvr_grpo._walk_parse_and_meter(music, use_bekern_full=needs_bf)
        return bool(ok and n_notes >= 1)
    import subprocess
    import tempfile

    text = " ".join(tokens)
    tmp_dir = Path(os.environ.get("TMP") or os.environ.get("TEMP") or tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_p = None
    out_p = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".bekern", dir=str(tmp_dir), delete=False, encoding="utf-8") as f_in:
            f_in.write(text)
            in_p = Path(f_in.name)
        out_p = in_p.with_suffix(".musicxml")
        res = subprocess.run(
            [str(exe), "bekern2musicxml", "--input", str(in_p), "--out", str(out_p)],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
        )
        if res.returncode != 0 or not out_p.is_file():
            return False
        xml_head = out_p.read_text(encoding="utf-8", errors="ignore")[:512]
        return "<score-partwise" in xml_head
    except Exception:
        return False
    finally:
        for p in (in_p, out_p):
            if p is not None and p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass


def compute_mvsc_group_rewards(
    group_tokens: Sequence[Sequence[str]],
    view_tiers: Sequence[int],
    *,
    terminated_eos_flags: Optional[Sequence[bool]] = None,
    use_compile_gate: bool = True,
    compile_fn: Optional[Callable[[Sequence[str]], bool]] = None,
    cross_tier_weight: float = 1.5,
    compile_edge_mult: float = 4.0,
    min_notes_per_sys: int = 12,
    max_rest_ratio: float = 0.35,
    min_unique_tuples: int = 6,
    mvsc_zoomed_anchor: bool = False,
    mvsc_anchor_weight: float = 2.5,
) -> Dict[str, Any]:
    """Compute EXP-L6-MVSC / EXP-V3-07 symbolic self-consistency rewards for an unlabeled group.

    - Pairwise symbolic similarity: ``S(i, j) = 0.60 * DP_Note_F1(i, j) + 0.40 * LCS(i, j)``
    - Cross-tier (weak vs strong_photo) edge weight: ``1.5x``
    - Rust ``assembly-serialize`` compile gate: ``4.0x`` edge weight when both compile
      (uncompilable rollouts penalized ``0.25x``)
    - Asymmetric Zoomed Anchor (``mvsc_zoomed_anchor=True``): when the high-res
      anchor view (tier 2, default View 0) passes the anti-collapse floor AND
      compiles cleanly through Rust, edges from global views ``i != anchor`` to
      ``anchor`` receive ``mvsc_anchor_weight`` (default ``2.5x``) so global
      pitch/accidental errors disagreeing with the zoomed anchor get negative
      advantage. If View 0 fails compile or floor, safely falls back to symmetric MVSC.
    - Anti-collapse floor: ``>= 12`` notes/sys, ``rest_ratio <= 0.35``, ``>= 6`` unique
      note tuples, plus group collapse guard (zeroes group if ``< 2`` rollouts pass floor).
    """
    G = len(group_tokens)
    if G == 0:
        return {
            "rewards": [],
            "compile_ok_rate": 0.0,
            "floor_pass_rate": 0.0,
            "floor_ok": [],
            "group_collapsed": True,
            "anchor_active": False,
            "anchor_vs_global_sim": 0.0,
        }

    c_fn = compile_fn if compile_fn is not None else check_bekern_rust_compile
    music_list: List[List[str]] = []
    bars_list: List[List[Counter]] = []
    floor_ok: List[bool] = []
    compile_ok: List[bool] = []

    for g in range(G):
        toks = list(group_tokens[g])
        music = _strip_layer3_and_schema(toks)
        music_list.append(music)
        bars = rlvr_clean_verifier.parse_measure_notes(music)
        bars_list.append(bars)

        n_sys = 1 + sum(1 for t in music if t == rlvr_grpo.uni_omr.SYS_TOKEN)
        note_counts = Counter()
        for bc in bars:
            note_counts.update(bc)
        n_notes = sum(note_counts.values())
        n_rests = sum(1 for t in music if t in ("rest", "bar-rest") or t.startswith("rest-"))
        rest_ratio = float(n_rests) / float(max(1, n_notes + n_rests))
        notes_per_sys = float(n_notes) / float(max(1, n_sys))
        n_unique = len(note_counts)

        ok_f = (
            notes_per_sys >= float(min_notes_per_sys)
            and rest_ratio <= float(max_rest_ratio)
            and n_unique >= int(min_unique_tuples)
        )
        floor_ok.append(bool(ok_f))
        compile_ok.append(bool(c_fn(toks)) if use_compile_gate else True)

    floor_pass_rate = float(sum(floor_ok)) / float(G)
    compile_ok_rate = float(sum(compile_ok)) / float(G)

    # Group collapse guard: require >= 2 rollouts passing anti-collapse floor
    if sum(floor_ok) < 2:
        return {
            "rewards": [0.0] * G,
            "compile_ok_rate": compile_ok_rate,
            "floor_pass_rate": floor_pass_rate,
            "floor_ok": list(floor_ok),
            "group_collapsed": True,
            "anchor_active": False,
            "anchor_vs_global_sim": 0.0,
        }

    # Pairwise symbolic consensus matrix (only among floor-passing rollouts; exact full-length bit-parallel LCS)
    sim_mat = [[0.0] * G for _ in range(G)]
    for i in range(G):
        if not floor_ok[i]:
            continue
        for j in range(i + 1, G):
            if not floor_ok[j]:
                continue
            dp_f1 = rlvr_clean_verifier.compute_dp_note_f1(bars_list[i], bars_list[j])
            lcs_s = _fast_tok_lcs_f1(music_list[i], music_list[j])
            s_ij = 0.60 * float(dp_f1) + 0.40 * float(lcs_s)
            sim_mat[i][j] = s_ij
            sim_mat[j][i] = s_ij

    # EXP-V3-07: Identify high-res zoomed anchor view (tier 2, else index 0).
    # Only activate asymmetric anchor weighting when View 0 passes floor AND compiles
    # cleanly; otherwise fall back cleanly to symmetric MVSC.
    anchor_idx = 0
    for idx_t, t_val in enumerate(view_tiers[:G]):
        if t_val == 2:
            anchor_idx = idx_t
            break
    anchor_active = bool(
        mvsc_zoomed_anchor
        and G >= 2
        and float(mvsc_anchor_weight) > 0.0
        and floor_ok[anchor_idx]
        and (compile_ok[anchor_idx] if use_compile_gate else True)
    )
    anchor_vs_global_sim = 0.0
    if anchor_active:
        others = [sim_mat[anchor_idx][j] for j in range(G) if j != anchor_idx and floor_ok[j]]
        if others:
            anchor_vs_global_sim = float(sum(others) / float(len(others)))

    rewards: List[float] = []
    for i in range(G):
        if not floor_ok[i]:
            rewards.append(0.0)
            continue
        num = 0.0
        den = 0.0
        for j in range(G):
            if i == j or not floor_ok[j]:
                continue
            w = float(cross_tier_weight) if (view_tiers[i] != view_tiers[j]) else 1.0
            if use_compile_gate and compile_ok[i] and compile_ok[j]:
                w *= float(compile_edge_mult)
            if anchor_active and i != anchor_idx and j == anchor_idx:
                # Asymmetric anchor authority: pull global rollouts strongly toward
                # the verified high-res zoomed anchor without pulling the anchor down.
                w *= float(mvsc_anchor_weight)
            num += w * sim_mat[i][j]
            den += w
        score = num / max(1e-6, den)
        if use_compile_gate and not compile_ok[i]:
            score *= 0.25
        if terminated_eos_flags is not None and not terminated_eos_flags[i]:
            score *= UNLABELED_NO_EOS_MULT
        rewards.append(float(max(0.0, min(1.0, score))))

    return {
        "rewards": rewards,
        "compile_ok_rate": compile_ok_rate,
        "floor_pass_rate": floor_pass_rate,
        "floor_ok": list(floor_ok),
        "group_collapsed": False,
        "anchor_active": anchor_active,
        "anchor_vs_global_sim": anchor_vs_global_sim,
    }


# ---------------------------------------------------------------------------
# EXP-L6-DensePRM: Bar/System-Level Span Process Rewards (0 Extra Fwd Passes)
# ---------------------------------------------------------------------------

def compute_dp_note_f1_per_bar(
    pred_bars: Sequence[Counter],
    ref_bars: Sequence[Counter],
    *,
    max_measures: int = 128,
) -> List[float]:
    """Banded Needleman-Wunsch DP with 2-bit backpointer returning per-predicted-bar F1 in [0, 1].

    Unlike sequence-level ``compute_dp_note_f1``, keeps 1-to-1 indexing with ``pred_bars``
    so each bar's localized pitch+duration F1 maps directly onto its ``[t_start, t_end)``
    token span in ``seq_ids[b, g, 1:]``.
    """
    m_full = len(pred_bars)
    if m_full == 0:
        return []
    m = min(m_full, int(max_measures))
    n = min(len(ref_bars), int(max_measures))
    out = [0.0] * m_full
    if n == 0:
        return out

    # Precompute pairwise overlap scores only where note multisets intersect
    ref_inv: Dict[Any, List[Tuple[int, int]]] = {}
    for j in range(n):
        for note, rc in ref_bars[j].items():
            ref_inv.setdefault(note, []).append((j, rc))

    band = max(16, abs(m - n) + 8)
    # dp[i][j] = best matched TP count for pred[:i] vs ref[:j]
    # ptr[i][j]: 0 = skip pred (up), 1 = skip ref (left), 2 = match (diag)
    prev = [0] * (n + 1)
    ptrs: List[bytearray] = [bytearray(n + 1) for _ in range(m + 1)]
    for j in range(1, n + 1):
        ptrs[0][j] = 1

    for i in range(m):
        ch = pred_bars[i]
        hits: Dict[int, int] = {}
        for note, cnt in ch.items():
            postings = ref_inv.get(note)
            if postings is not None:
                for j, rc in postings:
                    add = cnt if cnt < rc else rc
                    hits[j] = hits.get(j, 0) + add

        curr = [0] * (n + 1)
        row_ptr = ptrs[i + 1]
        center = (i * n) // max(1, m)
        j_lo = max(0, center - band)
        j_hi = min(n, center + band + 1)

        if j_lo > 0:
            for j in range(1, j_lo + 1):
                curr[j] = prev[j]
                row_ptr[j] = 0
        for j in range(j_lo, j_hi):
            best = prev[j + 1]
            bp = 0  # up
            left = curr[j]
            if left > best:
                best = left
                bp = 1  # left
            h = hits.get(j, 0)
            # Allow matching empty-rest bar to empty-rest bar with tiny tie-breaker
            if h > 0 or (not ch and not ref_bars[j]):
                diag = prev[j] + h
                if diag > best or (diag == best and h > 0):
                    best = diag
                    bp = 2  # diag
            curr[j + 1] = best
            row_ptr[j + 1] = bp
        if j_hi < n:
            tail_best = curr[j_hi]
            for j in range(j_hi, n):
                if prev[j + 1] > tail_best:
                    tail_best = prev[j + 1]
                    row_ptr[j + 1] = 0
                else:
                    row_ptr[j + 1] = 1
                curr[j + 1] = tail_best
        prev = curr

    # Backtrack from (m, n) to recover matched (i, j) pairs
    i, j = m, n
    while i > 0 and j > 0:
        bp = ptrs[i][j]
        if bp == 2:
            ch = pred_bars[i - 1]
            cr = ref_bars[j - 1]
            nh = sum(ch.values())
            nr = sum(cr.values())
            if nh == 0 and nr == 0:
                out[i - 1] = 1.0
            elif nh > 0 and nr > 0:
                tp = sum(min(cnt, cr.get(note, 0)) for note, cnt in ch.items())
                out[i - 1] = (2.0 * float(tp)) / float(nh + nr)
            else:
                out[i - 1] = 0.0
            i -= 1
            j -= 1
        elif bp == 1:
            j -= 1
        else:
            i -= 1
    return out


def _is_header_meta_tok(tok: str) -> bool:
    if tok in ("<staff-def>", "<part_name>"):
        return True
    if tok.startswith(("clef-", "key", "time-")):
        return True
    if len(tok) >= 2 and tok[0] == "k" and (tok[1].isdigit() or tok[1] in ("+", "-", "f", "s")):
        return True
    if len(tok) >= 3 and tok[0] == "t" and "/" in tok:
        return True
    return False


def _extract_header_signature(music_toks: Sequence[str]) -> Tuple[Set[str], int]:
    """Return (set of clef/key/time/staff-def header tokens before first bar/note, n_header_staves)."""
    hdr: Set[str] = set()
    n_st = 0
    for tok in music_toks:
        if tok in rlvr_grpo.grammar.BAR_LIKES or tok == rlvr_grpo.uni_omr.SYS_TOKEN:
            break
        if tok == "<staff-def>":
            n_st += 1
        elif _is_header_meta_tok(tok):
            hdr.add(tok)
        else:
            break
    return hdr, n_st


def _walk_parse_and_meter_per_bar(
    raw_tokens: Sequence[str],
    *,
    expected_staves: Optional[int] = None,
    tol: float = rlvr_grpo.METER_TOL,
) -> Dict[str, Any]:
    """Walk raw generated tokens (preserving exact indices) to emit header, bar, and system spans.

    Skips ``<schema:*>`` and Layer-3 ``</text_span>`` spans for musical meter/note tracking
    while keeping exact ``[t_start, t_end)`` indices into ``raw_tokens``.
    Uses canonical ``rlvr_clean_verifier.parse_measure_notes`` for exact bekern note multisets.
    """
    n_tok = len(raw_tokens)
    st = bekern_full.BekernFullGrammarState(strict=False, allow_percussion_tab=True, max_tuplet_depth=2)
    ms = st.music_state
    last_tsig: Optional[float] = None
    in_text_span = False

    hdr_end = 0
    seen_body = False
    cur_sys = 0
    cur_bar_start = 0
    cur_bar_staves: Set[int] = set()
    cur_staff = 0
    cur_bar_music_toks: List[str] = []
    cur_bar_is_pickup = False

    bars: List[Dict[str, Any]] = []
    sys_spans: List[Tuple[int, int, int]] = []
    cur_sys_start = 0

    def _flush_bar(
        end_idx: int,
        strict_ok: Optional[bool],
        pickup_ok: Optional[bool] = None,
        is_pickup: bool = False,
    ) -> None:
        nonlocal cur_bar_start, cur_bar_staves, cur_bar_music_toks, cur_bar_is_pickup
        if end_idx <= cur_bar_start:
            cur_bar_is_pickup = False
            return
        eff_ok = pickup_ok if is_pickup else strict_ok
        r_meter = 1.0 if (eff_ok is True) else (0.5 if eff_ok is None else 0.0)
        r_meter_strict = 1.0 if (strict_ok is True) else (0.5 if strict_ok is None else 0.0)
        n_st_bar = max(1, len(cur_bar_staves)) if cur_bar_staves else 1
        if expected_staves is not None and int(expected_staves) >= 1:
            diff = abs(n_st_bar - int(expected_staves))
            r_staff = max(0.0, 1.0 - float(diff) / float(max(1, int(expected_staves))))
        else:
            r_staff = 1.0
        parsed_c = rlvr_clean_verifier.parse_measure_notes(cur_bar_music_toks)
        note_counter: Counter = Counter()
        for c_item in parsed_c:
            note_counter.update(c_item)
        bars.append({
            "t_start": cur_bar_start,
            "t_end": end_idx,
            "sys_idx": cur_sys,
            "r_meter": r_meter,
            "r_meter_strict": r_meter_strict,
            "is_pickup": bool(is_pickup),
            "r_staff": r_staff,
            "notes": note_counter,
        })
        cur_bar_start = end_idx
        cur_bar_staves = set()
        cur_bar_music_toks = []
        cur_bar_is_pickup = False

    for idx, tok in enumerate(raw_tokens):
        if tok in _SCHEMA_TOKENS:
            if not seen_body:
                hdr_end = idx + 1
            continue
        if tok in _TEXT_SPAN_OPENS:
            in_text_span = True
            continue
        if in_text_span:
            if tok == _TEXT_SPAN_CLOSE:
                in_text_span = False
            continue

        if not seen_body and _is_header_meta_tok(tok):
            hdr_end = idx + 1
        else:
            if not seen_body:
                seen_body = True
                cur_bar_start = idx
                cur_bar_staves = set()

        if tok == rlvr_grpo.PICKUP_TOKEN:
            cur_bar_is_pickup = True
            continue

        if tok == rlvr_grpo.uni_omr.SYS_TOKEN:
            tail_strict = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=False)
            tail_pk = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=True) if cur_bar_is_pickup else tail_strict
            _flush_bar(idx + 1, tail_strict, tail_pk, cur_bar_is_pickup)
            sys_spans.append((cur_sys_start, idx + 1, cur_sys))
            cur_sys += 1
            cur_sys_start = idx + 1
            cur_bar_start = idx + 1
            if ms.tsig is not None:
                last_tsig = ms.tsig
            st.reset_system()
            ms.tsig = last_tsig
            cur_staff = 0
            continue

        if tok == "<staff>":
            cur_staff += 1
            cur_bar_staves.add(cur_staff)
        elif seen_body:
            cur_bar_staves.add(cur_staff)

        if seen_body and tok not in rlvr_grpo.grammar.BAR_LIKES:
            cur_bar_music_toks.append(tok)

        if tok in rlvr_grpo.grammar.BAR_LIKES:
            bar_strict = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=False)
            bar_pk = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=True) if cur_bar_is_pickup else bar_strict
            if cur_bar_is_pickup and bar_strict is None and ms.tsig is not None:
                bar_strict, bar_pk = False, False
            _flush_bar(idx + 1, bar_strict, bar_pk, cur_bar_is_pickup)
            cur_staff = 0

        try:
            st.step(tok)
        except ValueError:
            pass
        if ms.tsig is not None:
            last_tsig = ms.tsig

    if n_tok > cur_bar_start and seen_body:
        tail_strict = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=False)
        tail_pk = rlvr_grpo._check_measure_valid(ms, tol=tol, is_pickup=True) if cur_bar_is_pickup else tail_strict
        _flush_bar(n_tok, tail_strict, tail_pk, cur_bar_is_pickup)
    if n_tok > cur_sys_start:
        sys_spans.append((cur_sys_start, n_tok, cur_sys))

    # Anti-hacking spam guard: if > 25% of bars have <pickup> (when >= 4 bars), disable exemption!
    if len(bars) >= 4:
        n_pk = sum(1 for b in bars if b.get("is_pickup"))
        if float(n_pk) / float(len(bars)) > rlvr_grpo.MAX_PICKUP_BAR_FRAC:
            for b in bars:
                if b.get("is_pickup"):
                    b["r_meter"] = b["r_meter_strict"]

    return {
        "hdr_end": hdr_end,
        "bars": bars,
        "sys_spans": sys_spans,
        "n_systems": len(sys_spans),
    }


def compute_dense_prm_token_rewards(
    pred_tokens: Sequence[str],
    ref_tokens: Optional[Union[str, Sequence[str]]],
    *,
    seq_len: int,
    terminated_eos: bool = True,
    is_neg_control: bool = False,
    is_unlabeled: bool = False,
    expected_sys_count: Optional[float] = None,
    expected_staves: Optional[int] = None,
    _precomputed_ref_bar_counters: Optional[Sequence[Counter]] = None,
) -> torch.Tensor:
    """Compute localized ``[t_start, t_end)`` process rewards over generated token positions ``(seq_len,)``.

    Strictly returns zeros for negative controls (NC bypass enforces ``alpha = 0.0``).
    Zero extra GPU forward passes; runs analytically on CPU in ``< 0.2 ms`` per rollout.
    """
    r_tok = torch.zeros(int(seq_len), dtype=torch.float32)
    if is_neg_control or int(seq_len) <= 0 or not pred_tokens:
        return r_tok

    ref_list: List[str] = []
    if not is_unlabeled and ref_tokens is not None:
        ref_list = list(ref_tokens.split()) if isinstance(ref_tokens, str) else list(ref_tokens)

    # Determine expected staves & systems from ref when labeled
    ref_music = _strip_layer3_and_schema(ref_list) if ref_list else []
    pred_music = _strip_layer3_and_schema(pred_tokens)
    ref_hdr_set, ref_hdr_staves = _extract_header_signature(ref_music) if ref_music else (set(), 0)
    pred_hdr_set, _ = _extract_header_signature(pred_music)

    eff_exp_staves = expected_staves
    if eff_exp_staves is None and ref_hdr_staves >= 1:
        eff_exp_staves = ref_hdr_staves

    ref_sys_cnt: Optional[int] = None
    if ref_music:
        ref_sys_cnt = 1 + sum(1 for t in ref_music if t == rlvr_grpo.uni_omr.SYS_TOKEN)
    elif expected_sys_count is not None and float(expected_sys_count) > 0.5:
        ref_sys_cnt = max(1, int(round(float(expected_sys_count))))

    walk = _walk_parse_and_meter_per_bar(pred_tokens, expected_staves=eff_exp_staves)

    # 1. Header span reward r_hdr
    hdr_end = min(int(seq_len), int(walk["hdr_end"]))
    if hdr_end > 0:
        if ref_hdr_set:
            inter = len(pred_hdr_set & ref_hdr_set)
            r_hdr = (2.0 * float(inter)) / float(len(pred_hdr_set) + len(ref_hdr_set))
        else:
            r_hdr = 1.0 if pred_hdr_set else 0.5
        r_tok[0:hdr_end] = float(r_hdr)

    # 2. Per-bar NW DP Note F1 (when labeled) + r_meter + r_staff + sys_match
    bars = walk["bars"]
    if bars:
        if not is_unlabeled and (_precomputed_ref_bar_counters is not None or ref_music):
            if _precomputed_ref_bar_counters is not None:
                ref_bar_counters = list(_precomputed_ref_bar_counters)
            else:
                ref_walk = _walk_parse_and_meter_per_bar(ref_list, expected_staves=eff_exp_staves)
                ref_bar_counters = [b["notes"] for b in ref_walk["bars"]]
            pred_bar_counters = [b["notes"] for b in bars]
            bar_f1s = compute_dp_note_f1_per_bar(pred_bar_counters, ref_bar_counters)
        else:
            bar_f1s = None

        for k, b in enumerate(bars):
            ts = min(int(seq_len), max(0, int(b["t_start"])))
            te = min(int(seq_len), max(ts, int(b["t_end"])))
            if te <= ts:
                continue
            sys_idx = int(b["sys_idx"])
            sys_ok = 1.0 if (ref_sys_cnt is None or sys_idx < ref_sys_cnt) else 0.0
            if bar_f1s is not None:
                r_bar = 0.50 * float(bar_f1s[k]) + 0.25 * float(b["r_meter"]) + 0.25 * float(b["r_staff"])
                r_span = 0.85 * r_bar + 0.15 * sys_ok
            else:
                r_span = 0.50 * float(b["r_meter"]) + 0.35 * float(b["r_staff"]) + 0.15 * sys_ok
            r_tok[ts:te] = float(r_span)

    # 3. Terminal <eos> completeness check: reward clean <eos> with the rollout's mean span
    # reward (or 1.0 if no spans were populated) so <eos> is never left at 0.0 (negative adv).
    if terminated_eos:
        eos_idx = len(pred_tokens)
        if 0 <= eos_idx < int(seq_len):
            valid_n = min(int(seq_len), len(pred_tokens))
            if valid_n > 0 and (hdr_end > 0 or bars):
                r_tok[eos_idx] = float(r_tok[:valid_n].mean().item())
            else:
                r_tok[eos_idx] = 1.0
    else:
        last_idx = min(int(seq_len) - 1, len(pred_tokens) - 1)
        if last_idx >= 0:
            r_tok[last_idx] = 0.0

    return r_tok


# ---------------------------------------------------------------------------
# GRPO / Dr. GRPO Loss, Training Step & Frozen Reference Anchor
# ---------------------------------------------------------------------------

@dataclass
class GRPOTrainerConfig:
    """Hyperparameters for NorthStar Verifier v2 + Dr. GRPO / DAPO post-training."""

    group_size: int = 4
    max_len: int = 1536
    temperature: float = 0.7
    temp_spread: float = 0.0
    stratified_temps: Optional[Tuple[float, ...]] = None
    top_p: float = 0.95
    clip_eps: float = 0.2
    clip_low: Optional[float] = None
    clip_high: Optional[float] = None
    ppo_epochs: int = 1
    kl_beta: float = 0.04
    adv_eps: float = 1e-6
    dr_grpo: bool = True
    loss_norm: str = "auto"  # "auto" (legacy dr_grpo/token), "dr_grpo", or "token" (DAPO token-mean)
    zero_var_skip: bool = True
    zero_var_retries: int = 0
    zero_var_temp_step: float = 0.30
    use_grammar: bool = True
    strict_grammar: bool = False
    keep_ratio_override: Optional[float] = None
    enable_v23_struct_rewards: bool = False
    verifier_version: str = "v23"
    dense_prm: bool = False
    dense_prm_alpha: float = 0.35
    unlabeled_multiview: bool = False
    unlabeled_compile_gate: bool = False
    mvsc_strong_rot_deg: float = 1.5
    mvsc_cross_tier_weight: float = 1.5
    mvsc_compile_edge_mult: float = 4.0
    mvsc_min_notes_per_sys: int = 12
    mvsc_max_rest_ratio: float = 0.35
    mvsc_min_unique_tuples: int = 6
    mvsc_zoomed_anchor: bool = False
    mvsc_zoom_scale: float = 2.0
    mvsc_anchor_weight: float = 2.5
    expr_preserve_weight: float = 0.0  # Learn25 anti-erasure penalty for dropping L3 expr/text below ref density (0.0 on NC)
    extra_struct_weight: float = 0.0  # c606d77 3 era-invariant structural guards penalty weight (0.0 on NC)
    music_lm_ckpt: Optional[str] = None
    music_lm_weight: float = 0.0
    music_lm_prm_weight: float = 0.0
    music_lm_tau_floor: float = 4.5


_EXPR_PRESERVE_EXACT: frozenset[str] = frozenset(
    {
        "<text_span>",
        "<dir>",
        "<lyric>",
        "<tempo>",
        "<part_name>",
        "fermata",
        "trill",
    }
)
_EXPR_PRESERVE_PREFIXES: Tuple[str, ...] = (
    "dyn-",
    "hairpin-",
    "pedal-",
    "slur-",
    "art-",
    "orn-",
    "tempo-",
    "grace-",
)


def count_expr_text_tokens(tokens: Optional[Sequence[str]]) -> int:
    """Count Layer-2/3 expressive and text/directive tokens in a bekern sequence.

    Uses the canonical ``_EXPR_L23_TOKENS`` (``bekern_full.TOKEN_LAYER_ID in (2, 3)``)
    plus legacy fallback prefixes/exact tokens so real ``bekern-full`` tags
    (``<sys_lyr>``, ``<harm>``, ``<dir>``, ``<tempo>``, ``<reh>``, ``<fb>``,
    ``<part_name>``, ``dyn-*``, ``hairpin-*``, ``slur-*``, ``art-*``, ``stacc``,
    ``accent``, ``tenuto``, ``fermata``, ``mordent-*``, ``turn``, ``trill-line``,
    ``grace-slash``, ``ped``, ``pedal-*``, etc.) are accurately preserved.
    """
    if not tokens:
        return 0
    cnt = 0
    for tok in tokens:
        if (
            tok in _EXPR_L23_TOKENS
            or tok in _TEXT_SPAN_OPENS
            or tok in _EXPR_PRESERVE_EXACT
            or tok.startswith(_EXPR_PRESERVE_PREFIXES)
        ):
            cnt += 1
    return cnt


def compute_expr_preservation_penalty(
    hyp_tokens: Sequence[str],
    ref_tokens: Optional[Sequence[str]],
    *,
    is_neg_control: bool = False,
) -> float:
    """Learn25 anti-erasure reward adjustment in ``[-1.0, 0.0]``.

    Penalizes dropping expressive/text token density below the reference when the
    reference actually emits expressive/text tokens, without ever rewarding
    over-emission or hallucination on ``neg_control`` pages.
    """
    if is_neg_control or not ref_tokens:
        return 0.0
    ref_cnt = count_expr_text_tokens(ref_tokens)
    if ref_cnt <= 0:
        return 0.0
    hyp_cnt = count_expr_text_tokens(hyp_tokens)
    deficit = max(0.0, float(ref_cnt - hyp_cnt) / float(ref_cnt))
    return -min(1.0, deficit)


def apply_music_lm_reward_adjustment(
    res: Mapping[str, Any],
    hyp_tokens: Sequence[str],
    *,
    music_lm_model: Any,
    weight: float,
    tau_floor: float = 4.5,
    anchor_nll: Optional[float] = None,
    is_neg_control: bool = False,
) -> Dict[str, Any]:
    """EXP-RM-01 opt-in one-sided musical plausibility penalty for RLVR rollouts."""
    out = dict(res)
    if music_lm_model is None or float(weight) <= 0.0 or is_neg_control:
        out["music_lm_penalty"] = 0.0
        return out
    import music_lm as mlm

    ids = mlm.filter_pure_musical_ids(hyp_tokens)
    if len(ids) < 4:
        out["music_lm_penalty"] = 0.0
        return out
    struct_ok = float(out.get("r_meter", 1.0)) >= 0.50
    sc = mlm.score_bidirectional_nll(music_lm_model, [ids])[0]
    pen = mlm.compute_music_lm_penalty(
        float(sc["s_p95"]),
        anchor_nll=anchor_nll,
        tau_floor=float(tau_floor),
        is_neg_control=is_neg_control,
        struct_gate_ok=struct_ok,
    )
    out["music_lm_s_p95"] = float(sc["s_p95"])
    out["music_lm_penalty"] = float(pen)
    out["reward"] = float(out["reward"]) + float(weight) * float(pen)
    return out


def _strip_ref_unused_heads(
    ref_model: nn.Module,
    *,
    keep_sys_count_head: bool = True,
) -> None:
    """Strip training-only aux/MTP heads from a frozen reference ``UniOMRv2Net`` to save VRAM."""
    if hasattr(ref_model, "mtp_heads"):
        ref_model.mtp_heads = nn.ModuleList()
    for attr in ("sys_y_head", "stroke_hog_head"):
        if hasattr(ref_model, attr):
            setattr(ref_model, attr, None)
    if (
        hasattr(ref_model, "staff_seg_head")
        and not bool(getattr(getattr(ref_model, "cfg", None), "staff_geometry_field", False))
        and getattr(ref_model, "vprofile_struct_head", None) is None
    ):
        ref_model.staff_seg_head = None
    if not keep_sys_count_head and hasattr(ref_model, "sys_count_head"):
        ref_model.sys_count_head = None


def load_frozen_reference_from_ckpt(
    cfg: UniOMRv2Config,
    ckpt_path: Union[str, Path],
    *,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
    keep_sys_count_head: bool = True,
) -> nn.Module:
    """Build & load a frozen reference ``UniOMRv2Net`` on CPU, strip unused heads, then move to ``device``/``dtype``."""
    with torch.random.fork_rng(devices=[]):
        ref_model: nn.Module = UniOMRv2Net(cfg)
    train_uni_v2.load_v2_checkpoint(ref_model, Path(ckpt_path), encoder_only=False)
    _strip_ref_unused_heads(ref_model, keep_sys_count_head=keep_sys_count_head)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    if dtype is not None:
        ref_model = ref_model.to(device=device, dtype=dtype)
    else:
        ref_model = ref_model.to(device=device)
    return ref_model


def make_frozen_reference(
    model: nn.Module,
    *,
    dtype: Optional[torch.dtype] = None,
    keep_sys_count_head: bool = True,
) -> nn.Module:
    """Create a frozen, eval-mode reference copy of ``model`` built on CPU with aux/MTP heads stripped."""
    first_p = next(model.parameters(), None)
    target_device = first_p.device if first_p is not None else torch.device("cpu")
    target_dtype = dtype if dtype is not None else (first_p.dtype if first_p is not None else None)

    if isinstance(model, UniOMRv2Net):
        # Preserve global torch RNG state so constructing the reference copy is RNG-neutral.
        with torch.random.fork_rng(devices=[]):
            ref_model: nn.Module = UniOMRv2Net(model.cfg)
        cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        ref_model.load_state_dict(cpu_sd, strict=True)
        _strip_ref_unused_heads(ref_model, keep_sys_count_head=keep_sys_count_head)
    else:
        ref_model = copy.deepcopy(model).cpu()

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    if target_dtype is not None:
        ref_model = ref_model.to(device=target_device, dtype=target_dtype)
    else:
        ref_model = ref_model.to(device=target_device)
    return ref_model


def compute_advantages(
    rewards: torch.Tensor,
    *,
    dr_grpo: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group advantages for Dr. GRPO or standard GRPO.

    - ``dr_grpo=True`` (Liu et al., 2025): mean-centered ``R_i - mean(R)`` (no
      question-level std-division bias).
    - ``dr_grpo=False``: standard GRPO ``(R_i - mean(R)) / (std(R) + eps)``.
    """
    r = rewards.float()
    mean = r.mean(dim=-1, keepdim=True)
    if dr_grpo:
        return r - mean
    std = r.std(dim=-1, unbiased=False, keepdim=True)
    return (r - mean) / (std + float(eps))


def compute_grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    clip_low: Optional[float] = None,
    clip_high: Optional[float] = None,
    apply_clip: bool = True,
    kl_beta: float = 0.04,
    dr_grpo: bool = True,
    loss_norm: str = "auto",
    max_gen_len: Optional[int] = None,
    active_group_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute clipped GRPO / Dr. GRPO / DAPO surrogate + unbiased ``k3`` KL penalty.

    - ``loss_norm="token"`` (DAPO token-level normalization): divides BOTH
      ``pg_loss`` and ``kl_loss`` by ``tok_denom = eff_mask.sum()``, eliminating
      the ``~5x`` KL-to-PG imbalance on typical ~300-token scores when
      ``max_gen_len=1536``.
    - ``loss_norm="auto"`` (default, 100% backwards-compatible): uses Dr. GRPO
      fixed ``n_active_rollouts * max_gen_len`` denominator when ``dr_grpo=True``
      and ``tok_denom`` when ``dr_grpo=False``.
    - Asymmetric DAPO Clip-Higher: when ``clip_low`` / ``clip_high`` are set,
      clamps importance ratio to ``[1 - clip_low, 1 + clip_high]``; otherwise
      falls back to symmetric ``[1 - clip_eps, 1 + clip_eps]``.
    """
    new_lp = new_log_probs.float()
    old_lp = old_log_probs.detach().float()
    ref_lp = ref_log_probs.detach().float()
    adv_t = advantages.detach().float()
    adv = adv_t if adv_t.ndim == new_lp.ndim else adv_t.unsqueeze(-1)
    mask = action_mask.to(dtype=torch.float32)

    if active_group_mask is not None:
        g_mask = active_group_mask.to(device=mask.device, dtype=torch.float32)
        if mask.ndim == 3:
            eff_mask = mask * g_mask.view(-1, 1, 1)
            n_active_rollouts = float(g_mask.sum().item()) * float(mask.shape[1])
        else:
            eff_mask = mask * g_mask.view(-1, 1)
            n_active_rollouts = float(g_mask.sum().item())
    else:
        eff_mask = mask
        n_active_rollouts = float(mask[..., 0].numel())

    eff_clip_low = float(clip_eps) if clip_low is None else float(clip_low)
    eff_clip_high = float(clip_eps) if clip_high is None else float(clip_high)
    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    use_clip = bool(apply_clip) and (eff_clip_low > 0.0 or eff_clip_high > 0.0)
    if use_clip:
        clipped_ratio = torch.clamp(ratio, 1.0 - eff_clip_low, 1.0 + eff_clip_high)
        surr1 = ratio * adv
        surr2 = clipped_ratio * adv
        pg_per_tok = -torch.minimum(surr1, surr2)
    else:
        clipped_ratio = ratio
        pg_per_tok = -(ratio * adv)

    # Unbiased non-negative Schulman k3 KL estimator: KL(pi || pi_ref)
    ref_log_diff = (ref_lp - new_lp).clamp(-20.0, 20.0)
    kl_per_tok = torch.exp(ref_log_diff) - ref_log_diff - 1.0

    tok_denom = eff_mask.sum().clamp(min=1.0)
    norm_mode = str(loss_norm or "auto").lower()
    if norm_mode == "token":
        loss_denom: Union[float, torch.Tensor] = tok_denom
    elif norm_mode == "dr_grpo" or (norm_mode == "auto" and dr_grpo):
        eff_max_len = (
            int(max_gen_len)
            if (max_gen_len is not None and int(max_gen_len) > 0)
            else int(mask.shape[-1])
        )
        loss_denom = max(1.0, float(n_active_rollouts) * float(eff_max_len))
    else:
        loss_denom = tok_denom

    pg_loss = (pg_per_tok * eff_mask).sum() / loss_denom
    kl_loss = (kl_per_tok * eff_mask).sum() / tok_denom
    total_loss = pg_loss + float(kl_beta) * kl_loss

    with torch.no_grad():
        mean_ratio = (ratio * eff_mask).sum() / tok_denom
        if use_clip:
            clipped = ((ratio - clipped_ratio).abs() > 1e-7).to(torch.float32)
            clip_frac = (clipped * eff_mask).sum() / tok_denom
        else:
            clip_frac = torch.zeros((), dtype=torch.float32, device=new_lp.device)

    return {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "mean_ratio": mean_ratio,
        "clip_frac": clip_frac,
    }


def _predict_sys_counts_from_model(
    ref_model: nn.Module,
    images: torch.Tensor,
    *,
    keep_ratio_override: Optional[float] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> Optional[List[float]]:
    """Run frozen ``ref_model.sys_count_head`` if present; returns ``None`` when unavailable."""
    if getattr(ref_model, "sys_count_head", None) is None:
        return None
    use_amp = (amp_dtype is not None) and (images.device.type == "cuda")
    first_param = next(ref_model.parameters(), None)
    img_in = (
        images.to(dtype=first_param.dtype)
        if (first_param is not None and first_param.dtype != images.dtype and not use_amp)
        else images
    )
    was_training = ref_model.training
    ref_model.eval()
    try:
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = ref_model.encode_image(
                    img_in,
                    keep_ratio_override=keep_ratio_override,
                    return_aux=True,
                )
                aux_enc = out[1] if len(out) >= 2 and isinstance(out[1], dict) else {}
                pred = aux_enc.get("sys_count_pred", None)
                if pred is None:
                    return None
                vals = pred.detach().float().clamp(min=0.0, max=20.0).cpu().tolist()
                return [float(v) for v in vals]
    finally:
        if was_training:
            ref_model.train()


def grpo_rlvr_step(
    model: nn.Module,
    ref_model: nn.Module,
    images: torch.Tensor,
    ref_tokens_batch: Sequence[Optional[Union[str, Sequence[str]]]],
    *,
    cfg: Optional[GRPOTrainerConfig] = None,
    amp_dtype: Optional[torch.dtype] = None,
    layer_masks: Optional[Sequence[Optional[int]]] = None,
    is_bekern_full: Optional[bool] = None,
    is_unlabeled_batch: Optional[Sequence[bool]] = None,
    expected_sys_counts: Optional[Sequence[Optional[float]]] = None,
    expected_staves_batch: Optional[Sequence[Optional[int]]] = None,
    return_cache: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Run one complete NorthStar Verifier v2 + Dr. GRPO step on a batch of pages.

    Supports mixed labeled + unlabeled real-HW batches:
      - Labeled rows (``is_unlabeled=False``): scored with Verifier v2
        ``compute_omr_sequence_reward``.
      - Unlabeled rows (``is_unlabeled=True`` or ``ref_tokens_batch[b] is None``):
        scored with ``compute_unlabeled_omr_sequence_reward`` combining valid
        ``bekern`` FSA grammar, beat-conservation ``r_meter``, anti-looping,
        clean ``<eos>``, non-degenerate note density, and ``SysCountHead`` /
        visual staff-count consistency.

    Note on ``clip_eps``: on standard 1-epoch on-policy GRPO updates
    (``cfg.ppo_epochs == 1``), ``new_log_probs == old_log_probs`` (ratio == 1.0),
    so PPO clipping is a no-op; clipping is only applied when
    ``cfg.ppo_epochs > 1`` (multi-epoch off-policy reuse), while the KL anchor
    (``cfg.kl_beta``) provides trust-region regularization on 1-epoch updates.
    """
    c = cfg if cfg is not None else GRPOTrainerConfig()
    if c.music_lm_ckpt or float(c.music_lm_weight) > 0.0 or float(c.music_lm_prm_weight) > 0.0:
        raise NotImplementedError(
            "EXP-RM-01 music_lm_ckpt / music_lm_weight / music_lm_prm_weight is not yet wired into grpo_rlvr_step()."
        )
    B = int(images.shape[0])
    if len(ref_tokens_batch) != B:
        raise ValueError(
            f"Expected {B} reference sequences to match images batch, got {len(ref_tokens_batch)}"
        )
    if layer_masks is not None and len(layer_masks) != B:
        raise ValueError(
            f"Expected {B} layer_masks to match images batch, got {len(layer_masks)}"
        )
    if is_unlabeled_batch is not None and len(is_unlabeled_batch) != B:
        raise ValueError(
            f"Expected {B} is_unlabeled_batch flags to match images batch, got {len(is_unlabeled_batch)}"
        )
    if expected_sys_counts is not None and len(expected_sys_counts) != B:
        raise ValueError(
            f"Expected {B} expected_sys_counts to match images batch, got {len(expected_sys_counts)}"
        )
    if expected_staves_batch is not None and len(expected_staves_batch) != B:
        raise ValueError(
            f"Expected {B} expected_staves_batch to match images batch, got {len(expected_staves_batch)}"
        )

    unlabeled_flags: List[bool] = [
        (bool(is_unlabeled_batch[b]) if is_unlabeled_batch is not None else False)
        or (ref_tokens_batch[b] is None)
        for b in range(B)
    ]

    eff_full_flag = (
        bool(is_bekern_full)
        if is_bekern_full is not None
        else bekern_full.is_bekern_full_vocab_size(_model_vocab_size(model))
    )
    parsed_refs: List[Optional[_ParsedRef]] = [
        None
        if unlabeled_flags[b]
        else _prepare_ref(
            ref_tokens_batch[b],  # type: ignore[arg-type]
            is_bekern_full=eff_full_flag if (layer_masks is None or layer_masks[b] is None) else None,
            layer_mask=layer_masks[b] if layer_masks is not None else None,
        )
        for b in range(B)
    ]
    all_neg_ctrl = all(
        (not unlabeled_flags[b]) and (parsed_refs[b] is not None) and parsed_refs[b].is_neg_control  # type: ignore[union-attr]
        for b in range(B)
    )
    eff_max_len = min(int(c.max_len), 64) if all_neg_ctrl else int(c.max_len)

    # Resolve expected system counts for unlabeled rows (explicit -> SysCountHead -> visual ink fallback)
    eff_expected_sys: List[Optional[float]] = [
        float(expected_sys_counts[b])
        if (expected_sys_counts is not None and expected_sys_counts[b] is not None)
        else None
        for b in range(B)
    ]
    need_sys_idx = [
        b for b in range(B) if unlabeled_flags[b] and eff_expected_sys[b] is None
    ]
    if need_sys_idx:
        idx_t = torch.tensor(need_sys_idx, dtype=torch.long, device=images.device)
        head_preds = _predict_sys_counts_from_model(
            ref_model,
            images.index_select(0, idx_t),
            keep_ratio_override=c.keep_ratio_override,
            amp_dtype=amp_dtype,
        )
        for pos, b in enumerate(need_sys_idx):
            if head_preds is not None and head_preds[pos] > 0.5:
                eff_expected_sys[b] = float(head_preds[pos])
            else:
                eff_expected_sys[b] = estimate_visual_system_count(images[b])

    G = int(c.group_size)
    metric_keys = (
        "tok_lcs",
        "bar_note_f1",
        "sys_completeness",
        "r_meter",
        "expr_l3_f1",
        "rbe_penalty",
        "staff_drop_penalty",
        "dropped_system_penalty",
        "no_eos_penalty",
        "loop_penalty",
        "nc_fp_penalty",
        "schema_staff_def_penalty",
        "header_body_staff_penalty",
        "voice_overflow_collapse_penalty",
    )

    use_mvsc = bool(c.unlabeled_multiview) and any(unlabeled_flags)
    mvsc_view_images: Optional[torch.Tensor] = None
    mvsc_view_tiers: List[int] = [0] * G
    if use_mvsc:
        mvsc_view_images, mvsc_view_tiers = make_multiview_image_batch(
            images,
            G,
            unlabeled_flags,
            strong_rot_deg=float(c.mvsc_strong_rot_deg),
            mvsc_zoomed_anchor=bool(c.mvsc_zoomed_anchor),
            mvsc_zoom_scale=float(c.mvsc_zoom_scale),
        )

    def _sample_and_score_once(temp_offset: float = 0.0) -> Tuple[Any, Dict[str, float], int, int, int, float, int, float, int, torch.Tensor, torch.Tensor, torch.Tensor, float, int, List[Optional[List[bool]]]]:
        temps = resolve_rollout_temperatures(
            c.temperature,
            G,
            temp_spread=c.temp_spread,
            stratified_temps=c.stratified_temps,
            temp_offset=temp_offset,
        )
        r_batch = sample_v2_rollouts(
            model,
            images,
            group_size=G,
            max_len=eff_max_len,
            temperature=c.temperature + float(temp_offset),
            temperatures=temps,
            top_p=c.top_p,
            use_grammar=c.use_grammar,
            strict_grammar=c.strict_grammar,
            keep_ratio_override=c.keep_ratio_override,
            amp_dtype=amp_dtype,
            view_images=mvsc_view_images,
        )
        loc_sums: Dict[str, float] = {k: 0.0 for k in metric_keys}
        loc_nc = 0
        loc_unlab = 0
        loc_eos = 0
        loc_unlab_sum = 0.0
        loc_unlab_cnt = 0
        loc_lab_sum = 0.0
        loc_lab_cnt = 0
        loc_mvsc_comp_sum = 0.0
        loc_mvsc_comp_cnt = 0
        loc_mvsc_collapsed = 0
        rew_rows: List[List[float]] = []
        loc_mvsc_floor_ok: List[Optional[List[bool]]] = []

        for b in range(B):
            is_unlab = unlabeled_flags[b]
            pr_b = parsed_refs[b]
            if is_unlab:
                loc_unlab += 1
            elif pr_b is not None and pr_b.is_neg_control:
                loc_nc += 1

            if is_unlab and bool(c.unlabeled_multiview):
                eos_flags_b = [
                    bool(r_batch.terminated_eos[b, g].item())
                    if r_batch.terminated_eos is not None
                    else True
                    for g in range(G)
                ]
                loc_eos += sum(1 for ef in eos_flags_b if ef)
                mvsc_out = compute_mvsc_group_rewards(
                    r_batch.decoded_tokens[b],
                    mvsc_view_tiers,
                    terminated_eos_flags=eos_flags_b,
                    use_compile_gate=bool(c.unlabeled_compile_gate),
                    cross_tier_weight=float(c.mvsc_cross_tier_weight),
                    compile_edge_mult=float(c.mvsc_compile_edge_mult),
                    min_notes_per_sys=int(c.mvsc_min_notes_per_sys),
                    max_rest_ratio=float(c.mvsc_max_rest_ratio),
                    min_unique_tuples=int(c.mvsc_min_unique_tuples),
                    mvsc_zoomed_anchor=bool(c.mvsc_zoomed_anchor),
                    mvsc_anchor_weight=float(c.mvsc_anchor_weight),
                )
                row_rewards = [float(x) for x in mvsc_out["rewards"]]
                if float(c.extra_struct_weight) > 0.0 and not mvsc_out["group_collapsed"]:
                    for g_idx in range(len(row_rewards)):
                        inv_es = rlvr_clean_verifier.check_structural_invariants(
                            r_batch.decoded_tokens[b][g_idx]
                        )
                        row_rewards[g_idx] = (
                            float(row_rewards[g_idx])
                            - float(c.extra_struct_weight) * float(inv_es["extra_struct_penalty"])
                        )
                loc_unlab_sum += sum(row_rewards)
                loc_unlab_cnt += len(row_rewards)
                loc_mvsc_comp_sum += float(mvsc_out["compile_ok_rate"])
                loc_mvsc_comp_cnt += 1
                if mvsc_out["group_collapsed"]:
                    loc_mvsc_collapsed += 1
                rew_rows.append(row_rewards)
                loc_mvsc_floor_ok.append(list(mvsc_out.get("floor_ok", [True] * G)))
                continue

            loc_mvsc_floor_ok.append(None)
            row_rewards = []
            for g in range(G):
                eos_flag = (
                    bool(r_batch.terminated_eos[b, g].item())
                    if r_batch.terminated_eos is not None
                    else True
                )
                if eos_flag:
                    loc_eos += 1
                exp_staves_b = (
                    expected_staves_batch[b] if expected_staves_batch is not None else None
                )
                if is_unlab:
                    res = compute_unlabeled_omr_sequence_reward(
                        r_batch.decoded_tokens[b][g],
                        terminated_eos=eos_flag,
                        expected_sys_count=eff_expected_sys[b],
                        enable_v23_struct_rewards=bool(c.enable_v23_struct_rewards),
                        expected_staves=exp_staves_b,
                    )
                    if float(c.extra_struct_weight) > 0.0:
                        inv_es = rlvr_clean_verifier.check_structural_invariants(
                            r_batch.decoded_tokens[b][g]
                        )
                        res = dict(res)
                        res["reward"] = (
                            float(res["reward"])
                            - float(c.extra_struct_weight) * float(inv_es["extra_struct_penalty"])
                        )
                    loc_unlab_sum += float(res["reward"])
                    loc_unlab_cnt += 1
                else:
                    if str(c.verifier_version) == "v24_clean":
                        is_nc_b = bool(pr_b.is_neg_control) if pr_b is not None else False
                        lm_b = (
                            15
                            if (pr_b is not None and pr_b.use_expr_weight)
                            else 14
                        )
                        res = rlvr_clean_verifier.compute_clean_rlvr_reward(
                            r_batch.decoded_tokens[b][g],
                            ref_tokens_batch[b],  # type: ignore[arg-type]
                            is_neg_control=is_nc_b,
                            terminated_eos=eos_flag,
                            layer_mask=lm_b,
                        )
                    else:
                        res = compute_omr_sequence_reward(
                            r_batch.decoded_tokens[b][g],
                            ref_tokens_batch[b],  # type: ignore[arg-type]
                            terminated_eos=eos_flag,
                            _parsed_ref=pr_b,
                            enable_v23_struct_rewards=bool(c.enable_v23_struct_rewards),
                            expected_staves=exp_staves_b,
                        )
                    if float(c.expr_preserve_weight) > 0.0:
                        is_nc_ep = bool(pr_b.is_neg_control) if pr_b is not None else False
                        ep_pen = compute_expr_preservation_penalty(
                            r_batch.decoded_tokens[b][g],
                            ref_tokens_batch[b],
                            is_neg_control=is_nc_ep,
                        )
                        res = dict(res)
                        res["reward"] = float(res["reward"]) + float(c.expr_preserve_weight) * float(ep_pen)
                    if float(c.extra_struct_weight) > 0.0:
                        is_nc_es = bool(pr_b.is_neg_control) if pr_b is not None else False
                        if not is_nc_es:
                            inv_es = rlvr_clean_verifier.check_structural_invariants(r_batch.decoded_tokens[b][g])
                            res = dict(res)
                            res["reward"] = float(res["reward"]) - float(c.extra_struct_weight) * float(inv_es["extra_struct_penalty"])
                    loc_lab_sum += float(res["reward"])
                    loc_lab_cnt += 1
                row_rewards.append(float(res["reward"]))
                for k in metric_keys:
                    loc_sums[k] += float(res[k])
            rew_rows.append(row_rewards)

        rew_t = torch.tensor(rew_rows, dtype=torch.float32, device=images.device)
        adv_t = compute_advantages(rew_t, dr_grpo=c.dr_grpo, eps=c.adv_eps)
        g_std = rew_t.std(dim=-1, unbiased=False)
        act_mask = g_std >= 1e-4
        loc_comp_rate = loc_mvsc_comp_sum / float(loc_mvsc_comp_cnt) if loc_mvsc_comp_cnt > 0 else 0.0
        return (
            r_batch, loc_sums, loc_nc, loc_unlab, loc_eos,
            loc_unlab_sum, loc_unlab_cnt, loc_lab_sum, loc_lab_cnt,
            rew_t, adv_t, act_mask, loc_comp_rate, loc_mvsc_collapsed,
            loc_mvsc_floor_ok,
        )

    (
        rollouts, sums, n_neg_ctrl, n_unlabeled, n_eos,
        unlabeled_rew_sum, unlabeled_rew_cnt, labeled_rew_sum, labeled_rew_cnt,
        rewards, advantages, active_group_mask, mvsc_compile_ok_rate, mvsc_collapsed_groups,
        mvsc_floor_ok_batch,
    ) = _sample_and_score_once(temp_offset=0.0)

    # Non-NC zero-variance retry at higher temperature (NC pages strictly bypass retry!)
    zero_var_retried = 0
    max_retries = max(0, int(c.zero_var_retries))
    if max_retries > 0 and n_neg_ctrl == 0 and not all_neg_ctrl and not bool(active_group_mask.any().item()):
        for r_idx in range(1, max_retries + 1):
            zero_var_retried = r_idx
            (
                rollouts, sums, n_neg_ctrl, n_unlabeled, n_eos,
                unlabeled_rew_sum, unlabeled_rew_cnt, labeled_rew_sum, labeled_rew_cnt,
                rewards, advantages, active_group_mask, mvsc_compile_ok_rate, mvsc_collapsed_groups,
                mvsc_floor_ok_batch,
            ) = _sample_and_score_once(temp_offset=float(r_idx) * float(c.zero_var_temp_step))
            if bool(active_group_mask.any().item()):
                break

    zero_var_frac = float((~active_group_mask).float().mean().item())
    denom = float(max(1, B * G))
    mean_unlabeled_reward = (
        unlabeled_rew_sum / float(unlabeled_rew_cnt) if unlabeled_rew_cnt > 0 else 0.0
    )
    mean_labeled_reward = (
        labeled_rew_sum / float(labeled_rew_cnt) if labeled_rew_cnt > 0 else 0.0
    )

    eff_clip_low = float(c.clip_eps) if c.clip_low is None else float(c.clip_low)
    eff_clip_high = float(c.clip_eps) if c.clip_high is None else float(c.clip_high)
    clip_active = bool(int(c.ppo_epochs) > 1 and (eff_clip_low > 0.0 or eff_clip_high > 0.0))

    if c.zero_var_skip and not bool(active_group_mask.any().item()):
        first_p = next((p for p in model.parameters() if p.requires_grad), None)
        zero_loss = (
            (first_p.reshape(-1)[0] * 0.0).float()
            if first_p is not None
            else torch.zeros((), dtype=torch.float32, device=images.device)
        )
        stats: Dict[str, Any] = {
            "loss": 0.0,
            "pg_loss": 0.0,
            "kl_loss": 0.0,
            "mean_ratio": 1.0,
            "clip_frac": 0.0,
            "clip_active": clip_active,
            "mean_reward": float(rewards.mean().item()),
            "std_reward": float(rewards.std(unbiased=False).item()),
            "mean_labeled_reward": float(mean_labeled_reward),
            "mean_unlabeled_reward": float(mean_unlabeled_reward),
            "zero_var_frac": zero_var_frac,
            "zero_var_retried": int(zero_var_retried),
            "skipped_zero_var": True,
            "dr_grpo": bool(c.dr_grpo),
            "eos_rate": float(n_eos) / denom,
            "mean_tok_lcs": sums["tok_lcs"] / denom,
            "mean_bar_note_f1": sums["bar_note_f1"] / denom,
            "mean_sys_completeness": sums["sys_completeness"] / denom,
            "mean_r_meter": sums["r_meter"] / denom,
            "mean_expr_l3_f1": sums["expr_l3_f1"] / denom,
            "mean_rbe_penalty": sums["rbe_penalty"] / denom,
            "mean_staff_drop_penalty": sums["staff_drop_penalty"] / denom,
            "mean_dropped_system_penalty": sums["dropped_system_penalty"] / denom,
            "mean_no_eos_penalty": sums["no_eos_penalty"] / denom,
            "mean_loop_penalty": sums["loop_penalty"] / denom,
            "mean_nc_fp_penalty": sums["nc_fp_penalty"] / denom,
            "n_neg_ctrl": int(n_neg_ctrl),
            "n_unlabeled": int(n_unlabeled),
            "seq_len": int(rollouts.seq_ids.shape[-1]),
            "rewards": rewards.detach(),
            "advantages": advantages.detach(),
        }
        return zero_loss, stats

    # Compute frozen reference log-probs first under inference_mode() so reference
    # activations are freed before the policy autograd graph is allocated (lower peak VRAM).
    with torch.inference_mode():
        ref_log_probs = compute_v2_sequence_logprobs(
            ref_model,
            images,
            rollouts.seq_ids,
            keep_ratio_override=c.keep_ratio_override,
            amp_dtype=amp_dtype,
            view_images=mvsc_view_images,
        )
    ref_log_probs = ref_log_probs.clone()

    new_log_probs = compute_v2_sequence_logprobs(
        model,
        images,
        rollouts.seq_ids,
        keep_ratio_override=c.keep_ratio_override,
        amp_dtype=amp_dtype,
        view_images=mvsc_view_images,
    )

    # EXP-L6-DensePRM: blend global outcome advantage with group-centered span advantage
    # A_total(t) = (1 - alpha) * A_global + alpha * A_span(t), strictly alpha = 0.0 on NC!
    eff_advantages: torch.Tensor = advantages
    dense_prm_active_rows = 0
    if bool(c.dense_prm) and float(c.dense_prm_alpha) > 0.0:
        alpha = max(0.0, min(1.0, float(c.dense_prm_alpha)))
        T_act = int(rollouts.action_mask.shape[-1])
        adv_3d = advantages.unsqueeze(-1).expand(B, G, T_act).clone()
        for b in range(B):
            is_unlab = unlabeled_flags[b]
            pr_b = parsed_refs[b]
            is_nc_b = (not is_unlab) and (pr_b is not None) and bool(pr_b.is_neg_control)
            if is_nc_b:
                # Strict NC bypass: alpha = 0.0 (pure sequence-level outcome reward)
                continue
            exp_staves_b = expected_staves_batch[b] if expected_staves_batch is not None else None
            mvsc_floor_b = mvsc_floor_ok_batch[b] if mvsc_floor_ok_batch is not None else None
            # Hoist reference bar walk once per page b (outside the G-rollout loop)
            ref_bar_counters_b: Optional[List[Counter]] = None
            if not is_unlab and ref_tokens_batch[b] is not None:
                ref_list_b = (
                    list(ref_tokens_batch[b].split())
                    if isinstance(ref_tokens_batch[b], str)
                    else list(ref_tokens_batch[b])
                )
                if ref_list_b:
                    ref_walk_b = _walk_parse_and_meter_per_bar(ref_list_b, expected_staves=exp_staves_b)
                    ref_bar_counters_b = [rb["notes"] for rb in ref_walk_b["bars"]]
            r_tok_rows: List[torch.Tensor] = []
            for g in range(G):
                if mvsc_floor_b is not None and not mvsc_floor_b[g]:
                    # MVSC collapsed rollout: zero DensePRM token rewards so it never gets positive span adv
                    r_tok_rows.append(torch.zeros(T_act, dtype=torch.float32))
                    continue
                eos_flag = (
                    bool(rollouts.terminated_eos[b, g].item())
                    if rollouts.terminated_eos is not None
                    else True
                )
                r_tok_bg = compute_dense_prm_token_rewards(
                    rollouts.decoded_tokens[b][g],
                    ref_tokens_batch[b],
                    seq_len=T_act,
                    terminated_eos=eos_flag,
                    is_neg_control=False,
                    is_unlabeled=is_unlab,
                    expected_sys_count=eff_expected_sys[b],
                    expected_staves=exp_staves_b,
                    _precomputed_ref_bar_counters=ref_bar_counters_b,
                )
                r_tok_rows.append(r_tok_bg)
            r_tok_b = torch.stack(r_tok_rows, dim=0).to(device=images.device, dtype=torch.float32)  # (G, T_act)
            m_b = rollouts.action_mask[b].to(device=images.device, dtype=torch.float32)
            # Group-center span rewards across all active tokens in group b
            grp_mean = (r_tok_b * m_b).sum() / m_b.sum().clamp(min=1.0)
            a_span_b = (r_tok_b - grp_mean) * m_b
            adv_3d[b] = (1.0 - alpha) * advantages[b].unsqueeze(-1) + alpha * a_span_b
            dense_prm_active_rows += 1
        eff_advantages = adv_3d

    # On 1-epoch on-policy updates (ppo_epochs == 1), new_log_probs == old_log_probs so
    # PPO ratio clipping is a no-op; only enable clipping when ppo_epochs > 1.
    loss_dict = compute_grpo_loss(
        new_log_probs,
        rollouts.old_log_probs,
        ref_log_probs,
        eff_advantages,
        rollouts.action_mask,
        clip_eps=c.clip_eps,
        clip_low=c.clip_low,
        clip_high=c.clip_high,
        apply_clip=clip_active,
        kl_beta=c.kl_beta,
        dr_grpo=c.dr_grpo,
        loss_norm=c.loss_norm,
        max_gen_len=eff_max_len,
        active_group_mask=active_group_mask if c.zero_var_skip else None,
    )

    stats = {
        "loss": float(loss_dict["loss"].detach().item()),
        "pg_loss": float(loss_dict["pg_loss"].detach().item()),
        "kl_loss": float(loss_dict["kl_loss"].detach().item()),
        "mean_ratio": float(loss_dict["mean_ratio"].detach().item()),
        "clip_frac": float(loss_dict["clip_frac"].detach().item()),
        "clip_active": clip_active,
        "mean_reward": float(rewards.mean().item()),
        "std_reward": float(rewards.std(unbiased=False).item()),
        "mean_labeled_reward": float(mean_labeled_reward),
        "mean_unlabeled_reward": float(mean_unlabeled_reward),
        "zero_var_frac": zero_var_frac,
        "zero_var_retried": int(zero_var_retried),
        "skipped_zero_var": False,
        "dr_grpo": bool(c.dr_grpo),
        "eos_rate": float(n_eos) / denom,
        "mean_tok_lcs": sums["tok_lcs"] / denom,
        "mean_bar_note_f1": sums["bar_note_f1"] / denom,
        "mean_sys_completeness": sums["sys_completeness"] / denom,
        "mean_r_meter": sums["r_meter"] / denom,
        "mean_expr_l3_f1": sums["expr_l3_f1"] / denom,
        "mean_rbe_penalty": sums["rbe_penalty"] / denom,
        "mean_staff_drop_penalty": sums["staff_drop_penalty"] / denom,
        "mean_dropped_system_penalty": sums["dropped_system_penalty"] / denom,
        "mean_no_eos_penalty": sums["no_eos_penalty"] / denom,
        "mean_loop_penalty": sums["loop_penalty"] / denom,
        "mean_nc_fp_penalty": sums["nc_fp_penalty"] / denom,
        "n_neg_ctrl": int(n_neg_ctrl),
        "n_unlabeled": int(n_unlabeled),
        "dense_prm_active_rows": int(dense_prm_active_rows),
        "mvsc_compile_ok_rate": float(mvsc_compile_ok_rate),
        "mvsc_collapsed_groups": int(mvsc_collapsed_groups),
        "seq_len": int(rollouts.seq_ids.shape[-1]),
        "rewards": rewards.detach(),
        "advantages": advantages.detach(),
        "eff_advantages": eff_advantages.detach(),
    }
    if return_cache:
        stats["_ppo_cache"] = {
            "images": None if mvsc_view_images is not None else images.detach().cpu(),
            "view_images": mvsc_view_images.detach().cpu() if mvsc_view_images is not None else None,
            "seq_ids": rollouts.seq_ids.detach(),
            "old_log_probs": rollouts.old_log_probs.detach(),
            "ref_log_probs": ref_log_probs.detach(),
            "advantages": eff_advantages.detach(),
            "action_mask": rollouts.action_mask.detach(),
            "active_group_mask": active_group_mask.detach() if c.zero_var_skip else None,
            "eff_max_len": int(eff_max_len),
        }
    return loss_dict["loss"], stats


def compute_ppo_epoch_loss(
    model: nn.Module,
    cache: Dict[str, Any],
    cfg: GRPOTrainerConfig,
    *,
    amp_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Recompute fresh ``new_log_probs`` on cached rollouts for PPO epochs >= 2."""
    dev = cache["seq_ids"].device
    raw_view = cache.get("view_images")
    if raw_view is not None:
        view_imgs = raw_view.to(dev, non_blocking=(dev.type == "cuda"))
        imgs = None
    else:
        view_imgs = None
        imgs = cache["images"].to(dev, non_blocking=(dev.type == "cuda"))
    new_log_probs = compute_v2_sequence_logprobs(
        model,
        imgs,
        cache["seq_ids"],
        keep_ratio_override=cfg.keep_ratio_override,
        amp_dtype=amp_dtype,
        view_images=view_imgs,
    )
    eff_clip_low = float(cfg.clip_eps) if cfg.clip_low is None else float(cfg.clip_low)
    eff_clip_high = float(cfg.clip_eps) if cfg.clip_high is None else float(cfg.clip_high)
    clip_active = bool(int(cfg.ppo_epochs) > 1 and (eff_clip_low > 0.0 or eff_clip_high > 0.0))
    loss_dict = compute_grpo_loss(
        new_log_probs,
        cache["old_log_probs"],
        cache["ref_log_probs"],
        cache["advantages"],
        cache["action_mask"],
        clip_eps=cfg.clip_eps,
        clip_low=cfg.clip_low,
        clip_high=cfg.clip_high,
        apply_clip=clip_active,
        kl_beta=cfg.kl_beta,
        dr_grpo=cfg.dr_grpo,
        loss_norm=cfg.loss_norm,
        max_gen_len=int(cache["eff_max_len"]),
        active_group_mask=cache["active_group_mask"],
    )
    return loss_dict["loss"], {
        "loss": float(loss_dict["loss"].detach().item()),
        "pg_loss": float(loss_dict["pg_loss"].detach().item()),
        "kl_loss": float(loss_dict["kl_loss"].detach().item()),
        "mean_ratio": float(loss_dict["mean_ratio"].detach().item()),
        "clip_frac": float(loss_dict["clip_frac"].detach().item()),
    }


# ---------------------------------------------------------------------------
# Manifest Loading, Image Preprocessing & Checkpointing
# ---------------------------------------------------------------------------

def load_page_tensor(
    img_path: Path,
    *,
    max_width: int = 1024,
    max_height: int = 1536,
    div_multiple: int = 16,
) -> torch.Tensor:
    """Load an RGB page image as float32 ``(3, H, W)`` in ``[0, 1]`` with dims divisible by ``div_multiple``."""
    with Image.open(img_path) as pil_im:
        im = pil_im.convert("RGB")
        w, h = im.size
        scale = min(1.0, float(max_width) / max(1, w), float(max_height) / max(1, h))
        nw = max(div_multiple, int(round(w * scale / div_multiple)) * div_multiple)
        nh = max(div_multiple, int(round(h * scale / div_multiple)) * div_multiple)
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.Resampling.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_ref_tokens_from_files(bekern_paths: Sequence[Path]) -> List[str]:
    """Read and join per-system beKern files with ``<sys>`` separators (empty list for neg_control).

    Always strips open-vocabulary lyric words inside ``<sys_lyr>`` spans via
    ``bekern_canon.strip_sys_lyr_text_tokens`` so ``expr_l3_f1`` strictly follows
    the Lyrics-Free OMR (``Always-OCR``) contract.
    """
    if not bekern_paths:
        return []
    parts: List[List[str]] = []
    for bp in bekern_paths:
        txt = Path(bp).read_text(encoding="utf-8").strip()
        toks = txt.split()
        if toks:
            parts.append(toks)
    if not parts:
        return []
    out: List[str] = []
    for idx, p in enumerate(parts):
        if idx > 0:
            out.append("<sys>")
            if p and p[0] == "<schema:full>":
                p = p[1:]
        out.extend(p)
    try:
        import bekern_canon  # type: ignore

        out = bekern_canon.strip_sys_lyr_text_tokens(out)
    except Exception:
        pass
    return out


def pad_image_batch(imgs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Pad variable-size ``(3, H, W)`` tensors to batch max ``(B, 3, H_max, W_max)`` with white (1.0)."""
    if len(imgs) == 1:
        return imgs[0].unsqueeze(0)
    max_h = max(int(t.shape[1]) for t in imgs)
    max_w = max(int(t.shape[2]) for t in imgs)
    batch = torch.ones((len(imgs), 3, max_h, max_w), dtype=imgs[0].dtype)
    for i, t in enumerate(imgs):
        _, h, w = t.shape
        batch[i, :, :h, :w] = t
    return batch


# ---------------------------------------------------------------------------
# Hard-HW Photo & T4 Curriculum Sampler (--hw-curriculum)
# ---------------------------------------------------------------------------

_NC_HINTS = ("neg_control", "neg-control", "blank", "empty_page")
_HW_DOMAIN_HINTS = ("hw", "handwritten", "manuscript", "rism", "muscima", "archival")
_HW_PATH_HINTS = ("hw", "handwritten", "manuscript")
_T4_STAFF4_HINTS = (
    "t4",
    "quartet",
    "4staff",
    "4-staff",
    "4_staff",
    "satb",
    "choral",
    "orchestr",
    "string_quartet",
    "/sq_",
    "_sq_",
)
_PHOTO_HINTS = ("photo", "degrad", "camera", "phone")
_HARD_PRINTED_HINTS = (
    "photo",
    "degrad",
    "t4",
    "quartet",
    "4staff",
    "4-staff",
    "dense",
    "orchestr",
    "poly",
    "grand",
    "hard",
)


def classify_curriculum_row(row: Tuple[Any, ...]) -> Tuple[str, float, bool]:
    """Classify a manifest row into ``('hw' | 'printed' | 'nc', rel_weight, is_t4_hw)``.

    - ``nc``: empty ``bekerns`` or explicit ``neg_control`` domain/path.
    - ``hw``: handwritten/manuscript domain or path, with ``2.0x`` boost for T4/4-staff
      scores and ``1.25x`` boost for photo-degraded HW.
    - ``printed``: remaining rows, with ``2.0x`` boost for hard/photo/multi-staff printed.
    """
    img_p = row[0]
    beks = row[1] if len(row) >= 2 else []
    domain = str(row[2]).strip().lower() if len(row) >= 3 and row[2] is not None else ""
    path_str = str(img_p).lower().replace("\\", "/")

    if (not beks) or any(h in domain for h in _NC_HINTS) or any(h in path_str for h in _NC_HINTS):
        return "nc", 1.0, False

    is_hw = any(h in domain for h in _HW_DOMAIN_HINTS) or any(h in path_str for h in _HW_PATH_HINTS)
    if is_hw:
        w = 1.0
        is_t4 = any(h in domain or h in path_str for h in _T4_STAFF4_HINTS)
        if is_t4:
            w *= 2.0
        if any(h in domain or h in path_str for h in _PHOTO_HINTS):
            w *= 1.25
        return "hw", w, is_t4

    w = 2.0 if any(h in domain or h in path_str for h in _HARD_PRINTED_HINTS) else 1.0
    return "printed", w, False


def compute_hw_curriculum_weights(
    rows: Sequence[Tuple[Any, ...]],
    *,
    hw_frac: float = 0.70,
    printed_frac: float = 0.20,
    nc_frac: float = 0.10,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute stratified sampling probabilities (70% HW / 20% hard printed / 10% NC).

    Gracefully renormalizes over non-empty buckets so weights always sum to ``1.0``.
    """
    n = len(rows)
    if n == 0:
        return [], {"hw": 0, "printed": 0, "nc": 0, "t4_hw": 0, "bucket_mass": {}}

    target_fracs = {"hw": float(hw_frac), "printed": float(printed_frac), "nc": float(nc_frac)}
    buckets: List[str] = []
    rel_weights: List[float] = []
    bucket_counts = {"hw": 0, "printed": 0, "nc": 0}
    bucket_rel_sums = {"hw": 0.0, "printed": 0.0, "nc": 0.0}
    t4_hw_count = 0

    for row in rows:
        bkt, rel_w, is_t4 = classify_curriculum_row(row)
        buckets.append(bkt)
        rel_weights.append(rel_w)
        bucket_counts[bkt] += 1
        bucket_rel_sums[bkt] += rel_w
        if is_t4:
            t4_hw_count += 1

    active_mass = sum(target_fracs[k] for k in ("hw", "printed", "nc") if bucket_counts[k] > 0)
    if active_mass <= 0.0:
        uniform = [1.0 / float(n)] * n
        return uniform, {
            "hw": bucket_counts["hw"],
            "printed": bucket_counts["printed"],
            "nc": bucket_counts["nc"],
            "t4_hw": t4_hw_count,
            "bucket_mass": {k: 0.0 for k in ("hw", "printed", "nc")},
        }

    eff_fracs = {
        k: (target_fracs[k] / active_mass if bucket_counts[k] > 0 else 0.0)
        for k in ("hw", "printed", "nc")
    }
    probs: List[float] = []
    for bkt, rel_w in zip(buckets, rel_weights):
        denom = bucket_rel_sums[bkt]
        probs.append(eff_fracs[bkt] * (rel_w / denom) if denom > 0.0 else 0.0)

    total_p = sum(probs)
    if total_p > 0.0:
        probs = [p / total_p for p in probs]

    return probs, {
        "hw": bucket_counts["hw"],
        "printed": bucket_counts["printed"],
        "nc": bucket_counts["nc"],
        "t4_hw": t4_hw_count,
        "bucket_mass": eff_fracs,
    }


class CurriculumSampler:
    """O(log N) stratified curriculum sampler over manifest rows."""

    def __init__(
        self,
        rows: Sequence[Tuple[Any, ...]],
        *,
        hw_frac: float = 0.70,
        printed_frac: float = 0.20,
        nc_frac: float = 0.10,
    ) -> None:
        self.rows = list(rows)
        self.weights, self.summary = compute_hw_curriculum_weights(
            self.rows, hw_frac=hw_frac, printed_frac=printed_frac, nc_frac=nc_frac
        )
        self.buckets = [classify_curriculum_row(r)[0] for r in self.rows]
        self._cdf: List[float] = []
        acc = 0.0
        for w in self.weights:
            acc += w
            self._cdf.append(acc)
        if self._cdf:
            self._cdf[-1] = 1.0

    def sample(self, rng: random.Random) -> Tuple[Tuple[Any, ...], str]:
        if not self.rows:
            raise RuntimeError("Cannot sample from empty CurriculumSampler.")
        u = rng.random()
        idx = bisect.bisect_left(self._cdf, u)
        if idx >= len(self.rows):
            idx = len(self.rows) - 1
        return self.rows[idx], self.buckets[idx]


def apply_online_photo_aug(img: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Fast, notation-preserving online photo augmentation for ``(3, H, W)`` float32 tensors."""
    out = img.clone()
    # 1. Contrast & brightness jitter
    contrast = rng.uniform(0.82, 1.18)
    brightness = rng.uniform(-0.08, 0.08)
    mean_val = float(out.mean().item())
    out = (out - mean_val) * contrast + mean_val + brightness

    # 2. Slight warm/cool paper color cast
    tint = torch.tensor(
        [rng.uniform(0.95, 1.05), rng.uniform(0.96, 1.04), rng.uniform(0.92, 1.04)],
        dtype=out.dtype,
    ).view(3, 1, 1)
    out = out * tint

    # 3. Linear illumination gradient (phone shadow / uneven lamp)
    if rng.random() < 0.70:
        _, h, w = out.shape
        amp = rng.uniform(0.05, 0.16)
        if rng.random() < 0.5:
            ramp = torch.linspace(-amp, amp, steps=w, dtype=out.dtype).view(1, 1, w)
        else:
            ramp = torch.linspace(-amp, amp, steps=h, dtype=out.dtype).view(1, h, 1)
        if rng.random() < 0.5:
            ramp = -ramp
        out = out + ramp

    # 4. Light Gaussian sensor noise (seeded locally from rng for determinism)
    if rng.random() < 0.70:
        sigma = rng.uniform(0.005, 0.025)
        gen = torch.Generator(device=out.device)
        gen.manual_seed(rng.randint(0, 2**31 - 1))
        noise = torch.randn(out.shape, generator=gen, dtype=out.dtype, device=out.device) * sigma
        out = out + noise

    return out.clamp_(0.0, 1.0)


def _row_layer_mask(row: Tuple[Any, ...]) -> Optional[int]:
    """Extract optional ``layer_mask`` int from a manifest row tuple."""
    if len(row) >= 5 and row[4] is not None:
        return int(row[4])
    if len(row) >= 4 and str(row[3]).strip().lower() in ("full", "bekern-full"):
        return 15
    return None


@dataclass
class UnlabeledHWRow:
    """Single unlabeled real-HW page entry loaded from ``--unlabeled-hw-manifest``."""

    image_path: Path
    expected_sys_count: Optional[float] = None
    domain: str = "unlabeled_real_hw"
    expected_staves: Optional[int] = None


_UNLABELED_IMG_KEYS = ("image", "image_path", "img", "img_path", "path", "file")
_UNLABELED_SYS_KEYS = ("expected_sys_count", "n_sys", "n_systems", "sys_count", "staff_count")
_UNLABELED_STAVES_KEYS = ("expected_staves", "n_staves", "staves_per_sys")


def load_unlabeled_hw_manifest_rows(
    manifest_path: Union[str, Path],
    *,
    check_exists: bool = True,
) -> List[UnlabeledHWRow]:
    """Load unlabeled real-HW page rows from a JSONL manifest (or directory of images).

    Accepts JSONL objects with any of ``image`` / ``image_path`` / ``img`` / ``path`` / ``file``
    plus optional ``n_sys`` / ``n_systems`` / ``expected_sys_count`` / ``staff_count`` metadata,
    or plain-text lines containing one image path per line.
    """
    mp = Path(manifest_path)
    if not mp.exists():
        raise FileNotFoundError(f"Unlabeled HW manifest not found: {mp}")
    if mp.is_dir():
        dir_rows = [
            UnlabeledHWRow(image_path=p)
            for p in rlvr_grpo.collect_unlabeled_image_paths(mp)
        ]
        if dir_rows and hasattr(train_uni_v2, "_check_startup_eval_leakage"):
            train_uni_v2._check_startup_eval_leakage(
                [{"image": str(r.image_path)} for r in dir_rows]
            )
        return dir_rows

    base_dir = mp.parent
    out: List[UnlabeledHWRow] = []
    raw_recs: List[Dict[str, Any]] = []
    with mp.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            img_val: Optional[str] = None
            exp_sys: Optional[float] = None
            exp_staves: Optional[int] = None
            domain = "unlabeled_real_hw"
            row_sha = ""
            row_src = ""
            if line.startswith("{"):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                for k in _UNLABELED_IMG_KEYS:
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        img_val = v.strip()
                        break
                for sk in _UNLABELED_SYS_KEYS:
                    sv = obj.get(sk)
                    if sv is not None:
                        try:
                            fval = float(sv)
                            if math.isfinite(fval) and fval > 0.0:
                                exp_sys = fval
                                break
                        except (TypeError, ValueError):
                            pass
                for stk in _UNLABELED_STAVES_KEYS:
                    stv = obj.get(stk)
                    if stv is not None:
                        try:
                            ival = int(stv)
                            if ival > 0:
                                exp_staves = ival
                                break
                        except (TypeError, ValueError):
                            pass
                if obj.get("domain"):
                    domain = str(obj["domain"]).strip() or domain
                elif obj.get("source"):
                    domain = str(obj["source"]).strip() or domain
                row_sha = str(obj.get("image_sha256") or "").strip()
                row_src = str(obj.get("source_id") or "").strip()
            else:
                img_val = line

            if not img_val:
                continue
            p = Path(img_val)
            if not p.is_absolute() and not p.exists():
                cand = base_dir / p
                if cand.exists() or not check_exists:
                    p = cand
            if check_exists and not p.is_file():
                continue
            out.append(
                UnlabeledHWRow(
                    image_path=p,
                    expected_sys_count=exp_sys,
                    domain=domain,
                    expected_staves=exp_staves,
                )
            )
            raw_recs.append(
                {
                    "image": str(p),
                    "image_sha256": row_sha,
                    "source_id": row_src,
                }
            )
    if raw_recs and hasattr(train_uni_v2, "_check_startup_eval_leakage"):
        train_uni_v2._check_startup_eval_leakage(raw_recs)
    return out


def sample_mixed_batch_items(
    batch_size: int,
    labeled_rows: Sequence[Tuple[Any, ...]],
    rng: random.Random,
    *,
    sampler: Optional[CurriculumSampler] = None,
    unlabeled_rows: Optional[Sequence[UnlabeledHWRow]] = None,
    unlabeled_frac: float = 0.0,
) -> List[Dict[str, Any]]:
    """Sample a mixed batch of labeled anchor rows + optional unlabeled real-HW rows.

    Uses ``rlvr_grpo.mix_labeled_unlabeled_flags`` so ``unlabeled_frac == 0.0`` (default)
    or ``unlabeled_rows is None`` preserves 100% labeled sampling identically.
    """
    eff_frac = (
        float(max(0.0, min(1.0, unlabeled_frac)))
        if (unlabeled_rows is not None and len(unlabeled_rows) > 0)
        else 0.0
    )
    flags = rlvr_grpo.mix_labeled_unlabeled_flags(batch_size, unlabeled_frac=eff_frac, rng=rng)
    items: List[Dict[str, Any]] = []
    for is_unlab in flags:
        if is_unlab and unlabeled_rows:
            urow = rng.choice(unlabeled_rows)
            items.append(
                {
                    "is_unlabeled": True,
                    "image_path": urow.image_path,
                    "bucket": "hw",
                    "bekern_paths": None,
                    "layer_mask": None,
                    "expected_sys_count": urow.expected_sys_count,
                    "expected_staves": urow.expected_staves,
                }
            )
        else:
            if sampler is not None:
                row, bkt = sampler.sample(rng)
            else:
                row = rng.choice(labeled_rows)
                bkt = classify_curriculum_row(row)[0]
            items.append(
                {
                    "is_unlabeled": False,
                    "image_path": row[0],
                    "bucket": bkt,
                    "bekern_paths": row[1],
                    "layer_mask": _row_layer_mask(row),
                    "expected_sys_count": None,
                    "expected_staves": None,
                }
            )
    return items


def compute_cosine_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    *,
    warmup_steps: int = 0,
    min_lr_ratio: float = 1.0,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate.

    Returns constant ``base_lr`` when ``warmup_steps <= 0`` and ``min_lr_ratio >= 1.0``
    (100% identical to legacy flat-LR runs).
    """
    wu = max(0, int(warmup_steps))
    ratio_min = max(0.0, min(1.0, float(min_lr_ratio)))
    if wu <= 0 and ratio_min >= 1.0:
        return float(base_lr)
    s = max(1, int(step))
    if wu > 0 and s <= wu:
        return float(base_lr) * (float(s) / float(wu))
    total_decay = max(1, int(max_steps) - wu)
    prog = min(1.0, max(0.0, float(s - wu) / float(total_decay)))
    cos_mult = ratio_min + 0.5 * (1.0 - ratio_min) * (1.0 + math.cos(math.pi * prog))
    return float(base_lr) * cos_mult


class PolicyEMA:
    """Exponential moving average shadow copy of trainable policy weights (CPU-backed)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad and p.is_floating_point():
                    self.shadow[name] = p.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = self.decay
        for name, p in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(p.detach().float().cpu(), alpha=1.0 - d)

    def model_state_dict(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name, t in model.state_dict().items():
            if name in self.shadow:
                out[name] = self.shadow[name].to(dtype=t.dtype).clone()
            else:
                out[name] = t.detach().cpu().clone()
        return out

    def try_load_from_resume(
        self,
        resume_path: Union[str, Path],
        *,
        expected_step: Optional[int] = None,
    ) -> Optional[Path]:
        """Restore EMA shadow weights from sibling ``<stem>_ema.pt`` or ``latest_ema.pt`` if present."""
        rp = Path(resume_path)
        cands = [rp.with_name(f"{rp.stem}_ema{rp.suffix}")]
        latest_ema = rp.parent / "latest_ema.pt"
        if latest_ema not in cands:
            cands.append(latest_ema)
        for cand in cands:
            if not cand.is_file():
                continue
            ckpt = torch.load(str(cand), map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict):
                continue
            if cand.name == "latest_ema.pt" and expected_step is not None:
                if int(ckpt.get("step", -1)) != int(expected_step):
                    continue
            sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
            if not isinstance(sd, dict):
                continue
            loaded = 0
            with torch.no_grad():
                for name in list(self.shadow.keys()):
                    if name in sd and isinstance(sd[name], torch.Tensor) and sd[name].shape == self.shadow[name].shape:
                        self.shadow[name].copy_(sd[name].detach().float().cpu())
                        loaded += 1
            if loaded > 0:
                self.num_updates = int(ckpt.get("ema_updates", self.num_updates))
                return cand
        return None


def safe_optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_clip: float,
) -> Tuple[bool, float]:
    """Clip gradients and step optimizer ONLY if ``grad_norm`` is finite; else zero_grad and skip."""
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)))
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return False, grad_norm
    optimizer.step()
    return True, grad_norm


def validate_resume_kl_anchor(
    resume_from: Optional[str],
    init_from: Optional[str],
    ref_ckpt: Optional[str],
    *,
    allow_resume_as_ref: bool = False,
) -> None:
    """Prevent silent KL-anchor drift when resuming without an explicit ``--ref-ckpt`` or ``--init-from``."""
    if resume_from and not ref_ckpt and not init_from and not allow_resume_as_ref:
        raise ValueError(
            "Refusing --resume-from without --ref-ckpt or --init-from (would silently re-anchor "
            "frozen KL ref_model to the resumed policy). Pass --init-from <base_sft_ckpt>, "
            "--ref-ckpt <ref_ckpt>, or explicitly --allow-resume-as-ref."
        )


def build_adamw_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Split trainable parameters into decay vs no-decay (bias/norm/embedding) groups."""
    is_no_decay = getattr(train_uni_v2, "_is_no_decay_param", None)
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = (
            bool(is_no_decay(name, p))
            if callable(is_no_decay)
            else (p.ndim < 2 or any(k in name.lower() for k in ("bias", "norm", "emb", "layer_scale")))
        )
        if nd:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _to_cpu_obj(obj: Any) -> Any:
    """Recursively detach and move tensors to CPU so checkpoint snapshots never duplicate GPU VRAM."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_obj(v) for v in obj)
    return obj


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Any) -> None:
    if not isinstance(state, dict):
        return
    py_st = state.get("python")
    if py_st is not None:
        random.setstate(py_st)
    np_st = state.get("numpy")
    if np_st is not None:
        np.random.set_state(np_st)
    cpu_st = state.get("torch_cpu")
    if isinstance(cpu_st, torch.Tensor):
        torch.set_rng_state(cpu_st.to(dtype=torch.uint8, device="cpu"))
    cuda_st = state.get("torch_cuda")
    if cuda_st is not None and torch.cuda.is_available():
        try:
            if isinstance(cuda_st, (list, tuple)) and len(cuda_st) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([t.to(dtype=torch.uint8, device="cpu") for t in cuda_st])
        except Exception:
            pass


def save_grpo_checkpoint(
    out_dir: Path,
    model: UniOMRv2Net,
    optimizer: torch.optim.Optimizer,
    step: int,
    args: argparse.Namespace,
    *,
    ema: Optional[PolicyEMA] = None,
    write_milestone: bool = True,
) -> Path:
    """Save a UniOMR v2-compatible checkpoint to ``out_dir/step_{step:06d}.pt`` and ``latest.pt``.

    Snapshots tensors to CPU once and copies the serialized milestone to ``latest.pt`` (no
    double serialization or GPU state duplication).
    When ``ema`` is provided, also atomically writes ``step_{step:06d}_ema.pt`` and ``latest_ema.pt``.
    When ``write_milestone=False`` (time-based rolling save), only updates ``latest.pt`` / ``latest_ema.pt``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": _to_cpu_obj(optimizer.state_dict()),
        "step": int(step),
        "rng_state": _capture_rng_state(),
        "cfg": asdict(model.cfg),
        "vocab": train_uni_v2._model_vocab_list(model.cfg),
        "args": vars(args),
    }
    step_path = out_dir / f"step_{int(step):06d}.pt"
    latest_path = out_dir / "latest.pt"
    latest_tmp = out_dir / "latest.pt.tmp"
    if write_milestone:
        tmp_path = out_dir / f"step_{int(step):06d}.pt.tmp"
        torch.save(payload, str(tmp_path))
        tmp_path.replace(step_path)
        shutil.copy2(str(step_path), str(latest_tmp))
        latest_tmp.replace(latest_path)
    else:
        torch.save(payload, str(latest_tmp))
        latest_tmp.replace(latest_path)

    if ema is not None:
        ema_payload: Dict[str, Any] = {
            "model": ema.model_state_dict(model),
            "step": int(step),
            "ema_decay": float(ema.decay),
            "ema_updates": int(ema.num_updates),
            "cfg": asdict(model.cfg),
            "vocab": train_uni_v2._model_vocab_list(model.cfg),
            "args": vars(args),
        }
        ema_latest = out_dir / "latest_ema.pt"
        ema_latest_tmp = out_dir / "latest_ema.pt.tmp"
        if write_milestone:
            ema_step = out_dir / f"step_{int(step):06d}_ema.pt"
            ema_tmp = out_dir / f"step_{int(step):06d}_ema.pt.tmp"
            torch.save(ema_payload, str(ema_tmp))
            ema_tmp.replace(ema_step)
            shutil.copy2(str(ema_step), str(ema_latest_tmp))
            ema_latest_tmp.replace(ema_latest)
        else:
            torch.save(ema_payload, str(ema_latest_tmp))
            ema_latest_tmp.replace(ema_latest)

    return step_path if write_milestone else latest_path


# ---------------------------------------------------------------------------
# Model Construction, CPU Smoke Test & Main Loop
# ---------------------------------------------------------------------------

def _infer_ckpt_vocab_size(ckpt_path: Optional[Union[str, Path]]) -> Optional[int]:
    """Inspect a checkpoint's vocab_size (e.g. 265, 746, 747) without loading weights to GPU."""
    if not ckpt_path:
        return None
    p = Path(ckpt_path)
    if not p.is_file():
        return None
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(ckpt, dict):
        return None
    raw_cfg = ckpt.get("cfg")
    if isinstance(raw_cfg, dict) and raw_cfg.get("vocab_size") is not None:
        return int(raw_cfg["vocab_size"])
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if isinstance(sd, dict):
        for k in ("tok_emb.weight", "lm_head.weight"):
            t = sd.get(k)
            if isinstance(t, torch.Tensor) and t.ndim == 2:
                return int(t.shape[0])
    raw_vocab = ckpt.get("vocab")
    if isinstance(raw_vocab, (list, tuple)) and len(raw_vocab) > 0:
        return int(len(raw_vocab))
    return None


def _ckpt_has_sys_count_head(ckpt_path: Optional[Union[str, Path]]) -> bool:
    """Return True if a checkpoint contains ``sys_count_head.*`` weights."""
    if not ckpt_path:
        return False
    p = Path(ckpt_path)
    if not p.is_file():
        return False
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
    except Exception:
        return False
    if not isinstance(ckpt, dict):
        return False
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if isinstance(sd, dict):
        return any(str(k).startswith("sys_count_head.") for k in sd.keys())
    return False


def build_config_from_args(args: argparse.Namespace) -> UniOMRv2Config:
    """Construct ``UniOMRv2Config`` honoring ``--preset``, ``--bekern-full``, ``--aniso-patch-merger``, ``--max-mem-tokens``.

    Auto-detects ``vocab_size`` from ``--init-from`` (e.g. ``746`` vs ``747``) so
    746-vocab checkpoints are never silently expanded to 747 with uninitialized rows.
    Enables ``use_sys_count_aux`` when ``--unlabeled-hw-manifest`` + ``--unlabeled-frac > 0``
    is active and the checkpoint carries trained ``SysCountHead`` weights.
    """
    ckpt_ref_path = (
        getattr(args, "resume_from", None)
        or getattr(args, "init_from", None)
        or getattr(args, "ref_ckpt", None)
    )
    want_unlabeled = bool(getattr(args, "unlabeled_hw_manifest", None)) and (
        float(getattr(args, "unlabeled_frac", 0.0)) > 0.0
    )
    use_sys_count = bool(want_unlabeled and _ckpt_has_sys_count_head(ckpt_ref_path))

    overrides: Dict[str, Any] = {
        "max_mem_tokens": int(args.max_mem_tokens),
        "aniso_patch_merger": bool(args.aniso_patch_merger),
        "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
        "use_sys_y_aux": False,
        "use_sys_count_aux": use_sys_count,
        "use_staff_seg_aux": False,
        "use_stroke_hog_head": False,
    }
    ckpt_vsz = _infer_ckpt_vocab_size(
        getattr(args, "resume_from", None) or getattr(args, "init_from", None)
    )
    use_bekern_full = bool(args.bekern_full) or (
        ckpt_vsz is not None and bekern_full.is_bekern_full_vocab_size(ckpt_vsz)
    )
    if use_bekern_full:
        eff_vsz = (
            int(ckpt_vsz)
            if (ckpt_vsz is not None and bekern_full.is_bekern_full_vocab_size(ckpt_vsz))
            else int(bekern_full.FULL_VOCAB_SIZE)
        )
        overrides.update(
            bekern_full=True,
            vocab_size=eff_vsz,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )
    elif ckpt_vsz is not None and ckpt_vsz > 0:
        overrides["vocab_size"] = int(ckpt_vsz)
    return train_uni_v2.build_v2_config(args.preset, **overrides)


def rescale_accumulated_grads(model: nn.Module, scale: float) -> None:
    """In-place rescale accumulated parameter gradients by ``scale`` (no-op if ``scale == 1.0``).

    Used when ``0 < n_active_micro < grad_accum`` (some micro-steps skipped due
    to zero reward variance) so accumulated ``pg_loss`` and ``kl_loss`` gradients
    always represent the exact unweighted mean over active micro-steps without
    dilution under ``grad_accum >= 8``.
    """
    s = float(scale)
    if math.isclose(s, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        return
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(s)


def run_cpu_smoke(args: argparse.Namespace) -> Dict[str, Any]:
    """Run a 1-2 step CPU smoke test on a tiny synthetic ``UniOMRv2Net`` (265-vocab or 746-vocab)."""
    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))

    use_unlabeled_smoke = float(getattr(args, "unlabeled_frac", 0.0)) > 0.0
    tiny_overrides: Dict[str, Any] = dict(
        max_mem_tokens=min(256, int(args.max_mem_tokens)),
        aniso_patch_merger=bool(args.aniso_patch_merger),
        use_sys_y_aux=False,
        use_sys_count_aux=use_unlabeled_smoke,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    if bool(args.bekern_full):
        tiny_overrides.update(
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        )

    cfg = train_uni_v2.uni_omr_v2_tiny(**tiny_overrides)
    model = UniOMRv2Net(cfg)
    ref_model = make_frozen_reference(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=0.0)

    grpo_cfg = GRPOTrainerConfig(
        group_size=int(args.group_size),
        max_len=min(16, int(args.max_len)),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        clip_eps=float(args.clip_eps),
        ppo_epochs=max(1, int(getattr(args, "ppo_epochs", 1))),
        kl_beta=float(args.kl_beta),
        dr_grpo=bool(getattr(args, "dr_grpo", True)),
        zero_var_skip=bool(getattr(args, "zero_var_skip", True)),
        use_grammar=not bool(args.no_grammar),
        strict_grammar=bool(args.strict_grammar),
        enable_v23_struct_rewards=bool(getattr(args, "enable_v23_struct_rewards", True)),
        verifier_version=str(getattr(args, "verifier_version", "v23")),
        dense_prm=bool(getattr(args, "dense_prm", False)),
        dense_prm_alpha=float(getattr(args, "dense_prm_alpha", 0.35)),
        unlabeled_multiview=bool(getattr(args, "unlabeled_multiview", False)),
        unlabeled_compile_gate=bool(getattr(args, "unlabeled_compile_gate", False)),
        mvsc_strong_rot_deg=float(getattr(args, "mvsc_strong_rot_deg", 1.5)),
        mvsc_cross_tier_weight=float(getattr(args, "mvsc_cross_tier_weight", 1.5)),
        mvsc_compile_edge_mult=float(getattr(args, "mvsc_compile_edge_mult", 4.0)),
        mvsc_min_notes_per_sys=int(getattr(args, "mvsc_min_notes_per_sys", 12)),
        mvsc_max_rest_ratio=float(getattr(args, "mvsc_max_rest_ratio", 0.35)),
        mvsc_min_unique_tuples=int(getattr(args, "mvsc_min_unique_tuples", 6)),
        mvsc_zoomed_anchor=bool(getattr(args, "mvsc_zoomed_anchor", False)),
        mvsc_zoom_scale=float(getattr(args, "mvsc_zoom_scale", 2.0)),
        mvsc_anchor_weight=float(getattr(args, "mvsc_anchor_weight", 2.5)),
        expr_preserve_weight=float(getattr(args, "expr_preserve_weight", 0.0)),
        extra_struct_weight=float(getattr(args, "extra_struct_weight", 0.0)),
        music_lm_ckpt=getattr(args, "music_lm_ckpt", None),
        music_lm_weight=float(getattr(args, "music_lm_weight", 0.0)),
        music_lm_prm_weight=float(getattr(args, "music_lm_prm_weight", 0.0)),
        music_lm_tau_floor=float(getattr(args, "music_lm_tau_floor", 4.5)),
    )
    if grpo_cfg.dense_prm:
        print(
            f"[dense-prm] enabled (alpha={grpo_cfg.dense_prm_alpha:.2f}, nc_bypass_alpha=0.00, 0 extra fwd passes)"
        )
    if grpo_cfg.unlabeled_multiview:
        print(
            f"[mvsc] enabled (compile_gate={grpo_cfg.unlabeled_compile_gate}, "
            f"rot=+/-{grpo_cfg.mvsc_strong_rot_deg:.1f}deg, cross_w={grpo_cfg.mvsc_cross_tier_weight:.2f}, "
            f"comp_mult={grpo_cfg.mvsc_compile_edge_mult:.1f}x, floor: >={grpo_cfg.mvsc_min_notes_per_sys} notes/sys)"
        )

    sample_music = (
        "<schema:full> <tempo> Allegro </text_span> "
        "clef-G-2 key+0 time-4-4 dyn-f quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
        if bool(args.bekern_full)
        else "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    )
    ref_batch: List[Optional[Union[str, List[str]]]] = [sample_music, []]  # 1 music + 1 neg_control
    layer_masks: List[Optional[int]] = [15 if bool(args.bekern_full) else None, None]
    is_unlabeled_batch: List[bool] = [False, False]
    if use_unlabeled_smoke:
        ref_batch.append(None)  # +1 unlabeled real-HW structural GRPO prompt
        layer_masks.append(None)
        is_unlabeled_batch.append(True)
    smoke_bs = len(ref_batch)
    n_steps = min(2, max(1, int(args.max_steps)))
    history: List[Dict[str, float]] = []

    model.train()
    for step in range(1, n_steps + 1):
        images = torch.rand((smoke_bs, 3, 64, 64), dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        loss, stats = grpo_rlvr_step(
            model,
            ref_model,
            images,
            ref_batch,
            cfg=grpo_cfg,
            layer_masks=layer_masks,
            is_bekern_full=bool(args.bekern_full),
            is_unlabeled_batch=is_unlabeled_batch if use_unlabeled_smoke else None,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite GRPO smoke loss at step {step}: {loss.item()}")
        if not stats.get("skipped_zero_var", False):
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip)))
            optimizer.step()
        else:
            grad_norm = 0.0
        entry = {
            "step": float(step),
            "loss": float(stats["loss"]),
            "pg_loss": float(stats["pg_loss"]),
            "kl_loss": float(stats["kl_loss"]),
            "mean_reward": float(stats["mean_reward"]),
            "zero_var_frac": float(stats["zero_var_frac"]),
            "n_unlabeled": float(stats.get("n_unlabeled", 0)),
            "grad_norm": grad_norm,
        }
        history.append(entry)
        print(
            f"[cpu-smoke] step={step}/{n_steps} vocab={cfg.vocab_size} "
            f"aniso={cfg.aniso_patch_merger} dr_grpo={grpo_cfg.dr_grpo} "
            f"unlab={int(stats.get('n_unlabeled', 0))} "
            f"loss={entry['loss']:.4f} pg={entry['pg_loss']:.4f} kl={entry['kl_loss']:.4f} "
            f"rew={entry['mean_reward']:.4f} zvar={entry['zero_var_frac']:.2f} "
            f"eos={stats.get('eos_rate', 0.0):.2f} grad_norm={grad_norm:.4f}"
        )

    return {
        "vocab_size": int(cfg.vocab_size),
        "steps": n_steps,
        "use_unlabeled_smoke": bool(use_unlabeled_smoke),
        "history": history,
    }


def train_grpo_rlvr(args: argparse.Namespace) -> None:
    """Run full NorthStar Verifier v2 + Dr. GRPO post-training over ``--manifest``."""
    no_cudnn = bool(getattr(args, "no_cudnn", False)) or (sys.platform == "win32")
    if no_cudnn:
        torch.backends.cudnn.enabled = False

    if bool(args.cpu_smoke):
        run_cpu_smoke(args)
        return

    if not args.manifest:
        raise ValueError("--manifest is required unless --cpu-smoke is set.")
    if (
        getattr(args, "music_lm_ckpt", None)
        or float(getattr(args, "music_lm_weight", 0.0)) > 0.0
        or float(getattr(args, "music_lm_prm_weight", 0.0)) > 0.0
    ):
        raise NotImplementedError(
            "--music-lm-ckpt / --music-lm-weight / --music-lm-prm-weight (EXP-RM-01) is not yet wired into train_grpo_rlvr."
        )

    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and hasattr(train_uni_v2, "_configure_cuda_sdp_backends"):
        train_uni_v2._configure_cuda_sdp_backends(device, no_cudnn=no_cudnn)
    amp_dtype = torch.bfloat16 if (bool(args.bf16) and device.type == "cuda") else None

    validate_resume_kl_anchor(
        getattr(args, "resume_from", None),
        getattr(args, "init_from", None),
        getattr(args, "ref_ckpt", None),
        allow_resume_as_ref=bool(getattr(args, "allow_resume_as_ref", False)),
    )

    cfg = build_config_from_args(args)
    model = UniOMRv2Net(cfg).to(device)
    start_step = 0
    resume_opt_state: Optional[Dict[str, Any]] = None
    resume_rng_state: Optional[Dict[str, Any]] = None
    if getattr(args, "resume_from", None):
        resume_path = Path(args.resume_from)
        if not resume_path.is_file():
            raise FileNotFoundError(f"--resume-from checkpoint not found: {resume_path}")
        resume_ckpt = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if not isinstance(resume_ckpt, dict):
            raise ValueError(f"--resume-from checkpoint must be a dict: {resume_path}")
        sd = resume_ckpt.get("model", resume_ckpt.get("state_dict", resume_ckpt))
        model.load_state_dict(sd, strict=True)
        start_step = int(resume_ckpt.get("step", 0))
        resume_opt_state = resume_ckpt.get("optimizer")
        resume_rng_state = resume_ckpt.get("rng_state")
        del resume_ckpt, sd
        print(f"[resume] loaded GRPO checkpoint {resume_path} (start_step={start_step})")
    elif args.init_from:
        load_info = train_uni_v2.load_v2_checkpoint(model, Path(args.init_from), encoder_only=False)
        print(f"[init] loaded policy checkpoint {args.init_from}: {load_info}")

    ref_dtype = torch.bfloat16 if (amp_dtype == torch.bfloat16 and device.type == "cuda") else None
    if args.ref_ckpt:
        ref_model = load_frozen_reference_from_ckpt(
            cfg, Path(args.ref_ckpt), device=device, dtype=ref_dtype
        )
    elif getattr(args, "resume_from", None) and args.init_from:
        ref_model = load_frozen_reference_from_ckpt(
            cfg, Path(args.init_from), device=device, dtype=ref_dtype
        )
    else:
        ref_model = make_frozen_reference(model, dtype=ref_dtype)

    rows = train_uni_v2.load_fullpage_manifest_rows(
        Path(args.manifest),
        require_bekern_full_gt=bool(cfg.bekern_full),
        fail_fast=bool(cfg.bekern_full),
    )
    if not rows:
        raise RuntimeError(f"No valid rows found in manifest: {args.manifest}")
    if hasattr(train_uni_v2, "_check_startup_eval_leakage"):
        train_uni_v2._check_startup_eval_leakage(rows)

    unlabeled_frac = float(getattr(args, "unlabeled_frac", 0.0))
    if not (0.0 <= unlabeled_frac <= 1.0):
        raise ValueError(f"--unlabeled-frac must be in [0.0, 1.0], got {unlabeled_frac}")
    unlabeled_manifest_arg = getattr(args, "unlabeled_hw_manifest", None)
    unlabeled_rows: List[UnlabeledHWRow] = []
    if unlabeled_frac > 0.0:
        if not unlabeled_manifest_arg:
            raise ValueError("--unlabeled-frac > 0 requires --unlabeled-hw-manifest.")
        unlabeled_rows = load_unlabeled_hw_manifest_rows(Path(unlabeled_manifest_arg))
        if not unlabeled_rows:
            raise RuntimeError(
                f"No valid unlabeled real-HW rows found in --unlabeled-hw-manifest: {unlabeled_manifest_arg}"
            )
        if hasattr(train_uni_v2, "_check_startup_eval_leakage"):
            train_uni_v2._check_startup_eval_leakage([(r.image_path,) for r in unlabeled_rows])
    elif unlabeled_manifest_arg:
        print(
            f"[unlabeled] note: --unlabeled-hw-manifest={unlabeled_manifest_arg} provided with "
            f"--unlabeled-frac=0.0 (disabled; pass e.g. --unlabeled-frac 0.30 to enable)."
        )

    use_curriculum = bool(getattr(args, "hw_curriculum", True))
    sampler: Optional[CurriculumSampler] = CurriculumSampler(rows) if use_curriculum else None
    photo_aug_prob = float(getattr(args, "photo_aug_prob", 0.50))

    print(
        f"[data] loaded {len(rows)} manifest rows from {args.manifest} "
        f"(vocab={cfg.vocab_size}, aniso={cfg.aniso_patch_merger}, "
        f"max_mem={cfg.max_mem_tokens}, max_len={args.max_len}, "
        f"dr_grpo={getattr(args, 'dr_grpo', True)}, kl_beta={args.kl_beta}, G={args.group_size})"
    )
    if unlabeled_rows:
        print(
            f"[unlabeled] enabled: {len(unlabeled_rows)} real-HW pages from {unlabeled_manifest_arg} "
            f"(unlabeled_frac={unlabeled_frac:.2f}, sys_count_head={getattr(ref_model, 'sys_count_head', None) is not None})"
        )
    if sampler is not None:
        print(f"[curriculum] enabled (--hw-curriculum): {sampler.summary}, photo_aug_prob={photo_aug_prob:.2f}")

    adamw_kwargs: Dict[str, Any] = dict(
        lr=float(args.lr),
    )
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    param_groups = build_adamw_param_groups(model, float(args.weight_decay))
    optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    if resume_opt_state is not None:
        try:
            optimizer.load_state_dict(resume_opt_state)
            print(f"[resume] restored AdamW optimizer state from step {start_step}")
        except ValueError as exc:
            print(f"[resume][warn] could not restore legacy optimizer state ({exc}); starting fresh AdamW moments")
        del resume_opt_state

    raw_strat = getattr(args, "stratified_temps", None)
    parsed_strat: Optional[Tuple[float, ...]] = None
    if raw_strat:
        parsed_strat = tuple(float(x.strip()) for x in str(raw_strat).split(",") if x.strip())
    raw_loss_norm = str(getattr(args, "loss_norm", "auto") or "auto").lower()
    if bool(getattr(args, "kl_token_mean", False)) and raw_loss_norm == "auto":
        raw_loss_norm = "token"

    grpo_cfg = GRPOTrainerConfig(
        group_size=int(args.group_size),
        max_len=int(args.max_len),
        temperature=float(args.temperature),
        temp_spread=float(getattr(args, "temp_spread", 0.0)),
        stratified_temps=parsed_strat,
        top_p=float(args.top_p),
        clip_eps=float(args.clip_eps),
        clip_low=getattr(args, "clip_low", None),
        clip_high=getattr(args, "clip_high", None),
        ppo_epochs=max(1, int(getattr(args, "ppo_epochs", 1))),
        kl_beta=float(args.kl_beta),
        dr_grpo=bool(getattr(args, "dr_grpo", True)),
        loss_norm=raw_loss_norm,
        zero_var_skip=bool(getattr(args, "zero_var_skip", True)),
        zero_var_retries=max(0, int(getattr(args, "zero_var_retries", 0))),
        zero_var_temp_step=float(getattr(args, "zero_var_temp_step", 0.30)),
        use_grammar=not bool(args.no_grammar),
        strict_grammar=bool(args.strict_grammar),
        enable_v23_struct_rewards=bool(getattr(args, "enable_v23_struct_rewards", True)),
        verifier_version=str(getattr(args, "verifier_version", "v23")),
        dense_prm=bool(getattr(args, "dense_prm", False)),
        dense_prm_alpha=float(getattr(args, "dense_prm_alpha", 0.35)),
        unlabeled_multiview=bool(getattr(args, "unlabeled_multiview", False)),
        unlabeled_compile_gate=bool(getattr(args, "unlabeled_compile_gate", False)),
        mvsc_strong_rot_deg=float(getattr(args, "mvsc_strong_rot_deg", 1.5)),
        mvsc_cross_tier_weight=float(getattr(args, "mvsc_cross_tier_weight", 1.5)),
        mvsc_compile_edge_mult=float(getattr(args, "mvsc_compile_edge_mult", 4.0)),
        mvsc_min_notes_per_sys=int(getattr(args, "mvsc_min_notes_per_sys", 12)),
        mvsc_max_rest_ratio=float(getattr(args, "mvsc_max_rest_ratio", 0.35)),
        mvsc_min_unique_tuples=int(getattr(args, "mvsc_min_unique_tuples", 6)),
        mvsc_zoomed_anchor=bool(getattr(args, "mvsc_zoomed_anchor", False)),
        mvsc_zoom_scale=float(getattr(args, "mvsc_zoom_scale", 2.0)),
        mvsc_anchor_weight=float(getattr(args, "mvsc_anchor_weight", 2.5)),
        expr_preserve_weight=float(getattr(args, "expr_preserve_weight", 0.0)),
        extra_struct_weight=float(getattr(args, "extra_struct_weight", 0.0)),
        music_lm_ckpt=getattr(args, "music_lm_ckpt", None),
        music_lm_weight=float(getattr(args, "music_lm_weight", 0.0)),
        music_lm_prm_weight=float(getattr(args, "music_lm_prm_weight", 0.0)),
        music_lm_tau_floor=float(getattr(args, "music_lm_tau_floor", 4.5)),
    )
    if grpo_cfg.dense_prm:
        print(
            f"[dense-prm] enabled (alpha={grpo_cfg.dense_prm_alpha:.2f}, nc_bypass_alpha=0.00, 0 extra fwd passes)"
        )
    if grpo_cfg.unlabeled_multiview:
        print(
            f"[mvsc] enabled (compile_gate={grpo_cfg.unlabeled_compile_gate}, "
            f"rot=+/-{grpo_cfg.mvsc_strong_rot_deg:.1f}deg, cross_w={grpo_cfg.mvsc_cross_tier_weight:.2f}, "
            f"comp_mult={grpo_cfg.mvsc_compile_edge_mult:.1f}x, floor: >={grpo_cfg.mvsc_min_notes_per_sys} notes/sys)"
        )
    if grpo_cfg.ppo_epochs <= 1 and grpo_cfg.clip_eps > 0.0:
        print(
            f"[grpo] note: ppo_epochs={grpo_cfg.ppo_epochs} (1-epoch on-policy GRPO); "
            f"clip_eps={grpo_cfg.clip_eps} is disabled as a no-op — "
            f"KL anchor (kl_beta={grpo_cfg.kl_beta}) provides trust-region regularization."
        )
    else:
        eff_cl = grpo_cfg.clip_eps if grpo_cfg.clip_low is None else grpo_cfg.clip_low
        eff_ch = grpo_cfg.clip_eps if grpo_cfg.clip_high is None else grpo_cfg.clip_high
        print(
            f"[dapo] ppo_epochs={grpo_cfg.ppo_epochs} clip=[{eff_cl:.2f}, {eff_ch:.2f}] "
            f"loss_norm={grpo_cfg.loss_norm} temp_spread={grpo_cfg.temp_spread:.2f} "
            f"zv_retries={grpo_cfg.zero_var_retries}"
        )

    ema_decay = float(getattr(args, "ema_decay", 0.0))
    policy_ema: Optional[PolicyEMA] = PolicyEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
    if policy_ema is not None:
        if getattr(args, "resume_from", None):
            restored_ema = policy_ema.try_load_from_resume(args.resume_from, expected_step=start_step)
            if restored_ema is not None:
                print(f"[ema] restored PolicyEMA shadow weights from {restored_ema} (updates={policy_ema.num_updates})")
            else:
                print(f"[ema][warn] no sibling *_ema.pt found next to {args.resume_from}; initializing fresh PolicyEMA")
        print(f"[ema] PolicyEMA enabled (decay={ema_decay:.4f})")

    warmup_steps = max(0, int(getattr(args, "warmup_steps", 0)))
    min_lr_ratio = float(getattr(args, "min_lr_ratio", 1.0))
    save_every_minutes = float(getattr(args, "save_every_minutes", 0.0))

    out_dir = Path(args.out_dir)
    if start_step >= int(args.max_steps):
        print(f"[resume] start_step={start_step} >= max_steps={args.max_steps}; nothing to do.")
        return
    if resume_rng_state is not None:
        _restore_rng_state(resume_rng_state)
        del resume_rng_state
    rng = random.Random(int(args.seed) + start_step)
    grad_accum = max(1, int(args.grad_accum))
    batch_size = max(1, int(args.batch_size))

    model.train()
    t0 = time.perf_counter()
    last_time_save = t0
    nonfinite_grad_skips = 0
    empty_cache_threshold_bytes = (
        train_uni_v2._compute_empty_cache_threshold_bytes(device)
        if hasattr(train_uni_v2, "_compute_empty_cache_threshold_bytes")
        else 0
    )
    last_empty_cache_step = start_step - 15
    for step in range(start_step + 1, int(args.max_steps) + 1):
        cur_lr = compute_cosine_lr(
            step,
            int(args.max_steps),
            float(args.lr),
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss_unscaled = 0.0
        accum_pg = 0.0
        accum_kl = 0.0
        accum_clip_frac = 0.0
        accum_zero_var = 0.0
        accum_rew = 0.0
        accum_eos = 0.0
        accum_lcs = 0.0
        accum_barf1 = 0.0
        accum_sys = 0.0
        accum_meter = 0.0
        accum_expr = 0.0
        n_active_micro = 0
        ppo_caches: List[Dict[str, Any]] = []
        need_ppo_cache = int(grpo_cfg.ppo_epochs) > 1

        accum_unlabeled = 0
        for _ in range(grad_accum):
            batch_items = sample_mixed_batch_items(
                batch_size,
                rows,
                rng,
                sampler=sampler,
                unlabeled_rows=unlabeled_rows if unlabeled_rows else None,
                unlabeled_frac=unlabeled_frac,
            )

            img_tensors: List[torch.Tensor] = []
            ref_toks_batch: List[Optional[List[str]]] = []
            row_lmasks: List[Optional[int]] = []
            is_unlabeled_batch: List[bool] = []
            expected_sys_counts: List[Optional[float]] = []
            expected_staves_batch: List[Optional[int]] = []

            for item in batch_items:
                im_t = load_page_tensor(
                    item["image_path"],
                    max_width=int(args.max_width),
                    max_height=int(args.max_height),
                )
                if (
                    use_curriculum
                    and item["bucket"] == "hw"
                    and photo_aug_prob > 0.0
                    and not (grpo_cfg.unlabeled_multiview and item["is_unlabeled"])
                    and rng.random() < photo_aug_prob
                ):
                    im_t = apply_online_photo_aug(im_t, rng)
                img_tensors.append(im_t)
                if item["is_unlabeled"]:
                    ref_toks_batch.append(None)
                    row_lmasks.append(None)
                    is_unlabeled_batch.append(True)
                    expected_sys_counts.append(item["expected_sys_count"])
                    expected_staves_batch.append(item.get("expected_staves"))
                else:
                    ref_toks_batch.append(load_ref_tokens_from_files(item["bekern_paths"]))
                    row_lmasks.append(item["layer_mask"])
                    is_unlabeled_batch.append(False)
                    expected_sys_counts.append(None)
                    expected_staves_batch.append(None)

            images = pad_image_batch(img_tensors).to(device, non_blocking=True)

            loss, stats = grpo_rlvr_step(
                model,
                ref_model,
                images,
                ref_toks_batch,
                cfg=grpo_cfg,
                amp_dtype=amp_dtype,
                layer_masks=row_lmasks,
                is_bekern_full=bool(cfg.bekern_full),
                is_unlabeled_batch=is_unlabeled_batch if any(is_unlabeled_batch) else None,
                expected_sys_counts=expected_sys_counts if any(is_unlabeled_batch) else None,
                expected_staves_batch=expected_staves_batch if any(s is not None for s in expected_staves_batch) else None,
                return_cache=need_ppo_cache,
            )
            if not stats.get("skipped_zero_var", False):
                scaled_loss = loss / float(grad_accum)
                if torch.isfinite(scaled_loss):
                    scaled_loss.backward()
                    accum_loss_unscaled += float(loss.detach().item())
                    accum_pg += float(stats.get("pg_loss", 0.0))
                    accum_kl += float(stats.get("kl_loss", 0.0))
                    accum_clip_frac += float(stats.get("clip_frac", 0.0))
                    n_active_micro += 1
                    if need_ppo_cache and "_ppo_cache" in stats:
                        ppo_caches.append(stats["_ppo_cache"])
            accum_zero_var += float(stats.get("zero_var_frac", 0.0))
            accum_unlabeled += int(stats.get("n_unlabeled", 0))
            accum_rew += float(stats.get("mean_reward", 0.0))
            accum_eos += float(stats.get("eos_rate", 0.0))
            accum_lcs += float(stats.get("mean_tok_lcs", 0.0))
            accum_barf1 += float(stats.get("mean_bar_note_f1", 0.0))
            accum_sys += float(stats.get("mean_sys_completeness", 0.0))
            accum_meter += float(stats.get("mean_r_meter", 0.0))
            accum_expr += float(stats.get("mean_expr_l3_f1", 0.0))

        if n_active_micro > 0:
            # Rescale by grad_accum / n_active_micro so zero-var skipped micro-steps
            # never dilute pg_loss or kl_loss gradient magnitude.
            if n_active_micro < grad_accum:
                rescale_accumulated_grads(model, float(grad_accum) / float(n_active_micro))
            stepped_any = False
            ok_step, grad_norm = safe_optimizer_step(model, optimizer, float(args.grad_clip))
            if ok_step:
                stepped_any = True
            else:
                nonfinite_grad_skips += 1
                print(
                    f"[grpo][warn] step={step} ppo_epoch=0 non-finite grad_norm={grad_norm}; "
                    f"skipped optimizer.step() (total_skips={nonfinite_grad_skips})"
                )
            mean_loss = accum_loss_unscaled / float(n_active_micro)
            mean_pg = accum_pg / float(n_active_micro)
            mean_kl = accum_kl / float(n_active_micro)
            mean_clip = accum_clip_frac / float(n_active_micro)

            # Additional PPO epochs (ppo_epochs >= 2) over cached rollout old_lp & ref_lp
            for _ppo_ep in range(1, int(grpo_cfg.ppo_epochs)):
                if not ppo_caches:
                    break
                optimizer.zero_grad(set_to_none=True)
                ep_clip = 0.0
                ep_valid = 0
                for cache in ppo_caches:
                    ep_loss, ep_stats = compute_ppo_epoch_loss(
                        model, cache, grpo_cfg, amp_dtype=amp_dtype
                    )
                    scaled_ep = ep_loss / float(len(ppo_caches))
                    if torch.isfinite(scaled_ep):
                        scaled_ep.backward()
                        ep_clip += float(ep_stats.get("clip_frac", 0.0))
                        ep_valid += 1
                if ep_valid > 0:
                    if ep_valid < len(ppo_caches):
                        rescale_accumulated_grads(model, float(len(ppo_caches)) / float(ep_valid))
                    ok_ep, grad_norm = safe_optimizer_step(model, optimizer, float(args.grad_clip))
                    if ok_ep:
                        stepped_any = True
                        mean_clip = ep_clip / float(ep_valid)
                    else:
                        nonfinite_grad_skips += 1
                        print(
                            f"[grpo][warn] step={step} ppo_epoch={_ppo_ep} non-finite grad_norm={grad_norm}; "
                            f"skipped optimizer.step() (total_skips={nonfinite_grad_skips})"
                        )

            ppo_caches.clear()
            if policy_ema is not None and stepped_any:
                policy_ema.update(model)
        else:
            ppo_caches.clear()
            grad_norm = 0.0
            mean_loss = 0.0
            mean_pg = 0.0
            mean_kl = 0.0
            mean_clip = 0.0

        if step == start_step + 1 or (step % max(1, int(args.log_every)) == 0) or step == int(args.max_steps):
            elapsed = time.perf_counter() - t0
            ga_f = float(grad_accum)
            mean_zvar = accum_zero_var / ga_f
            unlab_str = (
                f" unlab={accum_unlabeled}/{grad_accum * batch_size}"
                if unlabeled_rows
                else ""
            )
            clip_str = f" clip={mean_clip:.3f}" if int(grpo_cfg.ppo_epochs) > 1 else ""
            lr_str = f" lr={cur_lr:.2e}" if (warmup_steps > 0 or min_lr_ratio < 1.0) else ""
            print(
                f"[grpo] step={step}/{args.max_steps} loss={mean_loss:.4f} "
                f"pg={mean_pg:.4f} kl={mean_kl:.4f}{clip_str}{lr_str} "
                f"rew={accum_rew / ga_f:.4f}{unlab_str} "
                f"zvar={mean_zvar:.2f} eos={accum_eos / ga_f:.2f} "
                f"lcs={accum_lcs / ga_f:.3f} "
                f"barF1={accum_barf1 / ga_f:.3f} "
                f"sys={accum_sys / ga_f:.3f} "
                f"meter={accum_meter / ga_f:.3f} "
                f"expr={accum_expr / ga_f:.3f} "
                f"grad={grad_norm:.3f} elapsed={elapsed:.1f}s"
            )

        now_t = time.perf_counter()
        if int(args.save_every) > 0 and (step % int(args.save_every) == 0 or step == int(args.max_steps)):
            ckpt_p = save_grpo_checkpoint(out_dir, model, optimizer, step, args, ema=policy_ema, write_milestone=True)
            last_time_save = now_t
            print(f"[ckpt] saved {ckpt_p}" + (" (+ema)" if policy_ema is not None else ""))
        elif save_every_minutes > 0.0 and (now_t - last_time_save) >= (save_every_minutes * 60.0):
            ckpt_p = save_grpo_checkpoint(out_dir, model, optimizer, step, args, ema=policy_ema, write_milestone=False)
            last_time_save = now_t
            print(f"[ckpt-rolling] updated {ckpt_p} at step={step}" + (" (+ema)" if policy_ema is not None else ""))

        if (
            device.type == "cuda"
            and empty_cache_threshold_bytes > 0
            and (step - last_empty_cache_step) >= 15
            and torch.cuda.memory_reserved(device) > empty_cache_threshold_bytes
        ):
            torch.cuda.empty_cache()
            last_empty_cache_step = step


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="NorthStar Verifier v2 + Dr. GRPO Post-Trainer for UniOMR v2 (265 & 746 vocab)."
    )
    ap.add_argument("--init-from", type=str, default=None, help="Warm-start UniOMRv2Net checkpoint path.")
    ap.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume GRPO training from a saved checkpoint (restores model, optimizer, EMA, and step counter).",
    )
    ap.add_argument(
        "--allow-resume-as-ref",
        action="store_true",
        help="Explicitly allow --resume-from without --init-from/--ref-ckpt (re-anchors KL ref_model to resumed policy).",
    )
    ap.add_argument("--ref-ckpt", type=str, default=None, help="Optional separate frozen EMA reference checkpoint.")
    ap.add_argument("--manifest", type=str, default=None, help="Full-page JSONL manifest path.")
    ap.add_argument(
        "--unlabeled-hw-manifest",
        type=str,
        default=None,
        help="Optional JSONL manifest (or image dir) of unlabeled real-HW pages for structural GRPO.",
    )
    ap.add_argument(
        "--unlabeled-frac",
        type=float,
        default=0.0,
        help="Fraction of GRPO prompts sampled from --unlabeled-hw-manifest (default: 0.0; recommended: 0.30).",
    )
    ap.add_argument(
        "--unlabeled-multiview",
        action="store_true",
        help="Enable EXP-L6-MVSC 4-view (2 weak + 2 strong photo/rot) symbolic self-consistency on unlabeled pages.",
    )
    ap.add_argument(
        "--unlabeled-compile-gate",
        action="store_true",
        help="Enable Rust assembly-serialize compile_ok 4x edge weighting inside EXP-L6-MVSC.",
    )
    ap.add_argument("--mvsc-strong-rot-deg", type=float, default=1.5, help="Strong photo view ±rotation deg (default: 1.5).")
    ap.add_argument("--mvsc-cross-tier-weight", type=float, default=1.5, help="Cross-tier (weak<->strong) consensus edge weight (default: 1.5).")
    ap.add_argument("--mvsc-compile-edge-mult", type=float, default=4.0, help="Compile-verified edge multiplier (default: 4.0).")
    ap.add_argument("--mvsc-min-notes-per-sys", type=int, default=12, help="MVSC anti-collapse min notes/system (default: 12).")
    ap.add_argument("--mvsc-max-rest-ratio", type=float, default=0.35, help="MVSC anti-collapse max rest ratio (default: 0.35).")
    ap.add_argument("--mvsc-min-unique-tuples", type=int, default=6, help="MVSC anti-collapse min unique pitch/dur tuples (default: 6).")
    ap.add_argument(
        "--mvsc-zoomed-anchor",
        "--mvsc-zoom-anchor",
        dest="mvsc_zoomed_anchor",
        action="store_true",
        help="EXP-V3-07: make MVSC View 0 a high-res ink-cropped zoomed anchor with asymmetric edge weighting.",
    )
    ap.add_argument("--mvsc-zoom-scale", type=float, default=2.0, help="EXP-V3-07 zoomed anchor upscale factor (default: 2.0).")
    ap.add_argument("--mvsc-anchor-weight", type=float, default=2.5, help="EXP-V3-07 asymmetric edge weight toward verified View 0 anchor (default: 2.5).")
    ap.add_argument("--out-dir", type=str, default="out/grpo_rlvr", help="Output directory for checkpoints.")
    ap.add_argument(
        "--preset",
        type=str,
        default="iter15_pro200m",
        help="UniOMRv2Net preset (iter15_pro200m, iter16_pro200m, small_45m, edge85m, pro200m, tiny).",
    )
    ap.add_argument("--bekern-full", action="store_true", help="Enable 746-vocab bekern-full mode.")
    ap.add_argument("--aniso-patch-merger", action="store_true", help="Enable anisotropic 1x2 patch merger.")
    ap.add_argument("--max-mem-tokens", type=int, default=6144, help="Max visual encoder memory tokens (default: 6144).")
    ap.add_argument("--group-size", type=int, default=4, help="GRPO rollout group size G (default: 4).")
    ap.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature (default: 0.7).")
    ap.add_argument(
        "--temp-spread",
        type=float,
        default=0.0,
        help="Stratified temperature spread across group G (0.0=uniform; e.g. 0.30 with T=0.85 -> [0.70..1.00]).",
    )
    ap.add_argument(
        "--stratified-temps",
        type=str,
        default=None,
        help="Optional explicit comma-separated rollout temperatures (e.g. '0.70,0.80,0.90,1.00').",
    )
    ap.add_argument("--top-p", type=float, default=0.95, help="Rollout nucleus top-p (default: 0.95).")
    ap.add_argument(
        "--clip-eps",
        type=float,
        default=0.2,
        help="Clipped PPO/GRPO surrogate epsilon (active only when --ppo-epochs > 1; default: 0.2).",
    )
    ap.add_argument(
        "--clip-low",
        "--clip-eps-low",
        dest="clip_low",
        type=float,
        default=None,
        help="DAPO asymmetric lower PPO clip bound (defaults to --clip-eps when unset).",
    )
    ap.add_argument(
        "--clip-high",
        "--clip-eps-high",
        dest="clip_high",
        type=float,
        default=None,
        help="DAPO asymmetric upper PPO clip bound (e.g. 0.28 for Clip-Higher; defaults to --clip-eps).",
    )
    ap.add_argument(
        "--ppo-epochs",
        type=int,
        default=1,
        help="PPO policy update epochs per rollout batch (default: 1; >=2 runs true multi-epoch updates over cached old_lp).",
    )
    ap.add_argument(
        "--loss-norm",
        type=str,
        choices=["auto", "dr_grpo", "token"],
        default="auto",
        help="Loss denominator mode: 'auto' (legacy dr_grpo/token), 'dr_grpo', or 'token' (DAPO token-mean fixing ~5x KL dilution).",
    )
    ap.add_argument(
        "--kl-token-mean",
        action="store_true",
        help="Alias for --loss-norm token (matches pg_loss and kl_loss token-mean normalization).",
    )
    ap.add_argument(
        "--zero-var-retries",
        type=int,
        default=0,
        help="Max retries at elevated temperature when a non-NC group hits zero reward variance (NC bypassed; default: 0).",
    )
    ap.add_argument(
        "--zero-var-temp-step",
        type=float,
        default=0.30,
        help="Temperature increment per zero-variance retry (default: 0.30).",
    )
    ap.add_argument(
        "--warmup-steps",
        type=int,
        default=0,
        help="Linear LR warmup steps before cosine decay (0=flat LR when min-lr-ratio=1.0).",
    )
    ap.add_argument(
        "--min-lr-ratio",
        type=float,
        default=1.0,
        help="Minimum cosine LR ratio vs --lr (1.0=legacy flat LR; e.g. 0.10 decays lr -> 0.1*lr).",
    )
    ap.add_argument(
        "--ema-decay",
        "--policy-ema-decay",
        dest="ema_decay",
        type=float,
        default=0.0,
        help="Policy EMA decay (0.0=disabled; e.g. 0.995 saves both RAW and *_ema.pt checkpoints).",
    )
    ap.add_argument(
        "--save-every-minutes",
        type=float,
        default=0.0,
        help="Optional rolling latest.pt / latest_ema.pt save interval in minutes (0.0=disabled).",
    )
    ap.add_argument("--kl-beta", type=float, default=0.04, help="Frozen EMA reference KL penalty weight (default: 0.04).")
    ap.add_argument(
        "--max-len",
        "--max-gen-len",
        dest="max_len",
        type=int,
        default=1536,
        help="Max rollout tokens per page (default: 1536).",
    )
    ap.add_argument(
        "--dr-grpo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Dr. GRPO fixed-length (max_gen_len) normalization & mean-centered advantages (default: True).",
    )
    ap.add_argument(
        "--zero-var-skip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip zero-variance rollout groups cleanly without wasted backward updates (default: True).",
    )
    ap.add_argument(
        "--enable-v23-struct-rewards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable EXP-L3 LearnS31-03 + LearnNS-03 structural/staff-consistency & strict NC rewards (default: True).",
    )
    ap.add_argument(
        "--verifier-version",
        type=str,
        choices=["v23", "v24_clean"],
        default="v23",
        help="Labeled RLVR verifier version: 'v23' (NorthStar Verifier v2+v23, default) or 'v24_clean' (3-term smooth multiplicative verifier).",
    )
    ap.add_argument(
        "--dense-prm",
        action="store_true",
        help="Enable EXP-L6-DensePRM bar/system-level token-span process-reward credit assignment (0 extra fwd passes; NC bypassed).",
    )
    ap.add_argument(
        "--dense-prm-alpha",
        type=float,
        default=0.35,
        help="DensePRM span-advantage blend weight alpha in A_total=(1-alpha)*A_global + alpha*A_span (default: 0.35; forced 0.0 on NC).",
    )
    ap.add_argument(
        "--expr-preserve-weight",
        type=float,
        default=0.0,
        help="Learn25 anti-erasure weight penalizing dropping Layer-3 expressive/text density below ref (default: 0.0; strictly 0.0 on NC).",
    )
    ap.add_argument(
        "--extra-struct-weight",
        type=float,
        default=0.0,
        help="Weight for the 3 era-invariant structural guards penalty on non-NC rollouts (default: 0.0; strictly 0.0 on NC).",
    )
    ap.add_argument(
        "--music-lm-ckpt",
        type=str,
        default=None,
        help="EXP-RM-01 opt-in SymbolicMusicLM checkpoint path (default: None = disabled).",
    )
    ap.add_argument(
        "--music-lm-weight",
        type=float,
        default=0.0,
        help="EXP-RM-01 one-sided sequence plausibility penalty weight (default: 0.0; strictly 0.0 on NC).",
    )
    ap.add_argument(
        "--music-lm-prm-weight",
        type=float,
        default=0.0,
        help="EXP-RM-01 per-measure DensePRM plausibility penalty weight (default: 0.0; strictly 0.0 on NC).",
    )
    ap.add_argument(
        "--music-lm-tau-floor",
        type=float,
        default=4.5,
        help="EXP-RM-01 calibrated 20c_21c s_p95 floor tau_floor (default: 4.5).",
    )
    ap.add_argument(
        "--hw-curriculum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stratified Hard-HW/T4 curriculum sampler (70%% HW w/ T4 boost + photo aug, 20%% hard printed, 10%% NC; default: True).",
    )
    ap.add_argument(
        "--photo-aug-prob",
        type=float,
        default=0.50,
        help="Online photo augmentation probability on HW rows when --hw-curriculum is enabled (default: 0.50).",
    )
    ap.add_argument("--no-grammar", action="store_true", help="Disable FSA grammar constraints during rollouts.")
    ap.add_argument("--strict-grammar", action="store_true", help="Enable strict FSA mode during rollouts.")
    ap.add_argument("--lr", type=float, default=1e-5, help="AdamW learning rate (default: 1e-5).")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01).")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient norm clip (default: 1.0).")
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (default: 1).")
    ap.add_argument("--batch-size", type=int, default=1, help="Pages per GRPO micro-step (default: 1).")
    ap.add_argument("--max-width", type=int, default=1024, help="Max input image width (default: 1024).")
    ap.add_argument("--max-height", type=int, default=1536, help="Max input image height (default: 1536).")
    ap.add_argument("--no-cudnn", action="store_true", help="Disable cuDNN (mandatory on Windows cuDNN 9.10).")
    ap.add_argument("--bf16", action="store_true", help="Enable CUDA bfloat16 autocast.")
    ap.add_argument("--grad-checkpoint", action="store_true", help="Enable gradient checkpointing to fit L4/A100 VRAM.")
    ap.add_argument("--max-steps", type=int, default=2000, help="Total GRPO optimizer steps (default: 2000).")
    ap.add_argument("--save-every", type=int, default=250, help="Checkpoint save interval in steps (default: 250).")
    ap.add_argument("--log-every", type=int, default=10, help="Console log interval in steps (default: 10).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    ap.add_argument("--cpu-smoke", action="store_true", help="Run tiny synthetic 1-2 step CPU smoke test.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    train_grpo_rlvr(args)
    return 0


__all__ = [
    "W_TOK_LCS",
    "W_BAR_NOTE_F1",
    "W_SYS_COMPLETENESS",
    "W_METER",
    "W_TOK_LCS_FULL",
    "W_BAR_NOTE_F1_FULL",
    "W_EXPR_L3",
    "W_REST_BAR_EXCESS",
    "RBE_SATURATION",
    "W_STAFF_DROP",
    "W_DROPPED_SYS",
    "W_NO_EOS",
    "W_LOOP",
    "W_SCHEMA_STAFF_DEF",
    "W_HEADER_BODY_STAFF",
    "W_VOICE_OVERFLOW_COLLAPSE",
    "GRPOTrainerConfig",
    "UnlabeledHWRow",
    "compute_v23_structural_penalties",
    "compute_omr_sequence_reward",
    "compute_unlabeled_omr_sequence_reward",
    "estimate_visual_system_count",
    "load_unlabeled_hw_manifest_rows",
    "sample_mixed_batch_items",
    "compute_advantages",
    "compute_grpo_loss",
    "rescale_accumulated_grads",
    "classify_curriculum_row",
    "compute_hw_curriculum_weights",
    "CurriculumSampler",
    "apply_online_photo_aug",
    "sample_v2_rollouts",
    "compute_v2_sequence_logprobs",
    "make_frozen_reference",
    "grpo_rlvr_step",
    "build_config_from_args",
    "run_cpu_smoke",
    "train_grpo_rlvr",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
