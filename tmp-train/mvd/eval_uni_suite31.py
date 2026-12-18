#!/usr/bin/env python3
"""Apples-to-apples Suite31+HW full-page evaluator for UniOMR.

Includes:
  - FSA grammar-constrained greedy decoding (``generate_constrained``)
    reusing ``grammar.PrefixState`` with clean ``<sys>`` state resets.
  - MTP-4 self-speculative decoding (``generate_mtp_spec``) using
    ``UniOMRNet.mtp_heads`` with exact token-for-token parity against
    standard greedy decoding (and optional grammar constraints).
  - Full ``suite31_hw_manifest.json`` (45 pieces: 31 printed + 14 HW)
    evaluation scoring BOTH Token F1/SER and real Note-Level F1/SER
    via ``assembly-serialize.exe`` + ``eval-harness.exe``.

Usage (from repo root):
    .\\.venv\\Scripts\\python.exe tmp-train/mvd/eval_uni_suite31.py \\
        --ckpt tmp-train/mvd-runs/uni-omr/uni_omr_best.pt \\
        --use-grammar --use-mtp-spec --device cuda \\
        --out tmp-train/mvd-runs/uni-omr/suite31_hw_eval.json
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
from dataclasses import asdict, fields
import difflib
import heapq
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
import bekern_full  # noqa: E402
import band_tiler  # noqa: E402
import decode_flags as _dflags  # noqa: E402
import data  # noqa: E402
import eval_sys_gate as esg  # noqa: E402
import grammar  # noqa: E402
import preprocess_archival  # noqa: E402
import bar_kv_rewind  # noqa: E402
import preprocess_dewarp  # noqa: E402
import staff_space_norm  # noqa: E402
import struct_mbr  # noqa: E402
import twopass_system_crop  # noqa: E402
import uni_omr  # noqa: E402
import uni_omr_v2  # noqa: E402


DEFAULT_MANIFEST = REPO_ROOT / "data-gen" / "score-corpus" / "suite31" / "suite31_hw_manifest.json"

# Known bad-GT D-B handwritten pieces (frozen at 0.08-0.10 across all runs due to
# mismatched/corrupted archival GT; excluded from first-class HW11_valid / All42_valid).
BAD_GT_DB3_PIECES: frozenset[str] = frozenset({
    "hw-hensel-morgengruss-d-b",
    "hw-mendelssohn-herbstlied-d-b",
    "hw-hensel-im-herbste-d-b",
})


# ---------------------------------------------------------------------------
# Helpers: Backward-Compat Vocab IDs, Grammar Masking, Truncation & KV Slicing
# ---------------------------------------------------------------------------

_VOCAB_SPEC_CACHE: Dict[
    int, Tuple[int, int, int, int, Dict[str, int], Dict[int, str]]
] = {}
_FAIL_OPEN_IDS_CACHE: Dict[int, List[int]] = {}


def _vocab_spec(
    vocab_size: int,
) -> Tuple[int, int, int, int, Dict[str, int], Dict[int, str]]:
    """Derive special IDs and token maps for any append-only UniOMR ``vocab_size``.

    Keeps legacy 182-vocab checkpoints (178 base + PAD/BOS/EOS/SYS) 100%
    evaluable alongside expanded vocabs (e.g. Option D1: 233 base + 4 = 237)
    and Iter 16 ``bekern-full`` (``FULL_VOCAB_SIZE`` with specials fixed at 261..264).
    """
    vsz = int(vocab_size)
    cached = _VOCAB_SPEC_CACHE.get(vsz)
    if cached is not None:
        return cached
    if bekern_full.is_bekern_full_vocab_size(vsz):
        spec = (
            bekern_full.PAD_ID,
            bekern_full.BOS_ID,
            bekern_full.EOS_ID,
            bekern_full.SYS_ID,
            {t: i for t, i in bekern_full.FULL_TOKEN_TO_ID.items() if i < vsz},
            {i: t for i, t in bekern_full.FULL_ID_TO_TOKEN.items() if i < vsz},
        )
        _VOCAB_SPEC_CACHE[vsz] = spec
        return spec
    n_base = vsz - 4
    if n_base < 0 or n_base > len(data.VOCAB):
        raise ValueError(
            f"Unsupported vocab_size={vocab_size} (expected 4..{len(data.VOCAB) + 4} or {sorted(bekern_full.COMPAT_FULL_VOCAB_SIZES)})"
        )
    pad_id = vsz - 4
    bos_id = vsz - 3
    eos_id = vsz - 2
    sys_id = vsz - 1
    base_vocab = data.VOCAB[:n_base]
    tok_to_id = {t: i for i, t in enumerate(base_vocab)}
    id_to_tok = {i: t for i, t in enumerate(base_vocab)}
    id_to_tok[pad_id] = "<pad>"
    id_to_tok[bos_id] = "<bos>"
    id_to_tok[eos_id] = "<eos>"
    id_to_tok[sys_id] = uni_omr.SYS_TOKEN
    spec = (pad_id, bos_id, eos_id, sys_id, tok_to_id, id_to_tok)
    _VOCAB_SPEC_CACHE[vsz] = spec
    return spec


def _is_bekern_full_vocab(vocab_size: Optional[int]) -> bool:
    return bekern_full.is_bekern_full_vocab_size(vocab_size)


def _make_grammar_state(
    vocab_size: int,
    strict: bool = False,
    vocab_map: Optional[Dict[str, int]] = None,
    enforce_declared_staff_cap: bool = False,
    allow_percussion_tab: bool = True,
) -> Any:
    """Instantiate ``BekernFullGrammarState`` for bekern-full (746/747) models, else ``PrefixState``."""
    if _is_bekern_full_vocab(vocab_size):
        return bekern_full.BekernFullGrammarState(
            strict=strict,
            vocab_size=int(vocab_size),
            enforce_declared_staff_cap=bool(enforce_declared_staff_cap),
            allow_percussion_tab=bool(allow_percussion_tab),
        )
    return grammar.PrefixState(
        strict=strict,
        vocab_map=vocab_map,
        enforce_declared_staff_cap=bool(enforce_declared_staff_cap),
    )


def decode_uni_compat(
    ids: Sequence[int],
    vocab_size: Optional[int] = None,
    skip_special: bool = True,
    text_spans: Optional[Sequence[Any]] = None,
) -> List[str]:
    """Decode UniOMR token IDs using ``vocab_size``'s special-ID layout."""
    vsz = int(vocab_size) if vocab_size is not None else uni_omr.VOCAB_SIZE
    if bekern_full.is_bekern_full_vocab_size(vsz):
        seq_str = bekern_full.decode_bekern_full_sequence(
            ids, text_spans=text_spans, skip_special=skip_special
        )
        return bekern_canon.strip_sys_lyr_text_tokens(seq_str.split()) if seq_str else []
    pad_id, bos_id, eos_id, _, _, id_to_tok = _vocab_spec(vsz)
    out: List[str] = []
    for idx in ids:
        i = int(idx)
        if skip_special and i in (pad_id, bos_id, eos_id):
            if i == eos_id:
                break
            continue
        tok = id_to_tok.get(i)
        if tok is not None:
            out.append(tok)
    return out


def trim_truncated_tokens(
    toks: Sequence[str],
    vocab_size: Optional[int] = None,
) -> List[str]:
    """Trim trailing incomplete note/chord/rest/voice tokens on max_len truncation.

    Walks ``toks`` with ``BekernFullGrammarState(strict=False)`` (for 746-vocab /
    ``<schema:*>`` / Layer 3 spans) or ``grammar.PrefixState(strict=False)``
    (resetting on ``<sys>``) and cuts back to the last complete bar or completed
    event boundary so ``bekern-decode`` does not crash on partial trailing tokens
    (e.g. ``quarter C`` -> ``missing step in measure 0``).
    """
    use_full = _is_bekern_full_vocab(vocab_size) or any(
        t in bekern_full.SCHEMA_TOKENS
        or t in bekern_full.TEXT_SPAN_OPEN_TOKENS
        or t == bekern_full.TEXT_SPAN_CLOSE_TOKEN
        or bekern_full._TUP_OPEN_PARAM_RE.match(t) is not None
        or bekern_full._MULTIREST_PARAM_RE.match(t) is not None
        or (
            t in bekern_full.FULL_TOKEN_TO_ID
            and t not in bekern_full._LEGACY_MUSIC_SET
            and t != uni_omr.SYS_TOKEN
        )
        for t in toks
    )
    _bf_vsz = int(vocab_size) if _is_bekern_full_vocab(vocab_size) else bekern_full.FULL_VOCAB_SIZE
    st: Any = (
        bekern_full.BekernFullGrammarState(strict=False, vocab_size=_bf_vsz)
        if use_full
        else grammar.PrefixState(strict=False)
    )
    last_complete = 0
    for i, tok in enumerate(toks):
        if tok == uni_omr.SYS_TOKEN:
            if use_full and st.in_text_span:
                break
            st.reset_system()
            continue
        if use_full and st.in_text_span:
            if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                try:
                    st.step(tok)
                except ValueError:
                    break
            else:
                # Free-text UTF-8 payload token inside <open> ... </text_span>:
                # never feed OOV words into BekernFullGrammarState.step().
                continue
        else:
            try:
                if use_full:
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
                            st.step(p)
                    elif m_mr is not None:
                        if st.multirest_state == 0:
                            st.step("<multirest>")
                        for p in bekern_full._decompose_uint_tokens(m_mr.group(1)):
                            st.step(p)
                    else:
                        st.step(tok)
                else:
                    st.step(tok)
            except ValueError:
                break
        _, eos_ok = st.allowed()
        if not eos_ok:
            continue
        ms = st.music_state if use_full else st
        if (
            tok in grammar.BAR_LIKES
            or tok == grammar.BAR_REST
            or tok == grammar.TIE_STOP
            or tok == grammar.TUPLET_STOP
            or tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN
            or (use_full and bekern_full._MULTIREST_PARAM_RE.match(tok) is not None)
            or ms.mode in ("pitch-tail", "tiestart", "rest-tail")
        ):
            last_complete = i + 1
    if last_complete > 0:
        return list(toks[:last_complete])
    return []


def _allowed_ids_for_state(state: Any, vocab_size: int) -> List[int]:
    """Return legal token IDs for ``state`` in the UniOMR vocabulary.

    Allows ``sys_id`` and ``eos_id`` whenever ``PrefixState`` / ``BekernFullGrammarState``
    permits end-of-system (``eos_ok`` or immediately after a barline). To avoid
    degenerate empty systems, ``sys_id`` is only offered once at least
    one token has been emitted in the current system.
    """
    pad_id, bos_id, eos_id, sys_id, tok_to_id, _ = _vocab_spec(vocab_size)
    if state.broken:
        # Fail open over all non-PAD/non-BOS tokens.
        fail_open = _FAIL_OPEN_IDS_CACHE.get(vocab_size)
        if fail_open is None:
            fail_open = [i for i in range(vocab_size) if i != pad_id and i != bos_id]
            _FAIL_OPEN_IDS_CACHE[vocab_size] = fail_open
        return fail_open

    allow_set, eos_ok = state.allowed()
    allow_ids = {i for i in allow_set if 0 <= i < vocab_size and i != pad_id and i != bos_id}

    # Suppress tight-loop cycle extension in BOTH strict=False and strict=True
    # modes whenever alternatives exist.
    cyc_tok = state.cycle_forbidden()
    if cyc_tok is not None:
        cyc_id = tok_to_id.get(cyc_tok)
        if cyc_id is not None and len(allow_ids) > 1:
            allow_ids.discard(cyc_id)

    after_bar = bool(state.recent) and (state.recent[-1] in grammar.BAR_LIKES)
    can_end_sys = (
        bool(eos_ok or (after_bar and state.can_emit_eos()))
        and (not state.has_open_tuplet())
        and (not state.in_text_span)
    )
    if can_end_sys:
        allow_ids.add(eos_id)
        if state.can_emit_sys():
            allow_ids.add(sys_id)

    # Never emit PAD or BOS as generated tokens.
    allow_ids.discard(pad_id)
    allow_ids.discard(bos_id)
    return sorted(allow_ids)


def _select_constrained_token(
    step_logits_1d: torch.Tensor,
    state: grammar.PrefixState,
) -> int:
    """Pick argmax token under ``state``'s grammar mask; safe fallback if empty/NaN."""
    vocab_size = int(step_logits_1d.shape[-1])
    allowed = _allowed_ids_for_state(state, vocab_size)
    if not allowed:
        return int(step_logits_1d.argmax(dim=-1).item())

    # Fast CPU path: avoid per-step torch.tensor(allowed) + index_select allocation.
    # Because `allowed` is sorted ascending, `max(..., key=vals.__getitem__)` breaks
    # ties by lowest token ID (100% bit-identical to `index_select` + `argmax`).
    if step_logits_1d.device.type == "cpu":
        vals = step_logits_1d.tolist()
        best_id = max(allowed, key=vals.__getitem__)
        if math.isfinite(vals[best_id]):
            return int(best_id)

    idx_t = torch.tensor(allowed, dtype=torch.long, device=step_logits_1d.device)
    sub_logits = step_logits_1d.index_select(0, idx_t)
    if not bool(torch.isfinite(sub_logits).any()):
        return int(step_logits_1d.argmax(dim=-1).item())

    best_pos = int(sub_logits.argmax(dim=-1).item())
    return int(allowed[best_pos])


def _topk_allowed_log_probs(
    row_logits: torch.Tensor,
    row_lp: torch.Tensor,
    allowed: List[int],
    k_per_beam: int,
) -> Optional[List[Tuple[float, int]]]:
    """Return top-k ``(log_prob, tok_id)`` over ``allowed``, or None if all non-finite.

    Uses a zero-allocation CPU ``heapq.nlargest`` fast path (100% bit-identical
    tie-breaking for sorted ``allowed``) and falls back to exact tensor ops on
    GPU or non-finite logits.
    """
    k_take = min(k_per_beam, len(allowed))
    if row_lp.device.type == "cpu":
        lp_vals = row_lp.tolist()
        top_ids = heapq.nlargest(k_take, allowed, key=lp_vals.__getitem__)
        finite_pairs = [
            (float(lp_vals[tid]), int(tid))
            for tid in top_ids
            if math.isfinite(lp_vals[tid])
        ]
        if finite_pairs:
            return finite_pairs

    idx_t = torch.tensor(allowed, dtype=torch.long, device=row_logits.device)
    sub_logits = row_logits.index_select(0, idx_t)
    if not bool(torch.isfinite(sub_logits).any()):
        return None
    sub_lp = row_lp.index_select(0, idx_t)
    top_vals, top_pos = torch.topk(sub_lp, k=k_take, dim=-1)
    pairs = [
        (float(val_t), int(allowed[int(pos_t)]))
        for val_t, pos_t in zip(top_vals.tolist(), top_pos.tolist())
        if math.isfinite(float(val_t))
    ]
    return pairs if pairs else None


def _advance_grammar_state(
    state: grammar.PrefixState,
    tok_id: int,
    strict: bool,
    vocab_size: Optional[int] = None,
) -> grammar.PrefixState:
    """Advance ``PrefixState`` by ``tok_id``; reset cleanly on ``sys_id``."""
    if vocab_size is not None:
        vsz = int(vocab_size)
    else:
        state_vsz = getattr(state, "vocab_size", None)
        vsz = int(state_vsz) if state_vsz is not None else (len(state.vocab_map) + 4)
    pad_id, bos_id, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vsz)
    if tok_id in (pad_id, bos_id, eos_id):
        return state
    if tok_id == sys_id:
        nxt = state.copy()
        nxt.reset_system()
        return nxt
    tok_str = id_to_tok.get(tok_id)
    if tok_str is None:
        state.broken = True
        return state
    try:
        state.step(tok_str)
    except ValueError:
        state.broken = True
    return state


def _is_static_self_kv(x: Any) -> bool:
    return x is not None and hasattr(x, "truncate") and hasattr(x, "view") and hasattr(x, "seq_len")


def _past_kv_len(past_kvs: Any) -> int:
    """Return cached self-attention sequence length for YOCO-CLA dict or legacy list caches."""
    if past_kvs is None:
        return 0
    if isinstance(past_kvs, dict):
        for sb in past_kvs.get("self_banks") or ():
            if sb is not None:
                return int(sb.seq_len) if _is_static_self_kv(sb) else int(sb[0].shape[2])
        return 0
    if len(past_kvs) > 0 and past_kvs[0] is not None and past_kvs[0][0] is not None:
        skv0 = past_kvs[0][0]
        return int(skv0.seq_len) if _is_static_self_kv(skv0) else int(skv0[0].shape[2])
    return 0


def _extract_cross_kvs(
    past_kvs: Any,
    expand_beam: int = 1,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract (and optionally beam-expand) cross-attention K/V tensors for YOCO-CLA dict or legacy list caches."""
    if isinstance(past_kvs, dict):
        raw_cross = past_kvs["cross_banks"]
    else:
        raw_cross = [cross_kv for _, cross_kv in past_kvs]
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    beam_n = int(expand_beam)
    for ck, cv in raw_cross:
        if beam_n > 1:
            out.append((
                ck.expand(beam_n, -1, -1, -1).contiguous(),
                cv.expand(beam_n, -1, -1, -1).contiguous(),
            ))
        else:
            out.append((ck, cv))
    return out


def _truncate_past_kvs(
    past_kvs: Any,
    keep_len: int,
) -> Any:
    """Slice decoder self-attention KV cache to ``keep_len`` (cross-attn untouched).

    Supports both Iter-15 YOCO-CLA dict caches (``{"self_banks": ..., "cross_banks": ...}``)
    and legacy per-layer ``List[Tuple[self_kv, cross_kv]]`` caches. For
    ``StaticSelfKVCache`` banks, truncation is O(1) in-place (zero copies).
    """
    if isinstance(past_kvs, dict):
        self_banks = past_kvs["self_banks"]
        if any(_is_static_self_kv(sb) for sb in self_banks):
            for sb in self_banks:
                if _is_static_self_kv(sb):
                    sb.truncate(keep_len)
            return past_kvs
        trimmed_self: List[Any] = []
        for sb in self_banks:
            if sb is None:
                trimmed_self.append(None)
            else:
                k, v = sb
                trimmed_self.append((
                    k[:, :, :keep_len, :].contiguous(),
                    v[:, :, :keep_len, :].contiguous(),
                ))
        return {
            "self_banks": trimmed_self,
            "cross_banks": list(past_kvs["cross_banks"]),
        }
    if any(entry is not None and _is_static_self_kv(entry[0]) for entry in past_kvs):
        for entry in past_kvs:
            if entry is not None and _is_static_self_kv(entry[0]):
                entry[0].truncate(keep_len)
        return past_kvs
    trimmed: List[Any] = []
    for self_kv, cross_kv in past_kvs:
        if self_kv is None:
            trimmed.append((None, cross_kv))
        else:
            k, v = self_kv
            trimmed.append(
                (
                    (k[:, :, :keep_len, :].contiguous(), v[:, :, :keep_len, :].contiguous()),
                    cross_kv,
                )
            )
    return trimmed


def _materialize_past_kvs_prefix(
    past_kvs: Any,
    keep_len: int,
) -> Any:
    """Return a non-mutating standard ``(k, v)`` prefix copy of ``past_kvs`` up to ``keep_len``.

    Used by ``_apply_measure_repair`` so speculative measure beam search never mutates
    the caller's live ``StaticSelfKVCache`` (preserving exact fallback if repair fails).
    """
    if isinstance(past_kvs, dict):
        trimmed_self: List[Any] = []
        for sb in past_kvs["self_banks"]:
            if sb is None:
                trimmed_self.append(None)
            else:
                k, v = sb.view() if _is_static_self_kv(sb) else sb
                trimmed_self.append((
                    k[:, :, :keep_len, :].contiguous(),
                    v[:, :, :keep_len, :].contiguous(),
                ))
        return {
            "self_banks": trimmed_self,
            "cross_banks": list(past_kvs["cross_banks"]),
        }
    trimmed: List[Any] = []
    for self_kv, cross_kv in past_kvs:
        if self_kv is None:
            trimmed.append((None, cross_kv))
        else:
            k, v = self_kv.view() if _is_static_self_kv(self_kv) else self_kv
            trimmed.append(
                (
                    (k[:, :, :keep_len, :].contiguous(), v[:, :, :keep_len, :].contiguous()),
                    cross_kv,
                )
            )
    return trimmed


def compute_token_lcs_f1(ref_toks: Sequence[str], hyp_toks: Sequence[str]) -> float:
    """Ordered token LCS F1 (``2 * matches / (|ref| + |hyp|)``) via SequenceMatcher.

    Unlike bag-of-tokens F1, ordered LCS F1 penalizes token loops and
    mis-ordered repetitions directly.
    """
    if not ref_toks and not hyp_toks:
        return 1.0
    if not ref_toks or not hyp_toks:
        return 0.0
    sm = difflib.SequenceMatcher(a=list(ref_toks), b=list(hyp_toks), autojunk=False)
    matches = sum(block.size for block in sm.get_matching_blocks())
    return 2.0 * float(matches) / float(len(ref_toks) + len(hyp_toks))


def _measure_violation_errors(state: grammar.PrefixState) -> Tuple[float, float]:
    """Return ``(meter_err, voice_err)`` for the measure about to close in ``state``.

    * ``meter_err``: max ``|vcurs[v] - tsig|`` over active voices (0.0 if no tsig).
    * ``voice_err``: max ``|vcurs[v] - vcurs[active[0]]|`` over active voices
      when multiple voices are present (0.0 for single-voice bars).
    """
    eff_vcurs = list(state.vcurs)
    if 0 <= state.seg < len(eff_vcurs):
        eff_vcurs[state.seg] += state._pending_value()
    active = [
        i for i, v in enumerate(eff_vcurs)
        if v > grammar._BAR_EPS or (i + 1) in state.opened
    ]
    if not active:
        active = [0]

    meter_err = 0.0
    if state.tsig is not None:
        meter_err = max(abs(eff_vcurs[v] - state.tsig) for v in active)

    voice_err = 0.0
    if len(active) > 1:
        ref_v = eff_vcurs[active[0]]
        voice_err = max(abs(eff_vcurs[v] - ref_v) for v in active[1:])

    return float(meter_err), float(voice_err)


def _measure_signed_offset(state: grammar.PrefixState) -> Optional[float]:
    """Return signed ``vcur - tsig`` for the primary active voice, or None if no tsig."""
    if state.tsig is None:
        return None
    eff_vcurs = list(state.vcurs)
    if 0 <= state.seg < len(eff_vcurs):
        eff_vcurs[state.seg] += state._pending_value()
    active = [
        i for i, v in enumerate(eff_vcurs)
        if v > grammar._BAR_EPS or (i + 1) in state.opened
    ]
    if not active:
        active = [0]
    return round(float(eff_vcurs[active[0]] - state.tsig), 4)


class MeasureBeamHeaderGuard:
    """Abort meter-only measure-beam repair when a wrong ``time-X-Y`` header is detected.

    If ``> const_offset_limit`` (default 3, i.e. ``>= 4``) bars trigger with the exact
    same non-zero signed meter offset while all active voices agree (``voice_err <= tol``),
    the piece almost certainly has a misread time-signature header (e.g. ``time-3-2``
    on a ``4/2`` piece) rather than local intra-bar rhythm errors. Once tripped, meter-only
    repairs are disabled for the current time-signature regime while genuine cross-voice
    mismatches (``voice_err > tol``) remain eligible for repair.
    """

    def __init__(
        self,
        const_offset_limit: int = 3,
        tol: float = 1e-3,
        max_triggers: Optional[int] = None,
    ) -> None:
        self.const_offset_limit = int(const_offset_limit)
        self.tol = float(tol)
        self.max_triggers: Optional[int] = (
            int(max_triggers) if max_triggers is not None else None
        )
        self.trigger_count: int = 0
        self.last_tsig: Optional[float] = None
        self.offset_counts: Dict[float, int] = {}
        self.tripped: bool = False

    def should_repair(
        self,
        state: grammar.PrefixState,
        meter_err: float,
        voice_err: float,
    ) -> bool:
        if self.max_triggers is not None and self.trigger_count >= self.max_triggers:
            return False
        if meter_err <= self.tol and voice_err <= self.tol:
            return False
        if state.tsig != self.last_tsig:
            self.last_tsig = state.tsig
            self.offset_counts.clear()
            self.tripped = False
        # Cross-voice mismatch is independent of the time-signature header.
        if voice_err > self.tol:
            self.trigger_count += 1
            return True
        if self.tripped:
            return False
        signed_off = _measure_signed_offset(state)
        if signed_off is not None and abs(signed_off) > self.tol:
            key = round(signed_off, 3)
            cnt = self.offset_counts.get(key, 0) + 1
            self.offset_counts[key] = cnt
            if cnt > self.const_offset_limit:
                self.tripped = True
                return False
        self.trigger_count += 1
        return True


@torch.no_grad()
def _beam_repair_measure(
    model: uni_omr.UniOMRNet,
    kv_prefix: List[Any],
    base_cross_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
    trigger_id: int,
    bar_start_state: grammar.PrefixState,
    beam_size: int,
    max_bar_toks: int,
    vocab_size: int,
    use_grammar: bool,
    strict_grammar: bool,
    device: torch.device,
    max_lp_drop: Optional[float] = 2.0,
    meter_w: float = 6.0,
    voice_w: float = 4.0,
    base_extra: Optional[Dict[str, Any]] = None,
    bar_start_sys_count: int = 0,
    bar_start_staff_def_count: int = 0,
) -> Tuple[Optional[List[int]], Optional[grammar.PrefixState], List[Any], float]:
    """Run a ``beam_size``-beam search over one measure starting after ``trigger_id``.

    Scores each closed measure by ``log_prob - meter_w * meter_err - voice_w * voice_err``
    (default ``6.0`` / ``4.0`` from promoted ``ov-34b`` ``mbeam2_cap4_lp2_w64``), with an
    optional log-prob drop guardrail ``max_lp_drop`` (default ``2.0``) that rejects repairs
    sacrificing more than ``max_lp_drop`` raw log-prob relative to the best-likelihood
    closed bar in the measure.
    Returns ``(best_toks, best_state, kv0, best_score)`` where ``kv0`` covers
    ``kv_prefix + [trigger_id]`` (so caller can fast-prefill ``best_toks[:-1]``).
    If no beam closes a bar within ``max_bar_toks``, returns ``(None, None, kv0, -inf)``.
    """
    _, _, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vocab_size)
    staff_def_id: Optional[int] = tok_to_id.get("<staff-def>")
    _forbidden_text_open_ids = (
        frozenset(tid for tid in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS if 0 <= tid < vocab_size)
        if _is_bekern_full_vocab(vocab_size)
        else frozenset()
    )
    trig_t = torch.tensor([[trigger_id]], dtype=torch.long, device=device)
    trig_extra = (
        _expand_decode_out_extra(
            base_extra, 1, [bar_start_sys_count], [bar_start_staff_def_count], device
        )
        if base_extra is not None
        else None
    )
    logits0, _, kv0 = _decode_tokens_step(
        model,
        trig_t,
        out_extra=trig_extra,
        memory=None,
        return_mtp=False,
        past_kvs=kv_prefix,
        use_cache=True,
    )
    if max_bar_toks <= 0:
        return None, None, kv0, float("-inf")
    bar_sys_off = bar_start_sys_count + (1 if trigger_id == sys_id else 0)
    bar_staff_off = bar_start_staff_def_count + (
        1 if (staff_def_id is not None and trigger_id == int(staff_def_id)) else 0
    )

    # Active beams: (bar_toks, raw_log_prob, grammar_state)
    active_beams: List[Tuple[List[int], float, grammar.PrefixState]] = [
        ([], 0.0, bar_start_state.copy())
    ]
    # Finished bars: (score, raw_log_prob, bar_toks, end_state)
    finished_bars: List[Tuple[float, float, List[int], grammar.PrefixState]] = []

    step_logits = logits0[:, -1, :]  # (1, V)
    past_kvs: List[Any] = kv0
    k_per_beam = min(vocab_size, beam_size + 1)

    for step_idx in range(max_bar_toks):
        if step_idx > 0:
            cur_ids = torch.tensor(
                [[b_toks[-1]] for b_toks, _, _ in active_beams],
                dtype=torch.long,
                device=device,
            )
            beam_extra = (
                _expand_decode_out_extra(
                    base_extra,
                    len(active_beams),
                    [bar_sys_off for _ in active_beams],
                    [
                        bar_staff_off
                        + (
                            sum(1 for t in b_toks[:-1] if t == int(staff_def_id))
                            if staff_def_id is not None
                            else 0
                        )
                        for b_toks, _, _ in active_beams
                    ],
                    device,
                )
                if base_extra is not None
                else None
            )
            logits, _, past_kvs = _decode_tokens_step(
                model,
                cur_ids,
                out_extra=beam_extra,
                memory=None,
                return_mtp=False,
                past_kvs=past_kvs,
                use_cache=True,
            )
            step_logits = logits[:, -1, :]  # (n_active, V)

        step_lp = F.log_softmax(step_logits.float(), dim=-1)  # (n_active, V)
        candidates: List[Tuple[float, int, int]] = []  # (raw_lp, parent_idx, tok_id)

        for i, (_, beam_lp, beam_state) in enumerate(active_beams):
            row_logits = step_logits[i]
            row_lp = step_lp[i]
            used_mask = False
            if use_grammar:
                allowed = [
                    tid for tid in _allowed_ids_for_state(beam_state, vocab_size)
                    if tid != eos_id and tid != sys_id and tid not in _forbidden_text_open_ids
                ]
                if allowed:
                    top_pairs = _topk_allowed_log_probs(row_logits, row_lp, allowed, k_per_beam)
                    if top_pairs is not None:
                        for val_f, tok_id in top_pairs:
                            candidates.append((beam_lp + val_f, i, tok_id))
                        used_mask = True
            if not used_mask:
                masked_lp = row_lp.clone()
                masked_lp[eos_id] = float("-inf")
                masked_lp[sys_id] = float("-inf")
                for _ftid in _forbidden_text_open_ids:
                    masked_lp[_ftid] = float("-inf")
                k_take = min(k_per_beam, max(1, vocab_size - 2 - len(_forbidden_text_open_ids)))
                top_vals, top_ids = torch.topk(masked_lp, k=k_take, dim=-1)
                for val_t, tid_t in zip(top_vals.tolist(), top_ids.tolist()):
                    if float(val_t) == float("-inf"):
                        continue
                    tid_int = int(tid_t)
                    if tid_int == eos_id or tid_int == sys_id or tid_int in _forbidden_text_open_ids:
                        continue
                    candidates.append((beam_lp + float(val_t), i, tid_int))

        if not candidates:
            break

        candidates.sort(key=lambda c: c[0], reverse=True)
        next_active: List[Tuple[List[int], float, grammar.PrefixState]] = []
        next_parents: List[int] = []

        for rank, (raw_lp, parent_i, tok_id) in enumerate(candidates):
            if tok_id == eos_id or tok_id == sys_id or tok_id in _forbidden_text_open_ids:
                continue
            p_toks, _, p_state = active_beams[parent_i]
            new_toks = p_toks + [tok_id]
            tok_str = id_to_tok.get(tok_id)
            is_bar_close = tok_str in grammar.BAR_LIKES

            if is_bar_close:
                meter_err, voice_err = _measure_violation_errors(p_state)
                score = raw_lp - float(meter_w) * meter_err - float(voice_w) * voice_err
                end_state = _advance_grammar_state(
                    p_state.copy(), tok_id, strict=strict_grammar, vocab_size=vocab_size
                )
                finished_bars.append((score, raw_lp, new_toks, end_state))
                continue

            if len(next_active) < beam_size:
                c_state = _advance_grammar_state(
                    p_state.copy(), tok_id, strict=strict_grammar, vocab_size=vocab_size
                )
                next_active.append((new_toks, raw_lp, c_state))
                next_parents.append(parent_i)

            if len(next_active) >= beam_size and rank >= beam_size * 2:
                break

        active_beams = next_active
        if not active_beams:
            break

        # Exact upper bound: future log_prob <= 0 and meter_err, voice_err >= 0.
        if len(finished_bars) >= beam_size:
            best_fin_score = max(f[0] for f in finished_bars)
            best_act_lp = max(a[1] for a in active_beams)
            if best_fin_score >= best_act_lp:
                break

        if step_idx + 1 < max_bar_toks:
            parent_idx_t = torch.tensor(next_parents, dtype=torch.long, device=device)
            past_kvs = _reorder_beam_kvs(past_kvs, parent_idx_t, base_cross_kvs)

    if not finished_bars:
        return None, None, kv0, float("-inf")

    if max_lp_drop is not None and float(max_lp_drop) >= 0.0:
        ref_lp = max(f[1] for f in finished_bars)
        eligible = [f for f in finished_bars if f[1] >= ref_lp - float(max_lp_drop)]
        pool = eligible if eligible else finished_bars
    else:
        pool = finished_bars
    best_score, _, best_toks, best_state = max(
        pool, key=lambda f: (f[0], f[1])
    )
    return best_toks, best_state, kv0, float(best_score)


def _get_model_router(model: Any) -> Any:
    """Return the ink-token router module for both UniOMR v1 and v2 models."""
    router = getattr(model, "router", None)
    if router is not None:
        return router
    encoder = getattr(model, "encoder", None)
    if encoder is not None:
        return getattr(encoder, "router", None)
    return None


@contextlib.contextmanager
def override_max_keep_ratio(
    model: Any,
    max_keep_ratio: Optional[float],
) -> Iterator[None]:
    """Temporarily override router ``max_keep_ratio`` for eval-time ablations (v1 & v2)."""
    if max_keep_ratio is None:
        yield
        return
    val = float(max_keep_ratio)
    if not (0.0 < val <= 1.0):
        raise ValueError(f"max_keep_ratio_override must be in (0, 1], got {val}")
    router = _get_model_router(model)
    if router is None or not hasattr(router, "max_keep_ratio"):
        raise AttributeError(
            f"Model {type(model).__name__} has no router with max_keep_ratio"
        )
    orig = float(router.max_keep_ratio)
    router.max_keep_ratio = val
    try:
        yield
    finally:
        router.max_keep_ratio = orig


@contextlib.contextmanager
def override_router_eval_thr(
    model: Any,
    router_eval_thr: Optional[float],
) -> Iterator[None]:
    """Temporarily override router eval saliency threshold (v1 ``saliency_thr`` / v2 ``eval_saliency_thr``)."""
    if router_eval_thr is None:
        yield
        return
    val = float(router_eval_thr)
    router = _get_model_router(model)
    if router is None:
        raise AttributeError(f"Model {type(model).__name__} has no router for --router-eval-thr")
    if hasattr(router, "eval_saliency_thr"):
        orig_override = router.eval_saliency_thr
        orig_logged = bool(getattr(router, "_logged_eval_thr", False))
        router.eval_saliency_thr = val
        router._logged_eval_thr = False
        try:
            yield
        finally:
            router.eval_saliency_thr = orig_override
            router._logged_eval_thr = orig_logged
        return
    if hasattr(router, "saliency_thr"):
        orig_thr = float(router.saliency_thr)
        router.saliency_thr = val
        try:
            yield
        finally:
            router.saliency_thr = orig_thr
        return
    raise AttributeError(f"Router {type(router).__name__} has no saliency_thr / eval_saliency_thr")


@contextlib.contextmanager
def override_router_percentile_border_thr(
    model: Any,
    enabled: bool,
) -> Iterator[None]:
    """Temporarily enable ``percentile_border_thr`` on the model's router (EXP-V3-10 Phase A)."""
    if not enabled:
        yield
        return
    router = _get_model_router(model)
    if router is None:
        yield
        return
    orig = bool(getattr(router, "percentile_border_thr", False))
    router.percentile_border_thr = True
    try:
        yield
    finally:
        router.percentile_border_thr = orig


DEFAULT_EVAL_MAX_MEM_TOKENS: int = 8192


@contextlib.contextmanager
def override_max_mem_tokens(
    model: Any,
    max_mem_tokens: Optional[int],
) -> Iterator[None]:
    """Temporarily override router ``max_mem_tokens`` at eval time when supported.

    Safely no-ops on older checkpoints (e.g. UniOMR v1) whose router does not
    expose ``max_mem_tokens``, or when ``max_mem_tokens`` is ``None`` / ``<= 0``.
    """
    if max_mem_tokens is None:
        yield
        return
    val = int(max_mem_tokens)
    if val <= 0:
        yield
        return
    router = _get_model_router(model)
    if router is None or not hasattr(router, "max_mem_tokens"):
        yield
        return
    n_bg = int(getattr(router, "n_bg_summary", 0))
    if val <= n_bg:
        raise ValueError(
            f"max_mem_tokens ({val}) must exceed router.n_bg_summary ({n_bg})"
        )
    orig = int(router.max_mem_tokens)
    router.max_mem_tokens = val
    try:
        yield
    finally:
        router.max_mem_tokens = orig


# ---------------------------------------------------------------------------
# 1. Opt-In Active Decode Guards (D1-04) & FSA Grammar-Constrained Greedy
# ---------------------------------------------------------------------------

def _rest_token_ids(tok_to_id: Dict[str, int]) -> Tuple[int, ...]:
    """Return vocabulary IDs for rest tokens (``bar-rest``, ``rest``) if present."""
    ids = [int(tok_to_id[t]) for t in ("bar-rest", "rest") if t in tok_to_id]
    return tuple(ids)


def _barline_token_ids(tok_to_id: Dict[str, int]) -> Tuple[int, ...]:
    """Return vocabulary IDs for barline tokens (``bar``, ``=``, ``bar-*`` excluding ``bar-rest``)."""
    return tuple(int(tid) for tok, tid in tok_to_id.items() if _dflags.is_barline_token(tok))


def _estimate_visual_sys_count(images: torch.Tensor) -> List[float]:
    """Lightweight horizontal-ink-projection fallback for visual system count.

    Used only when ``--suppress-early-eos`` is active and the model does not
    expose ``sys_count_pred``. Counts distinct horizontal dark-ink bands
    separated by white gaps.
    """
    B = int(images.shape[0])
    out: List[float] = []
    img_f = images.detach().float()
    if img_f.numel() > 0:
        min_v = float(img_f.min().item())
        max_v = float(img_f.max().item())
        if min_v < -0.05 and max_v <= 4.0:
            # Un-normalize ImageNet-normalized tensors ((x - mean) / std) back to [0, 1]
            if img_f.shape[1] == 3:
                mean = torch.tensor([0.485, 0.456, 0.406], device=img_f.device, dtype=img_f.dtype).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225], device=img_f.device, dtype=img_f.dtype).view(1, 3, 1, 1)
                img_f = img_f * std + mean
            else:
                img_f = img_f * 0.226 + 0.449
        elif max_v > 1.5:
            img_f = img_f / 255.0
    # Convert (B, C, H, W) -> luma (B, H, W) in [0, 1]
    luma = img_f.mean(dim=1).clamp(0.0, 1.0)
    H = int(luma.shape[1])
    min_band_h = max(3, int(round(H * 0.015)))
    min_gap_h = max(2, int(round(H * 0.010)))
    for b in range(B):
        # Background-relative ink density so sepia/archival/photo pages don't merge into 1 band
        row_luma = luma[b].mean(dim=-1)  # (H,)
        bg_luma = float(torch.quantile(row_luma, 0.90).item()) if H > 0 else 1.0
        row_ink = (bg_luma - row_luma).clamp(min=0.0)
        peak = float(row_ink.max().item()) if H > 0 else 0.0
        if peak < 0.02:
            out.append(0.0)
            continue
        thr = max(0.02, 0.25 * peak)
        active = (row_ink >= thr).cpu().tolist()
        bands = 0
        run = 0
        gap = min_gap_h
        in_band = False
        for is_ink in active:
            if is_ink:
                if not in_band:
                    if gap >= min_gap_h:
                        run = 1
                    else:
                        run += 1
                    in_band = True
                else:
                    run += 1
                gap = 0
            else:
                if in_band:
                    if run >= min_band_h:
                        bands += 1
                    in_band = False
                    run = 0
                gap += 1
        if in_band and run >= min_band_h:
            bands += 1
        out.append(float(bands))
    return out


def _extract_sys_count_pred(
    aux_enc: Optional[Dict[str, Any]],
    batch_size: int,
) -> Optional[List[float]]:
    """Extract per-item ``sys_count_pred`` floats from ``aux_enc`` if present."""
    if not isinstance(aux_enc, dict) or aux_enc.get("sys_count_pred") is None:
        return None
    pred = aux_enc["sys_count_pred"]
    if isinstance(pred, torch.Tensor):
        flat = pred.detach().float().reshape(-1).cpu().tolist()
        if len(flat) == batch_size:
            return [float(v) for v in flat]
        return None
    if isinstance(pred, (int, float)):
        return [float(pred)] * batch_size
    return None


def _resolve_expected_sys_counts_with_source(
    images: torch.Tensor,
    aux_enc: Optional[Dict[str, Any]],
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
) -> Tuple[List[float], bool]:
    """Resolve ``(expected_sys_counts, from_sys_count_pred)`` per batch item."""
    B = int(images.shape[0])
    if expected_sys_count is not None:
        if isinstance(expected_sys_count, (int, float)):
            return [float(expected_sys_count)] * B, False
        vals = [float(v) for v in expected_sys_count]
        if len(vals) == B:
            return vals, False
    preds = _extract_sys_count_pred(aux_enc, B)
    if preds is not None:
        return preds, True
    return _estimate_visual_sys_count(images), False


def _resolve_expected_sys_counts(
    images: torch.Tensor,
    aux_enc: Optional[Dict[str, Any]],
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
) -> List[float]:
    """Resolve per-item expected system count from override, ``sys_count_pred``, or visual projection."""
    counts, _ = _resolve_expected_sys_counts_with_source(images, aux_enc, expected_sys_count)
    return counts


def _apply_decode_guard_logits(
    logits_1d: torch.Tensor,
    guard_state: Optional[_dflags.DecodeGuardState],
    *,
    eos_id: int,
    rest_ids: Sequence[int],
    bar_rest_id: Optional[int] = None,
    barline_ids: Sequence[int] = (),
    sys_id: Optional[int] = None,
    staff_id: Optional[int] = None,
    allow_sys: bool = True,
    lyric_open_ids: Sequence[int] = (),
    text_span_close_id: Optional[int] = None,
) -> torch.Tensor:
    """Apply active decode-guard penalties to a 1D ``(V,)`` logit vector (no-op when inactive)."""
    if guard_state is None:
        return logits_1d
    penalties = guard_state.logit_penalties(
        eos_id=eos_id,
        rest_ids=rest_ids,
        bar_rest_id=bar_rest_id,
        barline_ids=barline_ids,
        sys_id=sys_id,
        staff_id=staff_id,
        allow_sys=allow_sys,
        lyric_open_ids=lyric_open_ids,
        text_span_close_id=text_span_close_id,
    )
    if not penalties:
        return logits_1d
    adj = logits_1d.clone()
    for tid, pen in penalties.items():
        if 0 <= tid < int(adj.shape[-1]):
            adj[tid] = adj[tid] - float(pen)
    return adj


def apply_raw_decode_overrides(args: Any, model: Optional[Any] = None) -> bool:
    """When ``--raw-decode`` is enabled, disable ALL heuristic decode/preprocess overrides in-place.

    Leaves pure model + syntactic FSA only so true heuristic debt (`NS_guarded - NS_raw`) can be measured:
      1. Disables all DecodeGuardConfig logit overrides (`suppress_early_eos`, `all_rest_gate`,
         `max_consec_rest_bars=0`, `max_sys_overrun=None`, `soft_sys_overrun_penalty=0.0`,
         `max_staves_per_measure=None`, `max_in_sys_measure_repeat=0`).
      2. Sets ``skip_dup_sys_trunc=True`` (deprecated backward-compat flag).
      3. Disables `oemer_dewarp`, `unitsize_norm`, `archival_autocrop`, `sepia_contrast_boost`,
         `two_pass_crop`, `struct_mbr`, and `measure_beam_size` (sets 1).
      4. Disables `min_max_dim` upscaling (`min_max_dim=0`).
      5. Forces `mode_gate_thresh = 0.0` (never suppresses Layer-3 text tokens).
      6. Disables `uni_omr_v2._decode_utf8_text_span` cyclic byte & `'Son nen'x3` word repetition
         breakers (`disable_text_cycle_guard=True` and `model._raw_decode_bypass_text_cycle_guard=True`).
    """
    if not bool(getattr(args, "raw_decode", False)):
        if model is not None and hasattr(model, "_raw_decode_bypass_text_cycle_guard"):
            model._raw_decode_bypass_text_cycle_guard = False
        return False
    args.suppress_early_eos = False
    args.all_rest_gate = False
    args.max_consec_rest_bars = 0
    args.max_sys_overrun = None
    args.soft_sys_overrun_penalty = 0.0
    args.max_staves_per_measure = None
    if hasattr(args, "header_staff_cap_margin"):
        args.header_staff_cap_margin = None
    args.max_in_sys_measure_repeat = 0
    args.max_lyrics_per_notehead = 0
    args.oemer_dewarp = False
    args.unitsize_norm = False
    args.archival_autocrop = False
    args.sepia_contrast_boost = False
    args.two_pass_crop = False
    if hasattr(args, "crop_dark_borders"):
        args.crop_dark_borders = False
    if hasattr(args, "auto_bg_flat"):
        args.auto_bg_flat = False
    if hasattr(args, "dewarp_2d_3band"):
        args.dewarp_2d_3band = False
    if hasattr(args, "gated_no_dewarp"):
        args.gated_no_dewarp = False
    if hasattr(args, "router_percentile_border_thr"):
        args.router_percentile_border_thr = False
    if hasattr(args, "bar_kv_rewind"):
        args.bar_kv_rewind = False
    if hasattr(args, "struct_mbr"):
        args.struct_mbr = False
    if hasattr(args, "measure_beam_size"):
        args.measure_beam_size = 1
    if hasattr(args, "tta_scales"):
        args.tta_scales = None
    if hasattr(args, "ilms_alpha"):
        args.ilms_alpha = 0.0
    if hasattr(args, "beam_size"):
        args.beam_size = 1
    if hasattr(args, "ttt_mode"):
        args.ttt_mode = "none"
    if hasattr(args, "enforce_declared_staff_cap"):
        args.enforce_declared_staff_cap = False
    args.min_max_dim = 0
    args.mode_gate_thresh = 0.0
    args.skip_dup_sys_trunc = True
    args.disable_text_cycle_guard = True
    if model is not None:
        if hasattr(model, "cfg") and hasattr(model.cfg, "mode_gate_conf_thresh"):
            model.cfg.mode_gate_conf_thresh = 0.0
        model._raw_decode_bypass_text_cycle_guard = True
    return True


def _build_decode_guard_cfg(args: Any) -> Optional[_dflags.DecodeGuardConfig]:
    """Construct ``DecodeGuardConfig`` from CLI args; returns ``None`` when all guards are OFF."""
    if bool(getattr(args, "raw_decode", False)):
        return None
    suppress_eos = bool(getattr(args, "suppress_early_eos", False))
    all_rest = bool(getattr(args, "all_rest_gate", False))
    raw_sys_overrun = getattr(args, "max_sys_overrun", None)
    max_sys_overrun = int(raw_sys_overrun) if raw_sys_overrun is not None else None
    raw_max_staves = getattr(args, "max_staves_per_measure", None)
    max_staves_per_measure = int(raw_max_staves) if raw_max_staves is not None else None
    raw_hdr_staff_margin = getattr(args, "header_staff_cap_margin", None)
    header_staff_cap_margin = (
        int(raw_hdr_staff_margin)
        if raw_hdr_staff_margin is not None and int(raw_hdr_staff_margin) >= 0
        else None
    )
    max_in_sys_repeat = int(getattr(args, "max_in_sys_measure_repeat", 0) or 0)
    max_lyrics_per_notehead = int(getattr(args, "max_lyrics_per_notehead", 4) or 0)
    cfg = _dflags.DecodeGuardConfig(
        suppress_early_eos=suppress_eos,
        eos_penalty=float(getattr(args, "eos_penalty", 8.0)),
        eos_min_sys_gap=int(getattr(args, "eos_min_sys_gap", 2)),
        eos_min_tokens_per_sys=int(getattr(args, "eos_min_tokens_per_sys", 180)),
        all_rest_gate=all_rest,
        all_rest_max_bars=int(getattr(args, "all_rest_max_bars", 3)),
        max_consec_rest_bars=int(getattr(args, "max_consec_rest_bars", 8)),
        all_rest_penalty=float(getattr(args, "all_rest_penalty", 10.0)),
        max_sys_overrun=max_sys_overrun,
        soft_sys_overrun_penalty=float(getattr(args, "soft_sys_overrun_penalty", 0.0) or 0.0),
        max_staves_per_measure=max_staves_per_measure,
        header_staff_cap_margin=header_staff_cap_margin,
        max_in_sys_measure_repeat=max_in_sys_repeat,
        max_lyrics_per_notehead=max_lyrics_per_notehead,
    )
    return cfg if cfg.active else None


@torch.no_grad()
def _init_decode_out_extra(
    model: Any,
    router_info: Dict[str, Any],
    batch_size: int,
    device: torch.device,
    *,
    batch_idx: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Build ``out_extra`` dict for ``band_bias_alpha`` / ``eos_progress_gate`` / ``enc_valid_mask`` / ``use_query_spatial_bias`` / ``coord_moments_fg``."""
    enc_vm = router_info.get("enc_valid_mask")
    has_enc_vm = enc_vm is not None and not bool(enc_vm.all().item())
    use_qsb = bool(getattr(getattr(model, "cfg", None), "use_query_spatial_bias", False))
    has_ca_moments = router_info.get("coord_moments_fg") is not None
    if (
        getattr(model, "band_bias_alpha", None) is None
        and getattr(model, "eos_progress_gate", None) is None
        and not has_enc_vm
        and not use_qsb
        and not has_ca_moments
    ):
        return None
    extra: Dict[str, Any] = {
        "sys_emitted_offset": torch.zeros(batch_size, dtype=torch.float32, device=device),
        "staves_emitted_offset": torch.zeros(batch_size, dtype=torch.float32, device=device),
    }

    def _slice_b(t: torch.Tensor) -> torch.Tensor:
        if batch_idx is not None and t.ndim >= 1 and int(t.shape[0]) > batch_idx:
            return t[batch_idx : batch_idx + 1]
        return t

    if (
        router_info.get("vprofile_sys_pred") is not None
        and router_info.get("vprofile_staves_pred") is not None
    ):
        vp_sys = _slice_b(router_info["vprofile_sys_pred"])
        vp_st = _slice_b(router_info["vprofile_staves_pred"])
        extra["vprofile_struct"] = (vp_sys, vp_st)
        extra["band_n_sys_est"] = vp_sys.detach()
    elif router_info.get("sys_count_pred") is not None:
        sc = router_info["sys_count_pred"]
        if isinstance(sc, torch.Tensor):
            extra["band_n_sys_est"] = _slice_b(sc).detach()
        else:
            vals = sc if isinstance(sc, (list, tuple)) else [sc]
            if batch_idx is not None and len(vals) > batch_idx:
                vals = [vals[batch_idx]]
            extra["band_n_sys_est"] = torch.tensor(
                [float(v) for v in vals], dtype=torch.float32, device=device
            )
    if router_info.get("mem_y_norm") is not None:
        extra["mem_y_norm"] = _slice_b(router_info["mem_y_norm"])
    if has_enc_vm and enc_vm is not None:
        extra["enc_valid_mask"] = _slice_b(enc_vm)
    if has_ca_moments:
        extra["coord_moments_fg"] = _slice_b(router_info["coord_moments_fg"])
    return extra


def _expand_decode_out_extra(
    base_extra: Optional[Dict[str, Any]],
    n_active: int,
    sys_counts: Sequence[int],
    staff_def_counts: Sequence[int],
    device: torch.device,
    *,
    include_ca_stats: bool = True,
) -> Optional[Dict[str, Any]]:
    """Expand a single-item ``out_extra`` to ``n_active`` beam hypotheses."""
    if base_extra is None:
        return None
    out: Dict[str, Any] = {
        "sys_emitted_offset": torch.tensor(sys_counts, dtype=torch.float32, device=device),
        "staves_emitted_offset": torch.tensor(staff_def_counts, dtype=torch.float32, device=device),
    }

    def _exp(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 1 and int(t.shape[0]) == 1 and n_active != 1:
            return t.expand(n_active, *t.shape[1:])
        return t

    if "vprofile_struct" in base_extra:
        vp_s, vp_st = base_extra["vprofile_struct"]
        out["vprofile_struct"] = (_exp(vp_s), _exp(vp_st))
    if "band_n_sys_est" in base_extra:
        out["band_n_sys_est"] = _exp(base_extra["band_n_sys_est"])
    if "mem_y_norm" in base_extra:
        out["mem_y_norm"] = _exp(base_extra["mem_y_norm"])
    if "enc_valid_mask" in base_extra:
        out["enc_valid_mask"] = _exp(base_extra["enc_valid_mask"])
    if include_ca_stats and "coord_moments_fg" in base_extra:
        out["coord_moments_fg"] = _exp(base_extra["coord_moments_fg"])
    return out


_THUMB_KV_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "_THUMB_KV_CTX", default=None
)


def _is_scale_id_one(scale_id: Optional[Any]) -> bool:
    if scale_id is None:
        return False
    try:
        if isinstance(scale_id, torch.Tensor):
            return int(scale_id.reshape(-1)[0].item()) == 1
        if isinstance(scale_id, (list, tuple)):
            return len(scale_id) > 0 and int(scale_id[0]) == 1
        return int(scale_id) == 1
    except (TypeError, ValueError, IndexError):
        return False


def _mem_seq_len(mem: Any) -> int:
    if isinstance(mem, (tuple, list)):
        if not mem:
            return 0
        t = mem[-1]
        return int(t.shape[1]) if isinstance(t, torch.Tensor) and t.ndim >= 2 else 0
    if isinstance(mem, torch.Tensor) and mem.ndim >= 2:
        return int(mem.shape[1])
    return 0


def _slice_mem_seq(mem: Any, k_keep: int) -> Any:
    if isinstance(mem, tuple):
        return tuple(t[:, :k_keep] for t in mem)
    if isinstance(mem, list):
        return [t[:, :k_keep] for t in mem]
    if isinstance(mem, torch.Tensor):
        return mem[:, :k_keep]
    return mem


def _normalize_coords_to_page(
    rinfo: Mapping[str, Any],
    k_len: int,
    device: torch.device,
    *,
    y_range_norm: Optional[Any] = None,
) -> Optional[torch.Tensor]:
    rc_page = rinfo.get("routed_coords_page")
    if isinstance(rc_page, torch.Tensor) and rc_page.ndim == 3:
        return rc_page[:, :k_len, :].to(device=device, dtype=torch.float32)
    rc = rinfo.get("routed_coords")
    if not isinstance(rc, torch.Tensor) or rc.ndim != 3:
        return None
    rc_s = rc[:, :k_len, :].to(device=device, dtype=torch.float32)
    grid_hw = rinfo.get("grid_hw") or (2, 2)
    gh = max(1, int(grid_hw[0]))
    gw = max(1, int(grid_hw[1]))
    yn = rc_s[..., 0] / float(max(1, gh - 1))
    xn = rc_s[..., 1] / float(max(1, gw - 1))
    if y_range_norm is not None:
        yr = (
            y_range_norm.to(device=device, dtype=torch.float32)
            if isinstance(y_range_norm, torch.Tensor)
            else torch.as_tensor(y_range_norm, device=device, dtype=torch.float32)
        )
        if yr.ndim == 1:
            y0, y1 = yr[0], yr[1]
        else:
            y0 = yr[:, 0].view(-1, 1)
            y1 = yr[:, 1].view(-1, 1)
        yn = y0 + yn * (y1 - y0)
    return torch.stack((yn.clamp(0.0, 1.0), xn.clamp(0.0, 1.0)), dim=-1)


def _fuse_thumb_and_band_memory(
    thumb_pack: Mapping[str, Any],
    band_mem: Any,
    band_aux: Any,
    band_rinfo: Any,
    *,
    y_range_norm: Optional[Any] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Concatenate ``[Thumb_mem (scale_id=0) || Band_m_mem (scale_id=1)]`` cleanly.

    Keeps total memory tokens ``<= max_mem_tokens`` (when configured), aligns
    ``coord_feat``, ``routed_coords_page``, ``enc_valid_mask``, and ``mem_y_norm``,
    and zeros ``m=0.0`` on all Thumb slots in ``coord_moments_fg`` so
    ``ca_xy_stats`` remains strictly foreground-band-only.
    """
    rinfo_b: Dict[str, Any] = dict(band_rinfo) if isinstance(band_rinfo, Mapping) else {}
    thumb_mem = thumb_pack.get("mem")
    thumb_rinfo_raw = thumb_pack.get("router_info")
    rinfo_t: Dict[str, Any] = dict(thumb_rinfo_raw) if isinstance(thumb_rinfo_raw, Mapping) else {}

    k_thumb = _mem_seq_len(thumb_mem)
    k_band = _mem_seq_len(band_mem)
    if k_thumb <= 0 or k_band <= 0:
        return band_mem, band_aux, rinfo_b
    if isinstance(thumb_mem, (tuple, list)) != isinstance(band_mem, (tuple, list)):
        return band_mem, band_aux, rinfo_b
    if isinstance(thumb_mem, (tuple, list)) and len(thumb_mem) != len(band_mem):
        return band_mem, band_aux, rinfo_b

    max_mem = thumb_pack.get("max_mem_tokens")
    k_thumb_eff = k_thumb
    k_band_eff = k_band
    if max_mem is not None:
        max_m = max(1, int(max_mem))
        if k_thumb_eff + k_band_eff > max_m:
            # Preserve band tokens first; trim excess from Thumb (fallback trims Band if needed).
            k_band_eff = min(k_band, max_m)
            k_thumb_eff = min(k_thumb, max(0, max_m - k_band_eff))
            if k_thumb_eff == 0:
                return _slice_mem_seq(band_mem, k_band_eff), band_aux, rinfo_b

    t_mem_s = _slice_mem_seq(thumb_mem, k_thumb_eff)
    b_mem_s = _slice_mem_seq(band_mem, k_band_eff)
    if isinstance(b_mem_s, (tuple, list)):
        fused_mem: Any = tuple(
            torch.cat([t_lvl.to(device=b_lvl.device, dtype=b_lvl.dtype), b_lvl], dim=1)
            for t_lvl, b_lvl in zip(t_mem_s, b_mem_s)
        )
        ref_t = fused_mem[-1]
    else:
        fused_mem = torch.cat([t_mem_s.to(device=b_mem_s.device, dtype=b_mem_s.dtype), b_mem_s], dim=1)
        ref_t = fused_mem

    B = int(ref_t.shape[0])
    dev = ref_t.device

    cf_t = rinfo_t.get("coord_feat")
    cf_b = rinfo_b.get("coord_feat")
    if isinstance(cf_t, torch.Tensor) and isinstance(cf_b, torch.Tensor):
        fused_rinfo_cf = torch.cat(
            [
                cf_t[:, :k_thumb_eff, :].to(device=dev, dtype=cf_b.dtype),
                cf_b[:, :k_band_eff, :].to(device=dev, dtype=cf_b.dtype),
            ],
            dim=1,
        )
        rinfo_b["coord_feat"] = fused_rinfo_cf
    elif cf_b is not None or cf_t is not None:
        # Incompatible coord_feat availability between Thumb and Band -> safe band-only fallback.
        return band_mem, band_aux, dict(band_rinfo) if isinstance(band_rinfo, Mapping) else {}

    t_coords_page = _normalize_coords_to_page(rinfo_t, k_thumb_eff, dev, y_range_norm=None)
    b_coords_page = _normalize_coords_to_page(rinfo_b, k_band_eff, dev, y_range_norm=y_range_norm)
    if t_coords_page is not None and b_coords_page is not None:
        rinfo_b["routed_coords_page"] = torch.cat([t_coords_page, b_coords_page], dim=1)
    rc_t = rinfo_t.get("routed_coords")
    rc_b = rinfo_b.get("routed_coords")
    if isinstance(rc_t, torch.Tensor) and isinstance(rc_b, torch.Tensor):
        rinfo_b["routed_coords"] = torch.cat(
            [
                rc_t[:, :k_thumb_eff, :].to(device=dev, dtype=rc_b.dtype),
                rc_b[:, :k_band_eff, :].to(device=dev, dtype=rc_b.dtype),
            ],
            dim=1,
        )
    elif "routed_coords_page" in rinfo_b:
        rinfo_b["routed_coords"] = rinfo_b["routed_coords_page"]

    vm_t = rinfo_t.get("enc_valid_mask")
    vm_b = rinfo_b.get("enc_valid_mask")
    vm_t_eff = (
        vm_t[:, :k_thumb_eff].to(device=dev, dtype=torch.bool)
        if isinstance(vm_t, torch.Tensor)
        else torch.ones((B, k_thumb_eff), device=dev, dtype=torch.bool)
    )
    vm_b_eff = (
        vm_b[:, :k_band_eff].to(device=dev, dtype=torch.bool)
        if isinstance(vm_b, torch.Tensor)
        else torch.ones((B, k_band_eff), device=dev, dtype=torch.bool)
    )
    fused_vm = torch.cat([vm_t_eff, vm_b_eff], dim=1)
    rinfo_b["enc_valid_mask"] = fused_vm
    rinfo_b["enc_valid_len"] = fused_vm.sum(dim=1).to(dtype=torch.long)

    my_t = rinfo_t.get("mem_y_norm")
    my_b = rinfo_b.get("mem_y_norm")
    if isinstance(my_t, torch.Tensor) or isinstance(my_b, torch.Tensor):
        my_t_eff = (
            my_t[:, :k_thumb_eff].to(device=dev, dtype=torch.float32)
            if isinstance(my_t, torch.Tensor)
            else (
                t_coords_page[..., 0]
                if t_coords_page is not None
                else torch.full((B, k_thumb_eff), 0.5, device=dev, dtype=torch.float32)
            )
        )
        my_b_eff = (
            my_b[:, :k_band_eff].to(device=dev, dtype=torch.float32)
            if isinstance(my_b, torch.Tensor)
            else (
                b_coords_page[..., 0]
                if b_coords_page is not None
                else torch.full((B, k_band_eff), 0.5, device=dev, dtype=torch.float32)
            )
        )
        rinfo_b["mem_y_norm"] = torch.cat([my_t_eff, my_b_eff], dim=1)

    band_cm = rinfo_b.get("coord_moments_fg")
    if isinstance(band_cm, torch.Tensor) and band_cm.ndim == 3:
        band_cm_s = band_cm[:, :k_band_eff, :].to(device=dev, dtype=torch.float32)
        thumb_zero_cm = torch.zeros(
            (int(band_cm_s.shape[0]), k_thumb_eff, int(band_cm_s.shape[2])),
            device=dev,
            dtype=band_cm_s.dtype,
        )
        rinfo_b["coord_moments_fg"] = torch.cat([thumb_zero_cm, band_cm_s], dim=1)

    rinfo_b["k_thumb"] = int(k_thumb_eff)
    rinfo_b["k_band"] = int(k_band_eff)
    rinfo_b["n_out"] = int(k_thumb_eff + k_band_eff)
    rinfo_b["used_thumb_kv"] = True
    return fused_mem, band_aux, rinfo_b


def _call_encode_image_raw(
    model: Any,
    images: torch.Tensor,
    enc_kwargs: Dict[str, Any],
) -> Any:
    """Invoke ``model.encode_image`` filtering optional kwargs only when unsupported."""
    try:
        return model.encode_image(images, **enc_kwargs)
    except TypeError:
        sig = inspect.signature(model.encode_image)
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            raise
        filtered = {k: v for k, v in enc_kwargs.items() if k in sig.parameters}
        if len(filtered) == len(enc_kwargs):
            raise
        return model.encode_image(images, **filtered)


def _encode_image_compat(
    model: Any,
    images: torch.Tensor,
    *,
    keep_ratio_override: Optional[float] = None,
    return_aux: bool = False,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
    thumb_kv: Optional[Dict[str, Any]] = None,
) -> Any:
    """Call ``model.encode_image`` forwarding ``scale_id`` / ``y_range_norm`` / ``want_ca_xy_stats`` only when provided."""
    enc_kwargs: Dict[str, Any] = dict(
        keep_ratio_override=keep_ratio_override,
        return_aux=return_aux,
    )
    if want_ca_xy_stats:
        enc_kwargs["want_ca_xy_stats"] = True
    if scale_id is not None:
        enc_kwargs["scale_id"] = (
            scale_id.to(device=images.device, dtype=torch.long)
            if isinstance(scale_id, torch.Tensor)
            else torch.as_tensor(scale_id, device=images.device, dtype=torch.long)
        )
    if y_range_norm is not None:
        enc_kwargs["y_range_norm"] = (
            y_range_norm.to(device=images.device, dtype=torch.float32)
            if isinstance(y_range_norm, torch.Tensor)
            else torch.as_tensor(y_range_norm, device=images.device, dtype=torch.float32)
        )
    active_thumb = thumb_kv if thumb_kv is not None else _THUMB_KV_CTX.get()
    if (
        active_thumb is not None
        and active_thumb.get("model") is model
        and _is_scale_id_one(scale_id)
    ):
        max_mem = active_thumb.get("max_mem_tokens")
        k_thumb = int(active_thumb.get("k_thumb", 0) or 0)
        router = _get_model_router(model)
        n_bg = int(getattr(router, "n_bg_summary", 0) or 0)
        band_cap = (int(max_mem) - k_thumb) if max_mem is not None else None
        cap_ctx = (
            override_max_mem_tokens(model, band_cap)
            if (band_cap is not None and band_cap > n_bg)
            else contextlib.nullcontext()
        )
        with cap_ctx:
            band_mem, band_aux, band_rinfo = _call_encode_image_raw(model, images, enc_kwargs)
        return _fuse_thumb_and_band_memory(
            active_thumb,
            band_mem,
            band_aux,
            band_rinfo,
            y_range_norm=y_range_norm,
        )
    return _call_encode_image_raw(model, images, enc_kwargs)


def _decode_tokens_step(
    model: Any,
    tgt_ids: torch.Tensor,
    *,
    out_extra: Optional[Dict[str, Any]] = None,
    return_sys_y: bool = False,
    **dec_kwargs: Any,
) -> Any:
    """Call ``model._decode_tokens_impl(..., out_extra=out_extra)`` when active, else ``model.decode_tokens``."""
    want_sys_y = bool(return_sys_y and getattr(model, "sys_y_head", None) is not None)
    if hasattr(model, "_decode_tokens_impl") and (out_extra is not None or want_sys_y):
        call_kwargs = dict(dec_kwargs)
        if want_sys_y:
            call_kwargs["return_aux"] = True
        logits, mtp_logits, sys_y, _text_logits, new_past_kvs = model._decode_tokens_impl(
            tgt_ids,
            apply_tok_dropout=False,
            out_extra=out_extra,
            **call_kwargs,
        )
        if return_sys_y:
            return logits, mtp_logits, sys_y, new_past_kvs
        return logits, mtp_logits, new_past_kvs
    logits, mtp_logits, new_past_kvs = model.decode_tokens(tgt_ids, **dec_kwargs)
    if return_sys_y:
        return logits, mtp_logits, None, new_past_kvs
    return logits, mtp_logits, new_past_kvs


def _attach_sys_y_norms_to_router_info(
    router_info: Dict[str, Any],
    seq: torch.Tensor,
    sys_y_traces: Sequence[Sequence[Optional[float]]],
    *,
    vocab_size: int,
    id_to_tok: Dict[int, str],
    bos_id: int,
    eos_id: int,
    pad_id: int,
    sys_id: int,
) -> None:
    """Extract per-system ``y_center`` predictions into ``router_info['sys_y_norms']``."""
    if not sys_y_traces:
        return
    B = int(seq.shape[0])
    cps_id = bekern_full.PREV_STATE_CLOSE_ID if _is_bekern_full_vocab(vocab_size) else None
    seq_lists = seq.detach().cpu().tolist()
    per_b = [
        _dflags.extract_sys_y_norms_from_trace(
            seq_lists[b],
            sys_y_traces[b],
            id_to_tok=id_to_tok,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            sys_id=sys_id,
            close_prev_state_id=cps_id,
        )
        for b in range(min(B, len(sys_y_traces)))
    ]
    if B == 1:
        if per_b and per_b[0] is not None:
            router_info["sys_y_norms"] = per_b[0]
    elif any(x is not None for x in per_b):
        router_info["sys_y_norms"] = per_b


def _apply_text_mode_gate_logits(
    row_l: torch.Tensor,
    text_open_ids: Sequence[int],
    gate_prob: Optional[float],
    conf_thresh: float,
) -> torch.Tensor:
    """Mask Layer 3 text-span open tokens when ``text_mode_gate`` probability is below threshold."""
    if not text_open_ids or gate_prob is None or gate_prob >= conf_thresh:
        return row_l
    out = row_l.clone()
    for tid in text_open_ids:
        if 0 <= tid < out.shape[-1]:
            out[tid] = float("-inf")
    return out


def generate_constrained(
    model: uni_omr.UniOMRNet,
    images: torch.Tensor,
    max_len: int = 1024,
    strict: bool = False,
    keep_ratio_override: Optional[float] = None,
    return_info: bool = False,
    decode_guard_cfg: Optional[_dflags.DecodeGuardConfig] = None,
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
    enforce_declared_staff_cap: bool = False,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
) -> Any:
    """KV-cached greedy decoding with per-item ``grammar.PrefixState`` masking.

    Resets ``PrefixState`` cleanly whenever ``SYS_ID`` (``<sys>``) is emitted,
    and falls back safely to unconstrained argmax if a mask ever empties.
    """
    has_sys_head = getattr(model, "sys_count_head", None) is not None
    need_aux = bool(
        has_sys_head
        or (
            decode_guard_cfg is not None
            and decode_guard_cfg.needs_expected_sys_count
            and expected_sys_count is None
        )
    )
    mem, aux_enc, router_info = _encode_image_compat(
        model,
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=need_aux,
        scale_id=scale_id,
        y_range_norm=y_range_norm,
        want_ca_xy_stats=want_ca_xy_stats,
    )
    coord_feat = router_info.get("coord_feat")
    B = int(images.shape[0])
    sys_preds = _extract_sys_count_pred(aux_enc, B)
    if sys_preds is not None:
        router_info["sys_count_pred"] = sys_preds[0] if B == 1 else sys_preds
    device = images.device
    vocab_size = int(model.cfg.vocab_size)
    pad_id, bos_id, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vocab_size)

    guards: Optional[List[_dflags.DecodeGuardState]] = None
    rest_ids: Tuple[int, ...] = ()
    barline_ids: Tuple[int, ...] = ()
    bar_rest_id: Optional[int] = tok_to_id.get("bar-rest")
    staff_id: Optional[int] = tok_to_id.get("<staff>")
    lyric_open_ids: Tuple[int, ...] = tuple(
        tok_to_id[t] for t in ("<sys_lyr>", "<lyr>") if t in tok_to_id
    )
    text_span_close_id: Optional[int] = tok_to_id.get("</text_span>")
    if decode_guard_cfg is not None and decode_guard_cfg.active:
        if decode_guard_cfg.needs_expected_sys_count:
            exp_counts, from_sys_pred = _resolve_expected_sys_counts_with_source(
                images, aux_enc, expected_sys_count
            )
        else:
            exp_counts, from_sys_pred = [None] * B, False
        guards = [
            _dflags.DecodeGuardState(
                decode_guard_cfg,
                expected_sys_count=exp_counts[b],
                expected_from_sys_count_pred=from_sys_pred,
                max_len=max_len,
            )
            for b in range(B)
        ]
        rest_ids = _rest_token_ids(tok_to_id)
        barline_ids = _barline_token_ids(tok_to_id)

    cur_ids = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
    past_kvs: Optional[Any] = (
        model.precompute_cross_kv(mem, coord_feat=coord_feat)
        if hasattr(model, "precompute_cross_kv")
        else None
    )
    finished = [False] * B
    states = [
        _make_grammar_state(
            vocab_size,
            strict=strict,
            vocab_map=tok_to_id,
            enforce_declared_staff_cap=enforce_declared_staff_cap,
        )
        for _ in range(B)
    ]
    out_tokens: List[torch.Tensor] = [cur_ids]
    can_decode_text = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "tok_emb_text", None) is not None
        and getattr(model, "lm_head_text", None) is not None
        and hasattr(model, "_decode_utf8_text_span")
    )
    _has_text_mode_gate = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "text_mode_gate", None) is not None
    )
    _text_open_ids_list: List[int] = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < vocab_size]
        if _has_text_mode_gate
        else []
    )
    _mode_gate_conf_thresh = float(getattr(model.cfg, "mode_gate_conf_thresh", 0.75))
    text_spans_per_batch: List[List[List[int]]] = [[] for _ in range(B)]
    pending_close = [False] * B
    staff_def_id: Optional[int] = tok_to_id.get("<staff-def>")
    gen_extra = _init_decode_out_extra(model, router_info, B, device)
    want_sys_y = getattr(model, "sys_y_head", None) is not None
    sys_y_traces: Optional[List[List[Optional[float]]]] = [[] for _ in range(B)] if want_sys_y else None
    want_ca = bool(want_ca_xy_stats and gen_extra is not None and gen_extra.get("coord_moments_fg") is not None)
    ca_xy_traces: Optional[List[List[List[float]]]] = [[] for _ in range(B)] if want_ca else None
    want_ca = bool(want_ca_xy_stats and gen_extra is not None and gen_extra.get("coord_moments_fg") is not None)
    ca_xy_traces: Optional[List[torch.Tensor]] = [] if want_ca else None

    for _ in range(max_len):
        dec_kwargs: Dict[str, Any] = dict(
            memory=mem if past_kvs is None else None,
            return_mtp=False,
            past_kvs=past_kvs,
            use_cache=True,
        )
        if past_kvs is None and coord_feat is not None:
            dec_kwargs["coord_feat"] = coord_feat
        if gen_extra is not None:
            gen_extra.pop("ca_xy_stats", None)
        logits, _, sys_y_step, past_kvs = _decode_tokens_step(
            model, cur_ids, out_extra=gen_extra, return_sys_y=True, **dec_kwargs
        )
        if ca_xy_traces is not None and gen_extra is not None:
            _ca_s = gen_extra.get("ca_xy_stats")
            if isinstance(_ca_s, torch.Tensor):
                ca_xy_traces.append(_ca_s[:, -1:, :].detach().float().cpu())
            else:
                ca_xy_traces.append(torch.zeros((B, 1, 4), dtype=torch.float32))
        if sys_y_traces is not None:
            if isinstance(sys_y_step, torch.Tensor) and sys_y_step.ndim == 2:
                _sy_vals = sys_y_step[:, -1].detach().float().cpu().tolist()
                for b in range(B):
                    sys_y_traces[b].append(None if finished[b] else float(_sy_vals[b]))
            else:
                for b in range(B):
                    sys_y_traces[b].append(None)
        if gen_extra is not None:
            cur_1d = cur_ids.squeeze(1)
            gen_extra["sys_emitted_offset"] = gen_extra["sys_emitted_offset"] + (
                cur_1d == sys_id
            ).to(torch.float32)
            if staff_def_id is not None:
                gen_extra["staves_emitted_offset"] = gen_extra["staves_emitted_offset"] + (
                    cur_1d == int(staff_def_id)
                ).to(torch.float32)
        step_logits = logits[:, -1, :].float().cpu()  # (B, V)
        gate_probs = getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
        if isinstance(gate_probs, torch.Tensor):
            gate_probs = gate_probs.float().cpu()
        next_ids: List[int] = []
        for b in range(B):
            if finished[b]:
                next_ids.append(pad_id)
                continue
            if can_decode_text and pending_close[b]:
                tok_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
                pending_close[b] = False
            else:
                row_l = (
                    _apply_decode_guard_logits(
                        step_logits[b],
                        guards[b],
                        eos_id=eos_id,
                        rest_ids=rest_ids,
                        bar_rest_id=bar_rest_id,
                        barline_ids=barline_ids,
                        sys_id=sys_id,
                        staff_id=staff_id,
                        allow_sys=(states[b].can_emit_sys() if states[b] is not None else True),
                        lyric_open_ids=lyric_open_ids,
                        text_span_close_id=text_span_close_id,
                    )
                    if guards is not None
                    else step_logits[b]
                )
                if _text_open_ids_list and gate_probs is not None and b < int(gate_probs.numel()):
                    row_l = _apply_text_mode_gate_logits(
                        row_l,
                        _text_open_ids_list,
                        float(gate_probs[b].item()),
                        _mode_gate_conf_thresh,
                    )
                tok_id = _select_constrained_token(row_l, states[b])
            next_ids.append(tok_id)
            if tok_id == eos_id:
                finished[b] = True
            else:
                states[b] = _advance_grammar_state(
                    states[b], tok_id, strict=strict, vocab_size=vocab_size
                )
                if guards is not None:
                    guards[b].update(id_to_tok.get(tok_id))
                if can_decode_text and tok_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                    mem_b = model._slice_mem_batch(mem, b)
                    coord_b = coord_feat[b : b + 1] if coord_feat is not None else None
                    past_kvs_b = model._slice_past_kvs_batch(past_kvs, b)
                    span_bytes = model._decode_utf8_text_span(
                        mem_b,
                        coord_b,
                        max_len=None,
                        past_kvs_b=past_kvs_b,
                        open_tok_id=int(tok_id),
                    )
                    text_spans_per_batch[b].append(span_bytes)
                    pending_close[b] = True

        next_tok = torch.tensor(next_ids, dtype=torch.long, device=device)
        out_tokens.append(next_tok.unsqueeze(1))
        if all(finished):
            break
        cur_ids = next_tok.unsqueeze(1)

    seq = torch.cat(out_tokens, dim=1)
    if ca_xy_traces is not None and ca_xy_traces:
        router_info["ca_xy_stats"] = torch.cat(ca_xy_traces, dim=1)
    if can_decode_text:
        router_info["text_spans"] = text_spans_per_batch[0] if B == 1 else text_spans_per_batch
    if sys_y_traces is not None:
        _attach_sys_y_norms_to_router_info(
            router_info,
            seq,
            sys_y_traces,
            vocab_size=vocab_size,
            id_to_tok=id_to_tok,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            sys_id=sys_id,
        )
    if return_info:
        return seq, router_info
    return seq


# ---------------------------------------------------------------------------
# 1b. Confidence-Gated ILMS Blank Decoding (Promoted i13-18b)
# ---------------------------------------------------------------------------

def build_canonical_blank_pil(max_dim: int) -> Image.Image:
    """Create a canonical A4-aspect warm-paper blank RGB page (encoded once per session)."""
    h = max(32, int(max_dim))
    w = max(64, int(round(h * 0.72)))
    return Image.new("RGB", (w, h), (242, 239, 230))


def apply_conf_gated_ilms_logits(
    logits_orig: torch.Tensor,
    logits_blank: Optional[torch.Tensor],
    *,
    alpha: float,
    conf_thr: float = 0.85,
    beta: float = 0.10,
    fsa_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool]:
    """Apply promoted ``i13-18b`` confidence-gated ILMS blank-prior subtraction.

    When ``max_prob >= conf_thr`` (default ``0.85``), leaves ``lo_masked``
    bit-identical and returns ``(lo_masked, False)`` without touching
    ``logits_blank``. Only on uncertain tokens (``max_prob < conf_thr``) does
    it compute ``(1 + alpha) * lo_masked - alpha * logits_blank`` with
    plausibility cutoff ``log_beta = log(beta)``.
    """
    lo = logits_orig.float()
    lo_masked = (lo + fsa_mask) if fsa_mask is not None else lo

    a = float(alpha)
    if a <= 0.0 or logits_blank is None:
        return lo_masked, False

    logp_o = F.log_softmax(lo_masked, dim=-1)
    max_logp = float(logp_o.max(dim=-1).values.item())
    log_conf_thr = math.log(max(1e-6, min(1.0, float(conf_thr))))
    if max_logp >= log_conf_thr:
        return lo_masked, False

    lr = logits_blank.float()
    plaus_cut = max_logp + math.log(max(1e-6, float(beta)))
    vcd_logits = (1.0 + a) * lo_masked - a * lr
    vcd_logits = vcd_logits.masked_fill(logp_o < plaus_cut, -1e9)
    if fsa_mask is not None:
        vcd_logits = vcd_logits + fsa_mask
    return vcd_logits, True


@torch.no_grad()
def generate_conf_gated_ilms(
    model: Any,
    images: torch.Tensor,
    mem_blank: Optional[Any],
    max_len: int = 1024,
    alpha: float = 0.40,
    conf_thr: float = 0.85,
    beta: float = 0.10,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    keep_ratio_override: Optional[float] = None,
    return_stats: bool = True,
    decode_guard_cfg: Optional[_dflags.DecodeGuardConfig] = None,
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
    enforce_declared_staff_cap: bool = False,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
) -> Any:
    """KV-cached greedy/FSA decoding with promoted ``i13-18b`` confidence-gated lazy ILMS.

    Encodes ``images`` once (B=1), skips the blank-LM decoder branch completely
    whenever ``max_prob >= conf_thr`` (guaranteeing ``0.000`` drift on confident
    tokens), and lazily catches up ``past_ref`` in a single parallel chunk pass
    only when an uncertain token triggers (``max_prob < conf_thr``).
    """
    if int(images.shape[0]) != 1:
        raise ValueError(
            f"generate_conf_gated_ilms expects batch size 1, got shape {tuple(images.shape)}"
        )

    has_sys_head = getattr(model, "sys_count_head", None) is not None
    need_aux = bool(
        has_sys_head
        or (
            decode_guard_cfg is not None
            and decode_guard_cfg.needs_expected_sys_count
            and expected_sys_count is None
        )
    )
    mem_orig, aux_enc, router_info = _encode_image_compat(
        model,
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=need_aux,
        scale_id=scale_id,
        y_range_norm=y_range_norm,
        want_ca_xy_stats=want_ca_xy_stats,
    )
    coord_feat = router_info.get("coord_feat")
    sys_preds = _extract_sys_count_pred(aux_enc, 1)
    if sys_preds is not None:
        router_info["sys_count_pred"] = sys_preds[0]
    mem_blank_val: Optional[Any] = mem_blank
    blank_coord_feat: Optional[torch.Tensor] = None
    blank_rinfo: Optional[Dict[str, Any]] = None
    if isinstance(mem_blank, tuple) and len(mem_blank) >= 2:
        mem_blank_val, blank_coord_feat = mem_blank[0], mem_blank[1]
        if len(mem_blank) >= 3 and isinstance(mem_blank[2], dict):
            blank_rinfo = mem_blank[2]

    device = images.device
    vocab_size = int(model.cfg.vocab_size)
    _, bos_id, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vocab_size)
    state = (
        _make_grammar_state(
            vocab_size,
            strict=strict_grammar,
            vocab_map=tok_to_id,
            enforce_declared_staff_cap=enforce_declared_staff_cap,
        )
        if use_grammar
        else None
    )
    guard_state: Optional[_dflags.DecodeGuardState] = None
    rest_ids: Tuple[int, ...] = ()
    barline_ids: Tuple[int, ...] = ()
    bar_rest_id: Optional[int] = tok_to_id.get("bar-rest")
    staff_id: Optional[int] = tok_to_id.get("<staff>")
    lyric_open_ids: Tuple[int, ...] = tuple(
        tok_to_id[t] for t in ("<sys_lyr>", "<lyr>") if t in tok_to_id
    )
    text_span_close_id: Optional[int] = tok_to_id.get("</text_span>")
    if decode_guard_cfg is not None and decode_guard_cfg.active:
        if decode_guard_cfg.needs_expected_sys_count:
            exp_list, from_sys_pred = _resolve_expected_sys_counts_with_source(
                images, aux_enc, expected_sys_count
            )
            exp_c = exp_list[0]
        else:
            exp_c, from_sys_pred = None, False
        guard_state = _dflags.DecodeGuardState(
            decode_guard_cfg,
            expected_sys_count=exp_c,
            expected_from_sys_count_pred=from_sys_pred,
            max_len=max_len,
        )
        rest_ids = _rest_token_ids(tok_to_id)
        barline_ids = _barline_token_ids(tok_to_id)

    out_ids: List[int] = [bos_id]
    past_orig: Optional[Any] = (
        model.precompute_cross_kv(mem_orig, coord_feat=coord_feat)
        if hasattr(model, "precompute_cross_kv")
        else None
    )
    past_ref: Optional[Any] = None
    ref_synced_len = 0

    use_ilms = (float(alpha) > 0.0) and (mem_blank_val is not None)
    log_conf_thr = math.log(max(1e-6, min(1.0, float(conf_thr))))

    n_uncertain = 0
    n_ilms_applied = 0
    n_changed = 0
    n_ref_calls = 0
    cur_id = bos_id
    fsa_mask_buf: Optional[torch.Tensor] = (
        torch.empty(vocab_size, dtype=torch.float32, device=device)
        if use_grammar and state is not None
        else None
    )
    can_decode_text = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "tok_emb_text", None) is not None
        and getattr(model, "lm_head_text", None) is not None
        and hasattr(model, "_decode_utf8_text_span")
    )
    _has_text_mode_gate = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "text_mode_gate", None) is not None
    )
    _text_open_ids_list: List[int] = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < vocab_size]
        if _has_text_mode_gate
        else []
    )
    _mode_gate_conf_thresh = float(getattr(model.cfg, "mode_gate_conf_thresh", 0.75))
    text_spans: List[List[int]] = []
    pending_close = False
    staff_def_id: Optional[int] = tok_to_id.get("<staff-def>")
    orig_extra = _init_decode_out_extra(model, router_info, 1, device)
    want_sys_y = getattr(model, "sys_y_head", None) is not None
    sys_y_trace: Optional[List[Optional[float]]] = [] if want_sys_y else None
    want_ca = bool(want_ca_xy_stats and orig_extra is not None and orig_extra.get("coord_moments_fg") is not None)
    ca_xy_trace: Optional[List[torch.Tensor]] = [] if want_ca else None
    blank_extra: Optional[Dict[str, Any]] = None
    if blank_rinfo is not None:
        blank_extra = _init_decode_out_extra(model, blank_rinfo, 1, device)
    elif (
        orig_extra is not None
        and orig_extra.get("mem_y_norm") is not None
        and isinstance(mem_blank_val, torch.Tensor)
        and mem_blank_val.ndim >= 2
        and int(orig_extra["mem_y_norm"].shape[1]) == int(mem_blank_val.shape[1])
    ):
        blank_extra = {
            "sys_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
            "staves_emitted_offset": torch.zeros(1, dtype=torch.float32, device=device),
            "mem_y_norm": orig_extra["mem_y_norm"],
        }

    for _ in range(int(max_len)):
        cur_t = torch.tensor([[cur_id]], dtype=torch.long, device=device)
        orig_kwargs: Dict[str, Any] = dict(
            memory=mem_orig if past_orig is None else None,
            return_mtp=False,
            past_kvs=past_orig,
            use_cache=True,
        )
        if past_orig is None and coord_feat is not None:
            orig_kwargs["coord_feat"] = coord_feat
        if orig_extra is not None:
            orig_extra.pop("ca_xy_stats", None)
        logits_o, _, sys_y_step, past_orig = _decode_tokens_step(
            model, cur_t, out_extra=orig_extra, return_sys_y=True, **orig_kwargs
        )
        if ca_xy_trace is not None and orig_extra is not None:
            _ca_o = orig_extra.get("ca_xy_stats")
            if isinstance(_ca_o, torch.Tensor):
                ca_xy_trace.append(_ca_o[:, -1:, :].detach().float().cpu())
            else:
                ca_xy_trace.append(torch.zeros((1, 1, 4), dtype=torch.float32))
        if sys_y_trace is not None:
            if isinstance(sys_y_step, torch.Tensor) and sys_y_step.ndim == 2:
                sys_y_trace.append(float(sys_y_step[0, -1].item()))
            else:
                sys_y_trace.append(None)
        if orig_extra is not None:
            if cur_id == sys_id:
                orig_extra["sys_emitted_offset"] = orig_extra["sys_emitted_offset"] + 1.0
            if staff_def_id is not None and cur_id == int(staff_def_id):
                orig_extra["staves_emitted_offset"] = orig_extra["staves_emitted_offset"] + 1.0
        gate_probs = getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
        if can_decode_text and pending_close:
            tok_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
            pending_close = False
        else:
            lo = logits_o[0, -1, :].float()
            if guard_state is not None:
                lo = _apply_decode_guard_logits(
                    lo,
                    guard_state,
                    eos_id=eos_id,
                    rest_ids=rest_ids,
                    bar_rest_id=bar_rest_id,
                    barline_ids=barline_ids,
                    sys_id=sys_id,
                    staff_id=staff_id,
                    allow_sys=(state.can_emit_sys() if (use_grammar and state is not None) else True),
                    lyric_open_ids=lyric_open_ids,
                    text_span_close_id=text_span_close_id,
                )
            if _text_open_ids_list and gate_probs is not None and int(gate_probs.numel()) > 0:
                lo = _apply_text_mode_gate_logits(
                    lo,
                    _text_open_ids_list,
                    float(gate_probs[0].item()),
                    _mode_gate_conf_thresh,
                )

            fsa_mask: Optional[torch.Tensor] = None
            if use_grammar and state is not None:
                allowed = _allowed_ids_for_state(state, vocab_size)
                if allowed:
                    assert fsa_mask_buf is not None
                    fsa_mask_buf.fill_(-1e9)
                    fsa_mask_buf[allowed] = 0.0
                    fsa_mask = fsa_mask_buf
                    lo_masked = lo + fsa_mask
                else:
                    lo_masked = lo
            else:
                lo_masked = lo

            greedy_tok = int(torch.argmax(lo_masked).item())
            tok_id = greedy_tok

            if use_ilms:
                logp_o = F.log_softmax(lo_masked, dim=-1)
                max_logp = float(logp_o[greedy_tok].item())
                if max_logp < log_conf_thr:
                    n_uncertain += 1
                    chunk_ids = out_ids[ref_synced_len:]
                    chunk_t = torch.tensor([chunk_ids], dtype=torch.long, device=device)
                    if past_ref is None and hasattr(model, "precompute_cross_kv"):
                        past_ref = model.precompute_cross_kv(
                            mem_blank_val, coord_feat=blank_coord_feat
                        )
                    ref_kwargs: Dict[str, Any] = dict(
                        memory=mem_blank_val if past_ref is None else None,
                        return_mtp=False,
                        past_kvs=past_ref,
                        use_cache=True,
                    )
                    if past_ref is None and blank_coord_feat is not None:
                        ref_kwargs["coord_feat"] = blank_coord_feat
                    logits_r, _, past_ref = _decode_tokens_step(
                        model, chunk_t, out_extra=blank_extra, **ref_kwargs
                    )
                    if blank_extra is not None:
                        n_sys_chunk = sum(1 for tid in chunk_ids if tid == sys_id)
                        if n_sys_chunk:
                            blank_extra["sys_emitted_offset"] = (
                                blank_extra["sys_emitted_offset"] + float(n_sys_chunk)
                            )
                        if staff_def_id is not None:
                            n_sd_chunk = sum(1 for tid in chunk_ids if tid == int(staff_def_id))
                            if n_sd_chunk:
                                blank_extra["staves_emitted_offset"] = (
                                    blank_extra["staves_emitted_offset"] + float(n_sd_chunk)
                                )
                    ref_synced_len = len(out_ids)
                    n_ref_calls += 1

                    lr = logits_r[0, -1, :].float()
                    vcd_logits, applied = apply_conf_gated_ilms_logits(
                        lo,
                        lr,
                        alpha=float(alpha),
                        conf_thr=float(conf_thr),
                        beta=float(beta),
                        fsa_mask=fsa_mask,
                    )
                    if applied:
                        n_ilms_applied += 1
                        tok_id = int(torch.argmax(vcd_logits).item())
                        if tok_id != greedy_tok:
                            n_changed += 1

        out_ids.append(tok_id)
        if tok_id == eos_id:
            break
        if use_grammar and state is not None:
            state = _advance_grammar_state(
                state, tok_id, strict=strict_grammar, vocab_size=vocab_size
            )
        if guard_state is not None:
            guard_state.update(id_to_tok.get(tok_id))
        if can_decode_text and tok_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
            mem_b = model._slice_mem_batch(mem_orig, 0)
            coord_b = coord_feat[0:1] if coord_feat is not None else None
            past_kvs_b = model._slice_past_kvs_batch(past_orig, 0)
            span_bytes = model._decode_utf8_text_span(
                mem_b,
                coord_b,
                max_len=None,
                past_kvs_b=past_kvs_b,
                open_tok_id=int(tok_id),
            )
            text_spans.append(span_bytes)
            pending_close = True
        cur_id = tok_id

    seq = torch.tensor([out_ids], dtype=torch.long, device=device)
    if ca_xy_trace is not None and ca_xy_trace:
        router_info["ca_xy_stats"] = torch.cat(ca_xy_trace, dim=1)
    if can_decode_text:
        router_info["text_spans"] = text_spans
    if sys_y_trace is not None:
        _attach_sys_y_norms_to_router_info(
            router_info,
            seq,
            [sys_y_trace],
            vocab_size=vocab_size,
            id_to_tok=id_to_tok,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            sys_id=sys_id,
        )
    n_steps = max(1, len(out_ids) - 1)
    stats = {
        "ilms_alpha": float(alpha),
        "ilms_conf_thr": float(conf_thr),
        "n_toks": len(out_ids),
        "n_uncertain": n_uncertain,
        "uncertain_frac": round(n_uncertain / n_steps, 4),
        "n_ilms_applied": n_ilms_applied,
        "n_ref_calls": n_ref_calls,
        "n_vcd_changed": n_changed,
        "router_info": router_info,
    }
    if return_stats:
        return seq, stats
    return seq


# ---------------------------------------------------------------------------
# 2. MTP-4 Self-Speculative Decoding (Exact Greedy Parity)
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_mtp_spec(
    model: uni_omr.UniOMRNet,
    images: torch.Tensor,
    max_len: int = 1024,
    use_grammar: bool = False,
    strict_grammar: bool = False,
    keep_ratio_override: Optional[float] = None,
    return_stats: bool = True,
    measure_beam_size: int = 0,
    max_bar_toks: int = 64,
    measure_beam_cap: Optional[int] = 4,
    measure_beam_lp: Optional[float] = 2.0,
    decode_guard_cfg: Optional[_dflags.DecodeGuardConfig] = None,
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
    enforce_declared_staff_cap: bool = False,
    use_mtp: bool = True,
    use_static_kv: bool = True,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
) -> Any:
    """MTP-k self-speculative KV-cached decoding using ``model.mtp_heads``.

    Drafts ``M = len(model.mtp_heads)`` lookahead tokens in parallel, verifies
    them in a single parallel KV-cached decoder forward pass, accepts the
    longest matching prefix (truncating KV cache cleanly to the accepted
    length), and guarantees exact token-for-token parity with standard greedy
    ``model.generate()`` (or ``generate_constrained()`` when ``use_grammar=True``).

    When ``measure_beam_size > 1``, tracks measure boundaries and, whenever an
    interior closed measure violates meter or cross-voice duration conservation,
    rewinds KV cache to the bar start, runs a ``measure_beam_size``-beam search
    scored by ``log_prob - 6.0 * meter_err - 4.0 * voice_err``, and resumes
    fast MTP-k decoding from the winning measure.

    Returns:
        ``(seq_ids, stats)`` when ``return_stats=True``, else ``seq_ids``.
    """
    t0 = time.perf_counter()
    B = int(images.shape[0])
    device = images.device
    vocab_size = int(model.cfg.vocab_size)
    pad_id, bos_id, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vocab_size)
    use_measure_beam = int(measure_beam_size) > 1

    # For B > 1 with measure-scoped beam search, run each item independently and pad.
    if use_measure_beam and B > 1:
        seqs_b: List[torch.Tensor] = []
        tot_prop = 0
        tot_acc = 0
        tot_passes = 0
        tot_triggers = 0
        tot_repaired = 0
        last_router_info: Dict[str, Any] = {}
        all_text_spans: List[List[List[int]]] = [[] for _ in range(B)]
        any_text_spans = False
        all_sys_preds: List[Any] = [None] * B
        any_sys_preds = False
        all_sys_y_norms: List[Any] = [None] * B
        any_sys_y_norms = False
        for b in range(B):
            s_b, st_b = generate_mtp_spec(
                model,
                images[b : b + 1],
                max_len=max_len,
                use_grammar=use_grammar,
                strict_grammar=strict_grammar,
                keep_ratio_override=keep_ratio_override,
                return_stats=True,
                measure_beam_size=measure_beam_size,
                max_bar_toks=max_bar_toks,
                measure_beam_cap=measure_beam_cap,
                measure_beam_lp=measure_beam_lp,
                decode_guard_cfg=decode_guard_cfg,
                expected_sys_count=(
                    expected_sys_count[b]
                    if isinstance(expected_sys_count, (list, tuple))
                    else expected_sys_count
                ),
                enforce_declared_staff_cap=enforce_declared_staff_cap,
                use_mtp=use_mtp,
                use_static_kv=use_static_kv,
                scale_id=(
                    scale_id[b : b + 1]
                    if isinstance(scale_id, torch.Tensor) and scale_id.ndim >= 1 and int(scale_id.shape[0]) == B
                    else scale_id
                ),
                y_range_norm=(
                    y_range_norm[b : b + 1]
                    if isinstance(y_range_norm, torch.Tensor) and y_range_norm.ndim >= 2 and int(y_range_norm.shape[0]) == B
                    else y_range_norm
                ),
                want_ca_xy_stats=want_ca_xy_stats,
            )
            seqs_b.append(s_b[0])
            tot_prop += int(st_b["draft_proposed"])
            tot_acc += int(st_b["draft_accepted"])
            tot_passes += int(st_b["verify_passes"])
            tot_triggers += int(st_b.get("measure_beam_triggers", 0))
            tot_repaired += int(st_b.get("measure_beam_repaired", 0))
            ri_b = st_b.get("router_info", {}) or {}
            last_router_info = ri_b
            if "text_spans" in ri_b:
                all_text_spans[b] = ri_b["text_spans"]
                any_text_spans = True
            if "sys_count_pred" in ri_b:
                all_sys_preds[b] = ri_b["sys_count_pred"]
                any_sys_preds = True
            if "sys_y_norms" in ri_b:
                all_sys_y_norms[b] = ri_b["sys_y_norms"]
                any_sys_y_norms = True
        merged_router_info = dict(last_router_info)
        if any_text_spans:
            merged_router_info["text_spans"] = all_text_spans
        if any_sys_preds:
            merged_router_info["sys_count_pred"] = all_sys_preds
        if any_sys_y_norms:
            merged_router_info["sys_y_norms"] = all_sys_y_norms
        max_out = max(int(s.shape[0]) for s in seqs_b)
        seq = torch.full((B, max_out), pad_id, dtype=torch.long, device=device)
        for b, s in enumerate(seqs_b):
            seq[b, : int(s.shape[0])] = s
        elapsed = max(1e-6, time.perf_counter() - t0)
        total_gen_toks = int((seq[:, 1:] != pad_id).sum().item())
        stats = {
            "mtp_k": 1 + (len(model.mtp_heads) if use_mtp else 0),
            "draft_proposed": tot_prop,
            "draft_accepted": tot_acc,
            "acceptance_rate": round(tot_acc / tot_prop, 6) if tot_prop > 0 else None,
            "verify_passes": tot_passes,
            "tokens_generated": total_gen_toks,
            "mean_tokens_per_pass": round(total_gen_toks / max(1, tot_passes), 3),
            "elapsed_secs": round(elapsed, 6),
            "tokens_per_sec": round(total_gen_toks / elapsed, 2),
            "measure_beam_triggers": tot_triggers,
            "measure_beam_repaired": tot_repaired,
            "router_info": merged_router_info,
        }
        return (seq, stats) if return_stats else seq

    has_sys_head = getattr(model, "sys_count_head", None) is not None
    need_aux = bool(
        has_sys_head
        or (
            decode_guard_cfg is not None
            and decode_guard_cfg.needs_expected_sys_count
            and expected_sys_count is None
        )
    )
    mem, aux_enc, router_info = _encode_image_compat(
        model,
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=need_aux,
        scale_id=scale_id,
        y_range_norm=y_range_norm,
        want_ca_xy_stats=want_ca_xy_stats,
    )
    coord_feat = router_info.get("coord_feat")
    sys_preds = _extract_sys_count_pred(aux_enc, B)
    if sys_preds is not None:
        router_info["sys_count_pred"] = sys_preds[0] if B == 1 else sys_preds
    n_mtp = len(model.mtp_heads) if use_mtp else 0

    guards: Optional[List[_dflags.DecodeGuardState]] = None
    rest_ids: Tuple[int, ...] = ()
    barline_ids: Tuple[int, ...] = ()
    bar_rest_id: Optional[int] = tok_to_id.get("bar-rest")
    staff_id: Optional[int] = tok_to_id.get("<staff>")
    lyric_open_ids: Tuple[int, ...] = tuple(
        tok_to_id[t] for t in ("<sys_lyr>", "<lyr>") if t in tok_to_id
    )
    text_span_close_id: Optional[int] = tok_to_id.get("</text_span>")
    if decode_guard_cfg is not None and decode_guard_cfg.active:
        if decode_guard_cfg.needs_expected_sys_count:
            exp_counts, from_sys_pred = _resolve_expected_sys_counts_with_source(
                images, aux_enc, expected_sys_count
            )
        else:
            exp_counts, from_sys_pred = [None] * B, False
        guards = [
            _dflags.DecodeGuardState(
                decode_guard_cfg,
                expected_sys_count=exp_counts[b],
                expected_from_sys_count_pred=from_sys_pred,
                max_len=max_len,
            )
            for b in range(B)
        ]
        rest_ids = _rest_token_ids(tok_to_id)
        barline_ids = _barline_token_ids(tok_to_id)

    bos = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
    if max_len <= 0:
        stats = {
            "mtp_k": 1 + n_mtp,
            "draft_proposed": 0,
            "draft_accepted": 0,
            "acceptance_rate": None,
            "verify_passes": 0,
            "tokens_generated": 0,
            "mean_tokens_per_pass": 0.0,
            "elapsed_secs": max(1e-6, time.perf_counter() - t0),
            "tokens_per_sec": 0.0,
            "measure_beam_triggers": 0,
            "measure_beam_repaired": 0,
            "router_info": router_info,
        }
        return (bos, stats) if return_stats else bos

    finished = [False] * B
    is_bekern_full = _is_bekern_full_vocab(vocab_size)
    can_decode_text = (
        is_bekern_full
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "tok_emb_text", None) is not None
        and getattr(model, "lm_head_text", None) is not None
        and hasattr(model, "_decode_utf8_text_span")
    )
    _has_text_mode_gate = (
        is_bekern_full
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "text_mode_gate", None) is not None
    )
    _text_open_ids_list: List[int] = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < vocab_size]
        if _has_text_mode_gate
        else []
    )
    _mode_gate_conf_thresh = float(getattr(model.cfg, "mode_gate_conf_thresh", 0.75))
    text_spans_per_batch: List[List[List[int]]] = [[] for _ in range(B)]
    pending_close = [False] * B
    states = (
        [
            _make_grammar_state(
                vocab_size,
                strict=strict_grammar,
                vocab_map=tok_to_id,
                enforce_declared_staff_cap=enforce_declared_staff_cap,
            )
            for _ in range(B)
        ]
        if (use_grammar or use_measure_beam)
        else None
    )
    staff_def_id: Optional[int] = tok_to_id.get("<staff-def>")
    out_ids: List[List[int]] = [[bos_id] * B]
    total_sys_counts: List[int] = [1 if bos_id == sys_id else 0] * B
    total_staves_counts: List[int] = [
        1 if (staff_def_id is not None and bos_id == int(staff_def_id)) else 0
    ] * B

    # Measure-scoped beam tracking state (B == 1 when use_measure_beam is True).
    bar_idx = 0
    bar_start_idx = 1
    bar_start_state: Optional[grammar.PrefixState] = (
        states[0].copy() if (use_measure_beam and states is not None) else None
    )
    bar_start_guard: Optional[_dflags.DecodeGuardState] = (
        guards[0].copy() if (use_measure_beam and guards is not None) else None
    )
    bar_start_n_spans: int = len(text_spans_per_batch[0]) if use_measure_beam else 0
    measure_beam_triggers = 0
    measure_beam_repaired = 0
    header_guard = (
        MeasureBeamHeaderGuard(max_triggers=measure_beam_cap)
        if use_measure_beam
        else None
    )

    def _pick_step(
        step_logits: torch.Tensor,
        gate_probs: Optional[torch.Tensor] = None,
    ) -> List[int]:
        def _prep_row(b: int) -> torch.Tensor:
            row_l = (
                _apply_decode_guard_logits(
                    step_logits[b],
                    guards[b],
                    eos_id=eos_id,
                    rest_ids=rest_ids,
                    bar_rest_id=bar_rest_id,
                    barline_ids=barline_ids,
                    sys_id=sys_id,
                    staff_id=staff_id,
                    allow_sys=(
                        states[b].can_emit_sys()
                        if (use_grammar and states is not None and states[b] is not None)
                        else True
                    ),
                    lyric_open_ids=lyric_open_ids,
                    text_span_close_id=text_span_close_id,
                )
                if guards is not None
                else step_logits[b]
            )
            if _text_open_ids_list and gate_probs is not None and b < int(gate_probs.numel()):
                row_l = _apply_text_mode_gate_logits(
                    row_l,
                    _text_open_ids_list,
                    float(gate_probs[b].item()),
                    _mode_gate_conf_thresh,
                )
            return row_l

        if can_decode_text and any(pending_close):
            forced: List[int] = []
            for b in range(B):
                if finished[b]:
                    forced.append(pad_id)
                elif pending_close[b]:
                    forced.append(bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID)
                else:
                    row_l = _prep_row(b)
                    if use_grammar and states is not None:
                        forced.append(_select_constrained_token(row_l, states[b]))
                    else:
                        forced.append(int(torch.argmax(row_l).item()))
            return forced
        if not use_grammar:
            if guards is None and not (_text_open_ids_list and gate_probs is not None):
                tok_list: List[int] = step_logits.argmax(dim=-1).tolist()
                for b in range(B):
                    if finished[b]:
                        tok_list[b] = pad_id
                return tok_list
            picked_ug: List[int] = []
            for b in range(B):
                if finished[b]:
                    picked_ug.append(pad_id)
                else:
                    picked_ug.append(int(torch.argmax(_prep_row(b)).item()))
            return picked_ug
        assert states is not None
        picked: List[int] = []
        for b in range(B):
            if finished[b]:
                picked.append(pad_id)
            else:
                picked.append(_select_constrained_token(_prep_row(b), states[b]))
        return picked

    def _commit_token(tok: List[int]) -> bool:
        """Append ``tok``, advance grammar state, and return True if measure-beam triggers."""
        nonlocal bar_idx, bar_start_idx, bar_start_state, bar_start_guard, bar_start_n_spans
        out_ids.append(list(tok))
        trigger_repair = False
        for b in range(B):
            tid = tok[b]
            if tid == sys_id:
                total_sys_counts[b] += 1
            if staff_def_id is not None and tid == int(staff_def_id):
                total_staves_counts[b] += 1
            if finished[b]:
                continue
            if tid == eos_id:
                finished[b] = True
                continue
            if guards is not None:
                guards[b].update(id_to_tok.get(tid))
            if states is None:
                continue
            if use_measure_beam and b == 0:
                tok_str = id_to_tok.get(tid)
                is_bar_close = tok_str in grammar.BAR_LIKES
                if is_bar_close:
                    bar_len = len(out_ids) - bar_start_idx
                    if (
                        bar_idx >= 1
                        and tok_str == "bar"
                        and 1 <= bar_len <= max_bar_toks
                    ):
                        meter_err, voice_err = _measure_violation_errors(states[0])
                        if header_guard is not None:
                            if header_guard.should_repair(states[0], meter_err, voice_err):
                                trigger_repair = True
                        elif meter_err > 1e-3 or voice_err > 1e-3:
                            trigger_repair = True
                    states[0] = _advance_grammar_state(
                        states[0], tid, strict=strict_grammar, vocab_size=vocab_size
                    )
                    if not trigger_repair:
                        bar_idx += 1
                        bar_start_idx = len(out_ids)
                        bar_start_state = states[0].copy()
                        bar_start_guard = guards[0].copy() if guards is not None else None
                        bar_start_n_spans = len(text_spans_per_batch[0])
                else:
                    states[0] = _advance_grammar_state(
                        states[0], tid, strict=strict_grammar, vocab_size=vocab_size
                    )
                    if tid == sys_id or states[0].header_open:
                        bar_start_idx = len(out_ids)
                        bar_start_state = states[0].copy()
                        bar_start_guard = guards[0].copy() if guards is not None else None
                        bar_start_n_spans = len(text_spans_per_batch[0])
            elif use_grammar:
                states[b] = _advance_grammar_state(
                    states[b], tid, strict=strict_grammar, vocab_size=vocab_size
                )
        return trigger_repair

    def _maybe_decode_text_spans(tok: List[int], cur_kv: Any) -> None:
        if not can_decode_text:
            return
        for b in range(B):
            if finished[b]:
                continue
            tid = tok[b]
            if pending_close[b] and tid == bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID:
                pending_close[b] = False
            elif tid in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                mem_b = model._slice_mem_batch(mem, b)
                coord_b = coord_feat[b : b + 1] if coord_feat is not None else None
                past_kvs_b = model._slice_past_kvs_batch(cur_kv, b)
                span_bytes = model._decode_utf8_text_span(
                    mem_b,
                    coord_b,
                    max_len=None,
                    past_kvs_b=past_kvs_b,
                    open_tok_id=tid,
                )
                text_spans_per_batch[b].append(span_bytes)
                pending_close[b] = True

    def _extract_drafts(mtp_logits_list: List[torch.Tensor], pos_idx: int) -> List[List[int]]:
        if not mtp_logits_list or (is_bekern_full and any(pending_close)):
            return []
        # Single batched argmax + single tiny (M, B) D2H transfer for all MTP heads.
        draft_mat: List[List[int]] = torch.stack(
            [m_logits[:, pos_idx, :].argmax(dim=-1) for m_logits in mtp_logits_list],
            dim=0,
        ).cpu().tolist()
        drafts_out: List[List[int]] = []
        for row in draft_mat:
            for b in range(B):
                if finished[b]:
                    row[b] = pad_id
            # Mitigation #6: stop MTP-4 speculative drafting at any music<->text mode-switch token.
            if is_bekern_full and any(
                (not finished[b]) and bekern_full.is_mode_switch_token(row[b])
                for b in range(B)
            ):
                break
            drafts_out.append(row)
        return drafts_out

    # Step 0 (prefill BOS): get first verified token + initial M drafts.
    gen_extra = _init_decode_out_extra(model, router_info, B, device)
    want_sys_y = getattr(model, "sys_y_head", None) is not None
    sys_y_traces: Optional[List[List[Optional[float]]]] = [[] for _ in range(B)] if want_sys_y else None
    want_ca = bool(want_ca_xy_stats and gen_extra is not None and gen_extra.get("coord_moments_fg") is not None)
    ca_xy_traces: Optional[List[List[List[float]]]] = [[] for _ in range(B)] if want_ca else None
    static_cap: Optional[int] = None
    if use_static_kv and hasattr(model, "precompute_cross_kv"):
        # Reserve room for BOS + max_len + MTP drafts + temporary UTF-8 text span.
        static_cap = int(max_len) + max(int(n_mtp), 4) + (264 if can_decode_text else 16)
    init_kvs: Optional[Any] = None
    if hasattr(model, "precompute_cross_kv"):
        if static_cap is not None:
            try:
                init_kvs = model.precompute_cross_kv(
                    mem, coord_feat=coord_feat, static_self_kv_capacity=static_cap
                )
            except TypeError:
                init_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat)
        else:
            init_kvs = model.precompute_cross_kv(mem, coord_feat=coord_feat)
    step0_kwargs: Dict[str, Any] = dict(
        memory=mem if init_kvs is None else None,
        return_mtp=(n_mtp > 0),
        past_kvs=init_kvs,
        use_cache=True,
    )
    if init_kvs is None and coord_feat is not None:
        step0_kwargs["coord_feat"] = coord_feat
    logits0, mtp0, sys_y0, past_kvs = _decode_tokens_step(
        model, bos, out_extra=gen_extra, return_sys_y=True, **step0_kwargs
    )
    if ca_xy_traces is not None and gen_extra is not None:
        _ca0 = gen_extra.get("ca_xy_stats")
        if isinstance(_ca0, torch.Tensor) and _ca0.ndim == 3:
            _ca0_list = _ca0[:, -1, :].detach().float().cpu().tolist()
            for b in range(B):
                ca_xy_traces[b].append(_ca0_list[b])
        else:
            for b in range(B):
                ca_xy_traces[b].append([0.0, 0.0, 0.0, 0.0])
    if sys_y_traces is not None:
        if isinstance(sys_y0, torch.Tensor) and sys_y0.ndim == 2:
            _s0_vals = sys_y0[:, -1].detach().float().cpu().tolist()
            for b in range(B):
                sys_y_traces[b].append(float(_s0_vals[b]))
        else:
            for b in range(B):
                sys_y_traces[b].append(None)
    base_cross_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = (
        _extract_cross_kvs(past_kvs, expand_beam=measure_beam_size)
        if use_measure_beam
        else []
    )

    gate0 = getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
    if isinstance(gate0, torch.Tensor):
        gate0 = gate0.float().cpu()
    cur_tok = _pick_step(logits0[:, -1, :].float().cpu(), gate_probs=gate0)
    _commit_token(cur_tok)
    _maybe_decode_text_spans(cur_tok, past_kvs)
    gen_len = 1
    _cur_is_msw = is_bekern_full and any(
        (not finished[b]) and bekern_full.is_mode_switch_token(cur_tok[b])
        for b in range(B)
    )
    drafts = _extract_drafts(mtp0, -1) if (n_mtp > 0 and not _cur_is_msw) else []

    draft_proposed = 0
    draft_accepted = 0
    verify_passes = 1  # counts prefill pass

    def _apply_measure_repair(cur_kv: List[Any]) -> None:
        nonlocal gen_len, past_kvs, cur_tok, drafts
        nonlocal bar_idx, bar_start_idx, bar_start_state, bar_start_guard, bar_start_n_spans
        nonlocal measure_beam_triggers, measure_beam_repaired
        assert states is not None and bar_start_state is not None
        measure_beam_triggers += 1
        orig_bar_toks = [row[0] for row in out_ids[bar_start_idx:]]
        kv_prefix = _materialize_past_kvs_prefix(cur_kv, bar_start_idx - 1)
        trigger_id = out_ids[bar_start_idx - 1][0]
        rem_steps = min(max_bar_toks, max_len - (bar_start_idx - 1))

        bar_start_sys_count = sum(1 for row in out_ids[: bar_start_idx - 1] if row[0] == sys_id)
        bar_start_staff_def_count = (
            sum(1 for row in out_ids[: bar_start_idx - 1] if row[0] == int(staff_def_id))
            if staff_def_id is not None
            else 0
        )
        best_toks, best_state, kv0, _ = _beam_repair_measure(
            model=model,
            kv_prefix=kv_prefix,
            base_cross_kvs=base_cross_kvs,
            trigger_id=trigger_id,
            bar_start_state=bar_start_state,
            beam_size=int(measure_beam_size),
            max_bar_toks=rem_steps,
            vocab_size=vocab_size,
            use_grammar=use_grammar,
            strict_grammar=strict_grammar,
            device=device,
            max_lp_drop=measure_beam_lp,
            base_extra=({k: v for k, v in gen_extra.items() if k not in ("coord_moments_fg", "ca_xy_stats")} if gen_extra is not None else None),
            bar_start_sys_count=bar_start_sys_count,
            bar_start_staff_def_count=bar_start_staff_def_count,
        )
        if best_toks is not None and best_state is not None:
            if best_toks != orig_bar_toks:
                measure_beam_repaired += 1
            out_ids[bar_start_idx:] = [[t] for t in best_toks]
            if sys_y_traces is not None:
                sys_y_traces[0] = sys_y_traces[0][:bar_start_idx]
            if ca_xy_traces is not None:
                ca_xy_traces[0] = ca_xy_traces[0][:bar_start_idx]
            total_sys_counts[0] = sum(1 for row in out_ids if row[0] == sys_id)
            if staff_def_id is not None:
                _sdef = int(staff_def_id)
                total_staves_counts[0] = sum(1 for row in out_ids if row[0] == _sdef)
            gen_len = len(out_ids) - 1
            states[0] = best_state
            if guards is not None and bar_start_guard is not None:
                guards[0] = bar_start_guard.copy()
                for _bt in best_toks:
                    if _bt != eos_id:
                        guards[0].update(id_to_tok.get(_bt))
            if can_decode_text:
                del text_spans_per_batch[0][bar_start_n_spans:]
                pending_close[0] = False
            if best_toks[-1] == eos_id:
                finished[0] = True
                past_kvs = kv0
                drafts = []
            else:
                if len(best_toks) > 1:
                    prefill_ids = torch.tensor(
                        [best_toks[:-1]], dtype=torch.long, device=device
                    )
                    prefill_extra = (
                        _expand_decode_out_extra(
                            gen_extra,
                            1,
                            [sum(1 for row in out_ids[:bar_start_idx] if row[0] == sys_id)],
                            [
                                sum(1 for row in out_ids[:bar_start_idx] if row[0] == int(staff_def_id))
                                if staff_def_id is not None
                                else 0
                            ],
                            device,
                        )
                        if gen_extra is not None
                        else None
                    )
                    _, _, prefill_sys_y, past_kvs = _decode_tokens_step(
                        model,
                        prefill_ids,
                        out_extra=prefill_extra,
                        return_sys_y=True,
                        memory=None,
                        return_mtp=False,
                        past_kvs=kv0,
                        use_cache=True,
                    )
                    if sys_y_traces is not None:
                        if isinstance(prefill_sys_y, torch.Tensor) and prefill_sys_y.ndim == 2:
                            sys_y_traces[0].extend(float(x) for x in prefill_sys_y[0].detach().float().cpu().tolist())
                        else:
                            sys_y_traces[0].extend([None] * len(best_toks[:-1]))
                    if ca_xy_traces is not None and prefill_extra is not None:
                        _pca = prefill_extra.get("ca_xy_stats")
                        if isinstance(_pca, torch.Tensor) and _pca.ndim == 3:
                            ca_xy_traces[0].extend(_pca[0].detach().float().cpu().tolist())
                        else:
                            ca_xy_traces[0].extend([[0.0, 0.0, 0.0, 0.0]] * len(best_toks[:-1]))
                else:
                    past_kvs = kv0
                cur_tok = [best_toks[-1]]
                drafts = []
        else:
            # Fallback: keep original greedy measure and resume cleanly.
            past_kvs = _truncate_past_kvs(cur_kv, len(out_ids) - 1)
            cur_tok = list(out_ids[-1])
            drafts = []

        bar_idx += 1
        bar_start_idx = len(out_ids)
        bar_start_state = states[0].copy()
        bar_start_guard = guards[0].copy() if guards is not None else None
        bar_start_n_spans = len(text_spans_per_batch[0])

    # Invariant at top of loop:
    #   - out_ids has [BOS, tok_1, ..., tok_{gen_len}]
    #   - past_kvs has length gen_len (covers [BOS, tok_1, ..., tok_{gen_len-1}])
    #   - cur_tok == tok_{gen_len} (verified & committed, not yet in past_kvs)
    #   - drafts has M speculative tokens for tok_{gen_len+1} .. tok_{gen_len+M}
    while gen_len < max_len and not all(finished):
        rem = max_len - gen_len
        m = min(len(drafts), rem - 1) if n_mtp > 0 else 0
        past_len = _past_kv_len(past_kvs)

        if m > 0:
            verify_ids = torch.tensor(
                [[cur_tok[b]] + [drafts[k][b] for k in range(m)] for b in range(B)],
                dtype=torch.long,
                device=device,
            )  # (B, 1 + m)
        else:
            verify_ids = torch.tensor(
                [[cur_tok[b]] for b in range(B)],
                dtype=torch.long,
                device=device,
            )  # (B, 1)

        if gen_extra is not None:
            # Compute exact emitted counts strictly before verify_ids (out_ids[:-1])
            # in O(B) on CPU without O(T^2) torch.cat allocations.
            if len(out_ids) > 1:
                prefix_sys = [
                    total_sys_counts[b] - (1 if cur_tok[b] == sys_id else 0)
                    for b in range(B)
                ]
                gen_extra["sys_emitted_offset"] = torch.tensor(
                    prefix_sys, dtype=torch.float32, device=device
                )
                if staff_def_id is not None:
                    _sdef = int(staff_def_id)
                    prefix_staves = [
                        total_staves_counts[b] - (1 if cur_tok[b] == _sdef else 0)
                        for b in range(B)
                    ]
                    gen_extra["staves_emitted_offset"] = torch.tensor(
                        prefix_staves, dtype=torch.float32, device=device
                    )
            else:
                gen_extra["sys_emitted_offset"] = torch.zeros(B, dtype=torch.float32, device=device)
                gen_extra["staves_emitted_offset"] = torch.zeros(B, dtype=torch.float32, device=device)
        if gen_extra is not None:
            gen_extra.pop("ca_xy_stats", None)
        v_logits, v_mtp, v_sys_y, new_past_kvs = _decode_tokens_step(
            model,
            verify_ids,
            out_extra=gen_extra,
            return_sys_y=True,
            memory=None,
            return_mtp=(n_mtp > 0),
            past_kvs=past_kvs,
            use_cache=True,
        )
        v_ca_cpu: Optional[List[List[List[float]]]] = (
            gen_extra["ca_xy_stats"].detach().float().cpu().tolist()
            if (ca_xy_traces is not None and gen_extra is not None and isinstance(gen_extra.get("ca_xy_stats"), torch.Tensor))
            else None
        )
        v_sys_y_cpu: Optional[List[List[float]]] = (
            v_sys_y.detach().float().cpu().tolist()
            if (sys_y_traces is not None and isinstance(v_sys_y, torch.Tensor) and v_sys_y.ndim == 2)
            else None
        )
        # Speed-11: move tiny (B, 1+m, V) logits to CPU once per verify pass so
        # _select_constrained_token hits its zero-allocation CPU fast path.
        v_logits_cpu = v_logits.float().cpu()
        v_gate_seq = getattr(model, "_last_text_gate_probs_seq", None) if _text_open_ids_list else None
        if isinstance(v_gate_seq, torch.Tensor):
            v_gate_seq = v_gate_seq.float().cpu()
        v_gate_last = getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
        if isinstance(v_gate_last, torch.Tensor):
            v_gate_last = v_gate_last.float().cpu()
        verify_passes += 1
        draft_proposed += m

        def _record_sys_y_col(col_idx: int) -> None:
            if sys_y_traces is not None:
                for _b in range(B):
                    if finished[_b]:
                        sys_y_traces[_b].append(None)
                    elif v_sys_y_cpu is not None and _b < len(v_sys_y_cpu) and col_idx < len(v_sys_y_cpu[_b]):
                        sys_y_traces[_b].append(float(v_sys_y_cpu[_b][col_idx]))
                    else:
                        sys_y_traces[_b].append(None)
            if ca_xy_traces is not None:
                for _b in range(B):
                    if finished[_b]:
                        ca_xy_traces[_b].append([0.0, 0.0, 0.0, 0.0])
                    elif v_ca_cpu is not None and _b < len(v_ca_cpu) and col_idx < len(v_ca_cpu[_b]):
                        ca_xy_traces[_b].append(v_ca_cpu[_b][col_idx])
                    else:
                        ca_xy_traces[_b].append([0.0, 0.0, 0.0, 0.0])

        n_acc = 0
        mismatched = False
        for j in range(m):
            gate_j = (
                v_gate_seq[:, j]
                if (v_gate_seq is not None and v_gate_seq.ndim == 2 and j < int(v_gate_seq.shape[1]))
                else None
            )
            target_j = _pick_step(v_logits_cpu[:, j, :], gate_probs=gate_j)
            draft_j = drafts[j]
            # For already-finished items, force draft_j == pad_id so they match target_j.
            if any(finished):
                draft_j = [pad_id if finished[b] else draft_j[b] for b in range(B)]

            _record_sys_y_col(j)
            if target_j == draft_j:
                trig = _commit_token(draft_j)
                gen_len += 1
                n_acc += 1
                draft_accepted += 1
                if trig:
                    _apply_measure_repair(new_past_kvs)
                    mismatched = True
                    break
                if all(finished):
                    past_kvs = _truncate_past_kvs(new_past_kvs, past_len + 1 + n_acc)
                    mismatched = True
                    break
            else:
                # First mismatch at draft j: commit corrected target_j and truncate KV cache.
                trig = _commit_token(target_j)
                gen_len += 1
                if trig:
                    _apply_measure_repair(new_past_kvs)
                else:
                    cur_tok = target_j
                    past_kvs = _truncate_past_kvs(new_past_kvs, past_len + 1 + n_acc)
                    _maybe_decode_text_spans(cur_tok, past_kvs)
                    _is_msw = is_bekern_full and any(
                        (not finished[b]) and bekern_full.is_mode_switch_token(cur_tok[b])
                        for b in range(B)
                    )
                    drafts = _extract_drafts(v_mtp, j) if (n_mtp > 0 and not _is_msw) else []
                mismatched = True
                break

        if not mismatched and not all(finished):
            # All m drafts matched: emit the free bonus token from position m!
            gate_m = (
                v_gate_seq[:, m]
                if (v_gate_seq is not None and v_gate_seq.ndim == 2 and m < int(v_gate_seq.shape[1]))
                else v_gate_last
            )
            bonus_tok = _pick_step(v_logits_cpu[:, m, :], gate_probs=gate_m)
            _record_sys_y_col(m)
            trig = _commit_token(bonus_tok)
            gen_len += 1
            if trig:
                _apply_measure_repair(new_past_kvs)
            else:
                cur_tok = bonus_tok
                past_kvs = new_past_kvs
                _maybe_decode_text_spans(cur_tok, past_kvs)
                _is_msw = is_bekern_full and any(
                    (not finished[b]) and bekern_full.is_mode_switch_token(cur_tok[b])
                    for b in range(B)
                )
                drafts = _extract_drafts(v_mtp, m) if (n_mtp > 0 and not _is_msw) else []

    elapsed = max(1e-6, time.perf_counter() - t0)
    seq = torch.tensor(out_ids, dtype=torch.long, device=device).transpose(0, 1).contiguous()
    if ca_xy_traces is not None:
        max_ca_t = max((len(c) for c in ca_xy_traces), default=0)
        if max_ca_t > 0:
            ca_t = torch.zeros((B, max_ca_t, 4), dtype=torch.float32)
            for _b, _c in enumerate(ca_xy_traces):
                if _c:
                    ca_t[_b, : len(_c)] = torch.tensor(_c, dtype=torch.float32)
            router_info["ca_xy_stats"] = ca_t
        else:
            router_info["ca_xy_stats"] = torch.zeros((B, 0, 4), dtype=torch.float32)
    if can_decode_text:
        router_info["text_spans"] = text_spans_per_batch[0] if B == 1 else text_spans_per_batch
    if sys_y_traces is not None:
        _attach_sys_y_norms_to_router_info(
            router_info,
            seq,
            sys_y_traces,
            vocab_size=vocab_size,
            id_to_tok=id_to_tok,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            sys_id=sys_id,
        )
    # Count non-PAD generated tokens (excluding BOS).
    total_gen_toks = sum(1 for row in out_ids[1:] for tid in row if tid != pad_id)

    stats = {
        "mtp_k": 1 + n_mtp,
        "draft_proposed": int(draft_proposed),
        "draft_accepted": int(draft_accepted),
        "acceptance_rate": round(draft_accepted / draft_proposed, 6) if draft_proposed > 0 else None,
        "verify_passes": int(verify_passes),
        "tokens_generated": total_gen_toks,
        "mean_tokens_per_pass": round(total_gen_toks / max(1, verify_passes), 3),
        "elapsed_secs": round(elapsed, 6),
        "tokens_per_sec": round(total_gen_toks / elapsed, 2),
        "measure_beam_triggers": int(measure_beam_triggers),
        "measure_beam_repaired": int(measure_beam_repaired),
        "measure_beam_header_guard_tripped": bool(header_guard.tripped) if header_guard is not None else False,
        "router_info": router_info,
    }
    if return_stats:
        return seq, stats
    return seq


# ---------------------------------------------------------------------------
# 2b. KV-Cached, Length-Normalized, FSA-Grammar-Constrained Beam Search
# ---------------------------------------------------------------------------

def _reorder_beam_kvs(
    past_kvs: Any,
    parent_idx: torch.Tensor,
    base_cross_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
) -> Any:
    """Gather decoder self-attention KV cache for surviving beam parents.

    Reuses pre-expanded contiguous cross-attention K/V slices (zero re-projection).
    Supports both Iter-15 YOCO-CLA dict caches and legacy per-layer list caches.
    """
    n_active = int(parent_idx.shape[0])
    if isinstance(past_kvs, dict):
        reordered_self: List[Any] = []
        for sb in past_kvs["self_banks"]:
            if sb is None:
                reordered_self.append(None)
            else:
                k_self, v_self = sb.view() if _is_static_self_kv(sb) else sb
                reordered_self.append((
                    k_self.index_select(0, parent_idx),
                    v_self.index_select(0, parent_idx),
                ))
        reordered_cross = [
            (ck[:n_active], cv[:n_active]) for ck, cv in base_cross_kvs
        ]
        return {
            "self_banks": reordered_self,
            "cross_banks": reordered_cross,
        }
    reordered: List[Any] = []
    for layer_idx, (self_kv, _) in enumerate(past_kvs):
        k_cross_base, v_cross_base = base_cross_kvs[layer_idx]
        if self_kv is None:
            reordered_self_kv = None
        else:
            k_self, v_self = self_kv.view() if _is_static_self_kv(self_kv) else self_kv
            reordered_self_kv = (
                k_self.index_select(0, parent_idx),
                v_self.index_select(0, parent_idx),
            )
        reordered.append(
            (
                reordered_self_kv,
                (
                    k_cross_base[:n_active],
                    v_cross_base[:n_active],
                ),
            )
        )
    return reordered


def _beam_norm_score(raw_score: float, length: int, length_penalty: float) -> float:
    if length_penalty == 0.0:
        return raw_score
    return raw_score / (float(max(1, length)) ** length_penalty)


@torch.no_grad()
def generate_beam(
    model: uni_omr.UniOMRNet,
    images: torch.Tensor,
    max_len: int = 1024,
    beam_size: int = 3,
    length_penalty: float = 0.6,
    use_grammar: bool = True,
    strict_grammar: bool = False,
    keep_ratio_override: Optional[float] = None,
    return_info: bool = False,
    decode_guard_cfg: Optional[_dflags.DecodeGuardConfig] = None,
    expected_sys_count: Optional[Union[float, Sequence[float]]] = None,
    enforce_declared_staff_cap: bool = False,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
) -> Any:
    """KV-cached, length-normalized, FSA-grammar-constrained beam search.

    Encodes ``images`` once via ``model.encode_image``, pre-expands cross-attn
    K/V caches once per item, and batches all active beams in a single
    KV-cached ``model.decode_tokens`` pass per step.

    When ``beam_size == 1`` and ``use_grammar=True``, matches
    ``generate_constrained()`` token-for-token.
    """
    if beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam_size}")

    has_sys_head = getattr(model, "sys_count_head", None) is not None
    need_aux = bool(
        has_sys_head
        or (
            decode_guard_cfg is not None
            and decode_guard_cfg.needs_expected_sys_count
            and expected_sys_count is None
        )
    )
    mem, aux_enc, router_info = _encode_image_compat(
        model,
        images,
        keep_ratio_override=keep_ratio_override,
        return_aux=need_aux,
        scale_id=scale_id,
        y_range_norm=y_range_norm,
        want_ca_xy_stats=want_ca_xy_stats,
    )
    coord_feat = router_info.get("coord_feat")
    B = int(images.shape[0])
    sys_preds = _extract_sys_count_pred(aux_enc, B)
    if sys_preds is not None:
        router_info["sys_count_pred"] = sys_preds[0] if B == 1 else sys_preds
    device = images.device
    vocab_size = int(model.cfg.vocab_size)
    pad_id, bos_id, eos_id, sys_id, tok_to_id, id_to_tok = _vocab_spec(vocab_size)
    if decode_guard_cfg is not None and decode_guard_cfg.needs_expected_sys_count:
        exp_counts, from_sys_pred = _resolve_expected_sys_counts_with_source(
            images, aux_enc, expected_sys_count
        )
    else:
        exp_counts, from_sys_pred = [None] * B, False
    rest_ids = (
        _rest_token_ids(tok_to_id)
        if (decode_guard_cfg is not None and decode_guard_cfg.active)
        else ()
    )
    barline_ids = (
        _barline_token_ids(tok_to_id)
        if (decode_guard_cfg is not None and decode_guard_cfg.active)
        else ()
    )
    bar_rest_id: Optional[int] = tok_to_id.get("bar-rest")
    staff_id: Optional[int] = tok_to_id.get("<staff>")
    lyric_open_ids: Tuple[int, ...] = tuple(
        tok_to_id[t] for t in ("<sys_lyr>", "<lyr>") if t in tok_to_id
    )
    text_span_close_id: Optional[int] = tok_to_id.get("</text_span>")

    if max_len <= 0:
        seq = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        return (seq, router_info) if return_info else seq

    can_decode_text = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "tok_emb_text", None) is not None
        and getattr(model, "lm_head_text", None) is not None
        and hasattr(model, "_decode_utf8_text_span")
    )
    _has_text_mode_gate = (
        _is_bekern_full_vocab(vocab_size)
        and bool(getattr(model.cfg, "bekern_full", False))
        and getattr(model, "text_mode_gate", None) is not None
    )
    _text_open_ids_list: List[int] = (
        [tid for tid in sorted(bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS) if tid < vocab_size]
        if _has_text_mode_gate
        else []
    )
    _mode_gate_conf_thresh = float(getattr(model.cfg, "mode_gate_conf_thresh", 0.75))
    text_spans_per_batch: List[List[List[int]]] = [[] for _ in range(B)]
    want_sys_y = getattr(model, "sys_y_head", None) is not None
    sys_y_traces: Optional[List[List[Optional[float]]]] = [[] for _ in range(B)] if want_sys_y else None
    want_ca = bool(want_ca_xy_stats and router_info.get("coord_moments_fg") is not None)
    ca_xy_traces: Optional[List[List[List[float]]]] = [[] for _ in range(B)] if want_ca else None

    best_seqs: List[List[int]] = []
    lp_exp = float(length_penalty)

    for b in range(B):
        if isinstance(mem, (tuple, list)):
            mem_b: Any = tuple(m[b : b + 1] for m in mem)
        else:
            mem_b = mem[b : b + 1]  # (1, L_mem, D)
        coord_feat_b = coord_feat[b : b + 1] if coord_feat is not None else None
        bos_b = torch.full((1, 1), bos_id, dtype=torch.long, device=device)

        # Prefill BOS once to populate cross-attn K/V cache.
        init_kvs0: Optional[Any] = (
            model.precompute_cross_kv(mem_b, coord_feat=coord_feat_b)
            if hasattr(model, "precompute_cross_kv")
            else None
        )
        staff_def_id: Optional[int] = tok_to_id.get("<staff-def>")
        base_extra_b = _init_decode_out_extra(model, router_info, 1, device, batch_idx=b)
        prefill_kwargs: Dict[str, Any] = dict(
            memory=mem_b if init_kvs0 is None else None,
            return_mtp=False,
            past_kvs=init_kvs0,
            use_cache=True,
        )
        if init_kvs0 is None and coord_feat_b is not None:
            prefill_kwargs["coord_feat"] = coord_feat_b
        if base_extra_b is not None:
            base_extra_b.pop("ca_xy_stats", None)
        logits0, _, sys_y0, past_kvs0 = _decode_tokens_step(
            model, bos_b, out_extra=base_extra_b, return_sys_y=True, **prefill_kwargs
        )
        s0_val: Optional[float] = (
            float(sys_y0[0, -1].item())
            if (want_sys_y and isinstance(sys_y0, torch.Tensor) and sys_y0.ndim == 2)
            else None
        )
        ca0_val: List[float] = (
            base_extra_b["ca_xy_stats"][0, -1, :].detach().float().cpu().tolist()
            if (want_ca and base_extra_b is not None and isinstance(base_extra_b.get("ca_xy_stats"), torch.Tensor))
            else [0.0, 0.0, 0.0, 0.0]
        )
        step_gate_probs = getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
        if isinstance(step_gate_probs, torch.Tensor):
            step_gate_probs = step_gate_probs.float().cpu()

        # Pre-expand cross-attn K/V once to (beam_size, H, L_mem, D_h) contiguous
        # so slicing [:n_active] is zero-copy and safe on all SDPA backends.
        base_cross_kvs = _extract_cross_kvs(past_kvs0, expand_beam=beam_size)

        # Active beam tuples: (tokens, raw_score, grammar_state, guard_state, pending_close, text_spans, sys_y_trace, ca_trace)
        init_state = (
            _make_grammar_state(
                vocab_size,
                strict=strict_grammar,
                vocab_map=tok_to_id,
                enforce_declared_staff_cap=enforce_declared_staff_cap,
            )
            if use_grammar
            else None
        )
        init_guard = (
            _dflags.DecodeGuardState(
                decode_guard_cfg,
                expected_sys_count=exp_counts[b],
                expected_from_sys_count_pred=from_sys_pred,
                max_len=max_len,
            )
            if (decode_guard_cfg is not None and decode_guard_cfg.active)
            else None
        )
        active_beams: List[
            Tuple[
                List[int],
                float,
                Optional[grammar.PrefixState],
                Optional[_dflags.DecodeGuardState],
                bool,
                List[List[int]],
                List[Optional[float]],
                List[List[float]],
            ]
        ] = [([], 0.0, init_state, init_guard, False, [], [s0_val] if want_sys_y else [], [ca0_val] if want_ca else [])]
        # Completed beam tuples: (norm_score, raw_score, tokens, text_spans, sys_y_trace, ca_trace)
        finished_beams: List[Tuple[float, float, List[int], List[List[int]], List[Optional[float]], List[List[float]]]] = []

        step_logits = logits0[:, -1, :].float().cpu()  # (1, V)
        past_kvs: List[Any] = past_kvs0

        for step_idx in range(max_len):
            step_sys_y: Optional[List[float]] = None
            step_ca_xy: Optional[List[List[float]]] = None
            if step_idx > 0:
                cur_ids = torch.tensor(
                    [[beam_toks[-1]] for beam_toks, _, _, _, _, _, _, _ in active_beams],
                    dtype=torch.long,
                    device=device,
                )
                beam_extra = (
                    _expand_decode_out_extra(
                        base_extra_b,
                        len(active_beams),
                        [sum(1 for t in bt[:-1] if t == sys_id) for bt, _, _, _, _, _, _, _ in active_beams],
                        [
                            sum(1 for t in bt[:-1] if staff_def_id is not None and t == staff_def_id)
                            for bt, _, _, _, _, _, _, _ in active_beams
                        ],
                        device,
                    )
                    if base_extra_b is not None
                    else None
                )
                logits, _, sys_y_step, past_kvs = _decode_tokens_step(
                    model,
                    cur_ids,
                    out_extra=beam_extra,
                    return_sys_y=True,
                    memory=None,
                    return_mtp=False,
                    past_kvs=past_kvs,
                    use_cache=True,
                )
                if want_sys_y and isinstance(sys_y_step, torch.Tensor) and sys_y_step.ndim == 2:
                    step_sys_y = [float(x) for x in sys_y_step[:, -1].detach().float().cpu().tolist()]
                if want_ca and beam_extra is not None and isinstance(beam_extra.get("ca_xy_stats"), torch.Tensor):
                    step_ca_xy = beam_extra["ca_xy_stats"][:, -1, :].detach().float().cpu().tolist()
                step_logits = logits[:, -1, :].float().cpu()  # (n_active, V)
                step_gate_probs = (
                    getattr(model, "_last_text_gate_prob", None) if _text_open_ids_list else None
                )
                if isinstance(step_gate_probs, torch.Tensor):
                    step_gate_probs = step_gate_probs.float().cpu()

            has_guard = decode_guard_cfg is not None and decode_guard_cfg.active
            has_gate = bool(_text_open_ids_list and step_gate_probs is not None)
            if has_guard or has_gate:
                adj_rows = []
                for i, (_, _, beam_state, beam_guard, _, _, _, _) in enumerate(active_beams):
                    row_l = (
                        _apply_decode_guard_logits(
                            step_logits[i],
                            beam_guard,
                            eos_id=eos_id,
                            rest_ids=rest_ids,
                            bar_rest_id=bar_rest_id,
                            barline_ids=barline_ids,
                            sys_id=sys_id,
                            staff_id=staff_id,
                            allow_sys=(
                                beam_state.can_emit_sys()
                                if (use_grammar and beam_state is not None)
                                else True
                            ),
                            lyric_open_ids=lyric_open_ids,
                            text_span_close_id=text_span_close_id,
                        )
                        if has_guard
                        else step_logits[i]
                    )
                    if has_gate and step_gate_probs is not None and i < int(step_gate_probs.numel()):
                        row_l = _apply_text_mode_gate_logits(
                            row_l,
                            _text_open_ids_list,
                            float(step_gate_probs[i].item()),
                            _mode_gate_conf_thresh,
                        )
                    adj_rows.append(row_l)
                step_logits_eff = torch.stack(adj_rows, dim=0)
            else:
                step_logits_eff = step_logits
            step_log_probs = F.log_softmax(step_logits_eff.float(), dim=-1)  # (n_active, V)

            # Collect top candidates across all active beams.
            # Tuple: (norm_score, raw_score, parent_beam_idx, tok_id)
            candidates: List[Tuple[float, float, int, int]] = []
            k_per_beam = 1 if beam_size == 1 else min(vocab_size, beam_size + 1)

            for i, (beam_toks, beam_score, beam_state, _, beam_pending_close, _, _, _) in enumerate(active_beams):
                next_len = len(beam_toks) + 1
                row_logits = step_logits_eff[i]
                row_lp = step_log_probs[i]

                if can_decode_text and beam_pending_close:
                    close_id = bekern_full.TEXT_SPAN_CLOSE_TOKEN_ID
                    raw_s = beam_score + float(row_lp[close_id].item())
                    norm_s = _beam_norm_score(raw_s, next_len, lp_exp)
                    candidates.append((norm_s, raw_s, i, close_id))
                    continue

                used_mask = False
                if use_grammar and beam_state is not None:
                    allowed = _allowed_ids_for_state(beam_state, vocab_size)
                    if allowed:
                        top_pairs = _topk_allowed_log_probs(row_logits, row_lp, allowed, k_per_beam)
                        if top_pairs is not None:
                            added = 0
                            for val_f, tok_id in top_pairs:
                                if not math.isfinite(val_f):
                                    continue
                                raw_s = beam_score + val_f
                                norm_s = _beam_norm_score(raw_s, next_len, lp_exp)
                                candidates.append((norm_s, raw_s, i, tok_id))
                                added += 1
                            if added > 0:
                                used_mask = True

                if not used_mask:
                    k_take = min(k_per_beam, vocab_size)
                    top_vals, top_ids = torch.topk(row_lp, k=k_take, dim=-1)
                    for val_t, tid_t in zip(top_vals.tolist(), top_ids.tolist()):
                        val_f = float(val_t)
                        if not math.isfinite(val_f):
                            continue
                        tok_id = int(tid_t)
                        raw_s = beam_score + val_f
                        norm_s = _beam_norm_score(raw_s, next_len, lp_exp)
                        candidates.append((norm_s, raw_s, i, tok_id))

            if not candidates:
                break

            candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)

            next_active: List[
                Tuple[
                    List[int],
                    float,
                    Optional[grammar.PrefixState],
                    Optional[_dflags.DecodeGuardState],
                    bool,
                    List[List[int]],
                    List[Optional[float]],
                    List[List[float]],
                ]
            ] = []
            next_parents: List[int] = []

            def _extend_sys_y(parent_idx_i: int, base_sy: List[Optional[float]]) -> List[Optional[float]]:
                if not want_sys_y:
                    return []
                if step_idx == 0:
                    return list(base_sy)
                val_i: Optional[float] = (
                    step_sys_y[parent_idx_i]
                    if (step_sys_y is not None and parent_idx_i < len(step_sys_y))
                    else None
                )
                return base_sy + [val_i]

            def _extend_ca_xy(parent_idx_i: int, base_ca: List[List[float]]) -> List[List[float]]:
                if not want_ca:
                    return []
                if step_idx == 0:
                    return list(base_ca)
                val_i = (
                    step_ca_xy[parent_idx_i]
                    if (step_ca_xy is not None and parent_idx_i < len(step_ca_xy))
                    else [0.0, 0.0, 0.0, 0.0]
                )
                return base_ca + [val_i]

            if beam_size == 1:
                norm_s, raw_s, parent_i, tok_id = candidates[0]
                p_toks, _, p_state, p_guard, _, p_spans, p_sy, p_ca = active_beams[parent_i]
                new_toks = p_toks + [tok_id]
                c_sy = _extend_sys_y(parent_i, p_sy)
                c_ca = _extend_ca_xy(parent_i, p_ca)
                if tok_id == eos_id:
                    finished_beams.append((norm_s, raw_s, new_toks, list(p_spans), c_sy, c_ca))
                else:
                    if use_grammar and p_state is not None:
                        c_state = _advance_grammar_state(
                            p_state.copy(), tok_id, strict=strict_grammar, vocab_size=vocab_size
                        )
                    else:
                        c_state = None
                    c_guard = p_guard.copy() if p_guard is not None else None
                    if c_guard is not None:
                        c_guard.update(id_to_tok.get(tok_id))
                    c_spans = list(p_spans)
                    c_pending_close = False
                    if can_decode_text and tok_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                        past_kvs_p = model._slice_past_kvs_batch(past_kvs, parent_i)
                        span_bytes = model._decode_utf8_text_span(
                            mem_b,
                            coord_feat_b,
                            max_len=None,
                            past_kvs_b=past_kvs_p,
                            open_tok_id=int(tok_id),
                        )
                        c_spans.append(span_bytes)
                        c_pending_close = True
                    next_active.append((new_toks, raw_s, c_state, c_guard, c_pending_close, c_spans, c_sy, c_ca))
                    next_parents.append(parent_i)
            else:
                for rank, (norm_s, raw_s, parent_i, tok_id) in enumerate(candidates):
                    p_toks, _, p_state, p_guard, _, p_spans, p_sy, p_ca = active_beams[parent_i]
                    new_toks = p_toks + [tok_id]
                    if tok_id == eos_id:
                        if rank < beam_size:
                            finished_beams.append(
                                (norm_s, raw_s, new_toks, list(p_spans), _extend_sys_y(parent_i, p_sy), _extend_ca_xy(parent_i, p_ca))
                            )
                        continue
                    if len(next_active) < beam_size:
                        if use_grammar and p_state is not None:
                            c_state = _advance_grammar_state(
                                p_state.copy(), tok_id, strict=strict_grammar, vocab_size=vocab_size
                            )
                        else:
                            c_state = None
                        c_guard = p_guard.copy() if p_guard is not None else None
                        if c_guard is not None:
                            c_guard.update(id_to_tok.get(tok_id))
                        c_spans = list(p_spans)
                        c_pending_close = False
                        if can_decode_text and tok_id in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                            past_kvs_p = model._slice_past_kvs_batch(past_kvs, parent_i)
                            span_bytes = model._decode_utf8_text_span(
                                mem_b,
                                coord_feat_b,
                                max_len=None,
                                past_kvs_b=past_kvs_p,
                                open_tok_id=int(tok_id),
                            )
                            c_spans.append(span_bytes)
                            c_pending_close = True
                        next_active.append(
                            (new_toks, raw_s, c_state, c_guard, c_pending_close, c_spans, _extend_sys_y(parent_i, p_sy), _extend_ca_xy(parent_i, p_ca))
                        )
                        next_parents.append(parent_i)
                    if len(next_active) >= beam_size and rank >= beam_size - 1:
                        break

            active_beams = next_active
            if not active_beams:
                break

            # Early stop when we have >= beam_size finished hypotheses and even the
            # highest-scoring active beam cannot beat the best finished hypothesis.
            if len(finished_beams) >= beam_size:
                best_fin_norm = max(f[0] for f in finished_beams)
                best_act_raw = max(a[1] for a in active_beams)
                # Since future log-probs <= 0, raw score can only stay <= best_act_raw,
                # and dividing a negative score by max_len**lp_exp is an upper bound.
                upper_bound = _beam_norm_score(best_act_raw, max_len, lp_exp)
                if best_fin_norm >= upper_bound:
                    break

            if step_idx + 1 < max_len:
                parent_idx_t = torch.tensor(next_parents, dtype=torch.long, device=device)
                past_kvs = _reorder_beam_kvs(past_kvs, parent_idx_t, base_cross_kvs)

        if finished_beams:
            best_fin = max(finished_beams, key=lambda f: (f[0], f[1]))
            best_toks = best_fin[2]
            best_spans = best_fin[3]
            best_sy = best_fin[4]
            best_ca = best_fin[5]
        elif active_beams:
            best_act = max(
                active_beams,
                key=lambda a: (_beam_norm_score(a[1], len(a[0]), lp_exp), a[1]),
            )
            best_toks = best_act[0]
            best_spans = best_act[5]
            best_sy = best_act[6]
            best_ca = best_act[7]
        else:
            best_toks = []
            best_spans = []
            best_sy = []
            best_ca = []

        best_seqs.append([bos_id] + best_toks)
        text_spans_per_batch[b] = best_spans
        if sys_y_traces is not None:
            sys_y_traces[b] = best_sy
        if ca_xy_traces is not None:
            ca_xy_traces[b] = best_ca

    max_out_len = max(len(s) for s in best_seqs)
    seq_tensor = torch.full((B, max_out_len), pad_id, dtype=torch.long, device=device)
    for b, s in enumerate(best_seqs):
        seq_tensor[b, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

    if ca_xy_traces is not None:
        max_ca_t = max((len(c) for c in ca_xy_traces), default=0)
        if max_ca_t > 0:
            ca_t = torch.zeros((B, max_ca_t, 4), dtype=torch.float32)
            for _b, _c in enumerate(ca_xy_traces):
                if _c:
                    ca_t[_b, : len(_c)] = torch.tensor(_c, dtype=torch.float32)
            router_info["ca_xy_stats"] = ca_t
        else:
            router_info["ca_xy_stats"] = torch.zeros((B, 0, 4), dtype=torch.float32)
    if can_decode_text:
        router_info["text_spans"] = text_spans_per_batch[0] if B == 1 else text_spans_per_batch
    if sys_y_traces is not None:
        _attach_sys_y_norms_to_router_info(
            router_info,
            seq_tensor,
            sys_y_traces,
            vocab_size=vocab_size,
            id_to_tok=id_to_tok,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            sys_id=sys_id,
        )
    if return_info:
        return seq_tensor, router_info
    return seq_tensor


# ---------------------------------------------------------------------------
# 3. Manifest Resolution, Stitching, and Checkpoint Loading
# ---------------------------------------------------------------------------

def resolve_manifest_pieces(manifest_path: str | Path) -> Tuple[Path, List[Dict[str, Any]]]:
    """Load ``suite31_hw_manifest.json`` and resolve ``clean``/``photo``/``gt`` paths."""
    mpath = Path(manifest_path)
    base_dir = mpath.parent
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    resolved: List[Dict[str, Any]] = []

    def _entry_path(entry: Any) -> Path:
        if isinstance(entry, dict):
            return base_dir / entry["file"]
        return base_dir / str(entry)

    for p in raw["pieces"]:
        resolved.append({
            "slug": str(p["slug"]),
            "handwritten": bool(p.get("handwritten", False)),
            "stratum": esg.classify_suite31_stratum(p),
            "clean": _entry_path(p["clean"]),
            "photo": _entry_path(p["photo"]),
            "gt": _entry_path(p["gt"]),
        })
    return base_dir, resolved


def stitch_uni_tokens(
    pred_toks: Sequence[str],
    *,
    skip_dup_sys_trunc: bool = False,
    expected_sys_count: Optional[float] = None,
) -> Tuple[List[str], int]:
    """Split UniOMR full-page tokens on ``<sys>`` and stitch into page bekern.

    Uses ``eval_sys_gate.stitch_page_toks`` so header deduplication and canonical
    tail ordering match the 2-stage ``suite31_hw`` evaluator. ``skip_dup_sys_trunc``
    and ``expected_sys_count`` are retained as no-op backward-compatible kwargs
    (post-decode trailing-system truncation is superseded by ``bar_kv_rewind``).
    Returns ``(stitched_tokens, n_systems)``.
    """
    del skip_dup_sys_trunc, expected_sys_count
    cleaned_toks = list(pred_toks)
    chunks: List[List[str]] = []
    cur: List[str] = []
    for t in cleaned_toks:
        if t == uni_omr.SYS_TOKEN:
            if cur:
                chunks.append(cur)
                cur = []
        else:
            cur.append(t)
    if cur:
        chunks.append(cur)

    if not chunks:
        return [], 0
    is_bekern_full = any(
        t == "<schema:full>" or t in bekern_full.TEXT_SPAN_OPEN_TOKENS
        for t in cleaned_toks
    )
    if is_bekern_full:
        # Preserve <sys> boundaries for bekern-full so System 2..K Layer-3 @i anchors
        # do not collapse onto System 1 and <print new-system="yes"/> is retained.
        out_full: List[str] = []
        for idx, ch in enumerate(chunks):
            if idx > 0:
                out_full.append(uni_omr.SYS_TOKEN)
            out_full.extend(esg.canonicalize_bekern_tail_order(ch))
        return out_full, len(chunks)
    if len(chunks) == 1:
        return esg.canonicalize_bekern_tail_order(chunks[0]), 1
    return esg.stitch_page_toks(chunks), len(chunks)


_V2_CONFIG_KEYS = frozenset({
    "n_axial_layers",
    "n_global_layers",
    "n_kv_heads",
    "backbone_channels",
    "backbone_blocks",
    "backbone_expand",
    "axial_ffn_mult",
    "irope_nope_every",
    "n_register_tokens",
    "rope_coord_scale",
    "use_sys_y_aux",
    "use_sys_count_aux",
    "use_staff_seg_aux",
    "use_stroke_hog_head",
})

_V2_STATE_PREFIXES = (
    "encoder.axial_layers.",
    "encoder.patch_merger.",
    "encoder.global_layers.",
    "deepstack_fusions.",
    "backbone.p2_to_p3.",
    "backbone.p2_to_p4.",
)


def _is_v2_checkpoint(
    ck: Any,
    sd: Dict[str, Any],
    cfg_dict: Dict[str, Any],
) -> bool:
    """Detect whether a loaded checkpoint payload belongs to ``UniOMRv2Net``."""
    if isinstance(ck, dict):
        arch = str(ck.get("arch", "")).strip().lower()
        if arch in ("uni_omr_v2", "uniomr_v2", "v2"):
            return True
        if arch in ("uni_omr", "uni_omr_v1", "uniomr_v1", "v1"):
            return False
    if any(k in _V2_CONFIG_KEYS for k in cfg_dict):
        return True
    for k in sd.keys():
        if isinstance(k, str) and k.startswith(_V2_STATE_PREFIXES):
            return True
    return False


def load_uni_checkpoint(
    ckpt_path: str | Path,
    device: torch.device,
    aniso_patch_merger: bool = False,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load a ``UniOMRNet`` (v1) or ``UniOMRv2Net`` (v2) checkpoint onto ``device`` in eval mode.

    Auto-detects ``UniOMRv2Net`` via ``ck["arch"] == "uni_omr_v2"``, v2 config keys
    (e.g. ``n_axial_layers``, ``n_kv_heads``, ``backbone_channels``), or v2 state-dict
    prefixes (e.g. ``encoder.axial_layers.*``, ``deepstack_fusions.*``).
    """
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    raw_cfg: Any = {}
    if isinstance(ck, dict):
        raw_cfg = ck.get("config") or ck.get("cfg") or {}
    if isinstance(raw_cfg, (uni_omr.UniOMRConfig, uni_omr_v2.UniOMRv2Config)):
        cfg_dict = asdict(raw_cfg)
    elif isinstance(raw_cfg, dict):
        cfg_dict = dict(raw_cfg)
    else:
        cfg_dict = {}

    if isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict):
        sd = ck["model"]
    elif isinstance(ck, dict) and "state_dict" in ck and isinstance(ck["state_dict"], dict):
        sd = ck["state_dict"]
    elif isinstance(ck, dict):
        sd = ck
    else:
        raise ValueError(f"Unsupported checkpoint payload type: {type(ck)!r}")

    if any(isinstance(k, str) and k.startswith("_orig_mod.") for k in sd):
        sd = {
            (k[len("_orig_mod."):] if isinstance(k, str) and k.startswith("_orig_mod.") else k): v
            for k, v in sd.items()
        }

    is_v2 = _is_v2_checkpoint(ck, sd, cfg_dict)
    if is_v2:
        valid_fields = {f.name for f in fields(uni_omr_v2.UniOMRv2Config)}
        filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        # Legacy v2 checkpoints trained before adaptive_ink_target existed used fixed 0.04 threshold.
        if "adaptive_ink_target" not in filtered_cfg:
            filtered_cfg["adaptive_ink_target"] = False
        for tup_k in ("backbone_channels", "backbone_blocks", "yoco_cross_banks"):
            if tup_k in filtered_cfg and isinstance(filtered_cfg[tup_k], list):
                filtered_cfg[tup_k] = tuple(int(x) for x in filtered_cfg[tup_k])
        if "aniso_patch_merger" not in filtered_cfg:
            pm_w = sd.get("encoder.patch_merger.fc1.weight")
            if isinstance(pm_w, torch.Tensor) and pm_w.ndim == 2 and pm_w.shape[1] == 2 * pm_w.shape[0]:
                filtered_cfg["aniso_patch_merger"] = True
        if aniso_patch_merger:
            filtered_cfg["aniso_patch_merger"] = True
        # Auto-detect bekern-full (746/747-vocab + Layer 3 UTF-8 text head) from config or tok_emb shape.
        _tok_w = sd.get("tok_emb.weight")
        _sd_vocab = int(_tok_w.shape[0]) if isinstance(_tok_w, torch.Tensor) and _tok_w.ndim == 2 else 0
        _cfg_vocab = int(filtered_cfg.get("vocab_size", 0) or 0)
        if (
            bool(filtered_cfg.get("bekern_full", False))
            or bekern_full.is_bekern_full_vocab_size(_cfg_vocab)
            or bekern_full.is_bekern_full_vocab_size(_sd_vocab)
        ):
            filtered_cfg["bekern_full"] = True
            if bekern_full.is_bekern_full_vocab_size(_sd_vocab):
                filtered_cfg["vocab_size"] = _sd_vocab
            elif bekern_full.is_bekern_full_vocab_size(_cfg_vocab):
                filtered_cfg["vocab_size"] = _cfg_vocab
            else:
                filtered_cfg["vocab_size"] = bekern_full.FULL_VOCAB_SIZE
            filtered_cfg.setdefault("pad_id", bekern_full.PAD_ID)
            filtered_cfg.setdefault("bos_id", bekern_full.BOS_ID)
            filtered_cfg.setdefault("eos_id", bekern_full.EOS_ID)
            filtered_cfg.setdefault("sys_id", bekern_full.SYS_ID)
            filtered_cfg.setdefault("music_vocab_end", bekern_full.MUSIC_VOCAB_END)
            filtered_cfg.setdefault("text_vocab_size", bekern_full.TEXT_VOCAB_SIZE)
            filtered_cfg.setdefault("text_aux_vocab_size", bekern_full.TEXT_VOCAB_SIZE)
            if "lm_head_text.weight" in sd or "tok_emb_text.weight" in sd:
                filtered_cfg["use_text_aux_head"] = True
        if not filtered_cfg.get("use_prose_layout_head") and any(
            isinstance(k, str) and k.startswith("encoder.prose_layout_head.") for k in sd
        ):
            filtered_cfg["use_prose_layout_head"] = True
        if not filtered_cfg.get("use_scale_id_emb") and any(
            isinstance(k, str) and k.startswith("encoder.scale_id_emb.") for k in sd
        ):
            filtered_cfg["use_scale_id_emb"] = True
        if not filtered_cfg.get("use_query_spatial_bias") and any(
            isinstance(k, str) and ".query_spatial_bias." in k for k in sd
        ):
            filtered_cfg["use_query_spatial_bias"] = True
        if not filtered_cfg.get("use_upgear_head") and any(
            isinstance(k, str) and k.startswith("upgear_head.") for k in sd
        ):
            filtered_cfg["use_upgear_head"] = True
        if not filtered_cfg.get("use_system_ribbon_head") and any(
            isinstance(k, str) and k.startswith("system_ribbon_head.") for k in sd
        ):
            filtered_cfg["use_system_ribbon_head"] = True
        if not filtered_cfg.get("use_tag_insert_editor") and any(
            isinstance(k, str) and k.startswith("tag_insert_editor.") for k in sd
        ):
            filtered_cfg["use_tag_insert_editor"] = True
        if not filtered_cfg.get("learnable_router_blend") and any(
            isinstance(k, str)
            and (k.endswith(".vrfm_band_alpha_logit") or k.endswith(".ink_max_weight_logit"))
            for k in sd
        ):
            filtered_cfg["learnable_router_blend"] = True
        cfg: Any = uni_omr_v2.UniOMRv2Config(**filtered_cfg)
        model: Any = uni_omr_v2.UniOMRv2Net(cfg)
        arch_name = "uni_omr_v2"
        if cfg.aniso_patch_merger:
            pm_key = "encoder.patch_merger.fc1.weight"
            pm_w = sd.get(pm_key)
            dst_w = model.state_dict().get(pm_key)
            if (
                isinstance(pm_w, torch.Tensor)
                and isinstance(dst_w, torch.Tensor)
                and pm_w.ndim == 2
                and dst_w.ndim == 2
                and pm_w.shape[0] == dst_w.shape[0]
                and pm_w.shape[1] == 2 * dst_w.shape[1]
                and (pm_w.shape[1] % 4 == 0)
            ):
                sd = dict(sd)
                sd[pm_key] = uni_omr_v2.warm_start_patch_merger_2x2_to_1x2(pm_w).to(dtype=dst_w.dtype)
                print(
                    f"[load_uni_checkpoint] zero-shock PatchMerger2x2 -> PatchMerger1x2 transfer: "
                    f"{pm_key}:{tuple(pm_w.shape)}->{tuple(dst_w.shape)}",
                    flush=True,
                )
    else:
        valid_fields = {f.name for f in fields(uni_omr.UniOMRConfig)}
        filtered_cfg = {k: v for k, v in cfg_dict.items() if k in valid_fields}
        cfg = uni_omr.UniOMRConfig(**filtered_cfg)
        model = uni_omr.UniOMRNet(cfg)
        arch_name = "uni_omr_v1"

    inc = model.load_state_dict(sd, strict=False)
    if inc.unexpected_keys:
        print(
            f"[load_uni_checkpoint] WARNING: {len(inc.unexpected_keys)} unexpected keys "
            f"when loading {ckpt_path} ({arch_name}): {list(inc.unexpected_keys)[:10]}",
            flush=True,
        )
    aux_key_prefixes = (
        "uv_head.",
        "sys_y_head.",
        "sys_count_head.",
        "staff_seg_head.",
        "stroke_hog_head.",
        "lm_head_text.",
        "bd3_repair_head.",
    )
    non_aux_missing = [
        k for k in inc.missing_keys
        if not any(k.startswith(pfx) for pfx in aux_key_prefixes)
    ]
    if non_aux_missing:
        raise RuntimeError(
            f"[load_uni_checkpoint] {len(non_aux_missing)} non-aux missing keys "
            f"when loading {ckpt_path} ({arch_name}): {non_aux_missing[:10]}"
        )
    model.to(device).eval()
    meta = {
        "arch": arch_name,
        "step": ck.get("step") if isinstance(ck, dict) else None,
        "val_ser": ck.get("val_ser") if isinstance(ck, dict) else None,
        "missing_keys": list(inc.missing_keys),
        "unexpected_keys": list(inc.unexpected_keys),
    }
    return model, cfg, meta


# ---------------------------------------------------------------------------
# 3b. Scale-Only Multi-View TTA & best_fsa_beat View Selection
# ---------------------------------------------------------------------------

def parse_tta_scales(raw: Optional[str]) -> List[int]:
    """Parse ``--tta-scales`` (e.g. ``'1152,1280,1536'``) into unique positive ints."""
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    scales: List[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        dim = int(tok)
        if dim < 64:
            raise ValueError(f"--tta-scales dimensions must be >= 64, got {dim}")
        if dim not in seen:
            seen.add(dim)
            scales.append(dim)
    return scales


def detect_token_loop(
    toks: Sequence[str],
    min_ngram: int = 4,
    max_ngram: int = 24,
    min_repeats: int = 4,
    max_single_run: int = 8,
    min_mv_bar_repeats: int = 3,
) -> bool:
    """Detect degenerate consecutive token loops (repeated n-grams, stuck tokens, or >=3 identical multi-voice bars)."""
    n = len(toks)
    if n < min_ngram * min_repeats:
        # Still check stuck single-token runs on short sequences.
        run = 1
        for i in range(1, n):
            if toks[i] == toks[i - 1] and toks[i] not in grammar.BAR_LIKES and toks[i] != grammar.BAR_REST:
                run += 1
                if run >= max_single_run:
                    return True
            else:
                run = 1
        return False

    # 1. Single non-bar/non-rest token stuck >= max_single_run consecutive times.
    run = 1
    for i in range(1, n):
        if toks[i] == toks[i - 1] and toks[i] not in grammar.BAR_LIKES and toks[i] != grammar.BAR_REST:
            run += 1
            if run >= max_single_run:
                return True
        else:
            run = 1

    # 2. Consecutive n-gram repeat >= min_repeats times (e.g. A B C D repeated 4x).
    # Exact O(N) contiguous-run scan per period k: a k-gram repeated min_repeats
    # times consecutively is equivalent to k * (min_repeats - 1) consecutive
    # positions t where tok_list[t] == tok_list[t + k].
    tok_list = list(toks)
    hi_k = min(max_ngram, n // min_repeats)
    for k in range(min_ngram, hi_k + 1):
        need_matches = k * (min_repeats - 1)
        match_run = 0
        for t in range(n - k):
            if tok_list[t] == tok_list[t + k]:
                match_run += 1
                if match_run >= need_matches:
                    return True
            else:
                match_run = 0

    # 3. >= min_mv_bar_repeats (default 3) consecutive verbatim identical normalized
    #    multi-voice bars (catches long cross-bar quartet/piano loops > max_ngram).
    if min_mv_bar_repeats >= 2:
        prev_mv: Optional[Tuple[str, ...]] = None
        mv_consec = 0
        cur_bar: List[str] = []
        for tok in tok_list:
            if tok == uni_omr.SYS_TOKEN:
                cur_bar = []
                prev_mv = None
                mv_consec = 0
                continue
            if tok in grammar.BAR_LIKES:
                if cur_bar:
                    canon = [t for t in cur_bar if t not in grammar._COSMETIC_BAR_TOKENS]
                    voices = {t for t in canon if t in grammar.VOICES}
                    has_pitch = any(t in grammar.STEPS for t in canon)
                    if has_pitch and len(voices) >= 2:
                        mv_key = tuple(grammar._canonicalize_single_measure(canon))
                        if mv_key == prev_mv:
                            mv_consec += 1
                            if mv_consec >= min_mv_bar_repeats:
                                return True
                        else:
                            prev_mv = mv_key
                            mv_consec = 1
                    else:
                        prev_mv = None
                        mv_consec = 0
                cur_bar = []
            else:
                cur_bar.append(tok)
    return False


def compute_fsa_beat_metrics(
    hyp_page_toks: Sequence[str],
    hit_eos: bool,
    bekern_decode_ok: bool,
) -> Dict[str, Any]:
    """Compute exact FSA beat-conservation, parse, and loop metrics for ``best_fsa_beat``.

    Matches the proven ``ov-36``/``ov-36b`` ``fsa_beat_score`` formula, augmented with
    explicit degenerate-loop detection (``has_loop``).
    """
    use_full = any(
        t in bekern_full.SCHEMA_TOKENS
        or t in bekern_full.TEXT_SPAN_OPEN_TOKENS
        or t == bekern_full.TEXT_SPAN_CLOSE_TOKEN
        or bekern_full._TUP_OPEN_PARAM_RE.match(t) is not None
        or bekern_full._MULTIREST_PARAM_RE.match(t) is not None
        or (
            t in bekern_full.FULL_TOKEN_TO_ID
            and t not in bekern_full._LEGACY_MUSIC_SET
            and t != uni_omr.SYS_TOKEN
        )
        for t in hyp_page_toks
    )
    st: Any = (
        bekern_full.BekernFullGrammarState(strict=False, vocab_size=bekern_full.FULL_VOCAB_SIZE)
        if use_full
        else grammar.PrefixState(strict=False)
    )
    n_bars = 0
    n_both_ok = 0
    meter_errs: List[float] = []
    voice_errs: List[float] = []
    broken_steps = 0

    for tok in hyp_page_toks:
        if tok == uni_omr.SYS_TOKEN:
            if use_full and st.in_text_span:
                broken_steps += 1
            st.reset_system()
            continue
        if use_full and st.in_text_span:
            if tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                try:
                    st.step(tok)
                except ValueError:
                    broken_steps += 1
            else:
                # Free-text UTF-8 payload token inside <open> ... </text_span>:
                # never feed OOV words into BekernFullGrammarState.step().
                continue
        else:
            if tok in grammar.BAR_LIKES:
                m_err, v_err = _measure_violation_errors(st)
                n_bars += 1
                meter_errs.append(min(4.0, float(m_err)))
                voice_errs.append(min(4.0, float(v_err)))
                if m_err <= 1e-3 and v_err <= 1e-3:
                    n_both_ok += 1
            try:
                if use_full:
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
                            st.step(p)
                    elif m_mr is not None:
                        if st.multirest_state == 0:
                            st.step("<multirest>")
                        for p in bekern_full._decompose_uint_tokens(m_mr.group(1)):
                            st.step(p)
                    else:
                        st.step(tok)
                else:
                    st.step(tok)
            except ValueError:
                broken_steps += 1

    has_loop = detect_token_loop(hyp_page_toks)
    beat_ok_rate = (float(n_both_ok) / float(n_bars)) if n_bars > 0 else 0.0
    mean_m_err = (sum(meter_errs) / len(meter_errs)) if meter_errs else 1.0
    mean_v_err = (sum(voice_errs) / len(voice_errs)) if voice_errs else 1.0
    broken_rate = float(broken_steps) / float(max(1, len(hyp_page_toks)))

    score = (
        (1.0 if bekern_decode_ok else -2.0)
        + (0.25 if hit_eos else -0.5)
        + (0.0 if not has_loop else -1.0)
        + 1.5 * beat_ok_rate
        - 0.5 * mean_m_err
        - 0.5 * mean_v_err
        - 0.25 * broken_rate
    )
    return {
        "n_bars": n_bars,
        "beat_conservation_rate": round(beat_ok_rate, 6),
        "mean_meter_err": round(mean_m_err, 6),
        "mean_voice_err": round(mean_v_err, 6),
        "broken_steps": broken_steps,
        "has_loop": bool(has_loop),
        "fsa_beat_score": round(float(score), 6),
    }


@torch.no_grad()
def compute_sequence_mean_logprob(
    model: Any,
    img_t: torch.Tensor,
    seq: torch.Tensor,
    pad_id: int,
) -> float:
    """Compute teacher-forced length-normalized mean log-probability for ``seq`` (B=1)."""
    if seq.ndim != 2 or seq.shape[1] < 2:
        return -10.0
    tf_out = model(
        img_t,
        seq[:, :-1],
        return_aux=False,
        return_mtp=False,
    )
    logits_f = tf_out["logits"].float()
    log_probs = F.log_softmax(logits_f, dim=-1)
    targets = seq[:, 1:]
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    valid = targets != int(pad_id)
    if not bool(valid.any()):
        return -10.0
    return float(tok_lp[valid].mean().item())


TTA_RERANK_MODES: Tuple[str, ...] = ("fsa_logprob", "fsa_logprob_mbr", "mbr")


def compute_mbr_vote_scores(candidates: Sequence[Dict[str, Any]]) -> List[float]:
    """Compute weighted pairwise token-LCS MBR vote scores across TTA candidates.

    Matches the promoted ``ov-36b`` MBR formula: for each view ``i``, average
    ``compute_token_lcs_f1(toks_i, toks_j)`` over all ``j != i`` with weight
    ``1.0`` if view ``j`` passed ``bekern-decode`` else ``0.25``.
    """
    n = len(candidates)
    if n == 0:
        return []
    if n == 1:
        if "mbr_vote" in candidates[0] and "hyp_page_toks" not in candidates[0]:
            return [float(candidates[0]["mbr_vote"])]
        return [0.0]

    has_toks = all("hyp_page_toks" in c for c in candidates)
    if not has_toks:
        return [float(c.get("mbr_vote", 0.0)) for c in candidates]

    scores: List[float] = []
    for i in range(n):
        toks_i = candidates[i]["hyp_page_toks"]
        w_sum = 0.0
        s_sum = 0.0
        for j in range(n):
            if i == j:
                continue
            w = 1.0 if bool(candidates[j].get("bekern_decode_ok", False)) else 0.25
            sim = compute_token_lcs_f1(toks_i, candidates[j]["hyp_page_toks"])
            s_sum += w * sim
            w_sum += w
        scores.append(s_sum / max(1e-6, w_sum))
    return scores


def select_best_fsa_beat_view(candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the winning scale-TTA view using ``best_fsa_beat``.

    Ranking priority (higher is better):
      1. ``bekern_decode_ok`` (valid Rust bekern parse beats failed parse)
      2. ``not has_loop`` (non-looping decode beats degenerate token loop)
      3. ``fsa_beat_score`` (exact FSA beat validity + EOS + meter/voice errors)
      4. ``mean_logprob`` (length-normalized teacher-forced log-prob tiebreak)
      5. Earlier scale in ``--tta-scales`` (deterministic final tiebreak)
    """
    if not candidates:
        raise ValueError("select_best_fsa_beat_view requires at least one candidate")

    best_idx = max(
        range(len(candidates)),
        key=lambda i: (
            1 if bool(candidates[i].get("bekern_decode_ok", False)) else 0,
            0 if bool(candidates[i].get("has_loop", False)) else 1,
            round(float(candidates[i].get("fsa_beat_score", float("-inf"))), 6),
            float(candidates[i].get("mean_logprob", float("-inf"))),
            -i,
        ),
    )
    return candidates[best_idx]


def select_tta_view(
    candidates: Sequence[Dict[str, Any]],
    rerank: str = "fsa_logprob_mbr",
) -> Tuple[Dict[str, Any], List[float], List[float]]:
    """Select the winning multi-scale TTA view using the promoted ``ov-36b`` reranker.

    Supported ``rerank`` modes:
      - ``fsa_logprob_mbr`` (promoted ``ov-36b`` default):
        ``0.5 * fsa_beat_score + 1.5 * mean_logprob + 1.0 * mbr_vote``
      - ``fsa_logprob``:
        ``fsa_beat_score + 2.0 * mean_logprob``
      - ``mbr``:
        ``mbr_vote`` (weighted pairwise token-LCS consensus)
      - ``fsa_beat``:
        legacy ``select_best_fsa_beat_view`` priority ranking

    Deterministic tie-breaking on equal rounded rerank score:
      1. ``bekern_decode_ok`` (True > False)
      2. ``not has_loop`` (False > True)
      3. ``mean_logprob`` (higher is better)
      4. Earlier scale in ``--tta-scales`` (``-i``)

    Returns ``(winner_dict, mbr_votes, rerank_scores)``.
    """
    if not candidates:
        raise ValueError("select_tta_view requires at least one candidate")

    mode = str(rerank).strip().lower()
    mbr_votes = compute_mbr_vote_scores(candidates)

    if mode == "fsa_beat":
        rerank_scores = [float(c.get("fsa_beat_score", float("-inf"))) for c in candidates]
        return select_best_fsa_beat_view(candidates), mbr_votes, rerank_scores

    if mode == "fsa_logprob_mbr":
        rerank_scores = [
            0.5 * float(c.get("fsa_beat_score", float("-inf")))
            + 1.5 * float(c.get("mean_logprob", -10.0))
            + 1.0 * float(mbr_votes[i])
            for i, c in enumerate(candidates)
        ]
    elif mode == "fsa_logprob":
        rerank_scores = [
            float(c.get("fsa_beat_score", float("-inf")))
            + 2.0 * float(c.get("mean_logprob", -10.0))
            for c in candidates
        ]
    elif mode == "mbr":
        rerank_scores = [float(mbr_votes[i]) for i in range(len(candidates))]
    else:
        raise ValueError(
            f"Unsupported --tta-rerank={rerank!r} (expected one of {TTA_RERANK_MODES})"
        )

    best_idx = max(
        range(len(candidates)),
        key=lambda i: (
            round(float(rerank_scores[i]), 6),
            1 if bool(candidates[i].get("bekern_decode_ok", False)) else 0,
            0 if bool(candidates[i].get("has_loop", False)) else 1,
            float(candidates[i].get("mean_logprob", float("-inf"))),
            -i,
        ),
    )
    return candidates[best_idx], mbr_votes, rerank_scores


# ---------------------------------------------------------------------------
# 4. Full Suite31+HW Evaluation Loop & Reporting
# ---------------------------------------------------------------------------

def _summarize_slice(rows: Sequence[Dict[str, Any]], domain: str) -> Dict[str, Any]:
    """Aggregate Token & Note metrics for one domain ('clean' or 'photo')."""
    def _mean(vals: List[Optional[float]]) -> Optional[float]:
        xs = [float(v) for v in vals if v is not None]
        return round(sum(xs) / len(xs), 6) if xs else None

    def _med(vals: List[Optional[float]]) -> Optional[float]:
        xs = [float(v) for v in vals if v is not None]
        return round(float(statistics.median(xs)), 2) if xs else None

    ok = [r for r in rows if not r.get("skipped")]
    p = domain + "_"
    n = len(ok)
    dec_ok = sum(1 for r in ok if r.get(p + "decode_ok"))
    draft_prop = sum(int(r.get(p + "draft_proposed", 0) or 0) for r in ok)
    draft_acc = sum(int(r.get(p + "draft_accepted", 0) or 0) for r in ok)

    mbeam_trig = sum(int(r.get(p + "measure_beam_triggers", 0) or 0) for r in ok)
    mbeam_rep = sum(int(r.get(p + "measure_beam_repaired", 0) or 0) for r in ok)

    return {
        "n_pieces": len(rows),
        "n_scored": n,
        "tok_f1_mean": _mean([r.get(p + "tok_f1") for r in ok]),
        "tok_lcs_mean": _mean([r.get(p + "tok_lcs") for r in ok]),
        "tok_ser_mean": _mean([r.get(p + "tok_ser") for r in ok]),
        "note_f1_mean": _mean([r.get(p + "note_f1") for r in ok]),
        "note_ser_mean": _mean([r.get(p + "note_ser") for r in ok]),
        "note_hr_ratio_mean": _mean([r.get(p + "note_hr_ratio") for r in ok]),
        "note_hr_ratio_median": _med([r.get(p + "note_hr_ratio") for r in ok]),
        "fixes_median": _med([r.get(p + "proxy_fixes") for r in ok]),
        "decode_ok_rate": round(dec_ok / max(1, n), 4) if n else None,
        **_dflags.summarize_flags(ok, p),
        "tok_per_sec_mean": _mean([r.get(p + "tok_per_sec") for r in ok]),
        "mtp_acceptance_rate": round(draft_acc / draft_prop, 4) if draft_prop > 0 else None,
        "measure_beam_triggers": mbeam_trig,
        "measure_beam_repaired": mbeam_rep,
    }


def summarize_suite31_rows(piece_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Build the full Suite31+HW summary dict, including first-class HW11_valid & All42_valid."""
    printed_rows = [r for r in piece_rows if not r.get("handwritten")]
    hw_rows = [r for r in piece_rows if r.get("handwritten")]
    hw_bad_gt_db3_rows = [r for r in hw_rows if r.get("piece") in BAD_GT_DB3_PIECES]
    hw11_valid_rows = [r for r in hw_rows if r.get("piece") not in BAD_GT_DB3_PIECES]
    all42_valid_rows = [r for r in piece_rows if r.get("piece") not in BAD_GT_DB3_PIECES]

    return {
        "printed_clean": _summarize_slice(printed_rows, "clean"),
        "printed_photo": _summarize_slice(printed_rows, "photo"),
        "hw_clean": _summarize_slice(hw_rows, "clean"),
        "hw_photo": _summarize_slice(hw_rows, "photo"),
        "hw11_valid_clean": _summarize_slice(hw11_valid_rows, "clean"),
        "hw11_valid_photo": _summarize_slice(hw11_valid_rows, "photo"),
        "hw_bad_gt_db3_clean": _summarize_slice(hw_bad_gt_db3_rows, "clean"),
        "hw_bad_gt_db3_photo": _summarize_slice(hw_bad_gt_db3_rows, "photo"),
        "all45_clean": _summarize_slice(piece_rows, "clean"),
        "all45_photo": _summarize_slice(piece_rows, "photo"),
        "all42_valid_clean": _summarize_slice(all42_valid_rows, "clean"),
        "all42_valid_photo": _summarize_slice(all42_valid_rows, "photo"),
    }


def _decode_single_view(
    model: Any,
    cfg: Any,
    img_t: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    use_bf16: bool,
    beam_size: int,
    beam_length_penalty: float,
    measure_beam_size: int,
    measure_beam_cap: Optional[int] = 4,
    measure_beam_lp: Optional[float] = 2.0,
    measure_beam_max_window: int = 64,
    compute_logprob: bool = False,
    ilms_alpha: float = 0.0,
    ilms_conf_thr: float = 0.85,
    mem_blank: Optional[Any] = None,
    aux_out: Optional[Dict[str, Any]] = None,
    scale_id: Optional[Any] = None,
    y_range_norm: Optional[Any] = None,
    want_ca_xy_stats: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]], float, Optional[float]]:
    """Decode one ``(1, 3, H, W)`` image tensor using the configured decoder mode."""
    pad_id, _, _, _, _, _ = _vocab_spec(int(cfg.vocab_size))
    decode_guard_cfg = _build_decode_guard_cfg(args)
    enforce_staff_cap = bool(getattr(args, "enforce_declared_staff_cap", False))
    t0 = time.perf_counter()
    mtp_stats: Optional[Dict[str, Any]] = None
    mean_lp: Optional[float] = None
    router_info_out: Optional[Dict[str, Any]] = None
    with torch.no_grad():
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        with ctx:
            if bool(getattr(args, "bar_kv_rewind", False)):
                vkl_thr_arg = getattr(args, "rewind_visual_kl_thr", None)
                vkl_flag = bool(getattr(args, "bar_kv_rewind_visual_kl", False))
                if vkl_thr_arg is not None:
                    vkl_enabled = float(vkl_thr_arg) > 0.0
                    vkl_thr = float(vkl_thr_arg)
                else:
                    vkl_enabled = vkl_flag
                    vkl_thr = 0.35
                rw_cfg = bar_kv_rewind.BarRewindConfig(
                    enabled=True,
                    beam_k=int(getattr(args, "bar_kv_rewind_beam", 4) or 4),
                    max_rewinds_per_page=int(getattr(args, "bar_kv_rewind_max_per_page", 3) or 3),
                    max_bar_toks=int(getattr(args, "bar_kv_rewind_max_bar_toks", 64) or 64),
                    visual_kl_enabled=vkl_enabled,
                    visual_kl_thr=vkl_thr,
                )
                _rw_kwargs: Dict[str, Any] = dict(
                    max_len=args.max_len,
                    cfg=rw_cfg,
                    use_grammar=args.use_grammar,
                    strict_grammar=args.strict_grammar,
                    decode_guard_cfg=decode_guard_cfg,
                    disable_cycle_guard=bool(getattr(args, "disable_text_cycle_guard", False)),
                    mem_blank=mem_blank,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                )
                if want_ca_xy_stats:
                    _rw_kwargs["want_ca_xy_stats"] = True
                if _THUMB_KV_CTX.get() is not None:
                    _rw_kwargs["encode_fn"] = lambda im, **kw: _encode_image_compat(model, im, **kw)
                seq, _rw_st = bar_kv_rewind.generate_with_bar_kv_rewind(
                    model,
                    img_t,
                    **_rw_kwargs,
                )
                if isinstance(_rw_st, dict):
                    router_info_out = _rw_st.get("router_info")
                    if aux_out is not None:
                        if _rw_st.get("text_spans") is not None:
                            aux_out["text_spans"] = _rw_st["text_spans"]
                        if _rw_st.get("rewind_telemetry") is not None:
                            aux_out["rewind_telemetry"] = _rw_st["rewind_telemetry"]
            elif beam_size > 1:
                seq, router_info_out = generate_beam(
                    model,
                    img_t,
                    max_len=args.max_len,
                    beam_size=beam_size,
                    length_penalty=beam_length_penalty,
                    use_grammar=args.use_grammar,
                    strict_grammar=args.strict_grammar,
                    return_info=True,
                    decode_guard_cfg=decode_guard_cfg,
                    enforce_declared_staff_cap=enforce_staff_cap,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                    want_ca_xy_stats=want_ca_xy_stats,
                )
            elif float(ilms_alpha) > 0.0 and mem_blank is not None:
                seq, _ilms_st = generate_conf_gated_ilms(
                    model,
                    img_t,
                    mem_blank=mem_blank,
                    max_len=args.max_len,
                    alpha=float(ilms_alpha),
                    conf_thr=float(ilms_conf_thr),
                    use_grammar=args.use_grammar,
                    strict_grammar=args.strict_grammar,
                    return_stats=True,
                    decode_guard_cfg=decode_guard_cfg,
                    enforce_declared_staff_cap=enforce_staff_cap,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                    want_ca_xy_stats=want_ca_xy_stats,
                )
                if isinstance(_ilms_st, dict):
                    router_info_out = _ilms_st.get("router_info")
            elif args.use_mtp_spec or measure_beam_size > 1:
                seq, mtp_stats = generate_mtp_spec(
                    model,
                    img_t,
                    max_len=args.max_len,
                    use_grammar=args.use_grammar,
                    strict_grammar=args.strict_grammar,
                    return_stats=True,
                    measure_beam_size=measure_beam_size,
                    max_bar_toks=int(measure_beam_max_window),
                    measure_beam_cap=measure_beam_cap,
                    measure_beam_lp=measure_beam_lp,
                    decode_guard_cfg=decode_guard_cfg,
                    enforce_declared_staff_cap=enforce_staff_cap,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                    want_ca_xy_stats=want_ca_xy_stats,
                )
                if isinstance(mtp_stats, dict):
                    router_info_out = mtp_stats.get("router_info")
            elif args.use_grammar:
                seq, router_info_out = generate_constrained(
                    model,
                    img_t,
                    max_len=args.max_len,
                    strict=args.strict_grammar,
                    return_info=True,
                    decode_guard_cfg=decode_guard_cfg,
                    enforce_declared_staff_cap=enforce_staff_cap,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                    want_ca_xy_stats=want_ca_xy_stats,
                )
            elif (
                int(cfg.vocab_size) != uni_omr.VOCAB_SIZE
                or decode_guard_cfg is not None
                or scale_id is not None
                or y_range_norm is not None
                or want_ca_xy_stats
            ):
                seq, _st = generate_mtp_spec(
                    model,
                    img_t,
                    max_len=args.max_len,
                    use_grammar=False,
                    return_stats=True,
                    decode_guard_cfg=decode_guard_cfg,
                    enforce_declared_staff_cap=enforce_staff_cap,
                    use_mtp=False,
                    scale_id=scale_id,
                    y_range_norm=y_range_norm,
                    want_ca_xy_stats=want_ca_xy_stats,
                )
                if isinstance(_st, dict):
                    router_info_out = _st.get("router_info")
            else:
                if aux_out is not None and getattr(model, "sys_y_head", None) is not None:
                    gen_out = model.generate(img_t, max_len=args.max_len, return_info=True)
                    if isinstance(gen_out, tuple) and len(gen_out) >= 2:
                        seq, router_info_out = gen_out[0], gen_out[1]
                    else:
                        seq = gen_out
                else:
                    seq = model.generate(img_t, max_len=args.max_len)
            if compute_logprob:
                mean_lp = compute_sequence_mean_logprob(model, img_t, seq, pad_id=pad_id)
    if aux_out is not None and isinstance(router_info_out, dict):
        if router_info_out.get("sys_count_pred") is not None:
            aux_out["sys_count_pred"] = float(router_info_out["sys_count_pred"])
        if router_info_out.get("text_spans") is not None:
            aux_out["text_spans"] = router_info_out["text_spans"]
        if router_info_out.get("prose_layout_out") is not None:
            aux_out["prose_layout_out"] = router_info_out["prose_layout_out"]
        if router_info_out.get("sys_y_norms") is not None:
            aux_out["sys_y_norms"] = router_info_out["sys_y_norms"]
        if router_info_out.get("ca_xy_stats") is not None:
            aux_out["ca_xy_stats"] = router_info_out["ca_xy_stats"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)
    return seq, mtp_stats, elapsed, mean_lp


def _run_bekern_decode_cli(
    cmd: Sequence[str],
    hyp_notes: Path,
    *,
    timeout: int = 30,
) -> Tuple[bool, int]:
    """Run ``assembly-serialize bekern-decode`` with bounded timeout and error handling."""
    try:
        p_dec = esg.run_cli(list(cmd), timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, -124
    except OSError:
        return False, -127
    return (p_dec.returncode == 0) and hyp_notes.exists(), int(p_dec.returncode)


def _estimate_staff_centers_for_two_gear(work_rgb: Image.Image, sp_px: float) -> List[float]:
    """Fast 5-line comb-filter staff center detector on horizontal darkness projection."""
    import numpy as np

    if sp_px <= 1.0:
        return []
    gray = np.asarray(work_rgb.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < int(round(6.0 * sp_px)) or w < 16:
        return []
    # Crop outer 8% horizontal margins to suppress desk borders/spines
    x0 = int(round(w * 0.08))
    x1 = max(x0 + 1, int(round(w * 0.92)))
    dark = np.clip(255.0 - gray[:, x0:x1], 0.0, 255.0)
    proj = dark.mean(axis=1)
    # 5-line comb response centered at y: lines at y - 2*sp, y - sp, y, y + sp, y + 2*sp
    r2 = int(round(2.0 * sp_px))
    r1 = int(round(1.0 * sp_px))
    if r2 <= 0 or h <= 2 * r2 + 1:
        return []
    ys = np.arange(r2, h - r2)
    comb = (
        proj[ys - r2]
        + proj[ys - r1]
        + proj[ys]
        + proj[ys + r1]
        + proj[ys + r2]
    ) / 5.0
    thr = float(np.mean(comb) + 0.75 * np.std(comb))
    min_sep = max(int(round(4.5 * sp_px)), 8)
    peaks: List[float] = []
    # Local maxima above threshold with greedy NMS by comb strength
    order = np.argsort(comb)[::-1]
    for idx in order:
        val = float(comb[idx])
        if val < thr:
            break
        y_pos = float(ys[idx])
        if all(abs(y_pos - p) >= min_sep for p in peaks):
            peaks.append(y_pos)
    peaks.sort()
    return peaks


def compute_gear2_band_resize_dims(
    orig_w: int,
    orig_h: int,
    *,
    sp_px: float,
    sp_conf: float = 1.0,
    max_dim: int = 1536,
    max_band_w: int = 4096,
    max_band_h: int = 1280,
    target_sp: float = 14.5,
) -> Tuple[int, int, float]:
    """Compute Gear-2 band dimensions ``(target_w, target_h, eff_scale)`` under encoder area budget.

    Targets ``target_sp = 14.5 px/sp`` while capping ``target_w <= max_band_w``
    (``4096``, staying ``<= 2496`` whenever ``s_target * orig_w <= 2496``),
    ``target_h <= max_band_h`` (``1280``), and ``target_w * target_h <= max_dim * max_dim``.
    """
    w = max(1, int(orig_w))
    h = max(1, int(orig_h))
    eff_sp = (
        float(sp_px)
        if (float(sp_conf) >= 0.25 and math.isfinite(float(sp_px)) and float(sp_px) > 0.0)
        else 12.0
    )
    area_budget_px = max(256, int(max_dim) * int(max_dim))
    eff_max_w = max(16, int(max_band_w))
    eff_max_h = max(16, int(max_band_h))

    s_target = min(float(target_sp) / max(eff_sp, 1e-3), float(eff_max_w) / float(w))
    area_scale = math.sqrt(float(area_budget_px) / float(w * h))
    height_scale = float(eff_max_h) / float(h)
    scale = min(s_target, area_scale, height_scale)

    raw_w = float(w) * scale
    raw_h = float(h) * scale
    target_w = uni_omr._round_mult16(raw_w, min_val=16, max_val=eff_max_w)
    target_h = uni_omr._round_mult16(raw_h, min_val=16, max_val=eff_max_h)

    while target_w * target_h > area_budget_px and (target_w > 16 or target_h > 16):
        err_w = target_w - raw_w
        err_h = target_h - raw_h
        if target_w > 16 and (target_h <= 16 or err_w > err_h or (err_w == err_h and target_w >= target_h)):
            target_w -= 16
        elif target_h > 16:
            target_h -= 16
        else:
            break

    eff_scale = min(float(target_w) / float(w), float(target_h) / float(h))
    return target_w, target_h, eff_scale


def _resize_gear2_band_pil(
    crop_im: Image.Image,
    *,
    sp_px: float,
    sp_conf: float = 1.0,
    max_dim: int = 1536,
    max_band_w: int = 4096,
    max_band_h: int = 1280,
) -> Tuple[Image.Image, float]:
    """Resize a Gear-2 band crop to native acuity using area-budgeted dims."""
    orig_w, orig_h = crop_im.size
    target_w, target_h, eff_scale = compute_gear2_band_resize_dims(
        orig_w,
        orig_h,
        sp_px=sp_px,
        sp_conf=sp_conf,
        max_dim=max_dim,
        max_band_w=max_band_w,
        max_band_h=max_band_h,
    )
    if (orig_w, orig_h) == (target_w, target_h):
        rgb = crop_im if crop_im.mode == "RGB" else crop_im.convert("RGB")
        return rgb, eff_scale
    if target_w > orig_w or target_h > orig_h:
        rgb = crop_im if crop_im.mode == "RGB" else crop_im.convert("RGB")
        return rgb.resize((target_w, target_h), Image.Resampling.LANCZOS), eff_scale
    return uni_omr._fast_resize_rgb(crop_im, (target_w, target_h)), eff_scale


def _align_ca_xy_stats_to_decoded_tokens(
    seq_ids: Sequence[int],
    ca_xy_stats: Optional[Any],
    decoded_toks: Sequence[str],
    *,
    vocab_size: int,
    text_spans: Optional[Sequence[Any]] = None,
) -> Optional[List[List[float]]]:
    """Align raw ``(1, T_gen, 4)`` decoder-step ``ca_xy_stats`` to ``decoded_toks``."""
    if ca_xy_stats is None or not decoded_toks:
        return None
    if isinstance(ca_xy_stats, torch.Tensor):
        t = ca_xy_stats.detach().float().cpu()
        if t.ndim == 3:
            t = t[0]
        ca_rows: List[List[float]] = t.tolist()
    elif isinstance(ca_xy_stats, (list, tuple)):
        raw_list = list(ca_xy_stats)
        if raw_list and isinstance(raw_list[0], (list, tuple)) and raw_list[0] and isinstance(raw_list[0][0], (list, tuple)):
            ca_rows = [[float(x) for x in r] for r in raw_list[0]]
        else:
            ca_rows = [[float(x) for x in r] for r in raw_list]
    else:
        return None

    if not ca_rows:
        return None

    def _row_at(pos: int) -> List[float]:
        if 0 <= pos < len(ca_rows):
            return ca_rows[pos]
        return [0.0, 0.0, 0.0, 0.0]

    pad_id, bos_id, eos_id, _, _, id_to_tok = _vocab_spec(int(vocab_size))
    aligned: List[List[float]] = []

    if not bekern_full.is_bekern_full_vocab_size(int(vocab_size)):
        for pos, raw_i in enumerate(seq_ids[1:]):
            i = int(raw_i)
            if i == eos_id:
                break
            if i in (pad_id, bos_id):
                continue
            if id_to_tok.get(i) is not None:
                aligned.append(_row_at(pos))
    else:
        spans_list = list(text_spans) if text_spans is not None else []
        span_idx = 0
        tok_stream: List[Tuple[int, int, str]] = []
        for pos, raw_i in enumerate(seq_ids[1:]):
            i = int(raw_i)
            if i == bekern_full.EOS_ID:
                break
            if i in (bekern_full.PAD_ID, bekern_full.BOS_ID):
                continue
            tok = bekern_full.FULL_ID_TO_TOKEN.get(i)
            if tok is not None:
                tok_stream.append((pos, i, tok))

        idx = 0
        n_toks = len(tok_stream)
        in_open_span = False
        while idx < n_toks:
            pos, i, tok = tok_stream[idx]
            row_cur = _row_at(pos)
            if tok == "<sys>" and in_open_span:
                aligned.append(row_cur)
                in_open_span = False
            if not in_open_span and tok == "tup-open":
                j = idx + 1
                a_parts = []
                while j < n_toks and tok_stream[j][2] in bekern_full._UINT_ARG_SET:
                    a_parts.append(tok_stream[j][2])
                    j += 1
                if a_parts and j < n_toks and tok_stream[j][2] == ":":
                    k = j + 1
                    n_parts = []
                    while k < n_toks and tok_stream[k][2] in bekern_full._UINT_ARG_SET:
                        n_parts.append(tok_stream[k][2])
                        k += 1
                    if n_parts:
                        aligned.append(row_cur)
                        idx = k
                        continue
            if not in_open_span and tok == "<multirest>":
                j = idx + 1
                has_d = False
                while j < n_toks and tok_stream[j][2] in bekern_full._UINT_ARG_SET:
                    has_d = True
                    j += 1
                aligned.append(row_cur)
                if has_d:
                    aligned.append(row_cur)
                    idx = j
                else:
                    idx += 1
                continue
            if i in bekern_full.TEXT_SPAN_OPEN_TOKEN_IDS:
                if in_open_span:
                    aligned.append(row_cur)
                aligned.append(row_cur)
                in_open_span = True
                if span_idx < len(spans_list):
                    sp = spans_list[span_idx]
                    span_idx += 1
                    decoded = sp if isinstance(sp, str) else bekern_full.decode_text_span_utf8(sp)
                    decoded = bekern_full.sanitize_decoded_text_span(decoded)
                    if tok == "<sys_lyr>" or (tok.startswith("<sys_lyr:") and tok.endswith(">")):
                        decoded = " ".join(bekern_full.strip_sys_lyr_span_body(decoded.split()))
                    for _ in decoded.split():
                        aligned.append(row_cur)
            elif tok == bekern_full.TEXT_SPAN_CLOSE_TOKEN:
                aligned.append(row_cur)
                in_open_span = False
            else:
                aligned.append(row_cur)
            idx += 1
        if in_open_span:
            aligned.append(aligned[-1] if aligned else [0.0, 0.0, 0.0, 0.0])

    n_target = len(decoded_toks)
    if len(aligned) > n_target:
        return aligned[:n_target]
    while len(aligned) < n_target:
        aligned.append(aligned[-1] if aligned else [0.0, 0.0, 0.0, 0.0])
    return aligned


def decode_two_gear_page(
    *,
    work_rgb: Image.Image,
    model: Any,
    cfg: Any,
    args: Any,
    device: torch.device,
    use_bf16: bool,
    eos_id: int,
    beam_size: int = 1,
    beam_length_penalty: float = 0.6,
    measure_beam_size: int = 1,
    measure_beam_cap: int = 4,
    measure_beam_lp: float = 2.0,
    measure_beam_max_window: int = 64,
    compute_logprob: bool = False,
    ilms_alpha: float = 0.0,
    ilms_conf_thr: float = 0.85,
    mem_blank: Optional[Any] = None,
    prev_state: Optional[str] = None,
    use_thumb_kv: bool = True,
) -> Dict[str, Any]:
    """Two-Gear page decoder using gutter-partitioned Mode-A / Mode-B band planning & stitching."""
    max_dim = int(getattr(args, "max_dim", 1536) or 1536)
    page_w = max(1, int(work_rgb.width))
    page_h_px = max(1, int(work_rgb.height))
    sp_px, sp_conf = staff_space_norm.estimate_staff_space_px(work_rgb)
    staff_centers = _estimate_staff_centers_for_two_gear(work_rgb, sp_px) if sp_conf >= 0.25 else []

    eff_sp = (
        float(sp_px)
        if (sp_conf >= 0.25 and math.isfinite(float(sp_px)) and float(sp_px) > 0.0)
        else 12.0
    )
    area_budget_px = max(256, int(max_dim) * int(max_dim))
    gear2_max_band_w = 4096
    gear2_max_band_h = 1280
    s_gear2 = min(14.5 / max(eff_sp, 1e-3), float(gear2_max_band_w) / float(page_w))
    target_band_w = uni_omr._round_mult16(
        float(page_w) * s_gear2, min_val=16, max_val=gear2_max_band_w
    )
    max_scaled_band_h = min(
        gear2_max_band_h, max(16, area_budget_px // max(16, target_band_w))
    )
    plan_max_band_h = max(
        max(32, int(round(10.0 * eff_sp))),
        min(gear2_max_band_h, int(math.floor(float(max_scaled_band_h) / max(s_gear2, 1e-6)))),
    )
    sp_at_single = (
        float(sp_px) * min(1.0, float(max_dim) / float(max(page_w, page_h_px)))
        if (sp_conf >= 0.25 and sp_px > 0.0)
        else None
    )
    plan = band_tiler.plan_two_mode_bands(
        work_rgb,
        staff_centers,
        eff_sp,
        max_band_h=plan_max_band_h,
        est_sp_px=(min(float(sp_px), float(sp_at_single)) if sp_at_single is not None else None),
        est_staves=(len(staff_centers) if staff_centers else None),
    )

    if len(plan.bands) <= 1:
        pil_im = uni_omr._resize_fullpage_pil(
            work_rgb,
            max_dim,
            min_max_dim=int(getattr(args, "min_max_dim", 0) or 0),
            area_budget=bool(getattr(args, "area_budget", False)),
            max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
        )
        img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
        aux_out: Dict[str, Any] = {}
        seq, mtp_stats, elapsed, mean_lp = _decode_single_view(
            model=model,
            cfg=cfg,
            img_t=img_t,
            args=args,
            device=device,
            use_bf16=use_bf16,
            beam_size=beam_size,
            beam_length_penalty=beam_length_penalty,
            measure_beam_size=measure_beam_size,
            measure_beam_cap=measure_beam_cap,
            measure_beam_lp=measure_beam_lp,
            measure_beam_max_window=measure_beam_max_window,
            compute_logprob=compute_logprob,
            ilms_alpha=ilms_alpha,
            ilms_conf_thr=ilms_conf_thr,
            mem_blank=mem_blank,
            aux_out=aux_out,
        )
        seq_ids = seq[0].detach().cpu().tolist()
        del img_t, seq
        raw_toks = decode_uni_compat(
            seq_ids,
            vocab_size=int(cfg.vocab_size),
            skip_special=True,
            text_spans=aux_out.get("text_spans"),
        )
        hit_eos = eos_id in seq_ids[1:]
        if not hit_eos:
            raw_toks = trim_truncated_tokens(raw_toks, vocab_size=int(cfg.vocab_size))
        return {
            "tokens": raw_toks,
            "hit_eos": hit_eos,
            "mtp_stats": mtp_stats,
            "elapsed": elapsed,
            "mean_logprob": mean_lp,
            "aux_out": aux_out,
            "two_gear_meta": {
                "gear": 1,
                "n_bands": len(plan.bands),
                "sp_px": round(float(sp_px), 2),
                "sp_conf": round(float(sp_conf), 3),
                "n_staves": len(staff_centers),
            },
        }

    band_records: List[Dict[str, Any]] = []
    prose_bands: List[Dict[str, Any]] = []
    band_sys_y_vals: List[float] = []
    band_effective_sps: List[float] = []
    total_elapsed = 0.0
    all_hit_eos = True
    last_mtp_stats: Optional[Dict[str, Any]] = None
    last_aux_out: Dict[str, Any] = {}
    lps: List[float] = []

    thumb_pack: Optional[Dict[str, Any]] = None
    if bool(use_thumb_kv) and callable(getattr(model, "encode_image", None)):
        router_tg = _get_model_router(model)
        n_bg_tg = int(getattr(router_tg, "n_bg_summary", 0) or 0)
        raw_max_mem = getattr(router_tg, "max_mem_tokens", None)
        if raw_max_mem is None:
            raw_max_mem = getattr(cfg, "max_mem_tokens", None)
        if raw_max_mem is None:
            raw_max_mem = getattr(getattr(model, "cfg", None), "max_mem_tokens", None)
        max_mem_tg = int(raw_max_mem) if raw_max_mem is not None else None
        thumb_k_cap = (
            min(512, max(n_bg_tg + 1, max_mem_tg // 2))
            if max_mem_tg is not None
            else 512
        )
        can_fit_thumb = (
            max_mem_tg is None
            or (max_mem_tg > max(1, 2 * n_bg_tg) and thumb_k_cap > n_bg_tg and (max_mem_tg - thumb_k_cap) > n_bg_tg)
        )
        if can_fit_thumb:
            try:
                thumb_pil = band_tiler.make_global_thumbnail(work_rgb, max_dim=512)
                if thumb_pil.mode != "RGB":
                    thumb_pil = thumb_pil.convert("RGB")
                thumb_t = uni_omr._pil_to_chw_tensor(thumb_pil).unsqueeze(0).to(device)
                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with torch.no_grad(), amp_ctx, override_max_mem_tokens(model, thumb_k_cap):
                    mem_t, aux_t, rinfo_t = model.encode_image(
                        thumb_t,
                        return_aux=bool(getattr(model, "sys_count_head", None) is not None),
                        scale_id=torch.zeros(1, dtype=torch.long, device=device),
                    )
                del thumb_t
                k_thumb = _mem_seq_len(mem_t)
                if k_thumb > thumb_k_cap:
                    mem_t = _slice_mem_seq(mem_t, thumb_k_cap)
                    k_thumb = thumb_k_cap
                if k_thumb > 0:
                    thumb_pack = {
                        "model": model,
                        "mem": mem_t,
                        "aux_enc": aux_t,
                        "router_info": rinfo_t if isinstance(rinfo_t, Mapping) else {},
                        "k_thumb": int(k_thumb),
                        "max_mem_tokens": max_mem_tg,
                    }
            except (AttributeError, NotImplementedError, TypeError):
                thumb_pack = None

    for b in plan.bands:
        band_prev_state = (
            band_tiler.slice_prev_state_for_band(prev_state, b.staff_start, b.staff_end)
            if prev_state
            else None
        )
        crop_im = band_tiler.crop_band_image(work_rgb, (b.y0, b.y1, b.band_idx, b.is_last))
        band_pil, eff_band_scale = _resize_gear2_band_pil(
            crop_im,
            sp_px=sp_px,
            sp_conf=sp_conf,
            max_dim=max_dim,
            max_band_w=gear2_max_band_w,
            max_band_h=gear2_max_band_h,
        )
        band_effective_sps.append(float(eff_sp) * float(eff_band_scale))
        img_t = uni_omr._pil_to_chw_tensor(band_pil).unsqueeze(0).to(device)
        b_aux: Dict[str, Any] = {}
        if band_prev_state:
            b_aux["prev_state"] = band_prev_state
        band_y_range = [float(b.y0) / float(page_h_px), float(b.y1) / float(page_h_px)]
        _thumb_tok = _THUMB_KV_CTX.set(thumb_pack) if thumb_pack is not None else None
        try:
            seq, mtp_stats, elapsed, mean_lp = _decode_single_view(
                model=model,
                cfg=cfg,
                img_t=img_t,
                args=args,
                device=device,
                use_bf16=use_bf16,
                beam_size=beam_size,
                beam_length_penalty=beam_length_penalty,
                measure_beam_size=measure_beam_size,
                measure_beam_cap=measure_beam_cap,
                measure_beam_lp=measure_beam_lp,
                measure_beam_max_window=measure_beam_max_window,
                compute_logprob=compute_logprob,
                ilms_alpha=ilms_alpha,
                ilms_conf_thr=ilms_conf_thr,
                mem_blank=mem_blank,
                aux_out=b_aux,
                scale_id=1,
                y_range_norm=band_y_range,
                want_ca_xy_stats=True,
            )
        finally:
            if _thumb_tok is not None:
                _THUMB_KV_CTX.reset(_thumb_tok)
        seq_ids = seq[0].detach().cpu().tolist()
        del img_t, seq
        b_toks = decode_uni_compat(
            seq_ids,
            vocab_size=int(cfg.vocab_size),
            skip_special=True,
            text_spans=b_aux.get("text_spans"),
        )
        b_eos = eos_id in seq_ids[1:]
        if not b_eos:
            b_toks = trim_truncated_tokens(b_toks, vocab_size=int(cfg.vocab_size))
        aligned_ca_xy = _align_ca_xy_stats_to_decoded_tokens(
            seq_ids,
            b_aux.get("ca_xy_stats"),
            b_toks,
            vocab_size=int(cfg.vocab_size),
            text_spans=b_aux.get("text_spans"),
        )
        all_hit_eos = all_hit_eos and b_eos
        total_elapsed += float(elapsed)
        last_mtp_stats = mtp_stats
        last_aux_out = b_aux
        _b_sy = b_aux.get("sys_y_norms")
        if isinstance(_b_sy, (list, tuple)):
            for _sy_item in _b_sy:
                if isinstance(_sy_item, (int, float)) and math.isfinite(float(_sy_item)):
                    band_sys_y_vals.append(float(_sy_item))
        if b_aux.get("prose_layout_out") is not None:
            prose_bands.append(
                {
                    "y_range_norm": [float(b.y0) / float(page_h_px), float(b.y1) / float(page_h_px)],
                    "prose_layout_out": b_aux["prose_layout_out"],
                }
            )
        if mean_lp is not None:
            lps.append(float(mean_lp))
        band_records.append(
            {
                "tokens": b_toks,
                "y0": b.y0,
                "y1": b.y1,
                "page_h": page_h_px,
                "mode": b.mode,
                "sys_indices": b.sys_indices,
                "staff_start": b.staff_start,
                "staff_end": b.staff_end,
                "ca_xy_stats": aligned_ca_xy,
            }
        )

    # Collapse consecutive Mode-A bands belonging to the same tall system via stitch_mode_a_bands,
    # then stitch all systems across the page via stitch_mode_b_bands.
    mode_b_inputs: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(band_records):
        rec = band_records[idx]
        if rec["mode"] == "mode_a":
            sys_key = rec["sys_indices"]
            grp = [rec]
            idx += 1
            while idx < len(band_records) and band_records[idx]["mode"] == "mode_a" and band_records[idx]["sys_indices"] == sys_key:
                grp.append(band_records[idx])
                idx += 1
            stitched_a = band_tiler.stitch_mode_a_bands(grp)
            mode_b_inputs.append(
                {
                    "tokens": stitched_a.split(),
                    "y0": grp[0]["y0"],
                    "y1": grp[-1]["y1"],
                    "ca_xy_stats": None,
                }
            )
        else:
            mode_b_inputs.append(rec)
            idx += 1

    stitched_page = band_tiler.stitch_mode_b_bands(mode_b_inputs)
    stitched_toks = stitched_page.split() if stitched_page else []
    last_aux_out = dict(last_aux_out)
    last_aux_out.pop("sys_y_norms", None)
    last_aux_out.pop("sys_y", None)
    if band_sys_y_vals:
        _sorted_sy = sorted(band_sys_y_vals)
        _dedup_sy: List[float] = []
        for _yc in _sorted_sy:
            if not _dedup_sy or (_yc - _dedup_sy[-1]) > 0.025:
                _dedup_sy.append(_yc)
        _stitched_n_sys = struct_mbr.count_emitted_systems(stitched_toks)
        _valid_tg_sy = _dflags.validate_sys_y_norms(
            _dedup_sy, expected_n_systems=_stitched_n_sys
        )
        if _valid_tg_sy is not None:
            last_aux_out["sys_y_norms"] = _valid_tg_sy
    if prose_bands:
        last_aux_out["prose_bands"] = prose_bands
    return {
        "tokens": stitched_toks,
        "hit_eos": all_hit_eos,
        "mtp_stats": last_mtp_stats,
        "elapsed": total_elapsed,
        "mean_logprob": (sum(lps) / len(lps)) if lps else None,
        "aux_out": last_aux_out,
        "two_gear_meta": {
            "gear": 2,
            "n_bands": len(plan.bands),
            "modes": [b.mode for b in plan.bands],
            "sp_px": round(float(sp_px), 2),
            "sp_conf": round(float(sp_conf), 3),
            "n_staves": len(staff_centers),
            "band_effective_sps": [round(float(v), 2) for v in band_effective_sps],
            "min_effective_sp": round(min(band_effective_sps), 2) if band_effective_sps else None,
            "used_thumb_kv": bool(thumb_pack is not None),
            "thumb_k_tokens": int(thumb_pack["k_thumb"]) if thumb_pack is not None else 0,
        },
    }


def evaluate_suite31(args: argparse.Namespace) -> Dict[str, Any]:
    if not Path(esg.ASER).is_file():
        raise FileNotFoundError(
            f"assembly-serialize binary not found at {esg.ASER}; build converter/assembly-serialize first."
        )
    if not Path(esg.EHARNESS).is_file():
        raise FileNotFoundError(
            f"eval-harness binary not found at {esg.EHARNESS}; build eval harness first."
        )
    use_cudnn = bool(getattr(args, "use_cudnn", False))
    no_cudnn_raw = getattr(args, "no_cudnn", None)
    if no_cudnn_raw is None:
        disable_cudnn = (sys.platform == "win32") and not use_cudnn
    else:
        disable_cudnn = bool(no_cudnn_raw) and not use_cudnn
    if disable_cudnn:
        torch.backends.cudnn.enabled = False
    device = torch.device(args.device)
    model, cfg, ckpt_meta = load_uni_checkpoint(
        args.ckpt,
        device=device,
        aniso_patch_merger=bool(getattr(args, "aniso_patch_merger", False)),
    )
    _, pieces = resolve_manifest_pieces(args.manifest)

    if args.pieces:
        wanted = {s.strip() for s in args.pieces.split(",") if s.strip()}
        pieces = [p for p in pieces if p["slug"] in wanted]
    if args.limit_pieces is not None:
        pieces = pieces[: int(args.limit_pieces)]

    apply_raw_decode_overrides(args, model=model)
    use_bf16 = bool(getattr(args, "bf16", False) and device.type == "cuda")
    beam_size = int(getattr(args, "beam_size", 1))
    if beam_size < 1:
        raise ValueError(f"--beam-size must be >= 1, got {beam_size}")
    beam_length_penalty = float(getattr(args, "beam_length_penalty", 0.6))
    measure_beam_size = int(getattr(args, "measure_beam_size", 1))
    if measure_beam_size < 0:
        raise ValueError(f"--measure-beam-size must be >= 0, got {measure_beam_size}")
    measure_beam_cap = int(getattr(args, "measure_beam_cap", 4))
    measure_beam_lp = float(getattr(args, "measure_beam_lp", 2.0))
    measure_beam_max_window = int(getattr(args, "measure_beam_max_window", 64))
    use_oemer_dewarp = bool(getattr(args, "oemer_dewarp", False))
    use_gated_no_dewarp = bool(getattr(args, "gated_no_dewarp", False))
    use_crop_dark_borders = bool(getattr(args, "crop_dark_borders", False))
    use_auto_bg_flat = bool(getattr(args, "auto_bg_flat", False))
    use_dewarp_2d_3band = bool(getattr(args, "dewarp_2d_3band", False))
    use_router_pbt = bool(getattr(args, "router_percentile_border_thr", False))
    use_unitsize_norm = bool(getattr(args, "unitsize_norm", False))
    use_archival_autocrop = bool(getattr(args, "archival_autocrop", False))
    use_sepia_contrast_boost = bool(getattr(args, "sepia_contrast_boost", False))
    use_two_pass_crop = bool(getattr(args, "two_pass_crop", False))
    two_pass_crop_max_dim = int(getattr(args, "two_pass_crop_max_dim", 1280))
    if two_pass_crop_max_dim < 128:
        raise ValueError(f"--two-pass-crop-max-dim must be >= 128, got {two_pass_crop_max_dim}")
    ilms_alpha = float(getattr(args, "ilms_alpha", 0.0))
    ilms_conf_thr = float(getattr(args, "ilms_conf_thr", 0.85))
    if ilms_alpha < 0.0:
        raise ValueError(f"--ilms-alpha must be >= 0.0, got {ilms_alpha}")
    if not (0.0 < ilms_conf_thr <= 1.0):
        raise ValueError(f"--ilms-conf-thr must be in (0, 1], got {ilms_conf_thr}")
    ttt_mode = str(getattr(args, "ttt_mode", "none")).strip().lower()
    if ttt_mode not in ("none", "backbone_cons"):
        raise ValueError(f"--ttt-mode must be 'none' or 'backbone_cons', got {ttt_mode!r}")
    ttt_conf_skip_thr_raw = getattr(args, "ttt_conf_skip_thr", None)
    ttt_conf_skip_thr: Optional[float] = (
        float(ttt_conf_skip_thr_raw) if ttt_conf_skip_thr_raw is not None else None
    )
    max_keep_ratio_override = getattr(args, "max_keep_ratio_override", None)
    router_eval_thr_raw = getattr(args, "router_eval_thr", None)
    router_eval_thr_override: Optional[float] = (
        float(router_eval_thr_raw) if router_eval_thr_raw is not None else None
    )
    max_mem_tokens_raw = getattr(args, "max_mem_tokens", 0)
    max_mem_tokens_override: Optional[int] = (
        int(max_mem_tokens_raw)
        if (max_mem_tokens_raw is not None and int(max_mem_tokens_raw) > 0)
        else None
    )
    tta_scales = parse_tta_scales(getattr(args, "tta_scales", None))
    tta_rerank = str(getattr(args, "tta_rerank", "fsa_logprob_mbr")).strip().lower()
    if tta_scales and tta_rerank not in TTA_RERANK_MODES:
        raise ValueError(
            f"--tta-rerank must be one of {TTA_RERANK_MODES}, got {tta_rerank!r}"
        )
    if tta_scales and ttt_mode != "none":
        raise ValueError("--tta-scales cannot be combined with --ttt-mode")
    if tta_scales and use_two_pass_crop:
        raise ValueError("--tta-scales cannot be combined with --two-pass-crop")
    if use_two_pass_crop and ttt_mode != "none":
        raise ValueError("--two-pass-crop cannot be combined with --ttt-mode")

    if beam_size > 1:
        mode_tag = (
            f"beam{beam_size}(lp={beam_length_penalty:g})"
            + ("+grammar" if args.use_grammar else "")
            + ("(strict)" if (args.use_grammar and args.strict_grammar) else "")
        )
    else:
        mode_tag = (
            ("ilms" if ilms_alpha > 0.0 else ("mtp-spec" if (args.use_mtp_spec or measure_beam_size > 1) else "greedy"))
            + ("+grammar" if args.use_grammar else "")
            + ("(strict)" if (args.use_grammar and args.strict_grammar) else "")
            + (
                f"+mbeam{measure_beam_size}(cap={measure_beam_cap},lp={measure_beam_lp:g},w={measure_beam_max_window})"
                if (measure_beam_size > 1 and ilms_alpha <= 0.0)
                else ""
            )
            + (f"(a={ilms_alpha:.2f},thr={ilms_conf_thr:.2f})" if ilms_alpha > 0.0 else "")
        )
    if use_archival_autocrop:
        mode_tag += "+autocrop"
    if use_sepia_contrast_boost:
        mode_tag += "+sepia"
    if use_crop_dark_borders:
        mode_tag += "+cropbg"
    if use_auto_bg_flat:
        mode_tag += "+autobgflat"
    if use_dewarp_2d_3band:
        mode_tag += "+dewarp2d"
    elif use_oemer_dewarp:
        mode_tag += "+dewarp"
    if use_router_pbt:
        mode_tag += "+pbt"
    if use_unitsize_norm:
        mode_tag += "+unitsize"
    if use_two_pass_crop:
        mode_tag += f"+2pass({two_pass_crop_max_dim})"
    if ttt_mode != "none":
        skip_tag = f",skip={ttt_conf_skip_thr:.3f}" if ttt_conf_skip_thr is not None else ""
        mode_tag += f"+ttt({ttt_mode}{skip_tag})"
    if tta_scales:
        mode_tag += f"+tta({','.join(str(s) for s in tta_scales)}:{tta_rerank})"
    if bool(getattr(args, "bar_kv_rewind", False)):
        _rw_max = int(getattr(args, "bar_kv_rewind_max_per_page", 3) or 3)
        _rw_k = int(getattr(args, "bar_kv_rewind_beam", 4) or 4)
        mode_tag += f"+barkv(k={_rw_k},max={_rw_max})"
    mkr_str = (
        f" | max_keep_ratio_override={float(max_keep_ratio_override):g}"
        if max_keep_ratio_override is not None
        else ""
    )
    mmt_str = (
        f" | max_mem_tokens={max_mem_tokens_override}"
        if max_mem_tokens_override is not None
        else ""
    )
    dim_str = (
        f"tta_scales={','.join(str(s) for s in tta_scales)}"
        if tta_scales
        else f"max_dim={args.max_dim}"
    )
    _router_obj = _get_model_router(model)
    _active_rthr = (
        router_eval_thr_override
        if router_eval_thr_override is not None
        else (
            float(getattr(_router_obj, "active_eval_saliency_thr", getattr(_router_obj, "saliency_thr", 0.05)))
            if _router_obj is not None
            else None
        )
    )
    rthr_str = f" | router_eval_thr={_active_rthr:g}" if _active_rthr is not None else ""
    raw_str = " | RAW_DECODE=ON" if bool(getattr(args, "raw_decode", False)) else ""
    print(
        f"[UniOMR suite31_hw] ckpt={args.ckpt} (arch={ckpt_meta['arch']}, step={ckpt_meta['step']}) | "
        f"device={device} | mode={mode_tag} | {dim_str} | "
        f"max_len={args.max_len} | pieces={len(pieces)}{mkr_str}{mmt_str}{rthr_str}{raw_str}",
        flush=True,
    )

    piece_rows: List[Dict[str, Any]] = []
    _, _, eos_id, _, _, _ = _vocab_spec(int(cfg.vocab_size))

    _rw_vkl_thr_arg = getattr(args, "rewind_visual_kl_thr", None)
    _rw_vkl_active = bool(getattr(args, "bar_kv_rewind", False)) and (
        float(_rw_vkl_thr_arg) > 0.0
        if _rw_vkl_thr_arg is not None
        else bool(getattr(args, "bar_kv_rewind_visual_kl", False))
    )
    need_mem_blank = (ilms_alpha > 0.0) or _rw_vkl_active

    ttt_session: Optional[Any] = None
    ttt_steps: int = 0
    if ttt_mode != "none":
        import trial_2028_ttt_adapt as ttt_mod  # noqa: PLC0415

        ttt_session, ttt_steps = ttt_mod.build_ttt_session(
            model,
            mode=ttt_mode,
            use_bf16=use_bf16,
            strict_grammar=args.strict_grammar,
            conf_skip_thr=ttt_conf_skip_thr,
        )

    _tmp_base = os.environ.get("UNIOMR_TMPDIR") or (
        r"D:\tmp" if Path(r"D:\tmp").is_dir() else None
    )
    pages_decoded = 0
    with (
        tempfile.TemporaryDirectory(prefix="uni_s31_", dir=_tmp_base) as _wd,
        override_max_keep_ratio(model, max_keep_ratio_override),
        override_max_mem_tokens(model, max_mem_tokens_override),
        override_router_eval_thr(model, router_eval_thr_override),
        override_router_percentile_border_thr(model, use_router_pbt),
    ):
        workdir = Path(_wd)
        mem_blank_cached: Optional[Any] = None
        if need_mem_blank:
            blank_pil = build_canonical_blank_pil(int(args.max_dim))
            blank_t = uni_omr._pil_to_chw_tensor(blank_pil).unsqueeze(0).to(device)
            with torch.no_grad():
                b_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with b_ctx:
                    mem_blank_val, _, blank_rinfo = model.encode_image(blank_t, return_aux=False)
                    mem_blank_cached = (mem_blank_val, blank_rinfo.get("coord_feat"))
            del blank_t
        for idx, piece in enumerate(pieces, start=1):
            slug = piece["slug"]
            is_hw = piece["handwritten"]
            tag = "HW" if is_hw else "PR"
            prow: Dict[str, Any] = {
                "piece": slug,
                "handwritten": is_hw,
                "stratum": piece["stratum"],
            }
            try:
                ref_page_toks, page_ref_notes = esg.suite31_page_refs(
                    piece["gt"], "uni-" + slug, workdir
                )
                prow["ref_tokens"] = len(ref_page_toks)
            except Exception as e:  # noqa: BLE001
                prow["skipped"] = True
                prow["reason"] = f"ref-error: {str(e)[:160]}"
                piece_rows.append(prow)
                print(f"[{idx:02d}/{len(pieces):02d}] {slug:34s} [{tag}] SKIP ref-error: {e}", flush=True)
                continue

            for domain in ("clean", "photo"):
                img_path: Path = piece[domain]
                tta_selected_scale: Optional[int] = None
                tta_views_summary: Optional[List[Dict[str, Any]]] = None
                pre_meta: Dict[str, Any] = {}
                decode_aux_out: Dict[str, Any] = {}

                with Image.open(img_path) as raw_im:
                    work_rgb = raw_im.convert("RGB")
                if use_archival_autocrop:
                    work_rgb, ac_meta = preprocess_archival.archival_autocrop(work_rgb)
                    pre_meta["archival_autocrop"] = ac_meta
                if use_crop_dark_borders:
                    work_rgb, cb_meta = preprocess_dewarp.crop_dark_borders(
                        work_rgb, percentile_thr=use_router_pbt
                    )
                    pre_meta["crop_dark_borders"] = cb_meta
                if use_auto_bg_flat:
                    work_rgb, bgf_meta = struct_mbr.auto_bg_flat_rgb(work_rgb)
                    pre_meta["auto_bg_flat"] = bgf_meta
                if use_sepia_contrast_boost:
                    work_rgb, sc_meta = preprocess_archival.sepia_contrast_boost(work_rgb)
                    pre_meta["sepia_contrast_boost"] = sc_meta
                pre_dewarp_rgb = work_rgb.copy() if (use_gated_no_dewarp and (use_dewarp_2d_3band or use_oemer_dewarp)) else None
                if use_dewarp_2d_3band:
                    work_rgb, dw2_meta = preprocess_dewarp.oemer_staffline_2d_bilinear_dewarp(work_rgb)
                    pre_meta["dewarp_2d_3band"] = dw2_meta
                elif use_oemer_dewarp:
                    work_rgb, dw_meta = preprocess_dewarp.oemer_staffline_vertical_dewarp(work_rgb)
                    pre_meta.update(dw_meta)

                if use_two_pass_crop and not tta_scales:
                    tp_res = twopass_system_crop.decode_twopass_crops(
                        model=model,
                        cfg=cfg,
                        full_img_pil=work_rgb,
                        crop_max_dim=two_pass_crop_max_dim,
                        pass1_max_dim=int(args.max_dim),
                        max_len_per_sys=min(int(args.max_len), 1536),
                        device=device,
                        use_bf16=use_bf16,
                        use_grammar=args.use_grammar,
                        strict_grammar=args.strict_grammar,
                        use_mtp_spec=args.use_mtp_spec,
                        decode_guard_cfg=_build_decode_guard_cfg(args),
                        all_rest_gate=bool(getattr(args, "all_rest_gate", False)),
                    )
                    pred_raw_toks = tp_res["pred_raw_toks"]
                    page_hit_eos = bool(tp_res["hit_eos"])
                    mtp_stats = tp_res["mtp_stats"]
                    elapsed = float(tp_res["elapsed_secs"])
                    decode_aux_out["sys_count_pred"] = float(tp_res["expected_sys_count"])
                    pre_meta["two_pass_crop"] = {
                        "crop_max_dim": two_pass_crop_max_dim,
                        "expected_sys_count": round(float(tp_res["expected_sys_count"]), 4),
                        "n_boxes": len(tp_res["boxes"]),
                        "boxes": [list(b) for b in tp_res["boxes"]],
                    }
                    hyp_page_toks, n_sys = stitch_uni_tokens(
                        pred_raw_toks,
                        skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                        expected_sys_count=decode_aux_out.get("sys_count_pred"),
                    )
                    # Layer-4 1-retry gated_no_dewarp: if dewarp was applied and emitted_sys < predicted_sys_count,
                    # retry once on the pre-dewarp image and keep retry iff it recovers more systems.
                    _pred_sys_cnt = decode_aux_out.get("sys_count_pred")
                    if (
                        pre_dewarp_rgb is not None
                        and _pred_sys_cnt is not None
                        and float(_pred_sys_cnt) >= 1.5
                        and int(n_sys) < int(round(float(_pred_sys_cnt)))
                    ):
                        _retry_pil = uni_omr._resize_fullpage_pil(
                            pre_dewarp_rgb,
                            int(target_dim),
                            min_max_dim=int(getattr(args, "min_max_dim", 0) or 0),
                            area_budget=bool(getattr(args, "area_budget", False)),
                            max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
                        )
                        _retry_t = uni_omr._pil_to_chw_tensor(_retry_pil).unsqueeze(0).to(device)
                        _retry_aux: Dict[str, Any] = {}
                        _r_seq, _r_mtp, _r_el, _ = _decode_single_view(
                            model=model,
                            cfg=cfg,
                            img_t=_retry_t,
                            args=args,
                            device=device,
                            use_bf16=use_bf16,
                            beam_size=beam_size,
                            beam_length_penalty=beam_length_penalty,
                            measure_beam_size=measure_beam_size,
                            measure_beam_cap=measure_beam_cap,
                            measure_beam_lp=measure_beam_lp,
                            measure_beam_max_window=measure_beam_max_window,
                            compute_logprob=False,
                            ilms_alpha=ilms_alpha,
                            ilms_conf_thr=ilms_conf_thr,
                            mem_blank=mem_blank_cached,
                            aux_out=_retry_aux,
                        )
                        _r_ids = _r_seq[0].detach().cpu().tolist()
                        del _retry_t, _r_seq
                        _r_toks = decode_uni_compat(
                            _r_ids,
                            vocab_size=int(cfg.vocab_size),
                            skip_special=True,
                            text_spans=_retry_aux.get("text_spans"),
                        )
                        _r_eos = eos_id in _r_ids[1:]
                        if not _r_eos:
                            _r_toks = trim_truncated_tokens(_r_toks, vocab_size=int(cfg.vocab_size))
                        _r_hyp, _r_nsys = stitch_uni_tokens(
                            _r_toks,
                            skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                            expected_sys_count=_retry_aux.get("sys_count_pred"),
                        )
                        pre_meta["gated_no_dewarp_retry"] = {
                            "triggered": True,
                            "orig_sys": int(n_sys),
                            "retry_sys": int(_r_nsys),
                            "pred_sys": round(float(_pred_sys_cnt), 2),
                            "adopted": bool(_r_nsys > n_sys),
                        }
                        if _r_nsys > n_sys:
                            pred_raw_toks = _r_toks
                            hyp_page_toks = _r_hyp
                            n_sys = _r_nsys
                            page_hit_eos = _r_eos
                            mtp_stats = _r_mtp
                            elapsed += _r_el

                    hyp_txt = workdir / f"uni-{slug}-{domain}-hyp-bekern.txt"
                    hyp_txt.write_text(" ".join(hyp_page_toks) + "\n", encoding="utf-8")
                    hyp_notes = workdir / f"uni-{slug}-{domain}-hyp-notes.json"
                    _tp_dec_cmd = [
                        esg.ASER, "bekern-decode", "--input", str(hyp_txt), "--out", str(hyp_notes),
                    ]
                    if _is_bekern_full_vocab(int(cfg.vocab_size)) or bool(getattr(cfg, "bekern_full", False)):
                        _tp_dec_cmd.append("--lenient")
                    bekern_decode_ok, dec_rc = _run_bekern_decode_cli(
                        _tp_dec_cmd, hyp_notes, timeout=30
                    )
                elif bool(getattr(args, "two_gear", False)):
                    tg_res = decode_two_gear_page(
                        work_rgb=work_rgb,
                        model=model,
                        cfg=cfg,
                        args=args,
                        device=device,
                        use_bf16=use_bf16,
                        eos_id=eos_id,
                        beam_size=beam_size,
                        beam_length_penalty=beam_length_penalty,
                        measure_beam_size=measure_beam_size,
                        measure_beam_cap=measure_beam_cap,
                        measure_beam_lp=measure_beam_lp,
                        measure_beam_max_window=measure_beam_max_window,
                        compute_logprob=False,
                        ilms_alpha=ilms_alpha,
                        ilms_conf_thr=ilms_conf_thr,
                        mem_blank=mem_blank_cached,
                    )
                    pred_raw_toks = list(tg_res["tokens"])
                    page_hit_eos = bool(tg_res["hit_eos"])
                    mtp_stats = tg_res["mtp_stats"]
                    elapsed = float(tg_res["elapsed"])
                    decode_aux_out.update(tg_res.get("aux_out") or {})
                    pre_meta["two_gear"] = tg_res.get("two_gear_meta")
                    hyp_page_toks, n_sys = stitch_uni_tokens(
                        pred_raw_toks,
                        skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                        expected_sys_count=decode_aux_out.get("sys_count_pred"),
                    )
                    hyp_txt = workdir / f"uni-{slug}-{domain}-hyp-bekern.txt"
                    hyp_txt.write_text(" ".join(hyp_page_toks) + "\n", encoding="utf-8")
                    hyp_notes = workdir / f"uni-{slug}-{domain}-hyp-notes.json"
                    _tg_dec_cmd = [
                        esg.ASER, "bekern-decode", "--input", str(hyp_txt), "--out", str(hyp_notes),
                    ]
                    if _is_bekern_full_vocab(int(cfg.vocab_size)) or bool(getattr(cfg, "bekern_full", False)):
                        _tg_dec_cmd.append("--lenient")
                    bekern_decode_ok, dec_rc = _run_bekern_decode_cli(
                        _tg_dec_cmd, hyp_notes, timeout=30
                    )
                elif not tta_scales:
                    if use_unitsize_norm:
                        target_dim, us_meta = preprocess_dewarp.estimate_unitsize_max_dim(
                            work_rgb, base_max_dim=int(args.max_dim)
                        )
                        pre_meta.update(us_meta)
                    else:
                        target_dim = int(args.max_dim)
                    pil_im = uni_omr._resize_fullpage_pil(
                        work_rgb,
                        target_dim,
                        min_max_dim=int(getattr(args, "min_max_dim", 0) or 0),
                        area_budget=bool(getattr(args, "area_budget", False)),
                        max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
                    )
                    img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
                    ttt_page_stats: Optional[Dict[str, Any]] = None
                    if ttt_session is not None:
                        ttt_session.restore()
                        try:
                            ttt_page_stats = ttt_session.adapt_on_page(img_t, steps=ttt_steps)
                            seq, mtp_stats, elapsed, _ = _decode_single_view(
                                model=model,
                                cfg=cfg,
                                img_t=img_t,
                                args=args,
                                device=device,
                                use_bf16=use_bf16,
                                beam_size=beam_size,
                                beam_length_penalty=beam_length_penalty,
                                measure_beam_size=measure_beam_size,
                                measure_beam_cap=measure_beam_cap,
                                measure_beam_lp=measure_beam_lp,
                                measure_beam_max_window=measure_beam_max_window,
                                compute_logprob=False,
                                ilms_alpha=ilms_alpha,
                                ilms_conf_thr=ilms_conf_thr,
                                mem_blank=mem_blank_cached,
                                aux_out=decode_aux_out,
                            )
                        finally:
                            ttt_session.restore()
                    else:
                        seq, mtp_stats, elapsed, _ = _decode_single_view(
                            model=model,
                            cfg=cfg,
                            img_t=img_t,
                            args=args,
                            device=device,
                            use_bf16=use_bf16,
                            beam_size=beam_size,
                            beam_length_penalty=beam_length_penalty,
                            measure_beam_size=measure_beam_size,
                            measure_beam_cap=measure_beam_cap,
                            measure_beam_lp=measure_beam_lp,
                            measure_beam_max_window=measure_beam_max_window,
                            compute_logprob=False,
                            ilms_alpha=ilms_alpha,
                            ilms_conf_thr=ilms_conf_thr,
                            mem_blank=mem_blank_cached,
                            aux_out=decode_aux_out,
                        )
                    if ttt_page_stats is not None:
                        pre_meta["ttt_steps"] = ttt_page_stats["steps"]
                        pre_meta["ttt_skipped"] = bool(ttt_page_stats.get("skipped_by_conf_gate", False))
                        pre_meta["ttt_mean_logprob"] = ttt_page_stats.get("mean_logprob")
                        pre_meta["ttt_elapsed_secs"] = ttt_page_stats["elapsed_secs"]
                    seq_ids = seq[0].detach().cpu().tolist()
                    del img_t, seq
                    pred_raw_toks = decode_uni_compat(
                        seq_ids,
                        vocab_size=int(cfg.vocab_size),
                        skip_special=True,
                        text_spans=decode_aux_out.get("text_spans"),
                    )
                    page_hit_eos = eos_id in seq_ids[1:]
                    if not page_hit_eos:
                        pred_raw_toks = trim_truncated_tokens(
                            pred_raw_toks, vocab_size=int(cfg.vocab_size)
                        )
                    hyp_page_toks, n_sys = stitch_uni_tokens(
                        pred_raw_toks,
                        skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                        expected_sys_count=decode_aux_out.get("sys_count_pred"),
                    )
                    # Layer-4 1-retry gated_no_dewarp: if dewarp was applied and emitted_sys < predicted_sys_count,
                    # retry once on the pre-dewarp image and keep retry iff it recovers more systems.
                    _pred_sys_cnt = decode_aux_out.get("sys_count_pred")
                    if (
                        pre_dewarp_rgb is not None
                        and _pred_sys_cnt is not None
                        and float(_pred_sys_cnt) >= 1.5
                        and int(n_sys) < int(round(float(_pred_sys_cnt)))
                    ):
                        _retry_pil = uni_omr._resize_fullpage_pil(
                            pre_dewarp_rgb,
                            int(target_dim),
                            min_max_dim=int(getattr(args, "min_max_dim", 0) or 0),
                            area_budget=bool(getattr(args, "area_budget", False)),
                            max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
                        )
                        _retry_t = uni_omr._pil_to_chw_tensor(_retry_pil).unsqueeze(0).to(device)
                        _retry_aux: Dict[str, Any] = {}
                        _r_seq, _r_mtp, _r_el, _ = _decode_single_view(
                            model=model,
                            cfg=cfg,
                            img_t=_retry_t,
                            args=args,
                            device=device,
                            use_bf16=use_bf16,
                            beam_size=beam_size,
                            beam_length_penalty=beam_length_penalty,
                            measure_beam_size=measure_beam_size,
                            measure_beam_cap=measure_beam_cap,
                            measure_beam_lp=measure_beam_lp,
                            measure_beam_max_window=measure_beam_max_window,
                            compute_logprob=False,
                            ilms_alpha=ilms_alpha,
                            ilms_conf_thr=ilms_conf_thr,
                            mem_blank=mem_blank_cached,
                            aux_out=_retry_aux,
                        )
                        _r_ids = _r_seq[0].detach().cpu().tolist()
                        del _retry_t, _r_seq
                        _r_toks = decode_uni_compat(
                            _r_ids,
                            vocab_size=int(cfg.vocab_size),
                            skip_special=True,
                            text_spans=_retry_aux.get("text_spans"),
                        )
                        _r_eos = eos_id in _r_ids[1:]
                        if not _r_eos:
                            _r_toks = trim_truncated_tokens(_r_toks, vocab_size=int(cfg.vocab_size))
                        _r_hyp, _r_nsys = stitch_uni_tokens(
                            _r_toks,
                            skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                            expected_sys_count=_retry_aux.get("sys_count_pred"),
                        )
                        pre_meta["gated_no_dewarp_retry"] = {
                            "triggered": True,
                            "orig_sys": int(n_sys),
                            "retry_sys": int(_r_nsys),
                            "pred_sys": round(float(_pred_sys_cnt), 2),
                            "adopted": bool(_r_nsys > n_sys),
                        }
                        if _r_nsys > n_sys:
                            pred_raw_toks = _r_toks
                            hyp_page_toks = _r_hyp
                            n_sys = _r_nsys
                            page_hit_eos = _r_eos
                            mtp_stats = _r_mtp
                            elapsed += _r_el

                    hyp_txt = workdir / f"uni-{slug}-{domain}-hyp-bekern.txt"
                    hyp_txt.write_text(" ".join(hyp_page_toks) + "\n", encoding="utf-8")
                    hyp_notes = workdir / f"uni-{slug}-{domain}-hyp-notes.json"
                    _dec_cmd = [
                        esg.ASER, "bekern-decode", "--input", str(hyp_txt), "--out", str(hyp_notes),
                    ]
                    if _is_bekern_full_vocab(int(cfg.vocab_size)) or bool(getattr(cfg, "bekern_full", False)):
                        _dec_cmd.append("--lenient")
                    bekern_decode_ok, dec_rc = _run_bekern_decode_cli(
                        _dec_cmd, hyp_notes, timeout=30
                    )
                else:
                    view_candidates: List[Dict[str, Any]] = []
                    total_elapsed = 0.0
                    for scale_dim in tta_scales:
                        pil_im = uni_omr._resize_fullpage_pil(
                            work_rgb,
                            scale_dim,
                            min_max_dim=int(getattr(args, "min_max_dim", 0) or 0),
                            area_budget=bool(getattr(args, "area_budget", False)),
                            max_edge=int(getattr(args, "area_budget_max_edge", 2048) or 2048),
                        )
                        img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
                        v_aux_out: Dict[str, Any] = {}
                        v_seq, v_mtp_stats, v_elapsed, v_mean_lp = _decode_single_view(
                            model=model,
                            cfg=cfg,
                            img_t=img_t,
                            args=args,
                            device=device,
                            use_bf16=use_bf16,
                            beam_size=beam_size,
                            beam_length_penalty=beam_length_penalty,
                            measure_beam_size=measure_beam_size,
                            measure_beam_cap=measure_beam_cap,
                            measure_beam_lp=measure_beam_lp,
                            measure_beam_max_window=measure_beam_max_window,
                            compute_logprob=True,
                            ilms_alpha=ilms_alpha,
                            ilms_conf_thr=ilms_conf_thr,
                            mem_blank=mem_blank_cached,
                            aux_out=v_aux_out,
                        )
                        total_elapsed += v_elapsed
                        v_seq_ids = v_seq[0].detach().cpu().tolist()
                        del img_t, v_seq
                        v_hit_eos = eos_id in v_seq_ids[1:]
                        v_pred_raw = decode_uni_compat(
                            v_seq_ids,
                            vocab_size=int(cfg.vocab_size),
                            skip_special=True,
                            text_spans=v_aux_out.get("text_spans"),
                        )
                        if not v_hit_eos:
                            v_pred_raw = trim_truncated_tokens(
                                v_pred_raw, vocab_size=int(cfg.vocab_size)
                            )
                        v_hyp_page_toks, v_n_sys = stitch_uni_tokens(
                            v_pred_raw,
                            skip_dup_sys_trunc=bool(getattr(args, "skip_dup_sys_trunc", False)),
                        )

                        v_hyp_txt = workdir / f"uni-{slug}-{domain}-s{scale_dim}-hyp-bekern.txt"
                        v_hyp_txt.write_text(" ".join(v_hyp_page_toks) + "\n", encoding="utf-8")
                        v_hyp_notes = workdir / f"uni-{slug}-{domain}-s{scale_dim}-hyp-notes.json"
                        _v_dec_cmd = [
                            esg.ASER, "bekern-decode", "--input", str(v_hyp_txt), "--out", str(v_hyp_notes),
                        ]
                        if _is_bekern_full_vocab(int(cfg.vocab_size)) or bool(getattr(cfg, "bekern_full", False)):
                            _v_dec_cmd.append("--lenient")
                        v_bekern_ok, v_dec_rc = _run_bekern_decode_cli(
                            _v_dec_cmd, v_hyp_notes, timeout=30
                        )
                        v_fsa = compute_fsa_beat_metrics(
                            v_hyp_page_toks, hit_eos=v_hit_eos, bekern_decode_ok=v_bekern_ok
                        )
                        view_candidates.append({
                            "scale": int(scale_dim),
                            "pred_raw_toks": v_pred_raw,
                            "hyp_page_toks": v_hyp_page_toks,
                            "n_sys": v_n_sys,
                            "hyp_notes": v_hyp_notes,
                            "bekern_decode_ok": v_bekern_ok,
                            "dec_rc": v_dec_rc,
                            "hit_eos": v_hit_eos,
                            "mtp_stats": v_mtp_stats,
                            "aux_out": v_aux_out,
                            "elapsed_secs": v_elapsed,
                            "mean_logprob": float(v_mean_lp) if v_mean_lp is not None else -10.0,
                            **v_fsa,
                        })

                    winner, mbr_votes, rerank_scores = select_tta_view(
                        view_candidates, rerank=tta_rerank
                    )
                    pred_raw_toks = winner["pred_raw_toks"]
                    page_hit_eos = bool(winner["hit_eos"])
                    hyp_page_toks = winner["hyp_page_toks"]
                    n_sys = int(winner["n_sys"])
                    hyp_notes = winner["hyp_notes"]
                    bekern_decode_ok = bool(winner["bekern_decode_ok"])
                    dec_rc = int(winner["dec_rc"])
                    mtp_stats = winner["mtp_stats"]
                    decode_aux_out = winner.get("aux_out") or {}
                    elapsed = max(1e-6, total_elapsed)
                    tta_selected_scale = int(winner["scale"])
                    tta_views_summary = [
                        {
                            "scale": c["scale"],
                            "fsa_beat_score": c["fsa_beat_score"],
                            "mean_logprob": round(float(c["mean_logprob"]), 6),
                            "mbr_vote": round(float(mbr_votes[i]), 6),
                            "tta_rerank_score": round(float(rerank_scores[i]), 6),
                            "beat_conservation_rate": c["beat_conservation_rate"],
                            "has_loop": c["has_loop"],
                            "hit_eos": c["hit_eos"],
                            "bekern_decode_ok": c["bekern_decode_ok"],
                            "n_pred_toks": len(c["hyp_page_toks"]),
                            "elapsed_secs": round(float(c["elapsed_secs"]), 4),
                        }
                        for i, c in enumerate(view_candidates)
                    ]

                # 1. Token-level F1, ordered TokLCS F1, canonical voice-major TokLCS & SER
                tok_edits = uni_omr.levenshtein_distance(ref_page_toks, hyp_page_toks)
                tok_ser = tok_edits / max(1, len(ref_page_toks))
                _, _, tok_f1 = uni_omr.compute_token_f1(ref_page_toks, hyp_page_toks)
                tok_lcs = compute_token_lcs_f1(ref_page_toks, hyp_page_toks)
                canonical_tok_lcs = compute_token_lcs_f1(
                    grammar.canonicalize_measure_voices(ref_page_toks),
                    grammar.canonicalize_measure_voices(hyp_page_toks),
                )

                # 2. Note-level F1 & SER via assembly-serialize + eval-harness
                ref_notes_cnt: Optional[int] = None
                hyp_notes_cnt: Optional[int] = None
                note_hr_ratio: Optional[float] = None
                if not bekern_decode_ok:
                    note_f1 = 0.0
                    note_ser = 1.0
                    proxy_fixes = None
                    decode_ok = False
                    zero_reason = f"bekern-decode-rc-{dec_rc}"
                else:
                    sc = esg.score_notes_pair(
                        page_ref_notes,
                        hyp_notes,
                        workdir,
                        f"uni-{slug}-{domain}",
                        esg.EHARNESS,
                        esg.ASER,
                    )
                    note_f1 = float(sc.get("f1", 0.0))
                    note_ser = float(sc.get("ser", 1.0))
                    proxy_fixes = sc.get("proxy_fixes")
                    decode_ok = not bool(sc.get("zeroed"))
                    zero_reason = sc.get("zero_reason")
                    ref_notes_cnt = sc.get("ref_len")
                    hyp_notes_cnt = sc.get("hyp_len")
                    if ref_notes_cnt is not None and ref_notes_cnt > 0 and hyp_notes_cnt is not None:
                        note_hr_ratio = float(hyp_notes_cnt) / float(ref_notes_cnt)

                flags = _dflags.decode_flags(
                    hit_eos=page_hit_eos, hyp_toks=hyp_page_toks, ref_toks=ref_page_toks
                )
                if flags["truncated"]:
                    # A truncated page must never read as a clean decode.
                    decode_ok = False
                    zero_reason = zero_reason or (
                        "truncated-no-eos" if flags["no_eos"] else "truncated-short-output"
                    )
                n_gen = max(1, len(pred_raw_toks) + 1)
                tok_per_sec = n_gen / elapsed

                pfx = domain + "_"
                prow[pfx + "tok_f1"] = round(tok_f1, 6)
                prow[pfx + "tok_lcs"] = round(tok_lcs, 6)
                prow[pfx + "canonical_tok_lcs"] = round(canonical_tok_lcs, 6)
                prow[pfx + "tok_ser"] = round(tok_ser, 6)
                prow[pfx + "note_f1"] = round(note_f1, 6)
                prow[pfx + "note_ser"] = round(note_ser, 6)
                prow[pfx + "ref_notes"] = ref_notes_cnt
                prow[pfx + "hyp_notes"] = hyp_notes_cnt
                prow[pfx + "note_hr_ratio"] = round(note_hr_ratio, 4) if note_hr_ratio is not None else None
                prow[pfx + "proxy_fixes"] = proxy_fixes
                prow[pfx + "decode_ok"] = decode_ok
                for _k, _v in flags.items():
                    prow[pfx + _k] = _v
                prow[pfx + "zero_reason"] = zero_reason
                prow[pfx + "n_sys"] = n_sys
                if decode_aux_out.get("sys_count_pred") is not None:
                    prow[pfx + "sys_count_pred"] = round(float(decode_aux_out["sys_count_pred"]), 4)
                if decode_aux_out.get("rewind_telemetry") is not None:
                    prow[pfx + "rewind_telemetry"] = decode_aux_out["rewind_telemetry"]
                prow[pfx + "n_pred_toks"] = len(hyp_page_toks)
                prow[pfx + "elapsed_secs"] = round(elapsed, 4)
                prow[pfx + "tok_per_sec"] = round(tok_per_sec, 2)
                if pre_meta:
                    prow[pfx + "preprocess"] = pre_meta
                if tta_selected_scale is not None:
                    prow[pfx + "tta_selected_scale"] = tta_selected_scale
                    prow[pfx + "tta_views"] = tta_views_summary
                if mtp_stats is not None:
                    prow[pfx + "draft_proposed"] = mtp_stats["draft_proposed"]
                    prow[pfx + "draft_accepted"] = mtp_stats["draft_accepted"]
                    prow[pfx + "mtp_acceptance_rate"] = mtp_stats["acceptance_rate"]
                    prow[pfx + "measure_beam_triggers"] = mtp_stats.get("measure_beam_triggers", 0)
                    prow[pfx + "measure_beam_repaired"] = mtp_stats.get("measure_beam_repaired", 0)

                mtp_str = (
                    (
                        f" mtp_acc={mtp_stats['acceptance_rate']:.2f}"
                        if mtp_stats.get("acceptance_rate") is not None
                        else " mtp_acc=n/a"
                    )
                    if mtp_stats is not None
                    else ""
                )
                mb_str = (
                    f" mb={mtp_stats.get('measure_beam_repaired', 0)}/{mtp_stats.get('measure_beam_triggers', 0)}"
                    if (mtp_stats is not None and measure_beam_size > 1)
                    else ""
                )
                tta_str = f" tta={tta_selected_scale}" if tta_selected_scale is not None else ""
                hr_str = f" H/R={note_hr_ratio:.2f}" if note_hr_ratio is not None else ""
                trunc_str = " TRUNC" if flags["truncated"] else ""
                dec_str = "OK" if decode_ok else f"FAIL({zero_reason})"
                print(
                    f"[{idx:02d}/{len(pieces):02d}] {slug:34s} [{tag}|{domain:5s}] "
                    f"tokF1={tok_f1:.3f} tokLCS={tok_lcs:.3f} tokSER={tok_ser:.3f} | "
                    f"noteF1={note_f1:.3f} noteSER={note_ser:.3f}{hr_str} ({dec_str}){trunc_str} | "
                    f"sys={n_sys} tok={len(hyp_page_toks):4d} {tok_per_sec:5.1f}tok/s{mtp_str}{mb_str}{tta_str}",
                    flush=True,
                )
                pages_decoded += 1
                if device.type == "cuda" and (
                    tta_scales or ttt_session is not None or (pages_decoded % 5 == 0)
                ):
                    torch.cuda.empty_cache()

            piece_rows.append(prow)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    summary = summarize_suite31_rows(piece_rows)

    _print_summary_table(summary, mode_tag=mode_tag)

    report = {
        "ckpt": str(args.ckpt),
        "ckpt_meta": ckpt_meta,
        "model_config": asdict(cfg),
        "eval_args": {
            "manifest": str(args.manifest),
            "max_dim": int(args.max_dim),
            "min_max_dim": int(getattr(args, "min_max_dim", 0) or 0),
            "area_budget": bool(getattr(args, "area_budget", False)),
            "area_budget_max_edge": int(getattr(args, "area_budget_max_edge", 2048) or 2048),
            "max_len": int(args.max_len),
            "use_grammar": bool(args.use_grammar),
            "strict_grammar": bool(args.strict_grammar),
            "enforce_declared_staff_cap": bool(getattr(args, "enforce_declared_staff_cap", False)),
            "use_mtp_spec": bool(args.use_mtp_spec),
            "beam_size": beam_size,
            "beam_length_penalty": beam_length_penalty,
            "measure_beam_size": measure_beam_size,
            "measure_beam_cap": measure_beam_cap,
            "measure_beam_lp": measure_beam_lp,
            "measure_beam_max_window": measure_beam_max_window,
            "oemer_dewarp": use_oemer_dewarp,
            "crop_dark_borders": use_crop_dark_borders,
            "auto_bg_flat": use_auto_bg_flat,
            "dewarp_2d_3band": use_dewarp_2d_3band,
            "router_percentile_border_thr": use_router_pbt,
            "router_eval_thr": router_eval_thr_override,
            "bar_kv_rewind": bool(getattr(args, "bar_kv_rewind", False)),
            "bar_kv_rewind_beam": int(getattr(args, "bar_kv_rewind_beam", 4) or 4),
            "bar_kv_rewind_max_per_page": int(getattr(args, "bar_kv_rewind_max_per_page", 3) or 3),
            "bar_kv_rewind_max_bar_toks": int(getattr(args, "bar_kv_rewind_max_bar_toks", 64) or 64),
            "bar_kv_rewind_visual_kl": bool(getattr(args, "bar_kv_rewind_visual_kl", False)),
            "rewind_visual_kl_thr": getattr(args, "rewind_visual_kl_thr", None),
            "unitsize_norm": use_unitsize_norm,
            "archival_autocrop": use_archival_autocrop,
            "sepia_contrast_boost": use_sepia_contrast_boost,
            "two_pass_crop": use_two_pass_crop,
            "two_pass_crop_max_dim": two_pass_crop_max_dim if use_two_pass_crop else None,
            "ilms_alpha": ilms_alpha,
            "ilms_conf_thr": ilms_conf_thr,
            "ttt_mode": ttt_mode,
            "ttt_conf_skip_thr": ttt_conf_skip_thr,
            "ttt_conf_skip_thr_str": (
                f"{ttt_conf_skip_thr:.3f}" if ttt_conf_skip_thr is not None else None
            ),
            "max_keep_ratio_override": (
                float(max_keep_ratio_override)
                if max_keep_ratio_override is not None
                else None
            ),
            "max_mem_tokens": max_mem_tokens_override,
            "aniso_patch_merger": bool(getattr(args, "aniso_patch_merger", False)),
            "tta_scales": tta_scales if tta_scales else None,
            "tta_rerank": tta_rerank if tta_scales else None,
            "tta_selector": tta_rerank if tta_scales else None,
            "suppress_early_eos": bool(getattr(args, "suppress_early_eos", False)),
            "eos_penalty": float(getattr(args, "eos_penalty", 8.0)),
            "eos_min_sys_gap": int(getattr(args, "eos_min_sys_gap", 2)),
            "eos_min_tokens_per_sys": int(getattr(args, "eos_min_tokens_per_sys", 180)),
            "all_rest_gate": bool(getattr(args, "all_rest_gate", False)),
            "all_rest_max_bars": int(getattr(args, "all_rest_max_bars", 3)),
            "max_consec_rest_bars": int(getattr(args, "max_consec_rest_bars", 8)),
            "all_rest_penalty": float(getattr(args, "all_rest_penalty", 10.0)),
            "max_sys_overrun": getattr(args, "max_sys_overrun", None),
            "soft_sys_overrun_penalty": float(getattr(args, "soft_sys_overrun_penalty", 0.0) or 0.0),
            "max_staves_per_measure": getattr(args, "max_staves_per_measure", None),
            "max_in_sys_measure_repeat": int(getattr(args, "max_in_sys_measure_repeat", 3) or 0),
            "raw_decode": bool(getattr(args, "raw_decode", False)),
            "device": str(device),
            "bf16": use_bf16,
            "no_cudnn": disable_cudnn,
            "use_cudnn": use_cudnn,
        },
        "summary": summary,
        "pieces": piece_rows,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_path, out_path)
        print(f"Wrote JSON report -> {out_path}", flush=True)
    return report


def _fmt_f(val: Optional[float], width: int = 6, prec: int = 4) -> str:
    if val is None:
        return f"{'n/a':>{width}s}"
    return f"{val:{width}.{prec}f}"


def _print_summary_table(summary: Dict[str, Dict[str, Any]], mode_tag: str) -> None:
    print("=" * 116, flush=True)
    print(f"UniOMR Suite31+HW Summary ({mode_tag})", flush=True)
    print("=" * 116, flush=True)
    print(
        f"{'Slice':19s} | {'N':>3s} | {'Tok F1':>7s} | {'TokLCS':>7s} | {'Tok SER':>7s} | "
        f"{'Note F1':>7s} | {'Note SER':>8s} | {'H/R':>6s} | {'DecOK':>6s} | {'Tok/s':>6s} | {'MTP Acc':>7s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    for key in (
        "printed_clean",
        "printed_photo",
        "hw_clean",
        "hw_photo",
        "hw11_valid_clean",
        "hw11_valid_photo",
        "hw_bad_gt_db3_clean",
        "hw_bad_gt_db3_photo",
        "all45_clean",
        "all45_photo",
        "all42_valid_clean",
        "all42_valid_photo",
    ):
        if key not in summary:
            continue
        s = summary[key]
        dec_pct = f"{s['decode_ok_rate'] * 100.0:5.1f}%" if s["decode_ok_rate"] is not None else "   n/a"
        print(
            f"{key:19s} | {s['n_scored']:3d} | {_fmt_f(s['tok_f1_mean'], 7, 4)} | "
            f"{_fmt_f(s.get('tok_lcs_mean'), 7, 4)} | {_fmt_f(s['tok_ser_mean'], 7, 4)} | "
            f"{_fmt_f(s['note_f1_mean'], 7, 4)} | {_fmt_f(s['note_ser_mean'], 8, 4)} | "
            f"{_fmt_f(s.get('note_hr_ratio_mean'), 6, 3)} | {dec_pct:>6s} | "
            f"{_fmt_f(s['tok_per_sec_mean'], 6, 1)} | {_fmt_f(s['mtp_acceptance_rate'], 7, 3)}",
            flush=True,
        )
    print("=" * 116, flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate UniOMR on Suite31+HW (45 full pages)")
    ap.add_argument("--ckpt", required=True, help="Path to UniOMR .pt checkpoint")
    ap.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Path to suite31_hw_manifest.json",
    )
    ap.add_argument(
        "--max-dim",
        type=int,
        default=1408,
        help="Full-page resize max dimension (ov-35b universal default: 1408)",
    )
    ap.add_argument(
        "--max-len",
        type=int,
        default=4096,
        help="Max autoregressive decode tokens (default: 4096)",
    )
    ap.add_argument(
        "--min-max-dim",
        type=int,
        default=1280,
        help="Upscale floor for low-res pages (max(W, H) < min_max_dim upscaled via LANCZOS, capped at --max-dim; default: 1280; pass 0 to disable).",
    )
    ap.add_argument(
        "--area-budget",
        action="store_true",
        default=False,
        help="Opt-in aspect-preserving pixel-area scaling (area <= max_dim^2, long edge <= --area-budget-max-edge). Default OFF for bit-identical legacy baselines.",
    )
    ap.add_argument(
        "--area-budget-max-edge",
        type=int,
        default=2048,
        help="Long-edge ceiling when --area-budget is enabled (default: 2048).",
    )
    ap.add_argument("--use-grammar", action="store_true", help="Enable FSA grammar-constrained decoding")
    ap.add_argument("--strict-grammar", action="store_true", help="Enable strict bar-duration grammar rules")
    ap.add_argument("--use-mtp-spec", action="store_true", help="Enable MTP-4 self-speculative decoding")
    ap.add_argument(
        "--beam-size",
        type=int,
        default=1,
        help="Beam search width (1 = existing greedy/MTP-4 fast path; >1 = KV-cached beam search)",
    )
    ap.add_argument(
        "--beam-length-penalty",
        type=float,
        default=0.6,
        help="Length normalization exponent for beam search (score / len**alpha)",
    )
    ap.add_argument(
        "--measure-beam-size",
        type=int,
        default=1,
        help="Violation-triggered measure-scoped beam search width (1 = fast default off; 2 = promoted ov-34b budget)",
    )
    ap.add_argument(
        "--measure-beam-cap",
        type=int,
        default=4,
        help="Max measure-beam repair triggers per page (ov-34b default: 4)",
    )
    ap.add_argument(
        "--measure-beam-lp",
        type=float,
        default=2.0,
        help="Max log-prob drop guardrail for measure-beam repair vs best-likelihood closed bar (ov-34b default: 2.0)",
    )
    ap.add_argument(
        "--measure-beam-max-window",
        type=int,
        default=64,
        help="Max tokens per measure-beam repair window (ov-34b default: 64)",
    )
    ap.add_argument(
        "--oemer-dewarp",
        action="store_true",
        help="Opt-in OEMER staffline-aware vertical dewarping (i13-10; auto-skips flat pages < 1.5 px)",
    )
    ap.add_argument(
        "--crop-dark-borders",
        "--auto-crop-dark-borders",
        dest="crop_dark_borders",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A edge-connected dark-border cropper (auto-skips clean pages)",
    )
    ap.add_argument(
        "--auto-bg-flat",
        dest="auto_bg_flat",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A auto-triggered illumination flattening (bgR > 0.25 or dyn < 0.55; NO-OP on clean pages)",
    )
    ap.add_argument(
        "--dewarp-2d-3band",
        "--dewarp-2d",
        dest="dewarp_2d_3band",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A 3-band 2D bilinear staff-grid dewarp (rectifies 2D arcs & keystone; auto-skips flat pages)",
    )
    ap.add_argument(
        "--gated-no-dewarp",
        dest="gated_no_dewarp",
        action="store_true",
        default=False,
        help="Layer-4 1-retry rescue without dewarp when emitted_sys < predicted_sys_count (default: False)",
    )
    ap.add_argument(
        "--router-percentile-border-thr",
        "--percentile-border-gate",
        dest="router_percentile_border_thr",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-10 Phase A percentile-relative InkTokenRouter border threshold (0.35 * p75_interior)",
    )
    ap.add_argument(
        "--bar-kv-rewind",
        dest="bar_kv_rewind",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 bar-level verifier-triggered past_kvs rewind + local beam (default: False)",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-per-page",
        "--rewind-max-per-page",
        dest="bar_kv_rewind_max_per_page",
        type=int,
        default=3,
        help="Max bar-level KV rewinds allowed per page (EXP-V3-06 default: 3)",
    )
    ap.add_argument(
        "--bar-kv-rewind-beam",
        "--rewind-beam-k",
        dest="bar_kv_rewind_beam",
        type=int,
        default=4,
        help="Local bar beam width for EXP-V3-06 KV rewind (default: 4)",
    )
    ap.add_argument(
        "--bar-kv-rewind-max-bar-toks",
        "--rewind-max-bar-toks",
        dest="bar_kv_rewind_max_bar_toks",
        type=int,
        default=64,
        help="Max tokens per rewound bar beam (EXP-V3-06 default: 64)",
    )
    ap.add_argument(
        "--bar-kv-rewind-visual-kl",
        dest="bar_kv_rewind_visual_kl",
        action="store_true",
        default=False,
        help="Opt-in EXP-V3-06 Trigger B per-measure Visual-KL silent-hallucination rewind (default: False)",
    )
    ap.add_argument(
        "--rewind-visual-kl-thr",
        dest="rewind_visual_kl_thr",
        type=float,
        default=None,
        help="Explicit Visual-KL threshold in nats for EXP-V3-06 (0.0 disables Trigger B; >0 enables Trigger B)",
    )
    ap.add_argument(
        "--unitsize-norm",
        action="store_true",
        help="Opt-in Homr unit_size inter-staffline spacing adaptive max_dim normalization (i13-10)",
    )
    ap.add_argument(
        "--archival-autocrop",
        action="store_true",
        help="Opt-in conservative archival dark-border & color-bar auto-crop (>=12px ink safety margin; off by default)",
    )
    ap.add_argument(
        "--sepia-contrast-boost",
        action="store_true",
        help="Opt-in strictly gated blue-channel + local CLAHE contrast boost for faint sepia manuscripts (off by default)",
    )
    ap.add_argument(
        "--ilms-alpha",
        type=float,
        default=0.0,
        help="Opt-in confidence-gated ILMS blank prior subtraction weight (i13-18b; 0.0 = off, 0.40 = promoted)",
    )
    ap.add_argument(
        "--ilms-conf-thr",
        type=float,
        default=0.85,
        help="Confidence probability threshold below which ILMS blank subtraction triggers (i13-18b default: 0.85)",
    )
    ap.add_argument(
        "--ttt-mode",
        type=str,
        default="none",
        choices=("none", "backbone_cons"),
        help="Opt-in per-page Test-Time Training preset (ov-38b; none = off, backbone_cons = promoted backbone+router consistency TTT)",
    )
    ap.add_argument(
        "--ttt-conf-skip-thr",
        type=float,
        default=None,
        help="Opt-in 3-decimal mean_logprob skip gate for --ttt-mode (i13-06c; promoted: -0.040)",
    )
    ap.add_argument(
        "--max-keep-ratio-override",
        type=float,
        default=None,
        help="Temporarily override model.router.max_keep_ratio at eval time (e.g. 0.55 or 0.65)",
    )
    ap.add_argument(
        "--max-mem-tokens",
        type=int,
        default=DEFAULT_EVAL_MAX_MEM_TOKENS,
        help=(
            "Temporarily override model.router.max_mem_tokens at eval time when supported "
            f"(default: {DEFAULT_EVAL_MAX_MEM_TOKENS} for dense high-ink HWM headroom; pass 0 to keep checkpoint value)"
        ),
    )
    ap.add_argument(
        "--aniso-patch-merger",
        action="store_true",
        default=False,
        help="EXP-ARCH-02: evaluate with anisotropic PatchMerger1x2 (/8 vertical x /16 horizontal), auto-projecting 2x2 checkpoints via zero-shock warm-start",
    )
    ap.add_argument(
        "--tta-scales",
        type=str,
        default="",
        help=(
            "Opt-in comma-separated clean scale-only Multi-View TTA max dimensions "
            "(e.g. 1280,1408,1536 or 1024,1152,1280,1408,1536). Empty string = disabled "
            "(default single-scale --max-dim unchanged)."
        ),
    )
    ap.add_argument(
        "--tta-rerank",
        type=str,
        default="fsa_logprob_mbr",
        choices=TTA_RERANK_MODES,
        help=(
            "Multi-scale TTA candidate reranker when --tta-scales is non-empty "
            "(promoted ov-36b default: fsa_logprob_mbr = 0.5*fsa + 1.5*mean_logprob + 1.0*mbr)."
        ),
    )
    ap.add_argument(
        "--suppress-early-eos",
        action="store_true",
        default=False,
        help=(
            "Opt-in D1-04 active decode guard: penalize <eos> when expected system count "
            "(sys_count_pred or visual projection) exceeds emitted systems by >= --eos-min-sys-gap "
            "and emitted tokens are below expected minimum floor (default: False)."
        ),
    )
    ap.add_argument(
        "--eos-penalty",
        type=float,
        default=8.0,
        help="Logit penalty subtracted from <eos> when --suppress-early-eos triggers (default: 8.0)",
    )
    ap.add_argument(
        "--eos-min-sys-gap",
        type=int,
        default=2,
        help="Minimum (expected_sys_count - emitted_systems) gap to trigger --suppress-early-eos (default: 2)",
    )
    ap.add_argument(
        "--eos-min-tokens-per-sys",
        type=int,
        default=180,
        help="Minimum expected tokens per system for --suppress-early-eos token-length floor (default: 180; <=0 uses sys_gap up to safety cap)",
    )
    ap.add_argument(
        "--all-rest-gate",
        action="store_true",
        default=False,
        help=(
            "Opt-in D1-04 all-rest hallucination guard: penalize repeated bar-rest/rest in "
            "note-less systems and consecutive bar-rest runs during decode (default: False)."
        ),
    )
    ap.add_argument(
        "--all-rest-max-bars",
        type=int,
        default=3,
        help="Max rest events in a note-less system before --all-rest-gate penalizes rest logits (default: 3)",
    )
    ap.add_argument(
        "--max-consec-rest-bars",
        type=int,
        default=8,
        help="Max consecutive pure-rest / bar-rest measures before breaking into <sys>/<eos> (default: 8; 0 = disabled).",
    )
    ap.add_argument(
        "--all-rest-penalty",
        type=float,
        default=10.0,
        help="Logit penalty subtracted from bar-rest/rest when --all-rest-gate or --max-consec-rest-bars triggers (default: 10.0)",
    )
    ap.add_argument(
        "--max-sys-overrun",
        type=int,
        default=None,
        help=(
            "Opt-in runaway <sys> loop breaker: suppress <sys> once emitted systems >= "
            "round(expected_sys_count) + N and favor <eos> at the next barline (default: None = off)."
        ),
    )
    ap.add_argument(
        "--soft-sys-overrun-penalty",
        type=float,
        default=0.0,
        help=(
            "Opt-in Learn23-01 soft <sys> penalty: subtract this value from <sys> logit once "
            "emitted_systems >= round(sys_count_pred) + 1 (when sys_count_pred >= 1.5; default: 0.0 = off)."
        ),
    )
    ap.add_argument(
        "--max-staves-per-measure",
        type=int,
        default=None,
        help=(
            "Opt-in runaway <staff> loop breaker: suppress <staff> once current measure "
            "reaches max(header_staves + 2, N) (default: None = off)."
        ),
    )
    ap.add_argument(
        "--enforce-declared-staff-cap",
        action="store_true",
        default=False,
        help=(
            "Opt-in RW-09 declared-K <staff> separator cap in grammar FSA (caps <staff> per bar at "
            "max(header_clefs, first_sys_staves) - 1; opt-in so legacy bekern streams where secondary "
            "clefs follow <staff> remain valid)."
        ),
    )
    ap.add_argument(
        "--max-in-sys-measure-repeat",
        type=int,
        default=3,
        help="In-system 1-bar/2-bar identical measure-loop breaker threshold (default: 3; 0 = disabled).",
    )
    ap.add_argument(
        "--router-eval-thr",
        type=float,
        default=None,
        help=(
            "Explicit eval saliency threshold override for InkTokenRouterV2 "
            "(default: None = respect checkpoint cfg.saliency_thr with no silent 0.15 clamp)."
        ),
    )
    ap.add_argument(
        "--raw-decode",
        action="store_true",
        default=False,
        help=(
            "Zero-heuristic eval mode: disables ALL DecodeGuardConfig logit overrides, "
            "oemer dewarp, min_max_dim upscaling, "
            "mode_gate_conf_thresh (sets 0.0), and UTF-8 text cycle breakers, leaving pure model + syntactic FSA only."
        ),
    )
    ap.add_argument(
        "--two-gear",
        action="store_true",
        default=False,
        help=(
            "Opt-in Two-Gear gutter-partitioned Mode-A/Mode-B band tiling & stitching "
            "(default: False so Gear-1 single-pass eval is unchanged)."
        ),
    )
    ap.add_argument(
        "--two-pass-crop",
        action="store_true",
        default=False,
        help=(
            "Opt-in EXP-INF-02A 2-pass high-res per-system crop decoding "
            "(segments full-res page via DP valley cutting + encoder saliency and decodes each system crop; default: False)."
        ),
    )
    ap.add_argument(
        "--two-pass-crop-max-dim",
        type=int,
        default=1280,
        help="Max dimension for each cropped system strip when --two-pass-crop is enabled (default: 1280)",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=("cuda", "cpu"),
        help="Inference device (cuda or cpu)",
    )
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast on CUDA")
    ap.add_argument(
        "--no-cudnn",
        action="store_true",
        default=(sys.platform == "win32"),
        help="Disable cuDNN (default ON on Windows to avoid cuDNN 9.10 multi-scale variable-shape stalls)",
    )
    ap.add_argument(
        "--use-cudnn",
        action="store_true",
        default=False,
        help="Opt-in override to keep cuDNN enabled on Windows (overrides default --no-cudnn)",
    )
    ap.add_argument("--out", default=None, help="Optional output JSON report path")
    ap.add_argument("--limit-pieces", type=int, default=None, help="Cap number of pieces (smoke test)")
    ap.add_argument("--pieces", default=None, help="Comma-separated slugs to evaluate")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    evaluate_suite31(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
