#!/usr/bin/env python3
"""Local RTX 4080 SUPER Meertens MTC Forced-<sys> Alignment Rescue.

Extracts all ``meertens-mtc`` rows from a full-page manifest (read-only),
decodes each page with UniOMR ``iter35_16k`` EMA on CUDA (greedy BF16,
single-pass Gear-1, ``max_dim=1280``, ``max_new_tokens=1536``), aligns
predicted bars monotonically against a prefix of the verbatim human GOLD
``.bekern`` bars via dynamic programming (handling multi-scan truncation
and mid-bar system-break splits), transfers ``<sys>`` boundaries onto the
verbatim human GOLD bars, validates every output against
``validate_bekern_full_tokens`` and ``assembly-serialize.exe bekern-decode``,
and writes rescued per-system ``.bekern`` files plus a verified JSONL manifest.

Strictly local (``EU_LOCAL_ONLY`` — never uploads to HF/cloud).
"""

from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_canon  # noqa: E402
import eval_uni_northstar_infer as ns_infer  # noqa: E402
import eval_uni_suite31 as E  # noqa: E402
import train_uni_v2 as T  # noqa: E402
import uni_omr  # noqa: E402

DEFAULT_MANIFEST = Path(r"D:\tmp\uni_fullpage_v3_140m_v7_iter36_final.jsonl")
DEFAULT_CKPT = Path(r"D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt")
DEFAULT_OUT_DIR = Path(r"D:\tmp\meertens_mtc_rescue")
ASER_BIN = REPO_ROOT / "converter" / "assembly-serialize" / "target" / "release" / (
    "assembly-serialize.exe" if os.name == "nt" else "assembly-serialize"
)

_STEPS = frozenset("ABCDEFG")
_OCTAVES = frozenset(str(d) for d in range(10))
_DURS = frozenset(
    (
        "long",
        "breve",
        "whole",
        "half",
        "quarter",
        "eighth",
        "16th",
        "32nd",
        "64th",
        "128th",
        "256th",
    )
)
_BARLINE_END_TOKENS = frozenset(
    (
        "bar",
        "bar-double",
        "bar-repeat-right",
        "bar-light-heavy",
        "bar-final",
        "bar-heavy",
    )
)
_BARLINE_START_TOKENS = frozenset(("bar-repeat-left",))
_ALTER_RE = re.compile(r"^a-?\d+$")
_TEMPO_VALUE_RE = re.compile(r"^[A-Za-z0-9]+=\d+$")
_TEXT_SPAN_OPENS = frozenset(
    ("<sys_lyr>", "<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<part_name>")
)
_BEAM_TOKENS = frozenset(("beam-start", "beam-cont", "beam-end"))


NoteTuple = Tuple[str, str, str, str]  # (dur_with_dots, pitch_or_REST, oct, acc)


@dataclass
class GoldBar:
    tokens: List[str]
    notes: List[NoteTuple]
    note_spans: List[Tuple[int, int]]  # token index [start, end) per note in tokens
    end_barline: Optional[str]


@dataclass
class PredBar:
    tokens: List[str]
    notes: List[NoteTuple]
    sys_idx: int
    is_sys_start: bool
    is_sys_end: bool


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def strip_malformed_tempo_tail(toks: Sequence[str]) -> List[str]:
    """Strip trailing malformed ``<tempo> @0 quarter=... </text_span>`` tails."""
    out = list(toks)
    while (
        len(out) >= 4
        and out[-4] == "<tempo>"
        and out[-3].startswith("@")
        and out[-1] == "</text_span>"
    ):
        out = out[:-4]
    return out


def has_malformed_tempo_tail(toks: Sequence[str]) -> bool:
    """Return True if any trailing ``<tempo> @... </text_span>`` remains."""
    if len(toks) >= 4 and toks[-4] == "<tempo>" and toks[-1] == "</text_span>":
        return True
    for i in range(max(0, len(toks) - 8), len(toks)):
        if toks[i] == "<tempo>":
            return True
    return False


def _strip_text_spans(toks: Sequence[str]) -> List[str]:
    """Remove any ``<open> ... </text_span>`` spans from predicted tokens."""
    out: List[str] = []
    in_span = False
    for t in toks:
        if t in _TEXT_SPAN_OPENS:
            in_span = True
            continue
        if in_span:
            if t == "</text_span>":
                in_span = False
            continue
        if t == "</text_span>":
            continue
        out.append(t)
    return out


def extract_notes_with_spans(toks: Sequence[str]) -> Tuple[List[NoteTuple], List[Tuple[int, int]]]:
    """Extract ordered ``(dur, pitch, oct, acc)`` tuples and token spans from bar tokens."""
    notes: List[NoteTuple] = []
    spans: List[Tuple[int, int]] = []
    n = len(toks)
    i = 0
    last_dur = ""
    while i < n:
        t = toks[i]
        if t == "bar-rest":
            notes.append(("bar-rest", "REST", "", ""))
            spans.append((i, i + 1))
            i += 1
            continue
        if t == "rest":
            start = i
            i += 1
            dur = "quarter"
            if i < n and toks[i] in _DURS:
                dur = toks[i]
                i += 1
                while i < n and toks[i] == "dot":
                    dur += "."
                    i += 1
            notes.append((dur, "REST", "", ""))
            spans.append((start, i))
            continue
        if t in _DURS:
            start = i
            dur = t
            i += 1
            while i < n and toks[i] == "dot":
                dur += "."
                i += 1
            if i < n and toks[i] == "rest":
                i += 1
                while i < n and toks[i] == "dot":
                    dur += "."
                    i += 1
                notes.append((dur, "REST", "", ""))
                spans.append((start, i))
                continue
            if i + 1 < n and toks[i] in _STEPS and toks[i + 1] in _OCTAVES:
                pitch = toks[i]
                octv = toks[i + 1]
                i += 2
                acc = ""
                if i < n and _ALTER_RE.match(toks[i]):
                    acc = "" if toks[i] == "a0" else toks[i]
                    i += 1
                while i < n and toks[i] == "dot":
                    dur += "."
                    i += 1
                # Attach trailing note modifiers (beams, stems, ties, slurs, fermata, etc.)
                while i < n:
                    nt = toks[i]
                    if (
                        nt in _DURS
                        or nt in ("rest", "bar-rest", "chord")
                        or nt in _BARLINE_END_TOKENS
                        or nt in _BARLINE_START_TOKENS
                        or nt.startswith("voice-")
                        or nt.startswith("clef-")
                        or nt.startswith("key")
                        or nt.startswith("time-")
                        or nt.startswith("volta-")
                        or nt == "<pickup>"
                    ):
                        break
                    i += 1
                last_dur = dur
                notes.append((dur, pitch, octv, acc))
                spans.append((start, i))
                continue
            # Duration not followed by step+oct (rare malformed/grace)
            continue
        if t == "chord" and i + 2 < n and toks[i + 1] in _STEPS and toks[i + 2] in _OCTAVES:
            start = i
            pitch = toks[i + 1]
            octv = toks[i + 2]
            i += 3
            acc = ""
            if i < n and _ALTER_RE.match(toks[i]):
                acc = "" if toks[i] == "a0" else toks[i]
                i += 1
            notes.append((last_dur or "quarter", pitch, octv, acc))
            spans.append((start, i))
            continue
        i += 1
    return notes, spans


def parse_gold_bekern(raw_text: str) -> Tuple[List[str], List[GoldBar]]:
    """Strip malformed tempo tail, extract header tokens and ordered ``GoldBar`` list."""
    toks = strip_malformed_tempo_tail(raw_text.split())
    hdr_end = 0
    while hdr_end < len(toks):
        t = toks[hdr_end]
        if (
            t == "<pickup>"
            or t.startswith("voice-")
            or t in _BARLINE_END_TOKENS
            or t in _BARLINE_START_TOKENS
        ):
            break
        hdr_end += 1
    header = toks[:hdr_end]
    body = toks[hdr_end:]

    bars: List[GoldBar] = []
    cur: List[str] = []
    for t in body:
        if t in _BARLINE_START_TOKENS:
            if cur:
                # Close dangling prior content before a repeat-left opener
                notes, spans = extract_notes_with_spans(cur)
                bars.append(GoldBar(tokens=cur, notes=notes, note_spans=spans, end_barline=None))
                cur = []
            cur.append(t)
        elif t in _BARLINE_END_TOKENS:
            cur.append(t)
            notes, spans = extract_notes_with_spans(cur)
            bars.append(GoldBar(tokens=cur, notes=notes, note_spans=spans, end_barline=t))
            cur = []
        else:
            cur.append(t)
    if cur:
        notes, spans = extract_notes_with_spans(cur)
        bars.append(GoldBar(tokens=cur, notes=notes, note_spans=spans, end_barline=None))
    return header, bars


def parse_pred_systems(pred_toks: Sequence[str]) -> List[PredBar]:
    """Split predicted full-page tokens into ``PredBar`` items with system boundary tags."""
    sys_chunks: List[List[str]] = []
    cur_sys: List[str] = []
    for t in pred_toks:
        if t == uni_omr.SYS_TOKEN:
            if cur_sys:
                sys_chunks.append(cur_sys)
                cur_sys = []
        else:
            cur_sys.append(t)
    if cur_sys:
        sys_chunks.append(cur_sys)

    all_bars: List[PredBar] = []
    for sys_idx, raw_chunk in enumerate(sys_chunks):
        cleaned = _strip_text_spans(raw_chunk)
        # Strip system-opening header tokens
        i = 0
        while i < len(cleaned):
            t = cleaned[i]
            if (
                t.startswith("<schema:")
                or t in ("<part>", "<staff-def>", "<staff>", "<group>")
                or t.startswith("clef-")
                or t.startswith("key")
                or t.startswith("time-")
                or t == "<pickup>"
            ):
                i += 1
            else:
                break
        body = cleaned[i:]
        sys_bars: List[List[str]] = []
        cur_bar: List[str] = []
        for t in body:
            if t in _BARLINE_START_TOKENS:
                if cur_bar:
                    sys_bars.append(cur_bar)
                    cur_bar = []
                cur_bar.append(t)
            elif t in _BARLINE_END_TOKENS:
                cur_bar.append(t)
                sys_bars.append(cur_bar)
                cur_bar = []
            else:
                cur_bar.append(t)
        if cur_bar:
            # Keep trailing bar if it has at least one musical event
            notes_chk, _ = extract_notes_with_spans(cur_bar)
            if notes_chk:
                sys_bars.append(cur_bar)
        for b_idx, b_toks in enumerate(sys_bars):
            notes, _ = extract_notes_with_spans(b_toks)
            if not notes:
                continue
            all_bars.append(
                PredBar(
                    tokens=b_toks,
                    notes=notes,
                    sys_idx=sys_idx,
                    is_sys_start=(b_idx == 0),
                    is_sys_end=(b_idx == len(sys_bars) - 1),
                )
            )
    # Recompute is_sys_start / is_sys_end after filtering empty bars
    by_sys: Dict[int, List[int]] = {}
    for idx, pb in enumerate(all_bars):
        by_sys.setdefault(pb.sys_idx, []).append(idx)
    for idxs in by_sys.values():
        for pos, idx in enumerate(idxs):
            all_bars[idx].is_sys_start = (pos == 0)
            all_bars[idx].is_sys_end = (pos == len(idxs) - 1)
    return all_bars


def _lcs_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [0] * (m + 1)
    for x in a:
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if x == b[j - 1]:
                dp[j] = prev + 1
            else:
                if dp[j - 1] > dp[j]:
                    dp[j] = dp[j - 1]
            prev = cur
    return dp[m]


def bar_similarity(
    notes_a: Sequence[NoteTuple],
    notes_b: Sequence[NoteTuple],
    *,
    ignore_accidental: bool = False,
) -> float:
    """Sequence-ordered LCS F1 over ``(dur, pitch, oct, acc)`` tuples."""
    if not notes_a and not notes_b:
        return 1.0
    if not notes_a or not notes_b:
        return 0.0
    if ignore_accidental:
        sa = [(d, p, o) for (d, p, o, _) in notes_a]
        sb = [(d, p, o) for (d, p, o, _) in notes_b]
    else:
        sa = list(notes_a)
        sb = list(notes_b)
    lcs = _lcs_len(sa, sb)
    return (2.0 * float(lcs)) / float(len(sa) + len(sb))


def _dp_pair_score(notes_a: Sequence[NoteTuple], notes_b: Sequence[NoteTuple]) -> float:
    """Soft DP similarity blending strict pitch+dur+acc F1 (85%) with acc-tolerant F1 (15%)."""
    s_strict = bar_similarity(notes_a, notes_b, ignore_accidental=False)
    s_noacc = bar_similarity(notes_a, notes_b, ignore_accidental=True)
    return 0.85 * s_strict + 0.15 * s_noacc


def align_pred_to_gold_prefix(
    pred_bars: Sequence[PredBar],
    gold_bars: Sequence[GoldBar],
) -> Optional[Dict[str, Any]]:
    """Monotonic prefix DP aligning ``pred_bars[0..P-1]`` to ``gold_bars[0..K-1]`` (``K <= M``).

    Supports:
      - 1-to-1 match: ``(i+1, j+1)``
      - 2-to-1 merge: ``(i+2, j+1)`` (e.g. bar split across a ``<sys>`` break in pred)
      - 1-to-2 split: ``(i+1, j+2)``
      - Skip pred bar: ``(i+1, j)``
      - Skip gold bar: ``(i, j+1)``
    """
    P = len(pred_bars)
    M = len(gold_bars)
    if P == 0 or M == 0:
        return None

    NEG_INF = -1e12
    SKIP_PRED_PEN = -0.35
    SKIP_GOLD_PEN = -0.35
    MERGE_PEN = -0.08

    dp: List[List[float]] = [[NEG_INF] * (M + 1) for _ in range(P + 1)]
    back: List[List[Optional[Tuple[int, int, str]]]] = [[None] * (M + 1) for _ in range(P + 1)]
    dp[0][0] = 0.0

    # Precompute 1-to-1 soft similarity matrix for speed
    sim_11: List[List[float]] = [
        [_dp_pair_score(pred_bars[i].notes, gold_bars[j].notes) for j in range(M)]
        for i in range(P)
    ]

    for i in range(P + 1):
        for j in range(M + 1):
            cur = dp[i][j]
            if cur <= NEG_INF * 0.5:
                continue
            # 1-to-1
            if i < P and j < M:
                s = sim_11[i][j]
                cand = cur + (1.5 * s - 0.30)
                if cand > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = cand
                    back[i + 1][j + 1] = (i, j, "1:1")
            # 2-to-1 (pred split bar -> 1 gold bar)
            if i + 1 < P and j < M:
                merged_p = pred_bars[i].notes + pred_bars[i + 1].notes
                s_21 = _dp_pair_score(merged_p, gold_bars[j].notes)
                best_single = max(sim_11[i][j], sim_11[i + 1][j])
                crosses_sys = pred_bars[i].is_sys_end and pred_bars[i + 1].is_sys_start
                margin = 0.02 if crosses_sys else 0.08
                if s_21 >= 0.55 and s_21 >= best_single + margin:
                    cand = cur + 2.0 * (1.5 * s_21 - 0.30) + MERGE_PEN
                    if cand > dp[i + 2][j + 1]:
                        dp[i + 2][j + 1] = cand
                        back[i + 2][j + 1] = (i, j, "2:1")
            # 1-to-2 (1 pred bar -> 2 gold bars)
            if i < P and j + 1 < M:
                merged_g = gold_bars[j].notes + gold_bars[j + 1].notes
                s_12 = _dp_pair_score(pred_bars[i].notes, merged_g)
                best_single = max(sim_11[i][j], sim_11[i][j + 1])
                if s_12 >= 0.55 and s_12 >= best_single + 0.08:
                    cand = cur + 2.0 * (1.5 * s_12 - 0.30) + MERGE_PEN
                    if cand > dp[i + 1][j + 2]:
                        dp[i + 1][j + 2] = cand
                        back[i + 1][j + 2] = (i, j, "1:2")
            # Skip pred
            if i < P:
                cand = cur + SKIP_PRED_PEN
                if cand > dp[i + 1][j]:
                    dp[i + 1][j] = cand
                    back[i + 1][j] = (i, j, "skip_p")
            # Skip gold
            if j < M:
                cand = cur + SKIP_GOLD_PEN
                if cand > dp[i][j + 1]:
                    dp[i][j + 1] = cand
                    back[i][j + 1] = (i, j, "skip_g")

    # Best prefix K in 1..M consuming all P pred bars
    best_k = max(range(1, M + 1), key=lambda k: dp[P][k])
    best_score = dp[P][best_k]
    if best_score <= NEG_INF * 0.5:
        return None

    ops: List[Tuple[int, int, int, int, str]] = []
    ci, cj = P, best_k
    while ci > 0 or cj > 0:
        b = back[ci][cj]
        if b is None:
            return None
        pi, pj, kind = b
        ops.append((pi, ci, pj, cj, kind))
        ci, cj = pi, pj
    ops.reverse()

    # Compute strict alignment metrics
    strict_f1s: List[float] = []
    pred_matched = 0
    gold_matched_set: set[int] = set()
    for pi, ni, pj, nj, kind in ops:
        if kind == "1:1":
            f1 = bar_similarity(pred_bars[pi].notes, gold_bars[pj].notes, ignore_accidental=False)
            strict_f1s.append(f1)
            if f1 >= 0.50:
                pred_matched += 1
            gold_matched_set.add(pj)
        elif kind == "2:1":
            f1 = bar_similarity(
                pred_bars[pi].notes + pred_bars[pi + 1].notes,
                gold_bars[pj].notes,
                ignore_accidental=False,
            )
            strict_f1s.extend([f1, f1])
            if f1 >= 0.50:
                pred_matched += 2
            gold_matched_set.add(pj)
        elif kind == "1:2":
            f1 = bar_similarity(
                pred_bars[pi].notes,
                gold_bars[pj].notes + gold_bars[pj + 1].notes,
                ignore_accidental=False,
            )
            strict_f1s.append(f1)
            if f1 >= 0.50:
                pred_matched += 1
            gold_matched_set.add(pj)
            gold_matched_set.add(pj + 1)

    mean_f1 = (sum(strict_f1s) / len(strict_f1s)) if strict_f1s else 0.0
    matched_pred_frac = float(pred_matched) / float(P)
    matched_gold_frac = float(len(gold_matched_set)) / float(best_k)
    n_skip_g = sum(1 for _, _, _, _, kind in ops if kind == "skip_g")
    return {
        "k_gold": best_k,
        "m_gold": M,
        "ops": ops,
        "mean_f1": mean_f1,
        "matched_pred_frac": matched_pred_frac,
        "matched_gold_frac": matched_gold_frac,
        "n_skip_g": n_skip_g,
        "score": best_score,
    }


def _repair_beam_edge(toks: List[str], *, side: str) -> List[str]:
    """Repair dangling beam tags created at a split-bar cut without altering notes."""
    out = list(toks)
    if side == "left":
        # Find beam tokens; if last beam token is beam-start or beam-cont, close or drop.
        beam_idxs = [i for i, t in enumerate(out) if t in _BEAM_TOKENS]
        if beam_idxs:
            last_bi = beam_idxs[-1]
            if out[last_bi] == "beam-cont":
                out[last_bi] = "beam-end"
            elif out[last_bi] == "beam-start":
                del out[last_bi]
    elif side == "right":
        beam_idxs = [i for i, t in enumerate(out) if t in _BEAM_TOKENS]
        if beam_idxs:
            first_bi = beam_idxs[0]
            if out[first_bi] == "beam-cont":
                out[first_bi] = "beam-start"
            elif out[first_bi] == "beam-end":
                del out[first_bi]
    return out


def split_gold_bar_at_system_break(
    gbar: GoldBar,
    p_left: PredBar,
    p_right: PredBar,
) -> Optional[Tuple[List[str], List[str]]]:
    """Split a verbatim ``GoldBar`` into ``(left_bar_toks, right_bar_toks)`` across a system break."""
    n_notes = len(gbar.notes)
    if n_notes < 2 or len(gbar.note_spans) != n_notes:
        return None
    best_c: Optional[int] = None
    best_score = -1.0
    for c in range(1, n_notes):
        s_l = _dp_pair_score(p_left.notes, gbar.notes[:c])
        s_r = _dp_pair_score(p_right.notes, gbar.notes[c:])
        tot = s_l + s_r
        if tot > best_score:
            best_score = tot
            best_c = c
    if best_c is None:
        return None

    split_tok_idx = gbar.note_spans[best_c][0]
    raw_left = list(gbar.tokens[:split_tok_idx])
    raw_right = list(gbar.tokens[split_tok_idx:])

    # Strip end barline if somehow included, then ensure clean end barline on left & right
    while raw_left and raw_left[-1] in _BARLINE_END_TOKENS:
        raw_left.pop()
    if not raw_left:
        return None
    raw_left = _repair_beam_edge(raw_left, side="left")
    raw_left.append("bar")

    # Right half starts with voice-1 if it doesn't already have voice-*
    raw_right = _repair_beam_edge(raw_right, side="right")
    has_voice = any(t.startswith("voice-") for t in raw_right[:3])
    if not has_voice:
        raw_right = ["voice-1"] + raw_right
    if not raw_right or raw_right[-1] not in _BARLINE_END_TOKENS:
        raw_right.append(gbar.end_barline or "bar")
    return raw_left, raw_right


def _extract_clef_key_time(toks: Sequence[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    clef = next((t for t in toks if t.startswith("clef-")), None)
    key = next((t for t in toks if t.startswith("key")), None)
    time_tok = next((t for t in toks if t.startswith("time-")), None)
    return clef, key, time_tok


def _update_clef_key_time(
    bar_toks: Sequence[str],
    clef: Optional[str],
    key: Optional[str],
    time_tok: Optional[str],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    for t in bar_toks:
        if t.startswith("clef-"):
            clef = t
        elif t.startswith("key"):
            key = t
        elif t.startswith("time-"):
            time_tok = t
    return clef, key, time_tok


def partition_gold_into_systems(
    header: Sequence[str],
    gold_bars: Sequence[GoldBar],
    pred_bars: Sequence[PredBar],
    align: Dict[str, Any],
) -> Optional[Tuple[List[List[str]], List[int], int]]:
    """Transfer ``pred_bars`` system breaks onto ``gold_bars[0..K-1]``.

    Returns ``(sys_token_lists, bars_per_sys, n_split_bars)`` or ``None`` if partitioning fails.
    """
    K = int(align["k_gold"])
    ops: List[Tuple[int, int, int, int, str]] = align["ops"]

    # Map each pred_bar index -> list of (gold_idx, kind, op_tuple)
    # Build system assignment for each gold bar 0..K-1, plus any split-bar at a sys break.
    # First find all predicted system boundaries: pairs (i_end, i_end + 1) where
    # pred_bars[i_end].sys_idx != pred_bars[i_end + 1].sys_idx.
    sys_ids = []
    for pb in pred_bars:
        if not sys_ids or sys_ids[-1] != pb.sys_idx:
            sys_ids.append(pb.sys_idx)
    if not sys_ids:
        return None

    # Map pred_bar idx -> sys_pos in 0..len(sys_ids)-1
    sys_pos_map = {sid: idx for idx, sid in enumerate(sys_ids)}

    # Check if any op is a 2:1 crossing a system break
    split_at_gold: Dict[int, Tuple[int, int, int]] = {}  # gold_j -> (sys_left, i_left, i_right)
    pred_to_gold_range: Dict[int, Tuple[int, int]] = {}
    for pi, ni, pj, nj, kind in ops:
        if kind == "2:1":
            s_l = sys_pos_map[pred_bars[pi].sys_idx]
            s_r = sys_pos_map[pred_bars[pi + 1].sys_idx]
            if s_r == s_l + 1:
                split_at_gold[pj] = (s_l, pi, pi + 1)
            pred_to_gold_range[pi] = (pj, nj)
            pred_to_gold_range[pi + 1] = (pj, nj)
        elif kind in ("1:1", "1:2"):
            pred_to_gold_range[pi] = (pj, nj)

    # Determine the gold split boundaries between consecutive systems s and s+1.
    # Each boundary between sys s and sys s+1 is either:
    #   ("split", j, pi_left, pi_right) -> gold bar j is split between sys s and sys s+1
    #   ("clean", j_after) -> sys s ends at gold bar j_after - 1, sys s+1 starts at j_after
    n_sys = len(sys_ids)
    sys_bar_chunks: List[List[List[str]]] = [[] for _ in range(n_sys)]
    n_split_bars = 0

    # Walk pred_bars grouped by system_pos
    pred_sys_ranges: List[Tuple[int, int]] = []
    start_p = 0
    for idx in range(1, len(pred_bars)):
        if pred_bars[idx].sys_idx != pred_bars[start_p].sys_idx:
            pred_sys_ranges.append((start_p, idx))
            start_p = idx
    pred_sys_ranges.append((start_p, len(pred_bars)))

    # For each boundary s -> s+1 (0 <= s < n_sys - 1), find the gold boundary position.
    boundaries: List[Tuple[str, int, int, int]] = []  # (kind, gold_j, pi_l, pi_r)
    for s in range(n_sys - 1):
        i_end = pred_sys_ranges[s][1] - 1
        i_next = pred_sys_ranges[s + 1][0]
        # Check if (i_end, i_next) share a 2:1 gold bar
        shared_j = None
        for gj, (s_l, pi_l, pi_r) in split_at_gold.items():
            if s_l == s and pi_l == i_end and pi_r == i_next:
                shared_j = gj
                break
        if shared_j is not None:
            boundaries.append(("split", shared_j, i_end, i_next))
            continue
        # Otherwise find last matched gold index <= i_end and first matched gold index >= i_next
        last_g = None
        for pi in range(i_end, pred_sys_ranges[s][0] - 1, -1):
            if pi in pred_to_gold_range:
                last_g = pred_to_gold_range[pi][1] - 1  # inclusive gold bar index
                break
        next_g = None
        for pi in range(i_next, pred_sys_ranges[s + 1][1]):
            if pi in pred_to_gold_range:
                next_g = pred_to_gold_range[pi][0]  # inclusive start gold bar index
                break
        if last_g is None or next_g is None:
            return None
        if next_g <= last_g:
            return None
        # If there are 0 skipped gold bars (next_g == last_g + 1), clean cut at next_g.
        # If >= 1 skipped gold bar between systems, reject if > 1 skipped at boundary, else attach to left/right cleanly.
        if next_g - last_g > 2:
            return None
        cut_j = last_g + 1
        boundaries.append(("clean", cut_j, i_end, i_next))

    # Materialize per-system bar token lists from gold_bars[0..K-1]
    cur_g = 0
    for s in range(n_sys):
        if s < n_sys - 1:
            b_kind, b_j, pi_l, pi_r = boundaries[s]
            if b_kind == "clean":
                if b_j <= cur_g and s > 0:
                    return None
                for gj in range(cur_g, b_j):
                    sys_bar_chunks[s].append(list(gold_bars[gj].tokens))
                cur_g = b_j
            else:
                if b_j < cur_g:
                    return None
                for gj in range(cur_g, b_j):
                    sys_bar_chunks[s].append(list(gold_bars[gj].tokens))
                split_res = split_gold_bar_at_system_break(
                    gold_bars[b_j], pred_bars[pi_l], pred_bars[pi_r]
                )
                if split_res is None:
                    return None
                left_toks, right_toks = split_res
                sys_bar_chunks[s].append(left_toks)
                sys_bar_chunks[s + 1].append(right_toks)
                n_split_bars += 1
                cur_g = b_j + 1
        else:
            for gj in range(cur_g, K):
                sys_bar_chunks[s].append(list(gold_bars[gj].tokens))

    if any(len(ch) == 0 for ch in sys_bar_chunks):
        return None

    # Prepend clean headers/continuations
    init_clef, init_key, init_time = _extract_clef_key_time(header)
    cur_clef, cur_key, cur_time = init_clef, init_key, init_time
    sys_tokens: List[List[str]] = []
    bars_per_sys: List[int] = []
    for s, bar_list in enumerate(sys_bar_chunks):
        if s == 0:
            stoks = list(header)
        else:
            stoks = ["<part>", "<staff-def>"]
            if cur_clef:
                stoks.append(cur_clef)
            if cur_key:
                stoks.append(cur_key)
            if cur_time:
                stoks.append(cur_time)
        for b_toks in bar_list:
            stoks.extend(b_toks)
            cur_clef, cur_key, cur_time = _update_clef_key_time(
                b_toks, cur_clef, cur_key, cur_time
            )
        sys_tokens.append(stoks)
        bars_per_sys.append(len(bar_list))
    return sys_tokens, bars_per_sys, n_split_bars


def confirm_single_system_visual(image_path: Path) -> bool:
    """Return True iff visual horizontal ink-band projection confirms <= 1 system."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        bands_luma, _ = uni_omr._detect_staff_bands_row_luma(rgb)
        bands_norm = ns_infer._estimate_sys_y_norms_from_image(rgb, n_systems=0) or []
    return len(bands_luma) <= 1 and len(bands_norm) <= 1


def validate_with_assembly_serialize(
    tokens: Sequence[str],
    tmp_dir: Path,
    tag: str,
) -> Tuple[bool, str]:
    """Run ``assembly-serialize.exe bekern-decode`` (strict) on a token sequence."""
    if not ASER_BIN.is_file():
        return False, f"missing assembly-serialize: {ASER_BIN}"
    in_p = tmp_dir / f"{tag}.bekern.txt"
    out_p = tmp_dir / f"{tag}.notes.json"
    in_p.write_text(" ".join(tokens) + "\n", encoding="utf-8")
    res = subprocess.run(
        [str(ASER_BIN), "bekern-decode", "--input", str(in_p), "--out", str(out_p)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if res.returncode != 0:
        return False, (res.stderr or res.stdout or f"rc={res.returncode}").strip()
    return True, ""


def _decode_worker(
    rows: Sequence[Dict[str, Any]],
    *,
    ckpt_path: Path,
    cache_path: Path,
    max_dim: int,
    max_new_tokens: int,
    worker_idx: int,
    num_workers: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = E.load_uni_checkpoint(ckpt_path, device=device)
    vocab_size = int(cfg.vocab_size)
    _, _, eos_id, _, _, _ = E._vocab_spec(vocab_size)

    my_rows = [r for idx, r in enumerate(rows) if (idx % num_workers) == worker_idx]
    if not my_rows:
        return

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Warmup first image for CUDA kernels
    with Image.open(my_rows[0]["image"]) as im0:
        pil0 = uni_omr._resize_fullpage_pil(im0.convert("RGB"), max_dim)
        t0_w = uni_omr._pil_to_chw_tensor(pil0).unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        _ = E.generate_mtp_spec(
            model,
            t0_w,
            max_len=max_new_tokens,
            use_grammar=True,
            strict_grammar=False,
            return_stats=True,
        )
    del t0_w

    t_start = time.perf_counter()
    with cache_path.open("a", encoding="utf-8") as fh:
        for done_i, r in enumerate(my_rows, 1):
            t_p = time.perf_counter()
            with Image.open(r["image"]) as im:
                pil_im = uni_omr._resize_fullpage_pil(im.convert("RGB"), max_dim)
                img_t = uni_omr._pil_to_chw_tensor(pil_im).unsqueeze(0).to(device)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                seq, st = E.generate_mtp_spec(
                    model,
                    img_t,
                    max_len=max_new_tokens,
                    use_grammar=True,
                    strict_grammar=False,
                    return_stats=True,
                )
            seq_ids = seq[0].detach().cpu().tolist()
            del img_t, seq
            ri = st.get("router_info") or {} if isinstance(st, dict) else {}
            tspans = ri.get("text_spans")
            sys_pred = ri.get("sys_count_pred")
            raw_toks = E.decode_uni_compat(
                seq_ids,
                vocab_size=vocab_size,
                skip_special=True,
                text_spans=tspans,
            )
            hit_eos = eos_id in seq_ids[1:]
            if not hit_eos:
                raw_toks = E.trim_truncated_tokens(raw_toks, vocab_size=vocab_size)
            stitched_toks, n_sys_pred = E.stitch_uni_tokens(
                raw_toks,
                expected_sys_count=sys_pred,
            )
            rec = {
                "source_id": r["source_id"],
                "image": r["image"],
                "pred_toks": stitched_toks,
                "n_sys_pred": int(n_sys_pred),
                "sys_count_pred": float(sys_pred) if sys_pred is not None else None,
                "hit_eos": bool(hit_eos),
                "elapsed_s": round(time.perf_counter() - t_p, 4),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if done_i % 25 == 0 or done_i == len(my_rows):
                dt_all = time.perf_counter() - t_start
                print(
                    f"[worker {worker_idx}/{num_workers}] {done_i}/{len(my_rows)} "
                    f"({dt_all / done_i:.2f}s/p)",
                    flush=True,
                )


def load_meertens_rows(manifest_path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if "meertens-mtc" not in line:
                continue
            r = json.loads(line)
            if r.get("art4_slug") == "meertens-mtc":
                rows.append(r)
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def load_pred_cache(out_dir: Path, main_cache: Path) -> Dict[str, Dict[str, Any]]:
    cache: Dict[str, Dict[str, Any]] = {}
    candidates = [main_cache] + sorted(out_dir.glob("pred_cache.shard*.jsonl"))
    for p in candidates:
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                sid = obj.get("source_id")
                if sid:
                    cache[str(sid)] = obj
    return cache


def merge_pred_caches(out_dir: Path, main_cache: Path) -> Dict[str, Dict[str, Any]]:
    cache = load_pred_cache(out_dir, main_cache)
    tmp = main_cache.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for sid in sorted(cache):
            fh.write(json.dumps(cache[sid], ensure_ascii=False) + "\n")
    os.replace(tmp, main_cache)
    return cache


def rescue_single_row(
    row: Dict[str, Any],
    pred_rec: Dict[str, Any],
    bekern_dir: Path,
    tmp_dir: Path,
    *,
    min_f1: float = 0.80,
    min_pred_match: float = 0.75,
    min_gold_match: float = 0.90,
    max_skip_g: int = 1,
    max_bars_per_sys: int = 12,
    write_files: bool = True,
) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any]]:
    """Run Step B, C, D on one ``meertens-mtc`` row.

    Returns ``(rescued_row_or_None, reason_if_rejected_or_ok, stats_dict)``.
    """
    sid = str(row["source_id"])
    raw_text = Path(row["bekerns"][0]).read_text(encoding="utf-8")
    header, gold_bars = parse_gold_bekern(raw_text)
    if not header or not gold_bars:
        return None, "empty_gold_parse", {}

    pred_bars = parse_pred_systems(pred_rec.get("pred_toks") or [])
    if not pred_bars:
        return None, "empty_pred_bars", {}

    align = align_pred_to_gold_prefix(pred_bars, gold_bars)
    if align is None:
        return None, "dp_failed", {}

    part = partition_gold_into_systems(header, gold_bars, pred_bars, align)
    if part is None:
        return None, "partition_failed", align
    sys_tokens, bars_per_sys, n_split_bars = part
    n_sys = len(sys_tokens)

    # Step D QA gates
    if align["mean_f1"] < min_f1:
        return None, f"low_f1:{align['mean_f1']:.3f}", align
    if align["matched_pred_frac"] < min_pred_match:
        return None, f"low_pred_match:{align['matched_pred_frac']:.3f}", align
    if align["matched_gold_frac"] < min_gold_match:
        return None, f"low_gold_match:{align['matched_gold_frac']:.3f}", align
    if int(align.get("n_skip_g", 0)) > max_skip_g:
        return None, f"too_many_skip_g:{align['n_skip_g']}", align
    if any(b < 1 or b > max_bars_per_sys for b in bars_per_sys):
        return None, f"bad_bars_per_sys:{bars_per_sys}", align

    if n_sys < 2:
        if n_sys != 1 or not confirm_single_system_visual(Path(row["image"])):
            return None, "single_sys_unconfirmed", align

    # Check zero malformed tempo tails on every system
    for stoks in sys_tokens:
        if has_malformed_tempo_tail(stoks):
            return None, "malformed_tempo_tail_remained", align

    # Check validate_bekern_full_tokens on joined full-page tokens
    joined_toks: List[str] = []
    for s_idx, stoks in enumerate(sys_tokens):
        if s_idx > 0:
            joined_toks.append(uni_omr.SYS_TOKEN)
        joined_toks.extend(stoks)
    val_err = T.validate_bekern_full_tokens(joined_toks)
    if val_err is not None:
        return None, f"validate_bekern_full:{val_err}", align

    # Validate joined full-page sequence with assembly-serialize.exe bekern-decode (strict)
    ok_full, err_full = validate_with_assembly_serialize(joined_toks, tmp_dir, f"{sid}_full")
    if not ok_full:
        return None, f"aser_full_fail:{err_full[:120]}", align

    sys_paths: List[str] = []
    for s_idx, stoks in enumerate(sys_tokens):
        ok_s, err_s = validate_with_assembly_serialize(stoks, tmp_dir, f"{sid}_s{s_idx}")
        if not ok_s:
            return None, f"aser_sys{s_idx}_fail:{err_s[:120]}", align
        out_p = bekern_dir / f"{sid}_s{s_idx}-bekern.txt"
        if write_files:
            _atomic_write_text(out_p, " ".join(stoks) + "\n")
        sys_paths.append(str(out_p))

    new_row = dict(row)
    new_row["bekerns"] = sys_paths
    new_row["n_systems"] = int(n_sys)
    new_row["n_tokens"] = int(len(joined_toks))
    new_row["rust_compile_ok"] = True
    new_row["rescue_align_f1"] = round(float(align["mean_f1"]), 4)
    new_row["rescue_matched_pred_frac"] = round(float(align["matched_pred_frac"]), 4)
    new_row["rescue_matched_gold_frac"] = round(float(align["matched_gold_frac"]), 4)
    new_row["rescue_gold_bars_used"] = int(align["k_gold"])
    new_row["rescue_gold_bars_total"] = int(align["m_gold"])
    new_row["rescue_bars_per_sys"] = bars_per_sys
    new_row["rescue_split_bars"] = int(n_split_bars)

    stats = {
        **align,
        "n_systems": n_sys,
        "bars_per_sys": bars_per_sys,
        "n_split_bars": n_split_bars,
        "n_tokens": len(joined_toks),
    }
    return new_row, "ok", stats


def run_rescue_all(
    rows: Sequence[Dict[str, Any]],
    pred_cache: Dict[str, Dict[str, Any]],
    out_dir: Path,
    out_manifest: Path,
    *,
    write_files: bool = True,
) -> Dict[str, Any]:
    bekern_dir = out_dir / "bekern"
    if write_files:
        bekern_dir.mkdir(parents=True, exist_ok=True)

    rescued_rows: List[Dict[str, Any]] = []
    reject_counts: Dict[str, int] = {}
    sys_dist: Dict[int, int] = {}
    f1s: List[float] = []
    split_bar_pages = 0
    truncated_pages = 0

    with tempfile.TemporaryDirectory(prefix="mtc_aser_") as td:
        tmp_dir = Path(td)
        # Parallelize assembly-serialize subprocesses + DP across CPU threads
        def _proc(r: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any]]:
            sid = str(r["source_id"])
            prec = pred_cache.get(sid)
            if prec is None:
                return None, "missing_pred_cache", {}
            sub_tmp = tmp_dir / sid
            sub_tmp.mkdir(parents=True, exist_ok=True)
            return rescue_single_row(
                r, prec, bekern_dir, sub_tmp, write_files=write_files
            )

        max_w = min(12, max(1, os.cpu_count() or 4))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as pool:
            results = list(pool.map(_proc, rows))

    for new_row, reason, st in results:
        if new_row is not None:
            rescued_rows.append(new_row)
            ns = int(new_row["n_systems"])
            sys_dist[ns] = sys_dist.get(ns, 0) + 1
            f1s.append(float(new_row["rescue_align_f1"]))
            if int(new_row["rescue_split_bars"]) > 0:
                split_bar_pages += 1
            if int(new_row["rescue_gold_bars_used"]) < int(new_row["rescue_gold_bars_total"]):
                truncated_pages += 1
        else:
            bucket = reason.split(":", 1)[0]
            reject_counts[bucket] = reject_counts.get(bucket, 0) + 1

    if write_files:
        keep_paths = {Path(p) for r in rescued_rows for p in r["bekerns"]}
        for old_p in bekern_dir.glob("*-bekern.txt"):
            if old_p not in keep_paths:
                old_p.unlink(missing_ok=True)
        out_manifest.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = out_manifest.with_suffix(".jsonl.tmp")
        with tmp_m.open("w", encoding="utf-8") as fh:
            for r in rescued_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp_m, out_manifest)

    mean_f1 = (sum(f1s) / len(f1s)) if f1s else 0.0
    summary = {
        "total_input": len(rows),
        "rescued_count": len(rescued_rows),
        "rejected_count": len(rows) - len(rescued_rows),
        "mean_align_f1": round(mean_f1, 4),
        "sys_count_dist": dict(sorted(sys_dist.items())),
        "split_bar_pages": split_bar_pages,
        "truncated_prefix_pages": truncated_pages,
        "reject_counts": dict(sorted(reject_counts.items(), key=lambda kv: -kv[1])),
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out-manifest", type=Path, default=None)
    ap.add_argument("--max-dim", type=int, default=1280)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--worker-idx", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--align-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    out_dir: Path = args.out_dir
    cache_path: Path = args.cache or (out_dir / "pred_cache.jsonl")
    out_manifest: Path = args.out_manifest or (out_dir / "iter36_meertens_mtc_rescued_gold.jsonl")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_meertens_rows(args.manifest, limit=args.limit)
    print(f"[rescue_meertens] loaded {len(rows)} meertens-mtc rows from {args.manifest}", flush=True)

    # Subprocess worker mode
    if args.worker_idx is not None:
        nw = int(args.num_workers or 1)
        wi = int(args.worker_idx)
        existing = load_pred_cache(out_dir, cache_path) if args.resume else {}
        todo = [r for r in rows if str(r["source_id"]) not in existing]
        shard_cache = out_dir / f"pred_cache.shard{wi}_of_{nw}.jsonl"
        _decode_worker(
            todo,
            ckpt_path=args.ckpt,
            cache_path=shard_cache,
            max_dim=int(args.max_dim),
            max_new_tokens=int(args.max_new_tokens),
            worker_idx=wi,
            num_workers=nw,
        )
        return 0

    if not args.align_only:
        existing = load_pred_cache(out_dir, cache_path) if args.resume else {}
        todo = [r for r in rows if str(r["source_id"]) not in existing]
        print(
            f"[rescue_meertens] GPU decode todo={len(todo)} (cached={len(existing)}, workers={args.workers})",
            flush=True,
        )
        if todo:
            t0 = time.perf_counter()
            nw = max(1, int(args.workers))
            if nw == 1:
                _decode_worker(
                    todo,
                    ckpt_path=args.ckpt,
                    cache_path=cache_path,
                    max_dim=int(args.max_dim),
                    max_new_tokens=int(args.max_new_tokens),
                    worker_idx=0,
                    num_workers=1,
                )
            else:
                procs = []
                for wi in range(nw):
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--manifest", str(args.manifest),
                        "--ckpt", str(args.ckpt),
                        "--out-dir", str(out_dir),
                        "--cache", str(cache_path),
                        "--max-dim", str(args.max_dim),
                        "--max-new-tokens", str(args.max_new_tokens),
                        "--worker-idx", str(wi),
                        "--num-workers", str(nw),
                    ]
                    if args.resume:
                        cmd.append("--resume")
                    if args.limit is not None:
                        cmd.extend(["--limit", str(args.limit)])
                    procs.append(subprocess.Popen(cmd))
                rcs = [p.wait() for p in procs]
                if any(rc != 0 for rc in rcs):
                    raise RuntimeError(f"Worker failed with exit codes: {rcs}")
            print(f"[rescue_meertens] GPU decode finished in {time.perf_counter() - t0:.1f}s", flush=True)

    pred_cache = merge_pred_caches(out_dir, cache_path)
    print(f"[rescue_meertens] merged pred_cache size={len(pred_cache)}", flush=True)

    summary = run_rescue_all(
        rows,
        pred_cache,
        out_dir,
        out_manifest,
        write_files=(not args.dry_run),
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
