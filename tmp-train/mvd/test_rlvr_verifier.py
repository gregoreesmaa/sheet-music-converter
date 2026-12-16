#!/usr/bin/env python3
"""Comprehensive pure-CPU unit tests for rlvr_verifier.py.

Covers:
  - Exact & fuzzy-jittered tail bar loops (k = 1, 2, 4, 5), unpitched percussion,
    rest-bar loops, earlier-system tail loops, mid-bar max_len truncation, and
    missing-EOS penalty.
  - Zero false positives on legitimate 2x musical repeats (AABB / 4-bar 2x).
  - Multirest double-emission (inline bar-rest, trailing pure-rest bars up to N-1,
    degenerate multirest-1) vs clean collapsed multirests.
  - Smooth encoder sys_count_pred alignment (exact match, phantom extra systems
    weighted > dropped systems, caps, None/invalid backward-compatible no-op).
  - Span balance penalty (balanced sequences = 0.0, unclosed spans, orphan
    closers, multi-staff/voice/system boundaries, cap at 0.20).
  - Full score_bekern_rollout reward & telemetry breakdown integration.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import pytest

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from rlvr_verifier import (  # noqa: E402
    compute_dense_prm_token_rewards,
    compute_expr_l3_f1,
    compute_multirest_double_emit_penalty,
    compute_r_meter,
    compute_span_balance_penalty,
    compute_spine_collapse_penalty,
    compute_staff_count_consistency_penalty,
    compute_sys_count_alignment_penalty,
    compute_tail_bar_loop_penalty,
    score_bekern_rollout,
)


def _build_vocab_and_encode(
    *seqs: Sequence[str],
    wrap_bos_eos: Sequence[bool] | None = None,
) -> Tuple[List[List[int]], Dict[int, str]]:
    """Build a dynamic id2tok mapping covering extended tokens (<multirest>, unpitched, etc.)."""
    tok2id: Dict[str, int] = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for s in seqs:
        for t in s:
            if t not in tok2id:
                tok2id[t] = len(tok2id)
    id2tok = {v: k for k, v in tok2id.items()}
    flags = [True] * len(seqs) if wrap_bos_eos is None else list(wrap_bos_eos)
    encoded: List[List[int]] = []
    for s, wrap in zip(seqs, flags):
        ids = [tok2id[t] for t in s]
        if wrap:
            ids = [tok2id["<bos>"]] + ids + [tok2id["<eos>"]]
        encoded.append(ids)
    return encoded, id2tok


def _perc_bar(p1: str, p2: str, p3: str, p4: str) -> List[str]:
    """17-token unpitched percussion bar (4 beats, cdr-percussion-01 style)."""
    return [
        "voice-1",
        "quarter", "unpitched", p1, "4",
        "quarter", "unpitched", p2, "4",
        "quarter", "unpitched", p3, "4",
        "quarter", "unpitched", p4, "4",
        "bar",
    ]


def _pitched_bar(p1: str, p2: str, p3: str, p4: str, octv: str = "4") -> List[str]:
    """13-token pitched bar (4 quarter notes)."""
    return [
        "voice-1",
        "quarter", p1, octv,
        "quarter", p2, octv,
        "quarter", p3, octv,
        "quarter", p4, octv,
        "bar",
    ]


# ---------------------------------------------------------------------------
# 1. Tail bar-loop penalty & missing-EOS tests
# ---------------------------------------------------------------------------


def test_tail_loop_k1_exact_and_cap() -> None:
    b_a = _pitched_bar("C", "D", "E", "F")
    b_b = _pitched_bar("G", "A", "B", "C")
    hdr = ["clef-G-2", "key+0", "time-4-4"]

    # 2x repeat -> 0 excess -> 0.0 penalty
    p2, m2 = compute_tail_bar_loop_penalty(hdr + b_a + b_b * 2, hit_eos=True)
    assert p2 == 0.0
    assert m2["bar_loop_excess_bars"] == 0.0

    # 3x repeat -> 1 excess bar -> 0.15
    p3, m3 = compute_tail_bar_loop_penalty(hdr + b_a + b_b * 3, hit_eos=True)
    assert math.isclose(p3, 0.15, abs_tol=1e-6)
    assert m3["bar_loop_excess_bars"] == 1.0

    # 8x repeat -> 6 excess bars -> capped at 0.60
    p8, m8 = compute_tail_bar_loop_penalty(hdr + b_a + b_b * 8, hit_eos=True)
    assert math.isclose(p8, 0.60, abs_tol=1e-6)
    assert m8["bar_loop_excess_bars"] == 6.0


def test_tail_loop_k2_and_k5_cycles() -> None:
    m1 = _pitched_bar("C", "D", "E", "F")
    m2 = _pitched_bar("G", "A", "B", "C")
    m3 = _pitched_bar("D", "E", "F", "G")
    m4 = _pitched_bar("A", "B", "C", "D")
    m5 = _pitched_bar("E", "F", "G", "A")

    # k=2 repeated 3 times -> 6 bars, excess = 6 - 4 = 2 -> 0.30
    p_k2, m_k2 = compute_tail_bar_loop_penalty((m1 + m2) * 3, hit_eos=True)
    assert math.isclose(p_k2, 0.30, abs_tol=1e-6)
    assert m_k2["bar_loop_excess_bars"] == 2.0

    # k=5 repeated 3 times -> 15 bars, excess = 15 - 10 = 5 -> capped at 0.60
    p_k5, m_k5 = compute_tail_bar_loop_penalty((m1 + m2 + m3 + m4 + m5) * 3, hit_eos=True)
    assert math.isclose(p_k5, 0.60, abs_tol=1e-6)
    assert m_k5["bar_loop_excess_bars"] == 5.0


def test_tail_loop_cdr_percussion_k4_unpitched() -> None:
    """cdr-percussion-01 style unpitched 4-bar cycle repeated 4x."""
    m1 = _perc_bar("C", "F", "C", "F")
    m2 = _perc_bar("C", "E", "G", "E")
    m3 = _perc_bar("D", "F", "A", "F")
    m4 = _perc_bar("G", "B", "D", "B")
    cycle = m1 + m2 + m3 + m4

    # 2x is natural repeat -> 0.0
    p_2x, _ = compute_tail_bar_loop_penalty(["clef-percussion", "time-4-4"] + cycle * 2, hit_eos=True)
    assert p_2x == 0.0

    # 4x -> 16 bars, excess = 8 -> capped at 0.60
    p_4x, m_4x = compute_tail_bar_loop_penalty(["clef-percussion", "time-4-4"] + cycle * 4, hit_eos=True)
    assert math.isclose(p_4x, 0.60, abs_tol=1e-6)
    assert m_4x["bar_loop_excess_bars"] == 8.0


def test_tail_loop_fuzzy_1token_jitter_detected() -> None:
    """1-token jitter inside a repeated bar must not evade loop detection."""
    m1 = _perc_bar("C", "F", "C", "F")
    m2 = _perc_bar("C", "E", "G", "E")
    m3 = _perc_bar("D", "F", "A", "F")
    m4 = _perc_bar("G", "B", "D", "B")

    # 1-token substitution jitter in m2 (E -> D) and 1-token insertion (dot) in m4
    m2_jit = _perc_bar("C", "E", "G", "D")
    m4_jit = m4[:-1] + ["dot", "bar"]

    seq = (
        m1 + m2 + m3 + m4
        + m1 + m2_jit + m3 + m4
        + m1 + m2 + m3 + m4_jit
    )
    pen, metrics = compute_tail_bar_loop_penalty(seq, hit_eos=True)
    assert metrics["bar_loop_excess_bars"] == 4.0
    assert math.isclose(pen, 0.60, abs_tol=1e-6)


def test_tail_loop_rest_bars_and_earlier_system_loop() -> None:
    rest_bar = ["voice-1", "bar-rest", "bar"]
    m1 = _pitched_bar("C", "D", "E", "F")
    m2 = _pitched_bar("G", "A", "B", "C")

    # 5 consecutive rest bars -> k=1, excess=3 -> 0.45
    pen_r, m_r = compute_tail_bar_loop_penalty(m1 + rest_bar * 5, hit_eos=True)
    assert m_r["bar_loop_excess_bars"] == 3.0
    assert math.isclose(pen_r, 0.45, abs_tol=1e-6)

    # Loop at the tail of system 1 followed by clean system 2 is still caught
    seq_sys = m1 * 4 + ["<sys>"] + m1 + m2
    pen_s, m_s = compute_tail_bar_loop_penalty(seq_sys, hit_eos=True)
    assert m_s["bar_loop_excess_bars"] == 2.0
    assert math.isclose(pen_s, 0.30, abs_tol=1e-6)


def test_tail_loop_mid_bar_truncation_and_no_eos() -> None:
    m1 = _perc_bar("C", "F", "C", "F")
    m2 = _perc_bar("G", "B", "D", "B")
    # 3 full cycles of k=2 (= 2 excess bars -> 0.30) + partial truncated tail bar (no closing barline)
    truncated = (m1 + m2) * 3 + ["voice-1", "quarter", "unpitched", "C"]
    pen, metrics = compute_tail_bar_loop_penalty(truncated, hit_eos=False)
    assert metrics["bar_loop_excess_bars"] == 2.0
    assert math.isclose(metrics["bar_loop_penalty"], 0.30, abs_tol=1e-6)
    assert math.isclose(metrics["no_eos_penalty"], 0.20, abs_tol=1e-6)
    assert math.isclose(pen, 0.50, abs_tol=1e-6)
    assert metrics["hit_eos"] == 0.0


def test_legitimate_2x_repeats_airds_air_aabb_zero_penalty() -> None:
    """Legitimate 2x repeats (AABB folk tunes, 2-bar & 4-bar phrases) get 0.0 penalty."""
    a1 = _pitched_bar("C", "E", "G", "E")
    a2 = _pitched_bar("F", "A", "C", "A")
    a3 = _pitched_bar("G", "B", "D", "B")
    a4 = _pitched_bar("C", "G", "E", "C")
    b1 = _pitched_bar("D", "F", "A", "F")
    b2 = _pitched_bar("E", "G", "B", "G")
    b3 = _pitched_bar("A", "C", "E", "C")
    b4 = _pitched_bar("G", "D", "B", "G")

    # 1-bar AABB: [A, A, B, B]
    assert compute_tail_bar_loop_penalty(a1 * 2 + b1 * 2, hit_eos=True)[0] == 0.0
    # 2-bar AABB: [A1, A2, A1, A2, B1, B2, B1, B2]
    assert compute_tail_bar_loop_penalty((a1 + a2) * 2 + (b1 + b2) * 2, hit_eos=True)[0] == 0.0
    # 4-bar AABB across systems: A(4 bars) x 2, <sys>, B(4 bars) x 2
    aabb_full = (a1 + a2 + a3 + a4) * 2 + ["<sys>"] + (b1 + b2 + b3 + b4) * 2
    assert compute_tail_bar_loop_penalty(aabb_full, hit_eos=True)[0] == 0.0

    # Short distinct bars differing by 1 pitch must NOT falsely match
    scale = (
        ["voice-1", "whole", "C", "4", "bar"]
        + ["voice-1", "whole", "D", "4", "bar"]
        + ["voice-1", "whole", "E", "4", "bar"]
        + ["voice-1", "whole", "F", "4", "bar"]
        + ["voice-1", "whole", "G", "4", "bar"]
    )
    assert compute_tail_bar_loop_penalty(scale, hit_eos=True)[0] == 0.0


# ---------------------------------------------------------------------------
# 2. Multirest double-emission penalty tests
# ---------------------------------------------------------------------------


def test_multirest_clean_collapsed_zero_penalty() -> None:
    clean_single = (
        ["clef-G-2", "key+0", "time-4-4", "<multirest>", "multirest-16", "bar"]
        + _pitched_bar("C", "D", "E", "F")
    )
    pen, viol = compute_multirest_double_emit_penalty(clean_single)
    assert pen == 0.0
    assert viol == 0

    # Multi-staff clean multirest + consecutive multirests (rehearsal split)
    clean_multi = [
        "clef-G-2", "key+0", "time-4-4",
        "<multirest>", "multirest-8", "<staff>", "<multirest>", "multirest-8", "bar",
        "<multirest>", "multirest-4", "<staff>", "<multirest>", "multirest-4", "bar",
        "voice-1", "whole", "C", "4", "<staff>", "voice-1", "whole", "C", "3", "bar-light-heavy",
    ]
    pen_m, viol_m = compute_multirest_double_emit_penalty(clean_multi)
    assert pen_m == 0.0
    assert viol_m == 0


def test_multirest_inline_bar_rest_and_trailing_pure_rest_bars() -> None:
    # 1. Inline bar-rest in the same bar as <multirest> multirest-16 -> 1 violation (-0.25)
    inline_bad = (
        ["<multirest>", "multirest-16", "voice-1", "bar-rest", "bar"]
        + _pitched_bar("C", "D", "E", "F")
    )
    pen_in, viol_in = compute_multirest_double_emit_penalty(inline_bad)
    assert viol_in == 1
    assert math.isclose(pen_in, 0.25, abs_tol=1e-6)

    # 2. 1 trailing pure-rest bar (rest whole) -> 1 violation (-0.25)
    trail_1 = (
        ["<multirest>", "multirest-8", "bar"]
        + ["voice-1", "rest", "whole", "bar"]
        + _pitched_bar("C", "D", "E", "F")
    )
    pen_t1, viol_t1 = compute_multirest_double_emit_penalty(trail_1)
    assert viol_t1 == 1
    assert math.isclose(pen_t1, 0.25, abs_tol=1e-6)

    # 3. 3 trailing pure-rest bars after multirest-8 -> 3 violations, capped at 0.50
    trail_3 = (
        ["<multirest>", "multirest-8", "bar"]
        + ["voice-1", "bar-rest", "bar"]
        + ["voice-1", "rest", "half", "rest", "half", "bar"]
        + ["voice-1", "bar-rest", "bar"]
        + _pitched_bar("C", "D", "E", "F")
    )
    pen_t3, viol_t3 = compute_multirest_double_emit_penalty(trail_3)
    assert viol_t3 == 3
    assert math.isclose(pen_t3, 0.50, abs_tol=1e-6)

    # 4. Bounded to N-1 trailing bars: multirest-2 checks at most 1 following bar
    trail_cap_n = (
        ["<multirest>", "multirest-2", "bar"]
        + ["voice-1", "bar-rest", "bar"]
        + ["voice-1", "bar-rest", "bar"]
        + _pitched_bar("C", "D", "E", "F")
    )
    pen_cn, viol_cn = compute_multirest_double_emit_penalty(trail_cap_n)
    assert viol_cn == 1
    assert math.isclose(pen_cn, 0.25, abs_tol=1e-6)


def test_multirest_degenerate_multirest_1() -> None:
    # Degenerate multirest-1 alone -> 1 violation (-0.25)
    deg1 = ["<multirest>", "multirest-1", "bar"] + _pitched_bar("C", "D", "E", "F")
    pen1, viol1 = compute_multirest_double_emit_penalty(deg1)
    assert viol1 == 1
    assert math.isclose(pen1, 0.25, abs_tol=1e-6)

    # Degenerate multirest-1 + inline bar-rest -> 2 violations (-0.50)
    deg2 = ["<multirest>", "multirest-1", "bar-rest", "bar"] + _pitched_bar("C", "D", "E", "F")
    pen2, viol2 = compute_multirest_double_emit_penalty(deg2)
    assert viol2 == 2
    assert math.isclose(pen2, 0.50, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. sys_count_pred alignment penalty tests
# ---------------------------------------------------------------------------


def test_sys_count_alignment_penalty() -> None:
    # Backward-compatible no-ops
    assert compute_sys_count_alignment_penalty(4, None) == 0.0
    assert compute_sys_count_alignment_penalty(4, 0.0) == 0.0
    assert compute_sys_count_alignment_penalty(4, 0.49) == 0.0
    assert compute_sys_count_alignment_penalty(4, float("nan")) == 0.0
    assert compute_sys_count_alignment_penalty(4, float("inf")) == 0.0

    # Exact match (with rounding) -> 0.0
    assert compute_sys_count_alignment_penalty(4, 4.0) == 0.0
    assert compute_sys_count_alignment_penalty(4, 4.3) == 0.0
    assert compute_sys_count_alignment_penalty(4, 3.6) == 0.0

    # Dropped systems: 0.12 per missing sys, capped at 0.40
    assert math.isclose(compute_sys_count_alignment_penalty(3, 4.0), 0.12, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(2, 4.0), 0.24, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(1, 4.0), 0.36, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(0, 5.0), 0.40, abs_tol=1e-6)

    # Phantom extra systems: 0.16 per excess sys (strictly > dropped), capped at 0.40
    p_ph1 = compute_sys_count_alignment_penalty(5, 4.0)
    p_dr1 = compute_sys_count_alignment_penalty(3, 4.0)
    assert p_ph1 > p_dr1
    assert math.isclose(p_ph1, 0.16, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(6, 4.0), 0.32, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(7, 4.0), 0.40, abs_tol=1e-6)
    assert math.isclose(compute_sys_count_alignment_penalty(12, 4.0), 0.40, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. End-to-end score_bekern_rollout integration tests
# ---------------------------------------------------------------------------


def test_score_bekern_rollout_end_to_end_penalties_and_metrics() -> None:
    m1 = _perc_bar("C", "F", "C", "F")
    m2 = _perc_bar("C", "E", "G", "E")
    m3 = _perc_bar("D", "F", "A", "F")
    m4 = _perc_bar("G", "B", "D", "B")

    ref_toks = (
        ["clef-percussion", "time-4-4", "<multirest>", "multirest-8", "bar"]
        + m1 + m2 + ["<sys>"] + m3 + m4
    )
    hyp_loop = ref_toks + (m1 + m2 + m3 + m4) * 3  # 4-bar unpitched loop
    hyp_mr_bad = (
        ["clef-percussion", "time-4-4", "<multirest>", "multirest-8", "bar-rest", "bar"]
        + ["voice-1", "bar-rest", "bar"]
        + m1 + m2 + ["<sys>"] + m3 + m4
    )
    hyp_phantom_sys = ref_toks + ["<sys>"] + m1 + ["<sys>"] + m2

    encoded, id2tok = _build_vocab_and_encode(
        ref_toks,
        ref_toks,
        hyp_loop,
        hyp_loop,
        hyp_mr_bad,
        hyp_phantom_sys,
        wrap_bos_eos=[True, True, True, False, True, True],
    )
    ref_ids, exact_ids, loop_eos_ids, loop_noeos_ids, mr_bad_ids, phantom_ids = encoded

    # Exact match with matching sys_count_pred=2.0 -> 0 penalties, full 1.00 reward (0.90 + 0.10 r_meter)
    r_exact, m_exact = score_bekern_rollout(exact_ids, ref_ids, id2tok, sys_count_pred=2.0)
    assert math.isclose(r_exact, 1.00, abs_tol=1e-6)
    assert math.isclose(m_exact["r_meter"], 1.0, abs_tol=1e-6)
    assert m_exact["has_ref_expr"] == 0.0
    assert "s_play" not in m_exact
    assert m_exact["tail_bar_loop_penalty"] == 0.0
    assert m_exact["bar_loop_penalty"] == 0.0
    assert m_exact["bar_loop_excess_bars"] == 0.0
    assert m_exact["no_eos_penalty"] == 0.0
    assert m_exact["hit_eos"] == 1.0
    assert m_exact["multirest_double_emit_penalty"] == 0.0
    assert m_exact["multirest_violations"] == 0.0
    assert m_exact["sys_count_alignment_penalty"] == 0.0
    assert m_exact["span_balance_penalty"] == 0.0
    assert m_exact["unclosed_spans"] == 0.0
    assert m_exact["orphan_closers"] == 0.0

    # Unpitched percussion loop with EOS vs without EOS (max_len truncation)
    r_loop_eos, m_loop_eos = score_bekern_rollout(loop_eos_ids, ref_ids, id2tok, sys_count_pred=2.0)
    r_loop_noeos, m_loop_noeos = score_bekern_rollout(loop_noeos_ids, ref_ids, id2tok, sys_count_pred=2.0)
    assert math.isclose(m_loop_eos["bar_loop_penalty"], 0.60, abs_tol=1e-6)
    assert m_loop_eos["no_eos_penalty"] == 0.0
    assert math.isclose(m_loop_noeos["bar_loop_penalty"], 0.60, abs_tol=1e-6)
    assert math.isclose(m_loop_noeos["no_eos_penalty"], 0.20, abs_tol=1e-6)
    assert math.isclose(m_loop_noeos["tail_bar_loop_penalty"], 0.80, abs_tol=1e-6)
    assert r_loop_noeos < r_loop_eos < r_exact

    # Multirest double-emission (inline bar-rest + 1 trailing rest bar -> 0.50)
    r_mr, m_mr = score_bekern_rollout(mr_bad_ids, ref_ids, id2tok, sys_count_pred=2.0)
    assert m_mr["multirest_violations"] == 2.0
    assert math.isclose(m_mr["multirest_double_emit_penalty"], 0.50, abs_tol=1e-6)
    assert r_mr < r_exact - 0.50

    # Phantom extra systems (4 emitted vs sys_count_pred=2.0 -> +2 phantom -> 0.32)
    r_ph, m_ph = score_bekern_rollout(phantom_ids, ref_ids, id2tok, sys_count_pred=2.0)
    assert math.isclose(m_ph["sys_count_alignment_penalty"], 0.32, abs_tol=1e-6)
    # Without sys_count_pred (backward-compatible None) -> 0.0 alignment penalty
    r_ph_none, m_ph_none = score_bekern_rollout(phantom_ids, ref_ids, id2tok)
    assert m_ph_none["sys_count_alignment_penalty"] == 0.0
    assert math.isclose(r_ph_none - r_ph, 0.32, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Span balance penalty tests (unclosed_spans & orphan_closers)
# ---------------------------------------------------------------------------


def test_span_balance_clean_balanced_zero_penalty() -> None:
    assert compute_span_balance_penalty([]) == (0.0, 0, 0)

    balanced = [
        "<part_name>", "Piano", "</text_span>",
        "clef-G-2", "key+0", "time-4-4",
        # Bar 1: cross-bar slur, tuplet, hairpin, <txt>, pedal with pedal-change, cross-sys ottava & trill-line
        "voice-1", "<txt>", "Allegro", "</txt>",
        "hairpin-cresc-start", "ottava-8va", "pedal-start", "trill-line-open",
        "tup-open", "3", "2", "eighth", "C", "4", "slur-start", "eighth", "D", "4", "eighth", "E", "4", "tup-close",
        "quarter", "F", "4", "slur-start", "slur-stop",  # phrase-chained slur
        "quarter", "G", "4", "tie-start", "beam-start",  # note-level tie/beam must not false-trigger
        "<staff>",
        "voice-1", "hairpin-1-dim", "quarter", "C", "3", "slur-1-open", "pedal-sost-open",
        "quarter", "D", "3", "pedal-change", "bar",
        # Bar 2: close cross-bar slur, hairpin, numbered slur/hairpin, pedal-sost
        "voice-1", "quarter", "A", "4", "slur-stop", "hairpin-stop", "pedal-stop",
        "tup-open-3-2", "eighth", "B", "4", "eighth", "C", "5", "eighth", "D", "5", "tup-close",
        "<staff>",
        "voice-1", "quarter", "E", "3", "slur-1-close", "hairpin-1-close", "pedal-sost-close", "bar",
        "<dir>", "@0", "dolce", "</text_span>",
        "<sys>",
        # System 2: close cross-system ottava and trill-line + balanced 8va/beam/tie/gliss/15ma
        "voice-1", "15ma-open", "gliss-open", "8va-open", "beam-open", "tie-open",
        "quarter", "C", "5", "ottava-stop", "trill-line-close",
        "quarter", "D", "5", "15ma-close", "gliss-close", "8va-close", "beam-close", "tie-close",
        "bar-light-heavy",
    ]
    pen, unclosed, orphan = compute_span_balance_penalty(balanced)
    assert pen == 0.0
    assert unclosed == 0
    assert orphan == 0


def test_span_balance_unclosed_spans_and_boundaries() -> None:
    # Mirrors mscz-rs lenient_decode test: <txt> at bar (1) + tup-open at bar (1)
    # + slur-start at <sys> (1) + hairpin-cresc-start at <sys> (1) = 4 unclosed -> 0.16
    unclosed_seq = [
        "clef-G-2", "key+0", "time-4-4", "voice-1", "<txt>", "Allegro", "bar",
        "voice-1", "tup-open", "3", "2", "eighth", "C", "4", "eighth", "D", "4", "bar",
        "voice-1", "hairpin-cresc-start", "quarter", "E", "4", "slur-start", "<sys>",
        "voice-1", "quarter", "F", "4",
    ]
    pen, unclosed, orphan = compute_span_balance_penalty(unclosed_seq)
    assert unclosed == 4
    assert orphan == 0
    assert math.isclose(pen, 0.16, abs_tol=1e-6)

    # Re-opening hairpin on same staff without closing prior + unclosed Layer-3 + unclosed page spans at EOF
    extra_unclosed = [
        "<part_name>", "Violin", "bar",  # 1: unclosed <part_name> at bar
        "voice-1", "hairpin-cresc-start", "quarter", "C", "4",
        "hairpin-dim-start", "quarter", "D", "4", "hairpin-stop",  # 2: prior cresc overwritten
        "trill-line-open", "pedal-open", "8va-open", "quarter", "E", "4", "bar",  # 3, 4, 5 at EOF
        "<dir>", "@0", "espressivo",  # 6 at EOF
    ]
    pen2, unclosed2, orphan2 = compute_span_balance_penalty(extra_unclosed)
    assert unclosed2 == 6
    assert orphan2 == 0
    assert math.isclose(pen2, 0.20, abs_tol=1e-6)  # capped at 0.20


def test_span_balance_orphan_closers_and_cap() -> None:
    # 4 orphan closers -> 0.16
    orphans_4 = [
        "clef-G-2", "key+0", "time-4-4", "</txt>", "tup-close", "hairpin-stop",
        "voice-1", "quarter", "G", "4", "slur-stop", "bar",
    ]
    pen4, unclosed4, orphan4 = compute_span_balance_penalty(orphans_4)
    assert unclosed4 == 0
    assert orphan4 == 4
    assert math.isclose(pen4, 0.16, abs_tol=1e-6)

    # Mixed orphan closers across families (7 total -> capped at 0.20)
    orphans_7 = [
        "</text_span>", "slur-2-close", "hairpin-1-close", "tuplet-stop",
        "trill-line-close", "pedal-close", "custom-span-close",
    ]
    pen7, unclosed7, orphan7 = compute_span_balance_penalty(orphans_7)
    assert unclosed7 == 0
    assert orphan7 == 7
    assert math.isclose(pen7, 0.20, abs_tol=1e-6)


def test_score_bekern_rollout_span_balance_integration() -> None:
    ref_toks = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "hairpin-cresc-start",
        "quarter", "C", "4", "slur-start",
        "quarter", "D", "4", "slur-stop", "hairpin-stop",
        "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    # 1 unclosed slur-start + 1 unclosed hairpin-cresc-start + 1 orphan tup-close = 3 issues -> 0.12
    hyp_unbalanced = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "hairpin-cresc-start",
        "quarter", "C", "4", "slur-start",
        "quarter", "D", "4", "tup-close",
        "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    encoded, id2tok = _build_vocab_and_encode(ref_toks, ref_toks, hyp_unbalanced)
    ref_ids, exact_ids, bad_ids = encoded

    r_ok, m_ok = score_bekern_rollout(exact_ids, ref_ids, id2tok)
    assert math.isclose(r_ok, 1.12, abs_tol=1e-6)  # 0.90 + 0.10 r_meter + 0.12 expr_l3_f1
    assert math.isclose(m_ok["r_meter"], 1.0, abs_tol=1e-6)
    assert math.isclose(m_ok["expr_l3_f1"], 1.0, abs_tol=1e-6)
    assert m_ok["has_ref_expr"] == 1.0
    assert m_ok["span_balance_penalty"] == 0.0
    assert m_ok["unclosed_spans"] == 0.0
    assert m_ok["orphan_closers"] == 0.0

    r_bad, m_bad = score_bekern_rollout(bad_ids, ref_ids, id2tok)
    assert m_bad["unclosed_spans"] == 2.0
    assert m_bad["orphan_closers"] == 1.0
    assert math.isclose(m_bad["span_balance_penalty"], 0.12, abs_tol=1e-6)
    # Verify reward equals the exact formula including r_meter, expr_l3_f1, and - span_balance_penalty
    expected_reward = (
        0.45 * m_bad["tok_lcs"]
        + 0.30 * m_bad["bar_note_f1"]
        + 0.15 * m_bad["sys_completeness"]
        + 0.10 * m_bad["r_meter"]
        + 0.12 * m_bad["expr_l3_f1"]
        - 0.10 * m_bad["rbe_penalty"]
        - 0.15 * m_bad["staff_drop_penalty"]
        - m_bad["tail_bar_loop_penalty"]
        - m_bad["multirest_double_emit_penalty"]
        - m_bad["sys_count_alignment_penalty"]
        - m_bad["span_balance_penalty"]
    )
    assert math.isclose(r_bad, expected_reward, abs_tol=1e-6)
    assert r_bad < r_ok - 0.12


# ---------------------------------------------------------------------------
# 6. Spine collapse & intra-page staff-count consistency tests
# ---------------------------------------------------------------------------


def _multi_staff_bar(staff_contents: Sequence[Sequence[str]], barline: str = "bar") -> List[str]:
    """Join per-staff token lists with <staff> separators and a closing barline."""
    out: List[str] = []
    for idx, content in enumerate(staff_contents):
        if idx > 0:
            out.append("<staff>")
        out.extend(content)
    out.append(barline)
    return out


def _pitched_staff(p1: str, p2: str, octv: str = "4") -> List[str]:
    return ["voice-1", "half", p1, octv, "half", p2, octv]


def _rest_staff() -> List[str]:
    return ["voice-1", "bar-rest"]


def _perc_staff() -> List[str]:
    return ["voice-1", "half", "unpitched", "C", "4", "half", "unpitched", "F", "4"]


def test_spine_collapse_empty_spine_berceuse_style() -> None:
    """3-staff score where P1 emits 0 pitched notes (all bar-rest) while P2+P3 are dense."""
    hdr = ["<part>", "<staff-def>", "clef-G-2", "<part>", "<staff-def>", "clef-G-2", "<part>", "<staff-def>", "clef-F-4"]
    ref_bar = _multi_staff_bar([_pitched_staff("C", "D", "5"), _pitched_staff("E", "F", "4"), _pitched_staff("C", "G", "3")])
    ref_seq = hdr + ref_bar * 2 + ["<sys>"] + ref_bar * 2

    # Clean 3-staff score -> 0.0 penalty (with or without ref_toks)
    pen_clean, m_clean = compute_spine_collapse_penalty(ref_seq, ref_toks=ref_seq)
    assert pen_clean == 0.0
    assert m_clean["collapsed_spines"] == 0.0
    assert compute_spine_collapse_penalty(ref_seq)[0] == 0.0

    # P1 collapses to 100% bar-rest across all systems while P2+P3 stay dense
    bad_bar = _multi_staff_bar([_rest_staff(), _pitched_staff("E", "F", "4"), _pitched_staff("C", "G", "3")])
    bad_seq = hdr + bad_bar * 2 + ["<sys>"] + bad_bar * 2

    pen_with_ref, m_with_ref = compute_spine_collapse_penalty(bad_seq, ref_toks=ref_seq)
    assert math.isclose(pen_with_ref, 0.20, abs_tol=1e-6)
    assert m_with_ref["collapsed_spines"] == 1.0
    assert m_with_ref["empty_spines_hyp"] == 1.0
    assert m_with_ref["dropped_staves"] == 0.0

    # Unlabeled (ref_toks=None) also detects the empty spine
    pen_unlab, m_unlab = compute_spine_collapse_penalty(bad_seq)
    assert math.isclose(pen_unlab, 0.20, abs_tol=1e-6)
    assert m_unlab["empty_spines_hyp"] == 1.0


def test_spine_collapse_legitimate_tacet_and_unpitched_zero_penalty() -> None:
    """Legitimate tacet parts in ref_toks and unpitched percussion staves incur 0.0 penalty."""
    tacet_p1_bar = _multi_staff_bar([_rest_staff(), _pitched_staff("E", "F", "4"), _pitched_staff("C", "G", "3")])
    ref_tacet = tacet_p1_bar * 3

    # Exact match on legitimate tacet part -> 0.0 penalty
    pen_ok, m_ok = compute_spine_collapse_penalty(ref_tacet, ref_toks=ref_tacet)
    assert pen_ok == 0.0
    assert m_ok["collapsed_spines"] == 0.0

    # Collapsing the WRONG staff (P2 empty instead of P1) is still penalized
    wrong_empty_bar = _multi_staff_bar([_pitched_staff("C", "D", "5"), _rest_staff(), _pitched_staff("C", "G", "3")])
    pen_wrong, m_wrong = compute_spine_collapse_penalty(wrong_empty_bar * 3, ref_toks=ref_tacet)
    assert math.isclose(pen_wrong, 0.20, abs_tol=1e-6)
    assert m_wrong["collapsed_spines"] == 1.0

    # Unpitched percussion staff counts as non-empty -> 0.0 penalty
    perc_multi_bar = _multi_staff_bar([_pitched_staff("C", "D", "4"), _perc_staff()])
    assert compute_spine_collapse_penalty(perc_multi_bar * 3)[0] == 0.0

    # Single-staff score (even all-rest) -> 0.0 penalty
    single_rest = ["clef-G-2", "key+0", "time-4-4"] + ["voice-1", "bar-rest", "bar"] * 4
    assert compute_spine_collapse_penalty(single_rest)[0] == 0.0


def test_spine_collapse_whole_staff_drop_and_cap() -> None:
    """Whole-staff collapse (3->2 or 7->3, all voice-1) is caught and capped at 0.45."""
    bar_3 = _multi_staff_bar([_pitched_staff("C", "D", "5"), _pitched_staff("E", "F", "4"), _pitched_staff("C", "G", "3")])
    bar_2 = _multi_staff_bar([_pitched_staff("E", "F", "4"), _pitched_staff("C", "G", "3")])
    pen_3to2, m_3to2 = compute_spine_collapse_penalty(bar_2 * 3, ref_toks=bar_3 * 3)
    assert math.isclose(pen_3to2, 0.20, abs_tol=1e-6)
    assert m_3to2["dropped_staves"] == 1.0
    assert m_3to2["max_staves_hyp"] == 2.0
    assert m_3to2["max_staves_ref"] == 3.0

    # 7-staff -> 3-staff (aloha-oe style) -> 4 dropped staves -> capped at 0.45
    bar_7 = _multi_staff_bar([_pitched_staff("C", "D", "4")] * 7)
    pen_7to3, m_7to3 = compute_spine_collapse_penalty(bar_3 * 3, ref_toks=bar_7 * 3)
    assert math.isclose(pen_7to3, 0.45, abs_tol=1e-6)
    assert m_7to3["dropped_staves"] == 4.0

    # 4-staff with 3 empty spines -> capped at 0.45
    bar_3empty = _multi_staff_bar([_rest_staff(), _rest_staff(), _rest_staff(), _pitched_staff("C", "D", "4")])
    pen_cap, m_cap = compute_spine_collapse_penalty(bar_3empty * 3)
    assert math.isclose(pen_cap, 0.45, abs_tol=1e-6)
    assert m_cap["collapsed_spines"] == 3.0


def test_staff_count_consistency_drift_and_cutaway() -> None:
    """Mid-page staff-count drift (4->2) is penalized; valid cutaway scores get 0.0."""
    bar_4 = _multi_staff_bar([_pitched_staff("C", "D", "4")] * 4)
    bar_2 = _multi_staff_bar([_pitched_staff("C", "D", "4")] * 2)
    bar_1 = _multi_staff_bar([_pitched_staff("C", "D", "4")])

    # Consistent 4-staff across 3 systems -> 0.0
    clean_4 = bar_4 * 2 + ["<sys>"] + bar_4 * 2 + ["<sys>"] + bar_4 * 2
    assert compute_staff_count_consistency_penalty(clean_4, ref_toks=clean_4) == (0.0, 0)

    # Single-staff multi-system -> 0.0
    clean_1 = bar_1 * 2 + ["<sys>"] + bar_1 * 2
    assert compute_staff_count_consistency_penalty(clean_1) == (0.0, 0)

    # Mid-page drop 4 -> 2 -> 2 (photo-debussy-lindaraja style) against non-cutaway ref -> drift=2 -> 0.24
    drift_4_2_2 = bar_4 * 2 + ["<sys>"] + bar_2 * 2 + ["<sys>"] + bar_2 * 2
    pen_d, drift_d = compute_staff_count_consistency_penalty(drift_4_2_2, ref_toks=clean_4)
    assert drift_d == 2
    assert math.isclose(pen_d, 0.24, abs_tol=1e-6)

    # Unlabeled (ref_toks=None) also catches the 4->2 drop
    pen_du, drift_du = compute_staff_count_consistency_penalty(drift_4_2_2)
    assert drift_du == 2
    assert math.isclose(pen_du, 0.24, abs_tol=1e-6)

    # Valid cutaway score (ref itself is 4 -> 2 -> 2) -> 0.0 penalty
    pen_cut, drift_cut = compute_staff_count_consistency_penalty(drift_4_2_2, ref_toks=drift_4_2_2)
    assert drift_cut == 0
    assert pen_cut == 0.0

    # Severe oscillation 4 -> 2 -> 4 -> 2 -> drift=6 -> capped at 0.36
    osc = bar_4 + ["<sys>"] + bar_2 + ["<sys>"] + bar_4 + ["<sys>"] + bar_2
    pen_osc, drift_osc = compute_staff_count_consistency_penalty(osc)
    assert drift_osc == 6
    assert math.isclose(pen_osc, 0.36, abs_tol=1e-6)


def test_score_bekern_rollout_spine_collapse_and_consistency_integration() -> None:
    bar_4 = _multi_staff_bar([
        _pitched_staff("C", "D", "5"),
        _pitched_staff("E", "F", "4"),
        _pitched_staff("G", "A", "3"),
        _pitched_staff("C", "G", "2"),
    ])
    bar_4_p1_empty = _multi_staff_bar([
        _rest_staff(),
        _pitched_staff("E", "F", "4"),
        _pitched_staff("G", "A", "3"),
        _pitched_staff("C", "G", "2"),
    ])
    bar_2 = _multi_staff_bar([
        _pitched_staff("G", "A", "3"),
        _pitched_staff("C", "G", "2"),
    ])

    ref_toks = bar_4 * 2 + ["<sys>"] + bar_4 * 2
    hyp_empty_p1 = bar_4_p1_empty * 2 + ["<sys>"] + bar_4_p1_empty * 2
    hyp_mid_drop = bar_4 * 2 + ["<sys>"] + bar_2 * 2

    encoded, id2tok = _build_vocab_and_encode(ref_toks, ref_toks, hyp_empty_p1, hyp_mid_drop)
    ref_ids, exact_ids, empty_ids, drop_ids = encoded

    r_ok, m_ok = score_bekern_rollout(exact_ids, ref_ids, id2tok)
    assert math.isclose(r_ok, 1.00, abs_tol=1e-6)
    assert m_ok["spine_collapse_penalty"] == 0.0
    assert m_ok["staff_count_consistency_penalty"] == 0.0
    assert m_ok["staff_count_drift"] == 0.0
    assert m_ok["max_staves_hyp"] == 4.0
    assert m_ok["max_staves_ref"] == 4.0

    r_empty, m_empty = score_bekern_rollout(empty_ids, ref_ids, id2tok)
    assert math.isclose(m_empty["spine_collapse_penalty"], 0.20, abs_tol=1e-6)
    assert m_empty["collapsed_spines"] == 1.0
    assert m_empty["staff_count_consistency_penalty"] == 0.0
    assert r_empty < r_ok - 0.20

    r_drop, m_drop = score_bekern_rollout(drop_ids, ref_ids, id2tok)
    assert m_drop["spine_collapse_penalty"] == 0.0
    assert math.isclose(m_drop["staff_count_consistency_penalty"], 0.24, abs_tol=1e-6)
    assert m_drop["staff_count_drift"] == 2.0
    expected_drop = (
        0.45 * m_drop["tok_lcs"]
        + 0.30 * m_drop["bar_note_f1"]
        + 0.15 * m_drop["sys_completeness"]
        + 0.10 * m_drop["r_meter"]
        - 0.10 * m_drop["rbe_penalty"]
        - 0.15 * m_drop["staff_drop_penalty"]
        - m_drop["tail_bar_loop_penalty"]
        - m_drop["multirest_double_emit_penalty"]
        - m_drop["sys_count_alignment_penalty"]
        - m_drop["span_balance_penalty"]
        - m_drop["spine_collapse_penalty"]
        - m_drop["staff_count_consistency_penalty"]
    )
    assert math.isclose(r_drop, expected_drop, abs_tol=1e-6)
    assert r_drop < r_ok - 0.24


def test_span_balance_cross_sys_slur_and_hairpin_zero_penalty() -> None:
    """Valid cross-<sys> slurs and hairpins must NOT be falsely flagged as unclosed."""
    cross_sys = [
        "clef-G-2", "key+0", "time-4-4",
        "voice-1", "hairpin-cresc-start", "quarter", "C", "4", "slur-start", "quarter", "D", "4", "bar",
        "<sys>",
        "voice-1", "quarter", "E", "4", "slur-stop", "quarter", "F", "4", "hairpin-stop", "bar",
    ]
    pen, unclosed, orphan = compute_span_balance_penalty(cross_sys)
    assert pen == 0.0
    assert unclosed == 0
    assert orphan == 0


def test_span_balance_and_multirest_net_excess_against_ref_toks() -> None:
    """When ref_toks is provided, exact-GT rollouts get 0.0 penalty and only net excess is penalized."""
    # Ref has 1 page-break unclosed slur + 1 degenerate multirest-1
    ref_toks = [
        "clef-G-2", "key+0", "time-4-4",
        "<multirest>", "multirest-1", "bar",
        "voice-1", "quarter", "C", "4", "slur-start", "quarter", "D", "4", "bar",
    ]
    # Without ref_toks, raw issues are still reported (preserves legacy unit-test contract)
    raw_span_pen, raw_unclosed, raw_orphan = compute_span_balance_penalty(ref_toks)
    assert raw_unclosed == 1 and raw_orphan == 0 and math.isclose(raw_span_pen, 0.04, abs_tol=1e-6)
    raw_mr_pen, raw_mr_v = compute_multirest_double_emit_penalty(ref_toks)
    assert raw_mr_v == 1 and math.isclose(raw_mr_pen, 0.25, abs_tol=1e-6)

    # With ref_toks == hyp_toks, net excess is 0 -> 0.0 penalty
    assert compute_span_balance_penalty(ref_toks, ref_toks=ref_toks) == (0.0, 0, 0)
    assert compute_multirest_double_emit_penalty(ref_toks, ref_toks=ref_toks) == (0.0, 0)

    # Hyp adds +1 extra unclosed hairpin and +1 extra inline bar-rest violation -> net excess = 1 each
    hyp_extra = [
        "clef-G-2", "key+0", "time-4-4",
        "<multirest>", "multirest-1", "bar-rest", "bar",
        "voice-1", "hairpin-cresc-start", "quarter", "C", "4", "slur-start", "quarter", "D", "4", "bar",
    ]
    net_span_pen, net_unclosed, net_orphan = compute_span_balance_penalty(hyp_extra, ref_toks=ref_toks)
    assert net_unclosed == 1 and net_orphan == 0 and math.isclose(net_span_pen, 0.04, abs_tol=1e-6)
    net_mr_pen, net_mr_v = compute_multirest_double_emit_penalty(hyp_extra, ref_toks=ref_toks)
    assert net_mr_v == 1 and math.isclose(net_mr_pen, 0.25, abs_tol=1e-6)

    # End-to-end score_bekern_rollout: exact-GT rollout MUST achieve 1.12 (0.90 + 0.10 r_meter + 0.12 expr_l3_f1) with 0.0 penalties
    encoded, id2tok = _build_vocab_and_encode(ref_toks, ref_toks, hyp_extra)
    ref_ids, exact_ids, extra_ids = encoded
    r_exact, m_exact = score_bekern_rollout(exact_ids, ref_ids, id2tok)
    assert math.isclose(r_exact, 1.12, abs_tol=1e-6)
    assert m_exact["span_balance_penalty"] == 0.0
    assert m_exact["multirest_double_emit_penalty"] == 0.0

    _, m_extra = score_bekern_rollout(extra_ids, ref_ids, id2tok)
    assert math.isclose(m_extra["span_balance_penalty"], 0.04, abs_tol=1e-6)
    assert math.isclose(m_extra["multirest_double_emit_penalty"], 0.25, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 7. Boundary-tolerant r_meter, expr_l3_f1, neg_control [-1, +1], and Dense PRM
# ---------------------------------------------------------------------------


def test_r_meter_boundary_tolerant_and_interior_violations() -> None:
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    bar_4q = _pitched_bar("C", "D", "E", "F")
    bar_pickup_1q = ["voice-1", "quarter", "G", "4", "bar"]
    bar_tail_3q = ["voice-1", "quarter", "A", "4", "quarter", "B", "4", "quarter", "C", "5", "bar"]
    bar_bad_5q = ["voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "quarter", "G", "4", "bar"]
    bar_bad_2q = ["voice-1", "quarter", "C", "4", "quarter", "D", "4", "bar"]
    bar_triplet = [
        "voice-1",
        "tup-open", "3", "2", "eighth", "C", "4", "eighth", "D", "4", "eighth", "E", "4", "tup-close",
        "quarter", "F", "4", "half", "G", "4", "bar",
    ]
    bar_chord = ["voice-1", "quarter", "C", "4", "chord", "E", "4", "chord", "G", "4", "half", "F", "4", "quarter", "A", "4", "bar"]

    # Boundary-tolerant pickup + valid interior (including triplet & chord) + partial final bar -> 1.0
    r_ok, n_v, n_c = compute_r_meter(hdr + bar_pickup_1q + bar_4q + bar_triplet + bar_chord + bar_tail_3q)
    assert n_c == 5 and n_v == 5
    assert math.isclose(r_ok, 1.0, abs_tol=1e-6)

    # Interior overflow (5 beats) + interior underfill (2 beats) -> 2 of 4 bars invalid -> 0.50
    r_bad, n_vb, n_cb = compute_r_meter(hdr + bar_4q + bar_bad_5q + bar_bad_2q + bar_4q)
    assert n_cb == 4 and n_vb == 2
    assert math.isclose(r_bad, 0.50, abs_tol=1e-6)

    # Boundary overflow (5 beats in bar 0) is still rejected
    r_ovf, n_vo, n_co = compute_r_meter(hdr + bar_bad_5q + bar_4q)
    assert n_co == 2 and n_vo == 1
    assert math.isclose(r_ovf, 0.50, abs_tol=1e-6)


def test_expr_l3_f1_and_score_bekern_rollout_weighting() -> None:
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    ref_expr = hdr + [
        "voice-1", "dyn-f", "quarter", "C", "4", "stacc", "slur-start",
        "quarter", "D", "4", "slur-stop", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "<dir>", "@0", "dolce", "</text_span>",
    ]
    hyp_no_expr = hdr + _pitched_bar("C", "D", "E", "F")
    ref_plain = hdr + _pitched_bar("C", "D", "E", "F")

    f1_exact, has_e = compute_expr_l3_f1(ref_expr, ref_expr)
    assert has_e is True
    assert math.isclose(f1_exact, 1.0, abs_tol=1e-6)

    f1_drop, has_e2 = compute_expr_l3_f1(hyp_no_expr, ref_expr)
    assert has_e2 is True
    assert f1_drop == 0.0

    f1_plain, has_plain = compute_expr_l3_f1(ref_plain, ref_plain)
    assert has_plain is False
    assert f1_plain == 0.0

    encoded, id2tok = _build_vocab_and_encode(ref_expr, ref_expr, hyp_no_expr, ref_plain)
    ref_e_ids, exact_e_ids, drop_e_ids, plain_ids = encoded

    r_exact, m_exact = score_bekern_rollout(exact_e_ids, ref_e_ids, id2tok)
    r_drop, m_drop = score_bekern_rollout(drop_e_ids, ref_e_ids, id2tok)
    r_plain, m_plain = score_bekern_rollout(plain_ids, plain_ids, id2tok)

    assert math.isclose(r_exact, 1.12, abs_tol=1e-6)
    assert math.isclose(r_plain, 1.00, abs_tol=1e-6)
    assert m_drop["has_ref_expr"] == 1.0 and m_drop["expr_l3_f1"] == 0.0
    assert r_drop < r_exact - 0.12
    assert "s_play" not in m_exact


def test_neg_control_shaping_plus_one_vs_minus_one() -> None:
    empty_ref: List[str] = []
    schema_only_ref = ["<schema:full>"]
    hallucinated = ["clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "bar"]

    encoded, id2tok = _build_vocab_and_encode(empty_ref, schema_only_ref, empty_ref, hallucinated)
    ref_empty_ids, ref_schema_ids, hyp_clean_ids, hyp_halluc_ids = encoded

    # Clean abstention -> +1.0
    r_ok1, m_ok1 = score_bekern_rollout(hyp_clean_ids, ref_empty_ids, id2tok)
    assert math.isclose(r_ok1, 1.0, abs_tol=1e-6)
    assert m_ok1["is_neg_control"] == 1.0
    assert m_ok1["nc_fp_penalty"] == 0.0

    r_ok2, _ = score_bekern_rollout(ref_schema_ids, ref_schema_ids, id2tok)
    assert math.isclose(r_ok2, 1.0, abs_tol=1e-6)

    # Hallucinated tokens on blank/prose negative control -> -1.0 (not 0.0!)
    r_bad, m_bad = score_bekern_rollout(hyp_halluc_ids, ref_empty_ids, id2tok)
    assert math.isclose(r_bad, -1.0, abs_tol=1e-6)
    assert m_bad["is_neg_control"] == 1.0
    assert m_bad["nc_fp_penalty"] == 1.0


def test_dense_prm_localizes_bar_meter_and_loop_errors() -> None:
    hdr = ["clef-G-2", "key+0", "time-4-4"]
    b1 = _pitched_bar("C", "D", "E", "F")
    b2 = _pitched_bar("G", "A", "B", "C")
    b3 = _pitched_bar("D", "E", "F", "G")
    b2_bad_meter = ["voice-1", "quarter", "G", "4", "quarter", "A", "4", "bar"]  # 2 beats in 4/4 interior

    ref_toks = hdr + b1 + b2 + b3
    hyp_meter_err = hdr + b1 + b2_bad_meter + b3
    hyp_loop = hdr + b1 + b2 * 4  # 2 excess looped bars at tail

    encoded, id2tok = _build_vocab_and_encode(
        ref_toks, hyp_meter_err, hyp_loop, [],
        wrap_bos_eos=[False, False, False, False],
    )
    eos_id = 2
    ref_ids = [1] + encoded[0] + [eos_id]
    hyp_m_ids = encoded[1] + [eos_id]
    hyp_l_ids = encoded[2] + [eos_id]
    nc_ref_ids = [1, eos_id]

    r_m = compute_dense_prm_token_rewards(hyp_m_ids, ref_ids, id2tok, seq_len=len(hyp_m_ids), hit_eos=True)
    # Bar 1 span (clean) must have strictly higher token reward than Bar 2 span (meter violation)
    b1_start = len(hdr)
    b2_start = b1_start + len(b1)
    b3_start = b2_start + len(b2_bad_meter)
    assert r_m[b1_start] > r_m[b2_start]
    assert r_m[b3_start] > r_m[b2_start]
    assert r_m[-1] > 0.0  # EOS gets positive mean span reward

    # Tail-looped bar tokens get strictly lower reward than clean non-looped bar 1 tokens
    r_l = compute_dense_prm_token_rewards(hyp_l_ids, ref_ids, id2tok, seq_len=len(hyp_l_ids), hit_eos=True)
    last_bar_start = len(hdr) + len(b1) + 3 * len(b2)
    assert r_l[b1_start] > r_l[last_bar_start]

    # Negative control bypass returns all zeros
    r_nc = compute_dense_prm_token_rewards(hyp_m_ids, nc_ref_ids, id2tok, seq_len=len(hyp_m_ids), hit_eos=True)
    assert all(v == 0.0 for v in r_nc)
