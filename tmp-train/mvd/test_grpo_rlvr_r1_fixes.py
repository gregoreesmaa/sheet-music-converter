#!/usr/bin/env python3
"""Targeted unit tests for Round-1 RLVR fixes (DensePRM <eos> & Bar-0 leak, MVSC floor_ok & full LCS)."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_grpo_rlvr as tgr  # noqa: E402


def test_dense_prm_rewards_clean_eos_instead_of_zero():
    """Clean <eos> at index len(pred_tokens) < seq_len must receive mean span reward, not 0.0."""
    ref = [
        "<schema:full>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
    ]
    seq_len = len(ref) + 2  # +1 for <eos>, +1 for pad
    r_clean = tgr.compute_dense_prm_token_rewards(
        ref,
        ref,
        seq_len=seq_len,
        terminated_eos=True,
    )
    eos_idx = len(ref)
    mean_span = float(r_clean[:eos_idx].mean().item())
    assert mean_span > 0.85
    assert float(r_clean[eos_idx].item()) == pytest.approx(mean_span, rel=1e-5)
    assert float(r_clean[eos_idx + 1].item()) == 0.0  # trailing pad stays 0.0

    # Non-EOS truncation still zeros the last generated token
    r_trunc = tgr.compute_dense_prm_token_rewards(
        ref,
        ref,
        seq_len=seq_len,
        terminated_eos=False,
    )
    assert float(r_trunc[len(ref) - 1].item()) == 0.0
    assert float(r_trunc[eos_idx].item()) == 0.0


def test_dense_prm_bar0_staff_def_does_not_leak():
    """Header <staff-def> tokens must NOT leak into Bar-0 cur_bar_staves and mask a dropped staff."""
    # 2-staff header, but Bar 0 only emits 1 staff (no <staff> token!)
    pred = [
        "<schema:full>", "<staff-def>", "clef-G-2", "<staff-def>", "clef-F-4",
        "time-4-4", "voice-1", "whole", "C", "4", "bar",
    ]
    walk = tgr._walk_parse_and_meter_per_bar(pred, expected_staves=2)
    assert len(walk["bars"]) == 1
    # Expected 2 staves, observed 1 staff -> r_staff = 1 - |1-2|/2 = 0.5 (NOT 1.0!)
    assert walk["bars"][0]["r_staff"] == pytest.approx(0.5, rel=1e-5)


def test_mvsc_floor_ok_false_does_not_pollute_consensus_and_full_lcs_no_512_truncation():
    """Collapsed (floor_ok=False) rollouts must not dilute passing rollouts; LCS must cover >512 tokens."""
    assert not hasattr(tgr, "_sequence_lcs_f1")

    # Build a rich passing rollout (>12 notes/sys, >=6 unique tuples, 0 rests)
    pitches = ["C", "D", "E", "F", "G", "A", "B"]
    bar_toks = ["voice-1"]
    for i in range(4):
        bar_toks.extend(["quarter", pitches[i % len(pitches)], "4"])
    bar_toks.append("bar")
    bar_toks2 = ["voice-1"]
    for i in range(4):
        bar_toks2.extend(["quarter", pitches[(i + 3) % len(pitches)], "5"])
    bar_toks2.append("bar")

    good = ["<schema:full>", "<staff-def>", "clef-G-2", "time-4-4"] + (bar_toks + bar_toks2) * 3
    collapsed = ["<schema:full>", "<staff-def>", "clef-G-2", "whole", "rest", "bar"]

    # 2 identical good rollouts + 2 collapsed rollouts:
    # Passing rollouts should get reward 1.0 (not diluted by the 2 collapsed rollouts!)
    out = tgr.compute_mvsc_group_rewards(
        [good, good, collapsed, collapsed],
        [0, 1, 0, 1],
        use_compile_gate=False,
    )
    assert out["floor_ok"] == [True, True, False, False]
    assert out["rewards"][0] == pytest.approx(1.0, rel=1e-5)
    assert out["rewards"][1] == pytest.approx(1.0, rel=1e-5)
    assert out["rewards"][2] == 0.0
    assert out["rewards"][3] == 0.0

    # Full-length LCS beyond 512 tokens: two sequences identical for first 520 tokens
    # then diverging for next 120 tokens MUST have LCS F1 < 1.0 (not truncated at 512!)
    prefix = ["quarter", "C", "4"] * 180  # 540 tokens
    seq_a = prefix + ["eighth", "D", "5"] * 40
    seq_b = prefix + ["sixteenth", "G", "3"] * 40
    lcs_f1 = tgr._fast_tok_lcs_f1(seq_a, seq_b)
    assert lcs_f1 < 0.90
    assert tgr._fast_tok_lcs_f1(seq_a, seq_a) == pytest.approx(1.0, rel=1e-6)


def test_dense_prm_precomputed_ref_bar_counters_parity():
    """Hoisted _precomputed_ref_bar_counters must produce bit-identical DensePRM token rewards."""
    ref = [
        "<schema:full>", "<staff-def>", "clef-G-2", "time-4-4",
        "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4", "quarter", "F", "4", "bar",
        "voice-1", "half", "G", "4", "half", "A", "4", "bar",
    ]
    pred = list(ref)
    r_direct = tgr.compute_dense_prm_token_rewards(pred, ref, seq_len=len(pred) + 1, terminated_eos=True)
    ref_walk = tgr._walk_parse_and_meter_per_bar(ref, expected_staves=1)
    ref_bars = [b["notes"] for b in ref_walk["bars"]]
    r_hoisted = tgr.compute_dense_prm_token_rewards(
        pred,
        ref,
        seq_len=len(pred) + 1,
        terminated_eos=True,
        _precomputed_ref_bar_counters=ref_bars,
    )
    assert torch.allclose(r_direct, r_hoisted)
