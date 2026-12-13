#!/usr/bin/env python3
"""TDD tests for leak-free soft_mplm_weights (Layer-3 veto exclusion & trailer inheritance)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import soft_mplm_weights as mplm  # noqa: E402


def test_soft_mplm_trailer_inherits_preceding_measure_weight_without_l3_veto() -> None:
    # Post-barline c_idxs == [] (e.g. '</text_span> <sys> <eos>') inherits preceding measure weight when prefix_ok=True
    seq_tokens = [
        "<schema:full>",
        "clef-G-2",
        "quarter",
        "C",
        "4",
        "bar",
        "<sys_lyr>",
        "@0",
        "v=1",
        "</text_span>",
        "<sys>",
        "<eos>",
    ]
    l3_mask = [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    w = mplm.compute_soft_mplm_weights(
        seq_tokens, measure_scores=[0.85], prefix_ok=True, layer3_mask=l3_mask
    )
    assert len(w) == len(seq_tokens)
    assert w[0] == pytest.approx(0.85)
    assert w[5] == pytest.approx(0.85)
    assert w[9] == pytest.approx(0.85)   # '</text_span>'
    assert w[10] == pytest.approx(0.85)  # '<sys>'
    assert w[-1] == pytest.approx(0.85)  # '<eos>' not collapsed to 0.0 or vetoed by Layer-3 span


def test_shifted_measure_weights_excludes_layer3_from_veto_and_inherits_trailer() -> None:
    toks = [
        "<schema:full>",
        "clef-G-2",
        "quarter",
        "C",
        "4",
        "<dir>",
        "</text_span>",
        "bar",
        "<sys_lyr>",
        "@0",
        "v=1",
        "</text_span>",
        "<sys>",
        "<eos>",
    ]
    # Note tokens have p=0.95; Layer-3 tags have catastrophic logp=-5.0 (< veto_logp=-3.0).
    # Structural boundary tokens have p=0.98 >= 0.85.
    lps = [
        math.log(0.98),  # <schema:full>
        math.log(0.95),  # clef-G-2
        math.log(0.95),  # quarter
        math.log(0.95),  # C
        math.log(0.95),  # 4
        -5.0,            # <dir> (Layer-3: MUST NOT veto measure 0)
        -5.0,            # </text_span> (Layer-3: MUST NOT veto measure 0)
        math.log(0.98),  # bar
        -4.5,            # <sys_lyr> (post-barline Layer-3 trailer)
        -4.5,            # @0
        -4.5,            # v=1
        -4.5,            # </text_span>
        math.log(0.98),  # <sys>
        math.log(0.99),  # <eos>
    ]
    res = mplm.compute_shifted_measure_weights(toks, lps)
    expected_w = ((0.95 - mplm.DEFAULT_P0) / (1.0 - mplm.DEFAULT_P0)) ** mplm.DEFAULT_GAMMA

    assert res.prefix_integrity_ok is True
    assert res.active_measure_frac == pytest.approx(1.0)
    assert res.measure_weights[0] == pytest.approx(expected_w, rel=1e-5)
    # Post-barline trailer tokens ('<sys_lyr> ... </text_span> <sys>' and '<eos>') inherit expected_w
    for idx in range(len(toks)):
        assert res.token_weights[idx] == pytest.approx(expected_w, rel=1e-5), f"idx={idx} tok={toks[idx]}"


def test_shifted_measure_weights_prefix_fail_zeroes_trailer() -> None:
    toks = [
        "<schema:full>",
        "quarter",
        "C",
        "4",
        "bar",
        "</text_span>",
        "<sys>",
        "<eos>",
    ]
    lps = [
        math.log(0.98),
        math.log(0.95),
        math.log(0.95),
        math.log(0.95),
        math.log(0.50),  # bar prob < 0.85 -> prefix_integrity_ok = False
        -4.0,
        math.log(0.98),
        math.log(0.99),
    ]
    res = mplm.compute_shifted_measure_weights(toks, lps)
    assert res.prefix_integrity_ok is False
    assert all(w == 0.0 for w in res.token_weights)


def test_shifted_measure_weights_multi_system_trailer_inheritance() -> None:
    toks = [
        "<schema:full>",
        "quarter", "C", "4", "bar",
        "<sys_lyr>", "@0", "v=1", "</text_span>", "<sys>",
        "quarter", "D", "4", "bar",
        "<eos>",
    ]
    lps = [
        math.log(0.99),
        math.log(0.96), math.log(0.96), math.log(0.96), math.log(0.99),
        -4.0, -4.0, -4.0, -4.0, math.log(0.99),
        math.log(0.84), math.log(0.84), math.log(0.84), math.log(0.99),
        math.log(0.99),
    ]
    res = mplm.compute_shifted_measure_weights(toks, lps)
    w0 = ((0.96 - mplm.DEFAULT_P0) / (1.0 - mplm.DEFAULT_P0)) ** mplm.DEFAULT_GAMMA
    w1 = ((0.84 - mplm.DEFAULT_P0) / (1.0 - mplm.DEFAULT_P0)) ** mplm.DEFAULT_GAMMA

    assert res.prefix_integrity_ok is True
    # System 0 trailer ('<sys_lyr> ... <sys>') inherits w0
    assert res.token_weights[5] == pytest.approx(w0, rel=1e-5)
    assert res.token_weights[9] == pytest.approx(w0, rel=1e-5)
    # System 1 '<eos>' trailer inherits w1
    assert res.token_weights[-1] == pytest.approx(w1, rel=1e-5)


def test_mtp_soft_weighted_ce_and_page_valid_gating() -> None:
    torch.manual_seed(7)
    per_tok_mtp_ce = torch.tensor([[1.0, 2.0, 1.5, 0.0]], dtype=torch.float32)
    valid_mask = torch.tensor([[True, True, True, False]])
    w_one = torch.ones_like(per_tok_mtp_ce)
    w_tenth = torch.full_like(per_tok_mtp_ce, 0.1)

    loss_one = mplm.mtp_soft_weighted_ce(per_tok_mtp_ce, w_one, valid_mask)
    loss_tenth = mplm.mtp_soft_weighted_ce(per_tok_mtp_ce, w_tenth, valid_mask)
    assert loss_tenth.item() == pytest.approx(0.1 * loss_one.item(), rel=1e-6)

    batch_weights = torch.tensor(
        [
            [0.85, 0.85, 0.85, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    page_valid = mplm.page_valid_mask_from_token_weights(batch_weights)
    assert page_valid.dtype == torch.bool
    assert page_valid.tolist() == [True, False]
