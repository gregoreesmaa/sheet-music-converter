"""Regression tests for Tier-0 P0 Fix Batch (RW-06, RW-09, RW-11, RW-13, RW-20, RW-29)."""

from __future__ import annotations

import sys
from pathlib import Path

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import decode_flags
import pseudo_consensus_filter as pcf
import rlvr_clean_verifier as rcv
import train_grpo_rlvr as tgr
import train_joint_sft_rlvr as tjsr
import train_uni_v2 as tuv2


def test_rw11_bekern_full_tuplets_grace_slash_chord_no_false_overflow():
    """RLVR + DensePRM must track tup-open/grace-slash/<chord> natively via BekernFullGrammarState."""
    toks = (
        "<schema:full> clef-G-2 key+0 time-4-4 "
        "tup-open 3 : 2 quarter C 4 quarter D 4 quarter E 4 tup-close "
        "grace-slash eighth F 4 "
        "half G 4 <chord> half B 4 bar "
        "whole C 5 bar-light-heavy"
    ).split()
    ok1, r1 = rcv._compute_r_meter(toks)
    assert ok1 is True and r1 == 1.0, f"rlvr_clean_verifier failed: ok={ok1}, r_meter={r1}"

    ok2, r2, n_valid, n_checked = tgr._compute_r_meter(toks)
    assert ok2 is True and r2 == 1.0 and n_valid == n_checked == 2

    # DensePRM per-bar meter must also score 1.0 on the tuplet+grace-slash+chord bar!
    prm = tgr._walk_parse_and_meter_per_bar(toks)
    assert len(prm["bars"]) == 2
    assert prm["bars"][0]["r_meter"] == 1.0, f"DensePRM bar 0 failed: {prm['bars'][0]}"
    assert prm["bars"][1]["r_meter"] == 1.0


def test_rw13_expr_preservation_uses_real_bekern_full_l23_tokens():
    """compute_expr_preservation_penalty must detect real <sys_lyr>/<harm>/<dir>/stacc/mordent drops."""
    ref = ["clef-G-2", "quarter", "C", "4", "stacc", "<sys_lyr>", "a", "</text_span>", "<harm>", "C", "</text_span>", "bar"]
    hyp_dropped = ["clef-G-2", "quarter", "C", "4", "bar"]
    assert tgr.count_expr_text_tokens(ref) >= 3
    pen = tgr.compute_expr_preservation_penalty(hyp_dropped, ref)
    assert pen < -0.5, f"Expected strong penalty for dropping L2/L3 tokens, got {pen}"
    assert tgr.compute_expr_preservation_penalty(ref, ref) == 0.0
    assert tgr.compute_expr_preservation_penalty(hyp_dropped, ref, is_neg_control=True) == 0.0


def test_rw06_suppress_early_eos_float_rounding():
    """scp=4.94 (5-sys) and scp=1.89 (2-sys) must suppress premature <eos>, while NC (<0.5) never does."""
    cfg = decode_flags.DecodeGuardConfig(suppress_early_eos=True, eos_min_sys_gap=2)

    # 1. debussy-vetement: scp=4.94 -> round=5, emitted=4 (n_sys_sep=3) -> MUST suppress!
    st5 = decode_flags.DecodeGuardState(
        cfg=cfg, expected_sys_count=4.94, expected_from_sys_count_pred=True
    )
    st5.n_tokens = 200
    st5.n_sys_sep = 3
    assert st5.emitted_systems == 4
    assert st5.should_suppress_eos() is True
    st5.n_sys_sep = 4
    assert st5.should_suppress_eos() is False

    # 2. beethoven-op135: scp=1.89 -> round=2, emitted=1 (n_sys_sep=0) -> MUST suppress!
    st2 = decode_flags.DecodeGuardState(
        cfg=cfg, expected_sys_count=1.89, expected_from_sys_count_pred=True
    )
    st2.n_tokens = 120
    st2.n_sys_sep = 0
    assert st2.emitted_systems == 1
    assert st2.should_suppress_eos() is True
    st2.n_sys_sep = 1
    assert st2.should_suppress_eos() is False

    # 3. Negative control: scp=0.3 (<0.5) -> NEVER suppress!
    st_nc = decode_flags.DecodeGuardState(
        cfg=cfg, expected_sys_count=0.3, expected_from_sys_count_pred=True
    )
    st_nc.n_tokens = 10
    st_nc.n_sys_sep = 0
    assert st_nc.should_suppress_eos() is False


def test_rw09_rw29_state_token_prefixes_and_joint_config():
    for tok in ("tup-open", "tup-close", "grace", "grace-slash", "<transpose>", "a0"):
        assert tok.startswith(tuv2._STATE_TOKEN_PREFIXES), f"{tok} missing from _STATE_TOKEN_PREFIXES"
    cfg = tjsr.JointSftRlvrConfig()
    assert cfg.state_token_loss_weight == 2.5


def test_rw20_pseudo_consensus_defaults_layer_mask_14():
    cfg = pcf.ConsensusConfig()
    row_unverified = pcf.build_variance_v4_row(
        {"image": "x.png", "width": 1000, "height": 1400},
        ["a.bekern"],
        n_staves=2,
        cfg=cfg,
        metrics={},
    )
    assert row_unverified["layer_mask"] == 14
    row_verified = pcf.build_variance_v4_row(
        {"image": "x.png", "width": 1000, "height": 1400, "layer3_verified": True},
        ["a.bekern"],
        n_staves=2,
        cfg=cfg,
        metrics={},
    )
    assert row_verified["layer_mask"] == 15
