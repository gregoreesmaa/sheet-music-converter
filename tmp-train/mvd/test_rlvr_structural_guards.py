#!/usr/bin/env python3
"""Focused CPU unit tests for the 3 era/style-invariant structural guards in rlvr_clean_verifier."""
from __future__ import annotations

from pathlib import Path
import sys

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import rlvr_clean_verifier as rcv  # noqa: E402


_HDR2 = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4 <part> <staff-def> clef-F-4 key-0 time-4-4"
_HDR4 = (
    "<schema:full> "
    "<part> <staff-def> clef-G-2 key-0 time-4-4 "
    "<part> <staff-def> clef-G-2 key-0 time-4-4 "
    "<part> <staff-def> clef-C-3 key-0 time-4-4 "
    "<part> <staff-def> clef-F-4 key-0 time-4-4"
)


def test_guard1_within_system_staff_invariance_allows_ossia_and_catches_drops():
    # 1. Orchestral ossia / hidden staves ACROSS different systems (4 staves in sys1, 2 in sys2, hdr=4) -> PASS
    ossia_ok = (
        f"{_HDR4} "
        "voice-1 whole C 5 <staff> voice-1 whole G 4 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar "
        "voice-1 whole D 5 <staff> voice-1 whole A 4 <staff> voice-1 whole F 4 <staff> voice-1 whole D 3 bar "
        "<sys> "
        "voice-1 whole E 5 <staff> voice-1 whole C 3 bar "
        "voice-1 whole F 5 <staff> voice-1 whole D 3 bar-light-heavy"
    ).split()
    inv_ok = rcv.check_structural_invariants(ossia_ok)
    assert inv_ok["within_sys_staff_ok"] == 1.0
    assert inv_ok["within_sys_bad_bars"] == 0

    # 2. Single-bar staff drop WITHIN a system (2, 2, 1, 2) -> FAIL
    dropped_bar = (
        f"{_HDR2} "
        "voice-1 whole C 4 <staff> voice-1 whole C 3 bar "
        "voice-1 whole D 4 <staff> voice-1 whole D 3 bar "
        "voice-1 whole E 4 bar "
        "voice-1 whole F 4 <staff> voice-1 whole F 3 bar-light-heavy"
    ).split()
    inv_drop = rcv.check_structural_invariants(dropped_bar)
    assert inv_drop["within_sys_staff_ok"] < 1.0
    assert inv_drop["within_sys_bad_bars"] == 1

    # 3. Exceeding header staff count (3 staves inside a 2-staff header) -> FAIL
    overflow = (
        f"{_HDR2} "
        "voice-1 whole C 4 <staff> voice-1 whole C 3 <staff> voice-1 whole G 2 bar "
        "voice-1 whole D 4 <staff> voice-1 whole D 3 <staff> voice-1 whole A 2 bar-light-heavy"
    ).split()
    inv_ov = rcv.check_structural_invariants(overflow)
    assert inv_ov["within_sys_staff_ok"] == 0.0
    assert inv_ov["within_sys_bad_bars"] == 2


def test_guard2_tie_pitch_identity_and_closure():
    # 1. Valid tie across barline and across <sys> in same (staff, voice) -> PASS
    good_tie = (
        f"{_HDR2} "
        "voice-1 half C 4 half D 4 tie-start <staff> voice-1 whole C 3 bar "
        "<sys> "
        "voice-1 half D 4 tie-stop half E 4 <staff> voice-1 whole G 3 bar-light-heavy"
    ).split()
    inv_ok = rcv.check_structural_invariants(good_tie)
    assert inv_ok["tie_consistency_ok"] == 1.0
    assert inv_ok["tie_violations"] == 0

    # 2. Mismatched tie pitch (D 4 tie-start -> E 4 tie-stop) -> FAIL
    bad_pitch = (
        f"{_HDR2} "
        "voice-1 half C 4 half D 4 tie-start <staff> voice-1 whole C 3 bar "
        "voice-1 half E 4 tie-stop half F 4 <staff> voice-1 whole G 3 bar-light-heavy"
    ).split()
    inv_bp = rcv.check_structural_invariants(bad_pitch)
    assert inv_bp["tie_consistency_ok"] < 1.0
    assert inv_bp["tie_violations"] >= 1

    # 3. Unclosed tie-start at end of page -> FAIL
    unclosed = (
        f"{_HDR2} "
        "voice-1 half C 4 half D 4 tie-start <staff> voice-1 whole C 3 bar-light-heavy"
    ).split()
    inv_uc = rcv.check_structural_invariants(unclosed)
    assert inv_uc["tie_consistency_ok"] == 0.0
    assert inv_uc["tie_violations"] == 1

    # 4. Stray tie-stop with no open tie -> FAIL
    stray = (
        f"{_HDR2} "
        "voice-1 half C 4 tie-stop half D 4 <staff> voice-1 whole C 3 bar-light-heavy"
    ).split()
    inv_st = rcv.check_structural_invariants(stray)
    assert inv_st["tie_consistency_ok"] == 0.0
    assert inv_st["tie_violations"] == 1


def test_guard3_chord_no_duplicate_pitch_allows_20c_clusters_and_cross_voice_unisons():
    # 1. Dense 20c cluster (C4 + C#4 + D4 + D#4) + cross-voice unison (voice-1 C4 & voice-2 C4) -> PASS
    cluster_and_unison = (
        f"{_HDR2} "
        "voice-1 half C 4 <chord> C 4 a1 <chord> D 4 <chord> D 4 a1 half E 4 "
        "voice-2 half C 4 half G 4 "
        "<staff> voice-1 whole C 3 bar-light-heavy"
    ).split()
    inv_ok = rcv.check_structural_invariants(cluster_and_unison)
    assert inv_ok["chord_no_dup_pitch_ok"] == 1.0
    assert inv_ok["dup_pitch_chords"] == 0
    assert inv_ok["total_chords"] == 1

    # 2. Autoregressive chord stutter (C 4 <chord> C 4 in same voice) -> FAIL
    stutter = (
        f"{_HDR2} "
        "voice-1 half C 4 <chord> C 4 <chord> E 4 half G 4 "
        "<staff> voice-1 whole C 3 bar-light-heavy"
    ).split()
    inv_dup = rcv.check_structural_invariants(stutter)
    assert inv_dup["chord_no_dup_pitch_ok"] == 0.0
    assert inv_dup["dup_pitch_chords"] == 1


def test_clean_rlvr_reward_integration_and_nc_zero_penalty():
    clean_ref = (
        f"{_HDR2} "
        "voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 <staff> voice-1 whole C 3 bar "
        "voice-1 half G 4 half E 4 <staff> voice-1 whole G 3 bar-light-heavy"
    )
    bad_pred = (
        f"{_HDR2} "
        "voice-1 quarter C 4 <chord> C 4 quarter D 4 quarter E 4 quarter F 4 tie-start <staff> voice-1 whole C 3 bar "
        "voice-1 half G 4 half E 4 bar-light-heavy"
    )
    # 1. Opt-in extra_struct_weight=0.25 reduces g_struct & reward on structural violations (zero overhead when 0.0)
    r_base = rcv.compute_clean_rlvr_reward(bad_pred, clean_ref, extra_struct_weight=0.0)
    r_pen = rcv.compute_clean_rlvr_reward(bad_pred, clean_ref, extra_struct_weight=0.25)
    assert r_base["extra_struct_penalty"] == 0.0
    assert r_pen["extra_struct_penalty"] > 0.0
    assert r_pen["g_struct"] < r_base["g_struct"]
    assert r_pen["g_struct"] >= rcv.G_STRUCT_FLOOR
    assert r_pen["reward"] < r_base["reward"]

    # 2. Strictly 0.0 penalty on neg_control
    r_nc = rcv.compute_clean_rlvr_reward(
        "<schema:full>", "", is_neg_control=True, terminated_eos=True, extra_struct_weight=0.25
    )
    assert r_nc["reward"] == 1.0
    assert r_nc["extra_struct_penalty"] == 0.0
    assert r_nc["within_sys_staff_ok"] == 1.0
    assert r_nc["tie_consistency_ok"] == 1.0
    assert r_nc["chord_no_dup_pitch_ok"] == 1.0


def test_pickup_meter_validation_bar0_midpiece_overflow_and_spam_guard():
    import rlvr_grpo as rg
    import train_grpo_rlvr as tgr

    # 1. Valid bar[0] <pickup> + valid mid-piece repeat <pickup> (2/8 = 25.0% <= 25%) -> r_meter = 1.0!
    hdr = "<schema:full> <part> <staff-def> clef-G-2 key-0 time-4-4"
    mid_pickup = (
        f"{hdr} "
        "<pickup> eighth E 5 bar "
        "whole C 4 bar whole D 4 bar whole E 4 bar "
        "<pickup> eighth B 4 bar-repeat-right "
        "whole F 4 bar whole G 4 bar whole A 4 bar-light-heavy"
    )
    ok_clean, r_meter_clean = rcv._compute_r_meter(rcv._strip_layer3_and_schema(mid_pickup.split()))
    assert ok_clean and r_meter_clean == 1.0, f"Mid-piece <pickup> falsely penalized: ok={ok_clean}, r_meter={r_meter_clean}"

    # Verify DensePRM per-bar walker also gives r_meter=1.0 on bar[0] and mid-piece <pickup>
    pb = tgr._walk_parse_and_meter_per_bar(mid_pickup.split())
    assert pb["bars"][0]["is_pickup"] is True and pb["bars"][0]["r_meter"] == 1.0
    assert pb["bars"][4]["is_pickup"] is True and pb["bars"][4]["r_meter"] == 1.0

    # 2. <pickup> bar with OVERFLOW (5 beats in 4/4) MUST still be rejected!
    overflow_pickup = (
        f"{hdr} "
        "whole C 4 bar whole D 4 bar "
        "<pickup> whole E 4 quarter F 4 bar "
        "whole G 4 bar whole A 4 bar-light-heavy"
    )
    ok_ov, r_meter_ov = rcv._compute_r_meter(rcv._strip_layer3_and_schema(overflow_pickup.split()))
    assert ok_ov and r_meter_ov < 1.0, f"Overflow <pickup> should fail meter: r_meter={r_meter_ov}"
    pb_ov = tgr._walk_parse_and_meter_per_bar(overflow_pickup.split())
    assert pb_ov["bars"][2]["r_meter"] == 0.0

    # 3. Anti-hacking spam guard: > 25% of bars tagged <pickup> (3/5 = 60%) disables exemption!
    spam_pickup = (
        f"{hdr} "
        "<pickup> quarter C 4 bar "
        "<pickup> quarter D 4 bar "
        "<pickup> quarter E 4 bar "
        "whole F 4 bar "
        "whole G 4 bar-light-heavy"
    )
    ok_sp, r_meter_sp = rcv._compute_r_meter(rcv._strip_layer3_and_schema(spam_pickup.split()))
    assert ok_sp and r_meter_sp < 0.5, f"Pickup spam should NOT be exempted: r_meter={r_meter_sp}"
    pb_sp = tgr._walk_parse_and_meter_per_bar(spam_pickup.split())
    assert pb_sp["bars"][1]["r_meter"] == 0.0 and pb_sp["bars"][2]["r_meter"] == 0.0

