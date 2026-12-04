"""CPU unit tests for EXP-L3 Verifier-v23 structural & staff-consistency Dr. GRPO rewards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import decode_flags as DF  # noqa: E402
import train_grpo_rlvr as T  # noqa: E402


_CLEAN_4STAFF_FULL = (
    "<schema:full> "
    "<part> <staff-def> clef-G-2 key+0 time-4-4 "
    "<part> <staff-def> clef-G-2 key+0 time-4-4 "
    "<part> <staff-def> clef-C-3 key+0 time-4-4 "
    "<part> <staff-def> clef-F-4 key+0 time-4-4 "
    "voice-1 whole C 5 <staff> voice-1 whole G 4 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar"
)


def test_v23_clean_full_4staff_gets_zero_v23_penalties() -> None:
    pen = T.compute_v23_structural_penalties(_CLEAN_4STAFF_FULL.split(), ref_clean=_CLEAN_4STAFF_FULL.split())
    assert pen["schema_staff_def_penalty"] == 0.0
    assert pen["header_body_staff_penalty"] == 0.0
    assert pen["voice_overflow_collapse_penalty"] == 0.0
    assert pen["total_v23_penalty"] == 0.0
    assert pen["n_header_staff_defs"] == 4
    assert pen["modal_body_staves"] == 4


def test_v23_strict_staff_def_and_legacy_schema_penalty_0_50() -> None:
    # (a) Non-empty <schema:full> omitting <staff-def> -> -0.50
    flat_full = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar"
    r_off = T.compute_omr_sequence_reward(flat_full, flat_full, enable_v23_struct_rewards=False)
    r_on = T.compute_omr_sequence_reward(flat_full, flat_full, enable_v23_struct_rewards=True)
    assert r_on["schema_staff_def_penalty"] == 1.0
    assert r_on["header_body_staff_penalty"] == 0.0
    assert r_on["reward"] == pytest.approx(r_off["reward"] - 0.50, abs=1e-6)

    # (b) Legacy <schema:v2a> double-schema token -> -0.50
    double_schema = "<schema:full> <schema:v2a> <part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar"
    pen = T.compute_v23_structural_penalties(double_schema.split())
    assert pen["schema_staff_def_penalty"] == 1.0
    assert pen["total_v23_penalty"] == pytest.approx(0.50)


def test_v23_header_vs_body_staff_count_mismatch_penalty_0_40() -> None:
    # 3 <staff-def> in header, 4 staves in body -> -0.40
    hdr3_body4 = (
        "<schema:full> "
        "<part> <staff-def> clef-G-2 key+0 time-4-4 "
        "<part> <staff-def> clef-C-3 key+0 time-4-4 "
        "<part> <staff-def> clef-F-4 key+0 time-4-4 "
        "voice-1 whole C 5 <staff> voice-1 whole G 4 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar"
    )
    pen = T.compute_v23_structural_penalties(hdr3_body4.split())
    assert pen["schema_staff_def_penalty"] == 0.0
    assert pen["header_body_staff_penalty"] == 1.0
    assert pen["n_header_staff_defs"] == 3
    assert pen["modal_body_staves"] == 4
    assert pen["total_v23_penalty"] == pytest.approx(0.40)

    # Multi-staff header (2 <staff-def>) with zero <staff> delimiters in body -> -0.40
    hdr2_nostaff = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 "
        "voice-1 whole C 5 voice-2 whole C 3 bar"
    )
    pen2 = T.compute_v23_structural_penalties(hdr2_nostaff.split())
    assert pen2["header_body_staff_penalty"] == 1.0
    assert pen2["total_v23_penalty"] == pytest.approx(0.40)


def test_v23_voice_overflow_collapse_penalty_0_15_on_multistaff_page() -> None:
    # Collapsed 2-staff header with voice-3/voice-4 overflow on a 4-staff page -> -0.15
    collapsed = (
        "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 "
        "voice-1 whole C 5 voice-3 whole E 4 <staff> voice-1 whole C 3 voice-4 whole G 2 bar"
    )
    pen = T.compute_v23_structural_penalties(collapsed.split(), ref_clean=_CLEAN_4STAFF_FULL.split())
    assert pen["schema_staff_def_penalty"] == 0.0
    assert pen["header_body_staff_penalty"] == 0.0
    assert pen["voice_overflow_collapse_penalty"] == 1.0
    assert pen["total_v23_penalty"] == pytest.approx(0.15)

    # Same rollout on a true 2-staff page (expected_staves=2) must NOT trigger collapse penalty
    pen_2s = T.compute_v23_structural_penalties(collapsed.split(), expected_staves=2)
    assert pen_2s["voice_overflow_collapse_penalty"] == 0.0


def test_v23_neg_control_abstention_reward_and_step0_eos_compatibility() -> None:
    # Step-0 <eos> is never suppressed by decode_flags even with high sys_count_pred
    gcfg = DF.DecodeGuardConfig(suppress_early_eos=True)
    gst = DF.DecodeGuardState(gcfg, expected_sys_count=12.0, expected_from_sys_count_pred=True)
    assert gst.should_suppress_eos() is False

    # Clean abstention on neg_control -> full +1.0
    r_abstain = T.compute_omr_sequence_reward(
        [], [], is_neg_control=True, terminated_eos=True, enable_v23_struct_rewards=True
    )
    assert r_abstain["reward"] == 1.0
    assert r_abstain["nc_fp_penalty"] == 0.0

    # Even a 1-token hallucination on neg_control -> full -1.0 under v23
    r_halluc = T.compute_omr_sequence_reward(
        ["clef-G-2"], [], is_neg_control=True, terminated_eos=True, enable_v23_struct_rewards=True
    )
    assert r_halluc["reward"] == -1.0
    assert r_halluc["nc_fp_penalty"] == 1.0


def test_v23_unlabeled_and_cli_default_on() -> None:
    # CLI --enable-v23-struct-rewards defaults to True, can be disabled via --no-enable-v23-struct-rewards
    ap = T.build_arg_parser()
    args_def = ap.parse_args([])
    assert args_def.enable_v23_struct_rewards is True
    args_off = ap.parse_args(["--no-enable-v23-struct-rewards"])
    assert args_off.enable_v23_struct_rewards is False

    # Unlabeled reward applies v23 penalties when enabled
    flat_full = "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar"
    u_off = T.compute_unlabeled_omr_sequence_reward(flat_full, enable_v23_struct_rewards=False)
    u_on = T.compute_unlabeled_omr_sequence_reward(flat_full, enable_v23_struct_rewards=True)
    assert u_on["schema_staff_def_penalty"] == 1.0
    assert u_on["reward"] < u_off["reward"]
