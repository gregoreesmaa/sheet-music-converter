"""CPU-only unit tests for EXP-INF-03 Confidence-Gated Structural-MBR Reranker."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
from PIL import Image

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import decode_flags as DF
import eval_uni_northstar_infer as nsi
import struct_mbr


def _make_systems(n_systems: int, prefix: str = "4c") -> List[str]:
    """Build a synthetic multi-system token sequence with ``n_systems`` systems."""
    toks: List[str] = []
    for s in range(n_systems):
        if s > 0:
            toks.append("<sys>")
        toks.extend(["clef-G2", f"{prefix}", "4d", "4e", "bar", "4f", "4g", "bar"])
    return toks


def _make_faded_score_image(w: int = 2400, h: int = 3200) -> Image.Image:
    """Create a synthetic low-contrast faded iron-gall manuscript RGB image."""
    arr = np.full((h, w, 3), 210, dtype=np.uint8)
    # Subtle low-contrast horizontal staff lines + noteheads (intensity 185 vs 210)
    for y in range(200, h - 200, 120):
        arr[y : y + 3, 150 : w - 150] = 185
        arr[y + 8 : y + 18, 250 : w - 250 : 90] = 175
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1. Trigger gating tests
# ---------------------------------------------------------------------------


def test_trigger_skips_clean_high_confidence_page():
    meta = {
        "hit_eos": True,
        "mean_logprob": -0.04,
        "mtp_acc": 0.96,
        "sys_count_pred": 6.0,
        "emitted_sys": 6,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr(meta) is False


def test_trigger_skips_clean_negative_control_abstention():
    meta = {
        "hit_eos": True,
        "mean_logprob": -0.01,
        "mtp_acc": 1.0,
        "sys_count_pred": 0.05,
        "emitted_sys": 0,
        "rest_bar_excess": 0,
        "toks": [],
    }
    assert struct_mbr.should_trigger_struct_mbr(meta) is False


def test_trigger_fires_on_truncation_no_eos():
    meta = {
        "hit_eos": False,
        "mean_logprob": -0.03,
        "mtp_acc": 0.98,
        "sys_count_pred": 4.0,
        "emitted_sys": 4,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr(meta) is True


def test_trigger_fires_on_low_mean_logprob_only_below_threshold():
    base = {
        "hit_eos": True,
        "mtp_acc": 0.95,
        "sys_count_pred": 4.0,
        "emitted_sys": 4,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr({**base, "mean_logprob": -0.10}) is False
    assert struct_mbr.should_trigger_struct_mbr({**base, "mean_logprob": -0.101}) is True


def test_trigger_fires_on_low_mtp_acc_only_below_threshold():
    base = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "sys_count_pred": 4.0,
        "emitted_sys": 4,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr({**base, "mtp_acc": 0.90}) is False
    assert struct_mbr.should_trigger_struct_mbr({**base, "mtp_acc": 0.899}) is True


def test_trigger_fires_on_sys_count_mismatch_and_infers_from_toks():
    # Dropped system 6 (5/6 on la-plus-que-lente photo)
    meta_explicit = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "mtp_acc": 0.95,
        "sys_count_pred": 5.9,
        "emitted_sys": 5,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr(meta_explicit) is True

    # Without explicit emitted_sys, count directly from toks
    meta_from_toks = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "mtp_acc": 0.95,
        "sys_count_pred": 6.0,
        "toks": _make_systems(5),
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr(meta_from_toks) is True

    # Below sys_count_pred < 1.5 gate -> does NOT trigger on sys mismatch
    meta_low_pred = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "mtp_acc": 0.95,
        "sys_count_pred": 1.2,
        "emitted_sys": 0,
        "rest_bar_excess": 0,
    }
    assert struct_mbr.should_trigger_struct_mbr(meta_low_pred) is False


def test_trigger_fires_on_rest_bar_excess_above_two():
    base = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "mtp_acc": 0.95,
        "sys_count_pred": 4.0,
        "emitted_sys": 4,
    }
    assert struct_mbr.should_trigger_struct_mbr({**base, "rest_bar_excess": 2}) is False
    assert struct_mbr.should_trigger_struct_mbr({**base, "rest_bar_excess": 3}) is True


def test_trigger_unreferenced_rest_bar_excess_skips_raw_count_and_uses_consec_run():
    # Scattered full-bar rests (6 total, max consecutive = 2) MUST NOT false-trigger
    # when rest_bar_excess_unreferenced=True (e.g., NorthStar without beKern GT).
    scattered_toks = [
        "clef-G2",
        "bar-rest", "bar", "bar-rest", "bar", "4c", "bar",
        "bar-rest", "bar", "4d", "bar",
        "bar-rest", "bar", "bar-rest", "bar", "4e", "bar",
        "bar-rest", "bar",
    ]
    base = {
        "hit_eos": True,
        "mean_logprob": -0.04,
        "mtp_acc": 0.96,
        "sys_count_pred": 4.0,
        "emitted_sys": 4,
        "rest_bar_excess": 6,
        "toks": scattered_toks,
    }
    assert struct_mbr.max_consecutive_rest_bars(scattered_toks) == 2
    # Via explicit keyword argument
    assert (
        struct_mbr.should_trigger_struct_mbr(base, rest_bar_excess_unreferenced=True)
        is False
    )
    # Via metadata flag
    assert (
        struct_mbr.should_trigger_struct_mbr(
            {**base, "rest_bar_excess_unreferenced": True}
        )
        is False
    )
    # Without toks when unreferenced, raw rest_bar_excess must not false-trigger
    assert (
        struct_mbr.should_trigger_struct_mbr(
            {k: v for k, v in base.items() if k != "toks"},
            rest_bar_excess_unreferenced=True,
        )
        is False
    )

    # 3 consecutive full-bar rests -> still below threshold (4)
    consec_3 = ["clef-G2", "bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar", "4c", "bar"]
    assert struct_mbr.max_consecutive_rest_bars(consec_3) == 3
    assert (
        struct_mbr.should_trigger_struct_mbr(
            {**base, "toks": consec_3}, rest_bar_excess_unreferenced=True
        )
        is False
    )

    # 4 consecutive full-bar rests -> genuine rest-hallucination run -> triggers
    consec_4 = [
        "clef-G2",
        "bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar", "bar-rest", "bar",
    ]
    assert struct_mbr.max_consecutive_rest_bars(consec_4) == 4
    assert (
        struct_mbr.should_trigger_struct_mbr(
            {**base, "toks": consec_4}, rest_bar_excess_unreferenced=True
        )
        is True
    )


def test_trigger_sys_count_continuous_threshold_eliminates_half_rounding_jitter():
    base = {
        "hit_eos": True,
        "mean_logprob": -0.05,
        "mtp_acc": 0.95,
        "emitted_sys": 4,
        "rest_bar_excess": 0,
    }
    # +/-0.5 rounding boundary jitter (4.51 -> round=5, 3.49 -> round=3) must NOT trigger
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 4.51}) is False
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 3.49}) is False
    # Just below 0.85 continuous threshold -> must NOT trigger
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 4.84}) is False
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 3.16}) is False
    # At and above 0.85 continuous threshold -> MUST trigger
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 4.85}) is True
    assert struct_mbr.should_trigger_struct_mbr({**base, "sys_count_pred": 3.15}) is True


# ---------------------------------------------------------------------------
# 2. CLAHE & hi-res view generation tests
# ---------------------------------------------------------------------------


def test_generate_mbr_views_produces_clahe_and_hires_complementary_views():
    faded = _make_faded_score_image(w=2400, h=3200)
    views = struct_mbr.generate_mbr_views(faded, base_max_dim=1536)
    assert len(views) == 2

    v_clahe, v_hires = views[0], views[1]
    assert v_clahe["name"] == "clahe"
    assert v_clahe["max_dim"] == 1536
    assert v_clahe["image"].mode == "RGB"
    assert max(v_clahe["image"].size) <= 1536
    assert v_clahe["image"].size[0] % 16 == 0
    assert v_clahe["image"].size[1] % 16 == 0

    # CLAHE should boost local contrast on a faded low-contrast image
    base_resized = faded.resize(v_clahe["image"].size, Image.Resampling.BICUBIC)
    base_std = float(np.asarray(base_resized, dtype=np.float32).std())
    clahe_std = float(np.asarray(v_clahe["image"], dtype=np.float32).std())
    assert clahe_std > base_std

    expected_hires_dim = min(2048, int(1536 * 1.18))
    assert v_hires["name"] == "hires"
    assert v_hires["max_dim"] == expected_hires_dim
    assert v_hires["image"].mode == "RGB"
    assert max(v_hires["image"].size) > max(v_clahe["image"].size)
    assert max(v_hires["image"].size) <= expected_hires_dim
    assert v_hires["image"].size[0] % 16 == 0
    assert v_hires["image"].size[1] % 16 == 0


def test_generate_mbr_views_caps_hires_at_2048_and_handles_grayscale():
    gray = Image.new("L", (2400, 3000), color=200)
    views = struct_mbr.generate_mbr_views(gray, base_max_dim=1900)
    assert views[0]["image"].mode == "RGB"
    assert views[1]["image"].mode == "RGB"
    assert views[1]["max_dim"] == 2048
    assert max(views[1]["image"].size) <= 2048


# ---------------------------------------------------------------------------
# 3. Structural-MBR candidate selection tests
# ---------------------------------------------------------------------------


def test_select_best_mbr_complete_6sys_beats_dropped_5sys_pass1():
    toks_5 = _make_systems(5)
    toks_6 = _make_systems(6)

    cands = [
        {
            "view": "orig",
            "toks": toks_5,
            "hit_eos": True,
            "sys_count_pred": 6.0,
            "mean_logprob": -0.08,
            "rest_bar_excess": 0,
        },
        {
            "view": "clahe",
            "toks": toks_5,
            "hit_eos": True,
            "sys_count_pred": 6.0,
            "mean_logprob": -0.09,
            "rest_bar_excess": 0,
        },
        {
            "view": "hires",
            "toks": toks_6,
            "hit_eos": True,
            "sys_count_pred": 6.0,
            "mean_logprob": -0.07,
            "rest_bar_excess": 0,
        },
    ]
    winner = struct_mbr.select_best_mbr_candidate(cands)
    assert winner["view"] == "hires"
    assert winner["mbr_index"] == 2
    assert winner["mbr_swapped"] is True
    assert winner["mbr_preserved_abstention"] is False
    assert struct_mbr.count_emitted_systems(winner["toks"]) == 6
    assert winner["mbr_breakdown"]["sys_match_score"] == 0.0
    assert winner["mbr_score"] > winner["mbr_all_scores"][0]


def test_select_best_mbr_eos_and_rbe_and_consensus_scoring():
    good_toks = _make_systems(4)
    outlier_toks = ["clef-F4", "2a", "2b", "bar", "2c", "bar"]

    cands = [
        # Truncated Pass 1 with heavy rest-bar excess
        {
            "view": "orig",
            "toks": good_toks[:12],
            "hit_eos": False,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.14,
            "rest_bar_excess": 6,
        },
        # CLAHE: complete, clean EOS, agrees with hi-res
        {
            "view": "clahe",
            "toks": good_toks,
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.06,
            "rest_bar_excess": 0,
        },
        # Hi-res: slightly worse logprob, agrees with CLAHE
        {
            "view": "hires",
            "toks": good_toks,
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.07,
            "rest_bar_excess": 0,
        },
        # Outlier with same logprob as CLAHE but low pairwise LCS consensus
        {
            "view": "outlier",
            "toks": outlier_toks,
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.06,
            "rest_bar_excess": 0,
        },
    ]
    winner = struct_mbr.select_best_mbr_candidate(cands)
    assert winner["view"] == "clahe"
    assert winner["mbr_swapped"] is True
    assert winner["mbr_breakdown"]["eos_bonus"] == pytest.approx(0.35)
    assert winner["mbr_breakdown"]["rbe_penalty"] == pytest.approx(0.0)
    assert winner["mbr_score"] > winner["mbr_all_scores"][3]


def test_select_best_mbr_preserves_clean_negative_control_abstention():
    # Pass 1 abstained cleanly with high confidence on a blank/text negative control;
    # Views 2 & 3 hallucinated music — abstention MUST be preserved!
    cands = [
        {
            "view": "orig",
            "toks": [],
            "hit_eos": True,
            "sys_count_pred": 0.08,
            "mean_logprob": -0.02,
            "rest_bar_excess": 0,
        },
        {
            "view": "clahe",
            "toks": _make_systems(2),
            "hit_eos": True,
            "sys_count_pred": 0.4,
            "mean_logprob": -0.01,
            "rest_bar_excess": 0,
        },
        {
            "view": "hires",
            "toks": _make_systems(2),
            "hit_eos": True,
            "sys_count_pred": 0.3,
            "mean_logprob": -0.01,
            "rest_bar_excess": 0,
        },
    ]
    winner = struct_mbr.select_best_mbr_candidate(cands)
    assert winner["view"] == "orig"
    assert winner["toks"] == []
    assert winner["mbr_swapped"] is False
    assert winner["mbr_preserved_abstention"] is True


def test_select_best_mbr_rescues_false_empty_on_real_music_page():
    # Pass 1 wrongly emitted empty tokens on a 4-system page (sys_count_pred=4.0 >= 0.5)
    cands = [
        {
            "view": "orig",
            "toks": [],
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.03,
            "rest_bar_excess": 0,
        },
        {
            "view": "clahe",
            "toks": _make_systems(4),
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.06,
            "rest_bar_excess": 0,
        },
        {
            "view": "hires",
            "toks": _make_systems(4),
            "hit_eos": True,
            "sys_count_pred": 4.0,
            "mean_logprob": -0.07,
            "rest_bar_excess": 0,
        },
    ]
    winner = struct_mbr.select_best_mbr_candidate(cands)
    assert winner["view"] == "clahe"
    assert winner["mbr_swapped"] is True
    assert winner["mbr_preserved_abstention"] is False
    assert struct_mbr.count_emitted_systems(winner["toks"]) == 4


def test_select_best_mbr_rejects_empty_candidates():
    with pytest.raises(ValueError):
        struct_mbr.select_best_mbr_candidate([])


# ---------------------------------------------------------------------------
# 4. eval_uni_northstar_infer CLI flag & ns_infer_flags.json integration tests
# ---------------------------------------------------------------------------


def test_eval_uni_northstar_infer_cli_struct_mbr_flag_default_false_and_opt_in():
    base_argv = ["--ckpt", "m.pt", "--manifest", "man.json", "--pred-dir", "out"]
    args_default = nsi.build_args(base_argv)
    assert args_default.struct_mbr is False

    args_enabled = nsi.build_args(base_argv + ["--struct-mbr"])
    assert args_enabled.struct_mbr is True


def test_build_ns_flags_summary_records_mbr_triggered_and_swapped_counts():
    f_clean = DF.decode_flags(hit_eos=True, hyp_toks=["4c", "4d"])
    f_clean.update({"mbr_triggered": False, "mbr_swapped": False})

    f_trig_keep = DF.decode_flags(hit_eos=True, hyp_toks=["4c", "4d"])
    f_trig_keep.update({"mbr_triggered": True, "mbr_swapped": False})

    f_trig_swap = DF.decode_flags(hit_eos=True, hyp_toks=["4c", "4d", "4e"])
    f_trig_swap.update({"mbr_triggered": True, "mbr_swapped": True})

    summ = nsi.build_ns_flags_summary(
        {"p1": f_clean, "p2": f_trig_keep, "p3": f_trig_swap},
        n_pages=3,
        n_ok_rust=3,
        n_ok_empty=0,
        n_ok_py=0,
        n_fail=0,
        max_len=4096,
        mbr_enabled=True,
    )
    assert summ["struct_mbr_enabled"] is True
    assert summ["mbr_triggered_count"] == 2
    assert summ["mbr_swapped_count"] == 1
