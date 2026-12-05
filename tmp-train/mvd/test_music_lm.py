"""CPU unit tests for EXP-RM-01 SymbolicMusicLM, pure-musical filter, bidirectional NLL, and RLVR/BoN-4 hooks."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

MVD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MVD_DIR.parent.parent
INF04_DIR = REPO_ROOT / "experiments" / "2026-12-05T10-15-exp-inf04-selective-bon4-verifier"
for p in (MVD_DIR, INF04_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bekern_full as bf
import music_lm as mlm
import run_exp_inf04 as inf04
import train_grpo_rlvr as rlvr


def test_pure_musical_filter_strips_text_engraving_and_expressives() -> None:
    raw = (
        "<schema:full> <part> <part_name> Soprano Solo </text_span> "
        "<staff-def> clef-G-2 key-2 time-4-4 "
        "<dir> Allegro molto </text_span> "
        "voice-1 dyn-f slur-start quarter C 4 stem-up beam-start stacc "
        "quarter D 4 stem-down beam-end fermata bar <sys> "
        "voice-1 half E 4 half F 4 bar-double"
    ).split()
    ids = mlm.filter_pure_musical_ids(raw)
    toks = [bf.FULL_ID_TO_TOKEN[i] for i in ids]
    # Must be strictly inside 0..470
    assert all(0 <= i <= 470 for i in ids)
    # Kept musical tokens
    for must_keep in ("<part>", "<staff-def>", "clef-G-2", "key-2", "time-4-4", "voice-1", "quarter", "C", "4", "D", "bar", "half", "E", "F", "bar-double"):
        assert must_keep in toks, f"Missing pure-musical token {must_keep}"
    # Stripped tokens
    for must_strip in ("<schema:full>", "<part_name>", "Soprano", "Solo", "</text_span>", "<dir>", "Allegro", "dyn-f", "slur-start", "stem-up", "beam-start", "stacc", "stem-down", "beam-end", "fermata", "<sys>"):
        assert must_strip not in toks, f"Failed to strip {must_strip}"


def test_default_model_param_count_and_tied_head() -> None:
    cfg = mlm.MusicLMConfig()
    model = mlm.SymbolicMusicLM(cfg)
    n_params = model.num_parameters()
    # ~14.3M params (allow 13M..16M)
    assert 13_000_000 <= n_params <= 16_000_000, f"Unexpected param count: {n_params:,}"
    assert model.lm_head.weight is model.tok_emb.weight


def test_bidirectional_nll_alignment_and_rest_bar_cap() -> None:
    small_cfg = mlm.MusicLMConfig(n_layers=2, d_model=64, n_heads=4, d_ff=128, max_len=128, dropout=0.0)
    model = mlm.SymbolicMusicLM(small_cfg)
    seq1 = mlm.filter_pure_musical_ids(
        "<part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar voice-1 whole G 4 bar".split()
    )
    seq2 = mlm.filter_pure_musical_ids(
        "<part> <staff-def> clef-F-4 key-1 time-3-4 voice-1 half C 3 quarter D 3 bar".split()
    )
    res = mlm.score_bidirectional_nll(model, [seq1, seq2], device=torch.device("cpu"), use_bf16=False)
    assert len(res) == 2
    assert len(res[0]["token_nlls"]) == len(seq1)
    assert len(res[1]["token_nlls"]) == len(seq2)
    assert res[0]["s_p95"] > 0.0
    assert len(res[0]["measure_nlls"]) >= 2

    # Consecutive rest bars are capped at max_consec_rest_bars=2
    rest_seq = mlm.filter_pure_musical_ids(
        "clef-G-2 bar-rest bar bar-rest bar bar-rest bar bar-rest bar bar-rest bar quarter C 4 bar".split()
    )
    meas_nlls, _, _ = mlm.aggregate_per_measure_nll(rest_seq, [1.0] * len(rest_seq), max_consec_rest_bars=2)
    # 1 header/first bar + at most 2 rest bars + 1 note bar = 3 or 4 (definitely < 6!)
    assert len(meas_nlls) <= 4


def test_one_sided_penalty_bounds_and_nc_bypass() -> None:
    # Never gives a positive bonus even when s_p95 << tau_floor
    assert mlm.compute_music_lm_penalty(0.5, tau_floor=4.5) == 0.0
    assert mlm.compute_music_lm_penalty(4.5, tau_floor=4.5) == 0.0
    # Linearly ramps from 0.0 to -1.0 over [tau, tau + 2.0]
    assert math.isclose(mlm.compute_music_lm_penalty(5.5, tau_floor=4.5), -0.5)
    assert math.isclose(mlm.compute_music_lm_penalty(9.0, tau_floor=4.5), -1.0)
    # Anchor raises tau when anchor + 0.35 > tau_floor
    assert mlm.compute_music_lm_penalty(5.1, anchor_nll=5.0, tau_floor=4.5) == 0.0
    assert mlm.compute_music_lm_penalty(6.35, anchor_nll=5.0, tau_floor=4.5) == -0.5
    # Strict NC & structural-gate bypass
    assert mlm.compute_music_lm_penalty(10.0, tau_floor=4.5, is_neg_control=True) == 0.0
    assert mlm.compute_music_lm_penalty(10.0, tau_floor=4.5, struct_gate_ok=False) == 0.0
    # Per-measure DensePRM penalties
    pm = mlm.compute_music_lm_per_measure_penalties([2.0, 5.5, 8.0], tau_floor=4.5)
    assert pm == [0.0, -0.5, -1.0]
    assert mlm.compute_music_lm_per_measure_penalties([8.0, 9.0], tau_floor=4.5, is_neg_control=True) == [0.0, 0.0]


def test_rlvr_and_bon4_opt_in_hooks() -> None:
    # 1. RLVR CLI & config defaults are strictly OFF
    cfg = rlvr.GRPOTrainerConfig()
    assert cfg.music_lm_ckpt is None
    assert cfg.music_lm_weight == 0.0
    assert cfg.music_lm_prm_weight == 0.0
    args = rlvr.build_arg_parser().parse_args(["--music-lm-weight", "0.2", "--music-lm-tau-floor", "4.2"])
    assert math.isclose(args.music_lm_weight, 0.2)
    assert math.isclose(args.music_lm_tau_floor, 4.2)

    # 2. RLVR adjustment respects NC bypass and one-sided penalty
    small_model = mlm.SymbolicMusicLM(mlm.MusicLMConfig(n_layers=1, d_model=32, n_heads=2, d_ff=64, max_len=64, dropout=0.0))
    toks = "<part> <staff-def> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 quarter D 4 bar".split()
    base_res = {"reward": 0.80, "r_meter": 1.0}
    nc_out = rlvr.apply_music_lm_reward_adjustment(
        base_res, toks, music_lm_model=small_model, weight=0.5, tau_floor=0.1, is_neg_control=True
    )
    assert nc_out["reward"] == 0.80 and nc_out["music_lm_penalty"] == 0.0
    mus_out = rlvr.apply_music_lm_reward_adjustment(
        base_res, toks, music_lm_model=small_model, weight=0.5, tau_floor=0.1, is_neg_control=False
    )
    assert mus_out["music_lm_penalty"] <= 0.0
    assert mus_out["reward"] <= 0.80

    # 3. BoN-4 score_candidate hook (default OFF, opt-in one-sided penalty on anomalous candidate vs clean pass1)
    inf_cfg = inf04.load_config(inf04.DEFAULT_CONFIG_PATH)
    p1 = inf04.CandidateEval(
        name="pass1", toks=toks, hyp_toks=toks, hit_eos=True, mean_logprob=-0.1,
        emitted_sys=1, sys_count_pred=1.0, parse_ok=True, rust_compile_ok=True,
        n_notes=2, r_meter=1.0, n_interior_bars=1, repeat_ratio=0.0,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=0, is_empty_abstention=False, used_dewarp=True,
        music_lm_s_p95=3.0,
    )
    c1 = inf04.CandidateEval(
        name="bon_1", toks=toks, hyp_toks=toks, hit_eos=True, mean_logprob=-0.1,
        emitted_sys=1, sys_count_pred=1.0, parse_ok=True, rust_compile_ok=True,
        n_notes=2, r_meter=1.0, n_interior_bars=1, repeat_ratio=0.0,
        consec_rest_bars=0, rest_bar_frac=0.0, loop_detected=False,
        decode_warnings_total=0, is_empty_abstention=False, used_dewarp=True,
        music_lm_s_p95=6.5,
    )
    s_off = inf04.score_candidate(c1, p1, inf_cfg)
    inf_cfg_on = dict(inf_cfg)
    inf_cfg_on["music_lm"] = {"weight": 0.4, "tau_floor": 4.5}
    s_on = inf04.score_candidate(c1, p1, inf_cfg_on)
    assert s_on < s_off
    assert c1.music_lm_penalty < 0.0
