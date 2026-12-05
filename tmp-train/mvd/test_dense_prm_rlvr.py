#!/usr/bin/env python3
"""CPU unit tests for EXP-L6-DensePRM (bar/system-level span process rewards) in train_grpo_rlvr.py."""
from __future__ import annotations

from collections import Counter
import math
import os
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

import train_grpo_rlvr as tgr
import train_uni_v2


def test_dp_note_f1_per_bar_localizes_corrupted_and_inserted_bars():
    b0 = Counter({(0, 0, "step-C", "oct-4", "", "dur-4"): 2})
    b1 = Counter({(0, 0, "step-D", "oct-4", "", "dur-4"): 2})
    b2 = Counter({(0, 0, "step-E", "oct-4", "", "dur-4"): 2})
    bad = Counter({(0, 0, "step-G", "oct-5", "", "dur-8"): 2})

    # Corrupted middle bar: bar 0 and bar 2 stay 1.0, bar 1 gets 0.0
    f1s = tgr.compute_dp_note_f1_per_bar([b0, bad, b2], [b0, b1, b2])
    assert len(f1s) == 3
    assert math.isclose(f1s[0], 1.0, abs_tol=1e-6)
    assert math.isclose(f1s[1], 0.0, abs_tol=1e-6)
    assert math.isclose(f1s[2], 1.0, abs_tol=1e-6)

    # Inserted hallucinated bar between b0 and b1: [b0, bad, b1, b2] vs [b0, b1, b2]
    f1s_ins = tgr.compute_dp_note_f1_per_bar([b0, bad, b1, b2], [b0, b1, b2])
    assert len(f1s_ins) == 4
    assert math.isclose(f1s_ins[0], 1.0, abs_tol=1e-6)
    assert math.isclose(f1s_ins[1], 0.0, abs_tol=1e-6)
    assert math.isclose(f1s_ins[2], 1.0, abs_tol=1e-6)
    assert math.isclose(f1s_ins[3], 1.0, abs_tol=1e-6)


def test_dense_prm_token_rewards_localize_bar_header_and_eos():
    ref = (
        "clef-G-2 key+0 time-4-4 "
        "whole C 4 bar "
        "half D 4 half E 4 bar"
    ).split()
    # Bar 0 matches ref exactly (C4 whole note, valid 4/4 meter); Bar 1 has wrong pitch + broken 4/4 meter!
    pred = (
        "clef-G-2 key+0 time-4-4 "
        "whole C 4 bar "
        "eighth G 5 bar"
    ).split()
    r_tok = tgr.compute_dense_prm_token_rewards(
        pred, ref, seq_len=len(pred), terminated_eos=True, is_neg_control=False, is_unlabeled=False
    )
    assert r_tok.shape == (len(pred),)
    # Header tokens [0, 3) match ref header -> 1.0
    assert torch.allclose(r_tok[0:3], torch.ones(3), atol=1e-6)
    # Good bar [3, 7) (F1=1.0, meter=1.0) strictly beats bad bar [7, 11) (F1=0.0, meter=0.0) by ~0.64!
    bar0_mean = float(r_tok[3:7].mean().item())
    bar1_mean = float(r_tok[7:11].mean().item())
    assert bar0_mean > bar1_mean + 0.55

    # Premature truncation (terminated_eos=False) penalizes terminal token to 0.0
    r_trunc = tgr.compute_dense_prm_token_rewards(
        pred, ref, seq_len=len(pred), terminated_eos=False, is_neg_control=False, is_unlabeled=False
    )
    assert float(r_trunc[-1].item()) == 0.0

    # Strict NC bypass: returns all zeros
    r_nc = tgr.compute_dense_prm_token_rewards(
        pred, "", seq_len=len(pred), terminated_eos=True, is_neg_control=True
    )
    assert torch.all(r_nc == 0.0)


def test_dense_prm_unlabeled_structural_rewards():
    good_unlab = "clef-G-2 key+0 time-4-4 whole C 4 bar half D 4 half E 4 bar".split()
    bad_unlab = "clef-G-2 key+0 time-4-4 eighth C 4 bar eighth D 4 bar".split()
    r_good = tgr.compute_dense_prm_token_rewards(
        good_unlab, None, seq_len=len(good_unlab), terminated_eos=True, is_unlabeled=True, expected_sys_count=1.0
    )
    r_bad = tgr.compute_dense_prm_token_rewards(
        bad_unlab, None, seq_len=len(bad_unlab), terminated_eos=True, is_unlabeled=True, expected_sys_count=1.0
    )
    assert float(r_good[3:].mean().item()) > float(r_bad[3:].mean().item()) + 0.45


def test_grpo_step_dense_prm_nc_bypass_and_dapo_composition():
    torch.manual_seed(11)
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    ref_model = tgr.make_frozen_reference(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    imgs = torch.randn(1, 3, 64, 64)

    # 1. Non-NC + DensePRM + DAPO ppo_epochs=2 composition
    dapo_prm_cfg = tgr.GRPOTrainerConfig(
        group_size=2, max_len=10, temperature=0.85, temp_spread=0.20,
        ppo_epochs=2, clip_low=0.20, clip_high=0.28, loss_norm="token",
        kl_beta=0.05, zero_var_skip=False, use_grammar=False,
        dense_prm=True, dense_prm_alpha=0.35,
    )
    opt.zero_grad(set_to_none=True)
    loss0, stats0 = tgr.grpo_rlvr_step(
        model, ref_model, imgs,
        ["clef-G2 k0 t4/4 whole C 4 bar half D 4 half E 4 bar"],
        cfg=dapo_prm_cfg, is_bekern_full=False, return_cache=True,
    )
    assert stats0["dense_prm_active_rows"] == 1
    assert stats0["eff_advantages"].ndim == 3
    assert stats0["_ppo_cache"]["advantages"].ndim == 3
    assert torch.isfinite(loss0)
    loss0.backward()
    opt.step()

    # Compose with epoch 1 PPO update using cached 3D token advantages
    opt.zero_grad(set_to_none=True)
    loss1, _ = tgr.compute_ppo_epoch_loss(model, stats0["_ppo_cache"], dapo_prm_cfg)
    assert torch.isfinite(loss1)
    loss1.backward()
    opt.step()

    # 2. NC prompt: MUST strictly bypass DensePRM (alpha = 0.0 -> uniform across tokens)
    _, stats_nc = tgr.grpo_rlvr_step(
        model, ref_model, imgs, [""], cfg=dapo_prm_cfg, is_bekern_full=False
    )
    assert stats_nc["dense_prm_active_rows"] == 0
    ea = stats_nc["eff_advantages"]  # (1, G, T)
    ga = stats_nc["advantages"]      # (1, G)
    assert torch.allclose(ea, ga.unsqueeze(-1).expand_as(ea), atol=1e-6)


def test_exp_l6_dense_prm_cli_args_parse_cleanly():
    ap = tgr.build_arg_parser()
    args = ap.parse_args([
        "--preset", "iter15_pro200m", "--bekern-full", "--aniso-patch-merger",
        "--max-mem-tokens", "6144", "--max-len", "1536",
        "--verifier-version", "v23", "--enable-v23-struct-rewards",
        "--dense-prm", "--dense-prm-alpha", "0.35",
        "--grad-accum", "2", "--dr-grpo", "--zero-var-skip", "--hw-curriculum",
        "--photo-aug-prob", "0.50", "--unlabeled-frac", "0.30",
        "--group-size", "4", "--temperature", "0.85", "--top-p", "0.95",
        "--clip-eps", "0.2", "--kl-beta", "0.05", "--lr", "4e-6",
        "--max-steps", "400", "--save-every", "200", "--log-every", "5",
        "--grad-checkpoint", "--bf16",
    ])
    assert args.dense_prm is True
    assert math.isclose(args.dense_prm_alpha, 0.35, abs_tol=1e-6)
