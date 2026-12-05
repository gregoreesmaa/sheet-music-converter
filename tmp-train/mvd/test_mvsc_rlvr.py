#!/usr/bin/env python3
"""CPU unit tests for EXP-L6-MVSC (Multi-View Symbolic Self-Consistency + Rust Compile Gate)."""
from __future__ import annotations

import math
import os
import random

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

import train_grpo_rlvr as tgr
import train_uni_v2


_RICH_PAGE_A = (
    "clef-G-2 key+0 time-4-4 "
    "quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
    "quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar "
    "half D 5 half E 5 bar "
    "half F 5 half G 5 bar"
).split()

_RICH_PAGE_A_MINOR_DIFF = (
    "clef-G-2 key+0 time-4-4 "
    "quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar "
    "quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar "
    "half D 5 half E 5 bar "
    "half F 5 half A 5 bar"
).split()

_RICH_PAGE_B_OUTLIER = (
    "clef-F-4 key-2 time-3-4 "
    "eighth A 2 eighth B 2 eighth C 3 eighth D 3 eighth E 3 eighth F 3 bar "
    "eighth G 3 eighth A 3 eighth B 3 eighth C 4 eighth D 4 eighth E 4 bar"
).split()

_TRIVIAL_COLLAPSE = (
    "clef-G-2 key+0 time-4-4 rest whole bar rest whole bar rest whole bar"
).split()


def test_make_multiview_image_batch_tiers_and_shapes():
    imgs = torch.rand(2, 3, 64, 64)
    # Row 0 unlabeled (gets 2 weak + 2 strong views), Row 1 labeled (identical repeats)
    views, tiers = tgr.make_multiview_image_batch(
        imgs, group_size=4, unlabeled_flags=[True, False], strong_rot_deg=1.5, rng=random.Random(42)
    )
    assert views.shape == (8, 3, 64, 64)
    assert tiers == [0, 0, 1, 1]
    # Labeled row views are bit-identical to original
    for g in range(4):
        assert torch.equal(views[4 + g], imgs[1])
    # Unlabeled row weak vs strong views differ from base
    assert not torch.equal(views[0], views[2])
    assert float(views.min().item()) >= 0.0 and float(views.max().item()) <= 1.0


def test_mvsc_rewards_cross_tier_consensus_and_compile_gate():
    # Rollouts 0,1 (weak) and 2 (strong) agree on rich score; rollout 3 (strong) is an outlier
    group = [_RICH_PAGE_A, _RICH_PAGE_A, _RICH_PAGE_A_MINOR_DIFF, _RICH_PAGE_B_OUTLIER]
    tiers = [0, 0, 1, 1]

    # All compile cleanly
    out_all_ok = tgr.compute_mvsc_group_rewards(
        group, tiers, use_compile_gate=True, compile_fn=lambda _: True
    )
    assert out_all_ok["group_collapsed"] is False
    assert out_all_ok["compile_ok_rate"] == 1.0
    assert out_all_ok["floor_pass_rate"] == 1.0
    r = out_all_ok["rewards"]
    # Consensus rollouts (0, 1, 2) strictly beat outlier (3)
    assert min(r[0], r[1], r[2]) > r[3] + 0.40

    # When rollout 0 fails Rust compile gate while 1 & 2 pass, rollout 0 is penalized sharply
    call_idx = {"n": 0}
    def _fail_first(_toks):
        idx = call_idx["n"]
        call_idx["n"] += 1
        return idx != 0

    out_one_bad = tgr.compute_mvsc_group_rewards(
        group, tiers, use_compile_gate=True, compile_fn=_fail_first
    )
    assert math.isclose(out_one_bad["compile_ok_rate"], 0.75, abs_tol=1e-6)
    assert out_one_bad["rewards"][1] > out_one_bad["rewards"][0] * 2.5


def test_mvsc_anti_collapse_floor_and_group_guard():
    tiers = [0, 0, 1, 1]
    # 3 trivial rest-only collapses + 1 rich -> < 2 pass floor -> group collapse guard zeroes all!
    group_collapsed = [_TRIVIAL_COLLAPSE, _TRIVIAL_COLLAPSE, _TRIVIAL_COLLAPSE, _RICH_PAGE_A]
    out_col = tgr.compute_mvsc_group_rewards(
        group_collapsed, tiers, use_compile_gate=False
    )
    assert out_col["group_collapsed"] is True
    assert out_col["rewards"] == [0.0, 0.0, 0.0, 0.0]

    # 2 rich + 2 trivial -> group passes, trivial rollouts get 0.0, rich rollouts get > 0
    group_mixed = [_RICH_PAGE_A, _TRIVIAL_COLLAPSE, _RICH_PAGE_A_MINOR_DIFF, _TRIVIAL_COLLAPSE]
    out_mix = tgr.compute_mvsc_group_rewards(
        group_mixed, tiers, use_compile_gate=False
    )
    assert out_mix["group_collapsed"] is False
    assert out_mix["rewards"][1] == 0.0 and out_mix["rewards"][3] == 0.0
    assert out_mix["rewards"][0] > 0.2 and out_mix["rewards"][2] > 0.2


def test_mvsc_end_to_end_view_matched_logprobs_and_dapo_ppo_compose():
    torch.manual_seed(13)
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    ref_model = tgr.make_frozen_reference(model)
    opt = torch.optim.AdamW(tgr.build_adamw_param_groups(model, 0.01), lr=1e-2)
    imgs = torch.rand(1, 3, 64, 64)

    mvsc_cfg = tgr.GRPOTrainerConfig(
        group_size=4, max_len=8, temperature=0.85,
        ppo_epochs=2, clip_low=0.20, clip_high=0.28, loss_norm="token",
        kl_beta=0.05, zero_var_skip=False, use_grammar=False,
        unlabeled_multiview=True, unlabeled_compile_gate=True,
    )
    opt.zero_grad(set_to_none=True)
    loss0, stats0 = tgr.grpo_rlvr_step(
        model, ref_model, imgs, [None],
        cfg=mvsc_cfg, is_bekern_full=False, is_unlabeled_batch=[True], return_cache=True,
    )
    assert torch.isfinite(loss0)
    assert stats0["_ppo_cache"]["view_images"] is not None
    assert stats0["_ppo_cache"]["view_images"].shape == (4, 3, 64, 64)
    # On epoch 0 before step, view-matched new_lp == old_lp -> mean_ratio == 1.0!
    assert math.isclose(stats0["mean_ratio"], 1.0, abs_tol=1e-4)
    loss0.backward()
    ok0, _ = tgr.safe_optimizer_step(model, opt, 1.0)
    assert ok0

    # Epoch 1 uses exact cached view_images cleanly
    opt.zero_grad(set_to_none=True)
    loss1, _ = tgr.compute_ppo_epoch_loss(model, stats0["_ppo_cache"], mvsc_cfg)
    assert torch.isfinite(loss1)
    loss1.backward()
    ok1, _ = tgr.safe_optimizer_step(model, opt, 1.0)
    assert ok1


def test_exp_l6_mvsc_cli_args_parse_cleanly():
    ap = tgr.build_arg_parser()
    args = ap.parse_args([
        "--preset", "iter15_pro200m", "--bekern-full", "--aniso-patch-merger",
        "--max-mem-tokens", "6144", "--max-len", "1536",
        "--verifier-version", "v23", "--enable-v23-struct-rewards",
        "--grad-accum", "2", "--dr-grpo", "--zero-var-skip", "--hw-curriculum",
        "--photo-aug-prob", "0.50", "--unlabeled-frac", "0.30",
        "--unlabeled-multiview", "--unlabeled-compile-gate",
        "--group-size", "4", "--temperature", "0.85", "--top-p", "0.95",
        "--clip-eps", "0.2", "--kl-beta", "0.05", "--lr", "4e-6",
        "--max-steps", "400", "--save-every", "200", "--save-every-minutes", "5.0", "--log-every", "5",
        "--grad-checkpoint", "--bf16",
    ])
    assert args.unlabeled_multiview is True
    assert args.unlabeled_compile_gate is True
    assert args.mvsc_strong_rot_deg == 1.5
    assert args.mvsc_cross_tier_weight == 1.5
    assert args.mvsc_compile_edge_mult == 4.0
    assert args.mvsc_min_notes_per_sys == 12
    assert args.mvsc_max_rest_ratio == 0.35
    assert args.mvsc_min_unique_tuples == 6
