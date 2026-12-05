#!/usr/bin/env python3
"""CPU unit tests for EXP-L6-DAPO upgrades in train_grpo_rlvr.py.

Verifies:
  1. Asymmetric DAPO Clip-Higher (clip_low=0.20, clip_high=0.28)
  2. Token-level loss normalization (--loss-norm token) fixing ~5x KL dilution + legacy auto parity
  3. Stratified rollout temperatures (--temp-spread & --stratified-temps)
  4. 1x non-NC zero-variance retry (with strict NC bypass)
  5. True --ppo-epochs=2 inner loop recomputing fresh new_lp vs cached old_lp & ref_lp
  6. Cosine LR schedule + PolicyEMA update & atomic RAW+EMA checkpointing
  7. Exact EXP-L6-DAPO CLI flag parsing parity
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

import train_grpo_rlvr as tgr
import train_uni_v2


def test_dapo_asymmetric_clip_higher():
    old_lp = torch.zeros(1, 3, 2)
    ref_lp = torch.zeros(1, 3, 2)
    mask = torch.ones(1, 3, 2)
    # 3 rollouts with ratios: [1.25 (unclipped under 0.28, clipped under 0.20), 1.35 (clipped at 1.28), 0.75 (clipped at 0.80)]
    ratios = torch.tensor([[[1.25, 1.25], [1.35, 1.35], [0.75, 0.75]]])
    new_lp = torch.log(ratios)
    adv = torch.tensor([[1.0, 1.0, -1.0]])

    dapo = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask,
        clip_eps=0.20, clip_low=0.20, clip_high=0.28,
        apply_clip=True, kl_beta=0.0, loss_norm="token",
    )
    sym = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask,
        clip_eps=0.20, apply_clip=True, kl_beta=0.0, loss_norm="token",
    )
    # Under symmetric 0.20: all 3 rollouts clipped (clip_frac = 1.0)
    assert math.isclose(float(sym["clip_frac"].item()), 1.0, abs_tol=1e-6)
    # Under DAPO 0.20/0.28: rollout 0 (1.25 <= 1.28) is NOT clipped -> clip_frac = 2/3
    assert math.isclose(float(dapo["clip_frac"].item()), 2.0 / 3.0, abs_tol=1e-6)
    # Rollout 0 contributes -1.25, rollout 1 clipped at -1.28, rollout 2 (adv=-1, ratio=0.75 < 0.80) clipped at +0.80 -> mean = (-1.25 - 1.28 + 0.80) / 3
    expected_pg = (-1.25 - 1.28 + 0.80) / 3.0
    assert math.isclose(float(dapo["pg_loss"].item()), expected_pg, abs_tol=1e-5)


def test_loss_norm_token_fixes_kl_dilution_and_preserves_legacy():
    B, G, T = 1, 4, 200
    max_gen_len = 1536
    old_lp = torch.zeros(B, G, T)
    new_lp = torch.full((B, G, T), -0.05)
    ref_lp = torch.zeros(B, G, T)
    mask = torch.ones(B, G, T)
    adv = torch.tensor([[0.5, -0.5, 0.25, -0.25]])

    tok_res = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask,
        apply_clip=False, kl_beta=0.05, dr_grpo=True, loss_norm="token", max_gen_len=max_gen_len,
    )
    leg_res = tgr.compute_grpo_loss(
        new_lp, old_lp, ref_lp, adv, mask,
        apply_clip=False, kl_beta=0.05, dr_grpo=True, loss_norm="auto", max_gen_len=max_gen_len,
    )
    # KL loss is identical in both modes (token-averaged), while pg_loss under token norm
    # is exactly (max_gen_len / T) = 7.68x larger than legacy Dr. GRPO diluted pg_loss!
    assert math.isclose(float(tok_res["kl_loss"].item()), float(leg_res["kl_loss"].item()), rel_tol=1e-6)
    ratio_pg = float(tok_res["pg_loss"].item()) / float(leg_res["pg_loss"].item())
    assert math.isclose(ratio_pg, float(max_gen_len) / float(T), rel_tol=1e-5)


def test_stratified_temperatures():
    temps = tgr.resolve_rollout_temperatures(0.85, 4, temp_spread=0.30)
    assert len(temps) == 4
    for got, exp in zip(temps, [0.70, 0.80, 0.90, 1.00]):
        assert math.isclose(got, exp, abs_tol=1e-6)

    temps_retry = tgr.resolve_rollout_temperatures(0.85, 4, temp_spread=0.30, temp_offset=0.30)
    for got, exp in zip(temps_retry, [1.00, 1.10, 1.20, 1.30]):
        assert math.isclose(got, exp, abs_tol=1e-6)

    temps_explicit = tgr.resolve_rollout_temperatures(0.85, 4, stratified_temps=(0.6, 0.8, 1.0, 1.2))
    assert temps_explicit == [0.6, 0.8, 1.0, 1.2]

    temps_uniform = tgr.resolve_rollout_temperatures(0.85, 4, temp_spread=0.0)
    assert temps_uniform == [0.85, 0.85, 0.85, 0.85]


def test_zero_var_retry_fires_on_non_nc_and_bypasses_nc():
    torch.manual_seed(0)
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    ref_model = tgr.make_frozen_reference(model)
    imgs = torch.zeros(1, 3, 64, 64)

    # Create a deterministic fake rollout returning identical tokens on call 1 (zero variance)
    # and diverse tokens on call 2 (non-zero variance).
    call_temps = []

    def fake_sample(m, im, *, group_size, max_len, temperature, temperatures=None, **kw):
        call_temps.append((temperature, list(temperatures or [])))
        if len(call_temps) == 1:
            toks = [["<sys>", "4c", "bar"]] * group_size
        else:
            toks = [["<sys>", "4c", "bar"], ["<sys>", "4d", "bar"], ["<sys>", "4e", "bar"], ["<sys>", "4f", "bar"]][:group_size]
        seq_ids = torch.tensor([[[1, 5, 6, 2]] * group_size], dtype=torch.long)
        old_lp = torch.zeros(1, group_size, 3)
        mask = torch.ones(1, group_size, 3)
        eos = torch.ones(1, group_size, dtype=torch.bool)
        return tgr.rlvr_grpo.RolloutBatch(
            seq_ids=seq_ids, old_log_probs=old_lp, action_mask=mask,
            decoded_tokens=toks if False else [toks], terminated_eos=eos,
        )

    grpo_cfg = tgr.GRPOTrainerConfig(
        group_size=2, max_len=8, temperature=0.85, temp_spread=0.30,
        zero_var_retries=1, zero_var_temp_step=0.30, zero_var_skip=True, use_grammar=False,
    )

    # 1. Non-NC prompt: should trigger 1 retry at T + 0.30
    with mock.patch.object(tgr, "sample_v2_rollouts", side_effect=fake_sample):
        _, stats = tgr.grpo_rlvr_step(model, ref_model, imgs, ["<sys> 4c bar"], cfg=grpo_cfg, is_bekern_full=False)
    assert stats["zero_var_retried"] == 1
    assert len(call_temps) == 2
    assert math.isclose(call_temps[1][0], 1.15, abs_tol=1e-6)

    # 2. NC prompt (empty ref): MUST strictly bypass retry!
    call_temps.clear()
    with mock.patch.object(tgr, "sample_v2_rollouts", side_effect=fake_sample):
        _, stats_nc = tgr.grpo_rlvr_step(model, ref_model, imgs, [""], cfg=grpo_cfg, is_bekern_full=False)
    assert stats_nc["zero_var_retried"] == 0
    assert len(call_temps) == 1


def test_ppo_epochs_2_recomputes_fresh_logprobs_and_updates():
    torch.manual_seed(7)
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    ref_model = tgr.make_frozen_reference(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    imgs = torch.randn(1, 3, 64, 64)

    grpo_cfg = tgr.GRPOTrainerConfig(
        group_size=2, max_len=6, temperature=1.0, temp_spread=0.2,
        ppo_epochs=2, clip_low=0.20, clip_high=0.28, loss_norm="token",
        kl_beta=0.05, zero_var_skip=False, use_grammar=False,
    )
    opt.zero_grad(set_to_none=True)
    loss0, stats0 = tgr.grpo_rlvr_step(
        model, ref_model, imgs, ["<sys> 4c 4d bar"], cfg=grpo_cfg, is_bekern_full=False, return_cache=True
    )
    assert "_ppo_cache" in stats0
    loss0.backward()
    opt.step()

    # Epoch 1 on cached rollouts: weights moved so new_lp != old_lp -> mean_ratio != 1.0
    opt.zero_grad(set_to_none=True)
    loss1, stats1 = tgr.compute_ppo_epoch_loss(model, stats0["_ppo_cache"], grpo_cfg)
    assert torch.isfinite(loss1)
    assert not math.isclose(stats1["mean_ratio"], 1.0, abs_tol=1e-6)
    loss1.backward()
    opt.step()


def test_cosine_lr_and_policy_ema_checkpoint(tmp_path: Path):
    # Legacy flat LR
    assert tgr.compute_cosine_lr(1, 400, 4e-6, warmup_steps=0, min_lr_ratio=1.0) == 4e-6
    assert tgr.compute_cosine_lr(400, 400, 4e-6, warmup_steps=0, min_lr_ratio=1.0) == 4e-6

    # Warmup + cosine decay
    assert math.isclose(tgr.compute_cosine_lr(10, 400, 4e-6, warmup_steps=20, min_lr_ratio=0.10), 2e-6, rel_tol=1e-6)
    assert math.isclose(tgr.compute_cosine_lr(20, 400, 4e-6, warmup_steps=20, min_lr_ratio=0.10), 4e-6, rel_tol=1e-6)
    assert math.isclose(tgr.compute_cosine_lr(400, 400, 4e-6, warmup_steps=20, min_lr_ratio=0.10), 4e-7, rel_tol=1e-6)

    # PolicyEMA math + atomic checkpointing
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ema = tgr.PolicyEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    assert ema.num_updates == 1
    first_name, first_p = next(model.named_parameters())
    ema_sd = ema.model_state_dict(model)
    # shadow = 0.9 * p0 + 0.1 * (p0 + 1) = p0 + 0.1 = p_now - 0.9
    assert torch.allclose(ema_sd[first_name].float(), first_p.detach().float().cpu() - 0.9, atol=1e-5)

    args = tgr.build_arg_parser().parse_args([])
    ckpt_p = tgr.save_grpo_checkpoint(tmp_path, model, opt, 200, args, ema=ema, write_milestone=True)
    assert ckpt_p.is_file()
    assert (tmp_path / "latest.pt").is_file()
    assert (tmp_path / "step_000200_ema.pt").is_file()
    assert (tmp_path / "latest_ema.pt").is_file()


def test_exp_l6_dapo_cli_args_parse_cleanly():
    ap = tgr.build_arg_parser()
    args = ap.parse_args([
        "--preset", "iter15_pro200m", "--bekern-full", "--aniso-patch-merger",
        "--max-mem-tokens", "6144", "--max-len", "1536",
        "--verifier-version", "v23", "--enable-v23-struct-rewards",
        "--grad-accum", "2", "--dr-grpo", "--zero-var-skip", "--hw-curriculum",
        "--photo-aug-prob", "0.50", "--unlabeled-frac", "0.30",
        "--group-size", "4", "--top-p", "0.95", "--kl-beta", "0.05", "--lr", "4e-6",
        "--ppo-epochs", "2", "--clip-low", "0.20", "--clip-high", "0.28", "--loss-norm", "token",
        "--temperature", "0.85", "--temp-spread", "0.30",
        "--zero-var-retries", "1", "--zero-var-temp-step", "0.30",
        "--warmup-steps", "20", "--min-lr-ratio", "0.10", "--ema-decay", "0.995",
        "--max-steps", "400", "--save-every", "200", "--save-every-minutes", "5.0", "--log-every", "5",
        "--grad-checkpoint", "--bf16",
    ])
    assert args.ppo_epochs == 2
    assert args.clip_low == 0.20
    assert args.clip_high == 0.28
    assert args.loss_norm == "token"
    assert args.temp_spread == 0.30
    assert args.zero_var_retries == 1
    assert args.zero_var_temp_step == 0.30
    assert args.warmup_steps == 20
    assert args.min_lr_ratio == 0.10
    assert args.ema_decay == 0.995
    assert args.save_every_minutes == 5.0


def test_safe_optimizer_step_skips_nonfinite_grads():
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    mod = torch.nn.Module()
    mod.p = p
    opt = torch.optim.AdamW([p], lr=0.1)

    # Inject NaN grad -> must skip step, zero grad, keep weights untouched
    p.grad = torch.tensor([float("nan"), 1.0])
    ok, gnorm = tgr.safe_optimizer_step(mod, opt, grad_clip=1.0)
    assert ok is False
    assert not math.isfinite(gnorm)
    assert p.grad is None
    assert torch.equal(p.detach(), torch.tensor([1.0, 2.0]))

    # Inject finite grad -> must step
    p.grad = torch.tensor([0.5, -0.5])
    ok2, gnorm2 = tgr.safe_optimizer_step(mod, opt, grad_clip=1.0)
    assert ok2 is True
    assert math.isfinite(gnorm2)
    assert not torch.equal(p.detach(), torch.tensor([1.0, 2.0]))


def test_policy_ema_restores_from_resume_sibling(tmp_path: Path):
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ema = tgr.PolicyEMA(model, decay=0.9)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(2.0)
    ema.update(model)
    expected_first = ema.shadow[next(iter(ema.shadow))].clone()

    args = tgr.build_arg_parser().parse_args([])
    ckpt_p = tgr.save_grpo_checkpoint(tmp_path, model, opt, 200, args, ema=ema, write_milestone=True)

    # Fresh PolicyEMA initialized from mutated model, then restored from sibling *_ema.pt
    ema_resumed = tgr.PolicyEMA(model, decay=0.9)
    assert not torch.allclose(ema_resumed.shadow[next(iter(ema_resumed.shadow))], expected_first)
    loaded_p = ema_resumed.try_load_from_resume(ckpt_p)
    assert loaded_p == tmp_path / "step_000200_ema.pt"
    assert ema_resumed.num_updates == 1
    assert torch.allclose(ema_resumed.shadow[next(iter(ema_resumed.shadow))], expected_first, atol=1e-5)


def test_validate_resume_kl_anchor_guard():
    with pytest.raises(ValueError, match="re-anchor"):
        tgr.validate_resume_kl_anchor("latest.pt", None, None, allow_resume_as_ref=False)
    # All safe variants pass cleanly
    tgr.validate_resume_kl_anchor("latest.pt", "sft_base.pt", None)
    tgr.validate_resume_kl_anchor("latest.pt", None, "ref.pt")
    tgr.validate_resume_kl_anchor("latest.pt", None, None, allow_resume_as_ref=True)
    tgr.validate_resume_kl_anchor(None, "sft_base.pt", None)


def test_build_adamw_param_groups_splits_no_decay():
    cfg = train_uni_v2.build_v2_config("tiny", vocab_size=265, max_mem_tokens=64)
    model = train_uni_v2.UniOMRv2Net(cfg)
    groups = tgr.build_adamw_param_groups(model, weight_decay=0.01)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.01
    assert groups[1]["weight_decay"] == 0.0
    assert len(groups[0]["params"]) > 0 and len(groups[1]["params"]) > 0
    total_grouped = sum(len(g["params"]) for g in groups)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_grouped == total_trainable

