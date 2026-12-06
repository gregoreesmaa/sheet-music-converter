#!/usr/bin/env python3
"""CPU unit tests for iter27+ Unified Joint SFT + RLVR Trainer and <pickup> struct weighting."""
from __future__ import annotations

import copy
from pathlib import Path
import random
import sys
import pytest
import torch
import torch.nn as nn

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import train_joint_sft_rlvr as jsr  # noqa: E402
import train_uni_v2 as tuv2  # noqa: E402


def test_pickup_is_in_struct_token_exact():
    assert "<pickup>" in tuv2._STRUCT_TOKEN_EXACT
    assert tuv2._is_struct_token("<pickup>") is True
    assert tuv2._is_struct_token("<sys>") is True
    assert tuv2._is_struct_token("<staff>") is True
    assert tuv2._is_struct_token("bar") is True
    assert tuv2._is_struct_token("bar-rest") is False


def test_joint_scheduler_and_validation():
    cfg = jsr.JointSftRlvrConfig(
        max_steps=100,
        warmup_steps=10,
        rlvr_warmup_steps=20,
        rlvr_every=10,
        rlvr_ref_sync_every=50,
        rlvr_nc_frac=0.10,
        rlvr_unlabeled_frac=0.50,
    )
    sched = jsr.JointSftRlvrScheduler(cfg)
    assert not sched.should_run_rlvr(1)
    assert not sched.should_run_rlvr(19)
    assert sched.should_run_rlvr(20)
    assert not sched.should_run_rlvr(25)
    assert sched.should_run_rlvr(30)
    assert sched.should_sync_ref_from_ema(50)
    assert not sched.should_sync_ref_from_ema(25)

    # Verify batch kinds respect >=5% NC and mix ratios
    rng = random.Random(42)
    kinds = sched.sample_rlvr_batch_kinds(1000, rng)
    nc_frac = kinds.count("neg_control") / len(kinds)
    unlab_frac = kinds.count("unlabeled_hw") / len(kinds)
    assert 0.07 <= nc_frac <= 0.14
    assert 0.44 <= unlab_frac <= 0.56

    # Reject unsafe configs (low NC floor or disabled SysYHead/struct)
    with pytest.raises(ValueError, match="rlvr_nc_frac"):
        jsr.JointSftRlvrConfig(rlvr_nc_frac=0.01).validate()
    with pytest.raises(ValueError, match="SysYHead"):
        jsr.JointSftRlvrConfig(sys_count_loss_weight=0.0).validate()
    with pytest.raises(ValueError, match="SysYHead"):
        jsr.JointSftRlvrConfig(struct_token_loss_weight=1.0).validate()


def test_joint_sft_rlvr_cpu_smoke_2_sft_1_rlvr_step(tmp_path: Path):
    """End-to-end CPU smoke test: 2 SFT steps + 1 interleaved RLVR step sharing 1 optimizer & EMA."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    ref_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    cfg = jsr.JointSftRlvrConfig(
        max_steps=2,
        warmup_steps=1,
        rlvr_warmup_steps=2,
        rlvr_every=1,
        rlvr_loss_scale=0.5,
        rlvr_grad_clip=0.5,
        rlvr_ref_sync_every=2,
        rlvr_nc_frac=0.10,
        milestones=(2,),
    )

    def _sft_batches():
        while True:
            yield torch.randn(4, 16), torch.randint(0, 8, (4,))

    def _rlvr_batches():
        while True:
            yield torch.randn(4, 16), torch.tensor([1.0, -0.5, 0.25, 0.0])

    def _sft_loss(m: nn.Module, _ref: nn.Module, batch):
        x, y = batch
        logits = m(x)
        loss = nn.functional.cross_entropy(logits, y)
        return loss, {"ce": float(loss.detach().item())}

    def _rlvr_loss(m: nn.Module, ref: nn.Module, batch):
        x, adv = batch
        logp = nn.functional.log_softmax(m(x), dim=-1)
        with torch.no_grad():
            ref_logp = nn.functional.log_softmax(ref(x), dim=-1)
        # Surrogate policy-gradient + KL anchor loss (finite, differentiable)
        pg = -(adv.unsqueeze(-1) * logp).mean()
        kl = (logp.exp() * (logp - ref_logp)).sum(dim=-1).mean()
        loss = pg + 0.04 * kl
        return loss, {"kl": float(kl.detach().item())}

    out_dir = tmp_path / "joint_ckpt"
    res = jsr.run_joint_training_loop(
        model,
        ref_model,
        opt,
        _sft_batches(),
        _rlvr_batches(),
        sft_loss_fn=_sft_loss,
        rlvr_loss_fn=_rlvr_loss,
        cfg=cfg,
        out_dir=out_dir,
    )
    assert res["n_sft_steps"] == 2
    assert res["n_rlvr_steps"] == 1
    assert res["n_ref_syncs"] == 1
    assert res["ema_updates"] == 3  # 2 SFT + 1 RLVR
    assert res["history"][0]["ran_rlvr"] is False
    assert res["history"][1]["ran_rlvr"] is True
    assert res["history"][1]["ref_synced"] is True
    assert (out_dir / "step_000002_ema.pt").is_file()
    assert (out_dir / "uni_omr_v2_joint_latest.pt").is_file()

    # Verify extra_struct_guard_bonus returns strictly 0.0 on neg_control
    bonuses = jsr.compute_extra_struct_guard_bonus(
        [["<schema:full>"], ["<schema:full>", "voice-1", "half", "C", "4", "<chord>", "C", "4", "bar"]],
        [True, False],
        weight=0.15,
    )
    assert bonuses[0] == 0.0
    assert bonuses[1] < 0.0


def test_joint_cli_dry_run():
    rc = jsr.main([
        "--dry-run",
        "--max-steps", "6000",
        "--rlvr-every", "10",
        "--ppo-epochs", "2",
        "--clip-low", "0.20",
        "--clip-high", "0.28",
        "--mvsc-zoomed-anchor",
        "--mvsc-zoom-scale", "2.0",
        "--mvsc-anchor-weight", "2.5",
        "--expr-preserve-weight", "0.25",
    ])
    assert rc == 0


def test_rlvr_next_and_zoomed_anchor_wiring():
    """Verify build_rlvr_next_grpo_cfg populates exact GRPOTrainerConfig fields with zero silent drops."""
    cfg = jsr.JointSftRlvrConfig(
        mvsc_zoomed_anchor=True,
        mvsc_zoom_scale=2.25,
        mvsc_anchor_weight=3.0,
    )
    grpo_cfg = jsr.build_rlvr_next_grpo_cfg(cfg)
    assert grpo_cfg.ppo_epochs == 2
    assert grpo_cfg.clip_low == pytest.approx(0.20)
    assert grpo_cfg.clip_high == pytest.approx(0.28)
    assert grpo_cfg.loss_norm == "token"
    assert grpo_cfg.enable_v23_struct_rewards is True
    assert grpo_cfg.dense_prm is True
    assert grpo_cfg.dense_prm_alpha == pytest.approx(0.35)
    assert grpo_cfg.unlabeled_multiview is True
    assert grpo_cfg.unlabeled_compile_gate is True
    assert grpo_cfg.mvsc_zoomed_anchor is True
    assert grpo_cfg.mvsc_zoom_scale == pytest.approx(2.25)
    assert grpo_cfg.mvsc_anchor_weight == pytest.approx(3.0)
    assert grpo_cfg.expr_preserve_weight == pytest.approx(0.25)
    assert cfg.state_token_loss_weight == pytest.approx(2.5)
    assert cfg.sys_y_loss_weight == pytest.approx(0.25)
    assert cfg.struct_token_loss_weight == pytest.approx(3.0)
