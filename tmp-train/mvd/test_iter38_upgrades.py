"""Focused CPU-only unit tests for iter38 training upgrades:
  1. Staff-stratified real_hw_archival (v15_iter38 preset).
  2. Directed real_hw -> multi-staff hw_sim G11 style transfer.
  3. recipe_iter38() & --online-jit-hwsim-max-parts CLI wiring.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import iter_recipe
import train_uni_v2
from uni_omr_v2 import UniOMRv2Net


# ---------------------------------------------------------------------------
# 1. Staff-stratified real_hw_archival (v15_iter38)
# ---------------------------------------------------------------------------


def test_v15_iter38_weights_and_v14_backwards_compat() -> None:
    w14 = train_uni_v2.STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30
    w15 = train_uni_v2.STRATIFIED_FULLPAGE_WEIGHTS_V15_ITER38

    assert sum(w14.values()) == pytest.approx(1.0, abs=1e-9)
    assert "real_hw_archival" in w14 and w14["real_hw_archival"] == pytest.approx(0.09)
    assert "real_hw_3plus" not in w14 and "real_hw_1_2" not in w14

    assert sum(w15.values()) == pytest.approx(1.0, abs=1e-9)
    assert "real_hw_archival" not in w15
    assert w15["real_hw_3plus"] == pytest.approx(0.06)
    assert w15["real_hw_1_2"] == pytest.approx(0.04)
    assert w15["real_hw_3plus"] > w15["real_hw_1_2"]
    assert w15["neg_control"] <= 0.04


def test_v15_iter38_splits_real_hw_1_2_vs_3plus() -> None:
    bek_1s = "<staff-def> clef-G2 =1 4c"
    bek_2s = "<staff-def> clef-G2 <staff-def> clef-F4 =1 4c"
    bek_4s = "<staff-def> clef-G2 <staff-def> clef-G2 <staff-def> clef-C3 <staff-def> clef-F4 =1 4c"

    # Under v14 (split_real_hw_staves=False), all archival real_hw stays in real_hw_archival
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/meertens_001.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter30_buckets=True,
            split_real_hw_staves=False,
            beks=[bek_1s],
        )
        == "real_hw_archival"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/quartet_001.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_synth_hw_staves=True,
            split_iter30_buckets=True,
            split_real_hw_staves=False,
            beks=[bek_4s],
        )
        == "real_hw_archival"
    )

    # Under v15 (split_real_hw_staves=True), 1-2 staves -> real_hw_1_2, >=3 staves -> real_hw_3plus
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/meertens_001.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            beks=[bek_1s],
        )
        == "real_hw_1_2"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/piano_001.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            beks=[bek_2s],
        )
        == "real_hw_1_2"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/quartet_001.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            beks=[bek_4s],
        )
        == "real_hw_3plus"
    )
    # Tier-based routing (T1/T2/T3_keyboard -> real_hw_1_2 vs T4-T6 -> real_hw_3plus)
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/folk_01.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            tier="T1",
        )
        == "real_hw_1_2"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/piano_t3_01.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            tier="T3_keyboard",
        )
        == "real_hw_1_2"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/organ_t3_3s.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            tier="T3_keyboard",
            n_staves=3,
        )
        == "real_hw_3plus"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/orch_01.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            tier="T4_chamber",
        )
        == "real_hw_3plus"
    )
    # Explicit n_staves metadata routing
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw/trio_01.png",
            "real_hw",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            n_staves=3,
        )
        == "real_hw_3plus"
    )
    # Pseudo HW and neg_control stay in their own buckets
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "real_hw_pseudo/rism_01.png",
            "real_hw_pseudo",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
            beks=[bek_4s],
        )
        == "real_hw_pseudo"
    )
    assert (
        train_uni_v2.classify_fullpage_bucket_v2(
            "neg_control/blank_01.png",
            "neg_control",
            split_archival_hw=True,
            support_v3_buckets=True,
            split_real_hw_staves=True,
        )
        == "neg_control"
    )


def test_archival_sampler_v15_iter38_protects_real_hw_3plus() -> None:
    bek_1s = "<staff-def> clef-G2 =1 4c"
    bek_4s = "<staff-def> clef-G2 <staff-def> clef-G2 <staff-def> clef-C3 <staff-def> clef-F4 =1 4c"
    bek_8s = " ".join(["<staff-def> clef-G2"] * 8) + " =1 4c"

    pairs: List[Dict[str, Any]] = []
    # 100 1-staff folk tunes vs only 4 multi-staff real HW pages
    for i in range(100):
        pairs.append({"image": f"real_hw/meertens_{i:03d}.png", "domain": "real_hw", "bekerns": [bek_1s]})
    for i in range(4):
        pairs.append({"image": f"real_hw/quartet_{i:03d}.png", "domain": "real_hw", "bekerns": [bek_4s]})
    # Add representative rows for remaining buckets
    pairs.append({"image": "real_hw_pseudo/p0.png", "domain": "real_hw_pseudo", "bekerns": [bek_1s]})
    pairs.append({"image": "printed/legacy_0.png", "domain": "printed", "bekerns": [bek_2s := "<staff-def> clef-G2 <staff-def> clef-F4 =1 4c"]})
    pairs.append({"image": "verovio/eng_0.png", "domain": "printed", "engraver": "verovio", "bekerns": [bek_2s]})
    pairs.append({"image": "printed/orch_0.png", "domain": "orchestral_8plus", "bekerns": [bek_8s]})
    pairs.append({"image": "printed/tab_0.png", "domain": "printed_tails_perc_tab", "bekerns": [bek_1s]})
    pairs.append({"image": "pre_engraved/pre_0.png", "domain": "pre_engraved", "bekerns": [bek_2s]})
    pairs.append({"image": "synth_hw/s8_0.png", "domain": "synth_hw_8plus", "bekerns": [bek_8s]})
    pairs.append({"image": "synth_hw/s3_0.png", "domain": "synth_hw_3plus", "bekerns": [bek_4s]})
    pairs.append({"image": "synth_hw/s1_0.png", "domain": "synth_hw_1_2", "bekerns": [bek_1s]})
    pairs.append({"image": "neg_control/nc_0.png", "domain": "neg_control", "bekerns": [""]})

    sampler = train_uni_v2.ArchivalStratifiedFullPageSampler(pairs, preset="v15_iter38")
    counts = sampler.bucket_counts()
    assert counts["real_hw_1_2"] == 100
    assert counts["real_hw_3plus"] == 4
    assert sum(sampler.active_weights.values()) == pytest.approx(1.0, abs=1e-9)
    assert sampler.active_weights["real_hw_3plus"] == pytest.approx(0.06, abs=1e-6)
    assert sampler.active_weights["real_hw_1_2"] == pytest.approx(0.04, abs=1e-6)
    assert sampler.split_real_hw_staves is True
    assert sampler.split_iter30_buckets is True


# ---------------------------------------------------------------------------
# 2. Directed real_hw -> multi-staff hw_sim G11 style transfer
# ---------------------------------------------------------------------------


def test_directed_realhw_style_transfer_ring_buffer_and_application() -> None:
    torch.manual_seed(123)
    xfer = train_uni_v2.DirectedRealHWStyleTransfer(p=1.0, maxlen=4, seed=42)
    assert len(xfer) == 0

    # Observe a mixed batch: only real_hw_gold & real_hw_pseudo should populate buffer
    imgs_obs = torch.rand(5, 3, 64, 64, dtype=torch.float32) * 0.4 + 0.35  # warm archival mid-tone
    domains_obs = [
        "real_hw_gold",
        "real_hw_pseudo",
        "legacy_printed",
        "synth_hw_3plus",
        "neg_control",
    ]
    nc_obs = torch.tensor([False, False, False, False, True], dtype=torch.bool)
    added = xfer.observe_batch(imgs_obs, domains=domains_obs, is_neg_control=nc_obs)
    assert added == 2
    assert len(xfer) == 2

    # Ring buffer respects maxlen=4 and stores CPU float32 descriptors
    for _ in range(5):
        xfer.observe_batch(torch.rand(1, 3, 48, 80), domains=["real_hw_archival"])
    assert len(xfer) == 4
    for amp_top, amp_bot, b_mean, b_std in xfer._buffer:
        assert amp_top.device.type == "cpu" and amp_top.dtype == torch.float32
        assert amp_bot.device.type == "cpu" and amp_bot.dtype == torch.float32
        assert b_mean.device.type == "cpu" and b_std.device.type == "cpu"

    # Apply to mixed target batch:
    #   idx 0: synth_hw_3plus (eligible -> modified)
    #   idx 1: hw_sim + telemetry n_staves=4 (eligible -> modified)
    #   idx 2: synth_hw_1_2 (1-2 staves -> skipped bit-exact)
    #   idx 3: legacy_printed (non-hw_sim -> skipped bit-exact)
    #   idx 4: real_hw_3plus (non-hw_sim -> skipped bit-exact)
    #   idx 5: synth_hw_3plus + neg_control=True (NC -> skipped bit-exact)
    imgs_tgt = torch.rand(6, 3, 64, 96, dtype=torch.float32) * 0.9 + 0.05
    domains_tgt = [
        "synth_hw_3plus",
        "hw_sim",
        "synth_hw_1_2",
        "legacy_printed",
        "real_hw_3plus",
        "synth_hw_3plus",
    ]
    telem_tgt: List[Any] = [
        None,
        {"n_staves": 4, "renderer": "hw_sim"},
        {"n_staves": 1},
        {"n_staves": 6},
        {"n_staves": 4},
        {"n_staves": 4},
    ]
    nc_tgt = torch.tensor([False, False, False, False, False, True], dtype=torch.bool)

    out = xfer.apply_batch(
        imgs_tgt,
        domains=domains_tgt,
        batch_stream_telemetry=telem_tgt,
        is_neg_control=nc_tgt,
    )
    assert out.shape == imgs_tgt.shape
    assert out.dtype == imgs_tgt.dtype
    assert torch.isfinite(out).all()
    assert float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0

    # Eligible multi-staff hw_sim rows were transformed
    assert float((out[0] - imgs_tgt[0]).abs().max().item()) > 1e-4
    assert float((out[1] - imgs_tgt[1]).abs().max().item()) > 1e-4
    # Ineligible rows are bit-identical
    for skip_idx in (2, 3, 4, 5):
        assert torch.equal(out[skip_idx], imgs_tgt[skip_idx]), f"row {skip_idx} should be skipped"

    # BF16 safety check (zero NaN/Inf, preserves dtype and shape)
    imgs_bf16 = imgs_tgt[:2].to(torch.bfloat16)
    out_bf16 = xfer.apply_batch(
        imgs_bf16,
        domains=["synth_hw_8plus", "synth_hw_1_2"],
    )
    assert out_bf16.dtype == torch.bfloat16
    assert out_bf16.shape == imgs_bf16.shape
    assert torch.isfinite(out_bf16).all()
    assert not torch.equal(out_bf16[0], imgs_bf16[0])
    assert torch.equal(out_bf16[1], imgs_bf16[1])

    # T3_keyboard (2-staff piano) is excluded from multi-staff hw_sim target unless n_staves >= 3
    assert xfer.is_multistaff_hw_sim_target("hw_sim", {"tier": "T3_keyboard"}) is False
    assert xfer.is_multistaff_hw_sim_target("hw_sim", {"tier": "T3_keyboard", "n_staves": 2}) is False
    assert xfer.is_multistaff_hw_sim_target("hw_sim", {"tier": "T3_keyboard", "n_staves": 3}) is True
    assert xfer.is_multistaff_hw_sim_target("hw_sim", {"tier": "T4_chamber"}) is True

    # Zero-sync CPU nc_list + staves_per_sample fast path & NaN/Inf device-side safety
    imgs_nan = imgs_tgt[:2].clone()
    imgs_nan[0, 0, 0, 0] = float("nan")
    imgs_nan[0, 1, 2, 3] = float("inf")
    out_nan = xfer.apply_batch(
        imgs_nan,
        domains=["hw_sim", "hw_sim"],
        nc_list=[False, True],
        staves_per_sample=[4, 4],
    )
    assert torch.isfinite(out_nan[0]).all()
    assert torch.equal(out_nan[1], imgs_nan[1])


def test_lr_coupled_ema_warmup_only_preserves_wsd_cooldown() -> None:
    # During warmup (step < warmup_steps), lr_coupled scales (1 - d_t) by cur_lr / max_lr
    d_warm = train_uni_v2.compute_ema_decay_for_step(
        step=50,
        total_steps=2000,
        warmup_steps=100,
        base_decay=0.998,
        cooldown_decay=0.990,
        schedule="wsd",
        wsd_decay_frac=0.25,
        lr_coupled=True,
        cur_lr=0.5e-4,
        max_lr=1.0e-4,
    )
    assert d_warm == pytest.approx(1.0 - 0.5 * (1.0 - 0.998), abs=1e-9)

    # During WSD cooldown (step >= warmup_steps), lr_coupled MUST NOT reverse cooldown annealing
    d_cd_off = train_uni_v2.compute_ema_decay_for_step(
        step=1900,
        total_steps=2000,
        warmup_steps=100,
        base_decay=0.998,
        cooldown_decay=0.990,
        schedule="wsd",
        wsd_decay_frac=0.25,
        lr_coupled=False,
        cur_lr=0.05e-4,
        max_lr=1.0e-4,
    )
    d_cd_on = train_uni_v2.compute_ema_decay_for_step(
        step=1900,
        total_steps=2000,
        warmup_steps=100,
        base_decay=0.998,
        cooldown_decay=0.990,
        schedule="wsd",
        wsd_decay_frac=0.25,
        lr_coupled=True,
        cur_lr=0.05e-4,
        max_lr=1.0e-4,
    )
    assert d_cd_on == pytest.approx(d_cd_off, abs=1e-12)
    assert d_cd_on < 0.995  # annealing toward 0.990, NOT frozen at 0.9995


def test_directed_realhw_style_transfer_forward_and_loss_v2_cpu() -> None:
    torch.manual_seed(7)
    cfg = train_uni_v2.build_v2_config(
        "tiny",
        use_yoco_cla=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        use_chained_mtp=True,
        n_dec_layers=4,
        mtp_k=2,
        keep_ratio=0.5,
        dynamic_routing=False,
        grad_checkpoint=False,
    )
    net = UniOMRv2Net(cfg).train()
    xfer = train_uni_v2.DirectedRealHWStyleTransfer(p=1.0, maxlen=8, seed=11)

    # First pass: real_hw_gold populates buffer
    imgs1 = torch.rand(1, 3, 64, 64)
    seq1 = torch.tensor([[1, 5, 7, 9, 2]], dtype=torch.long)
    losses1, _ = train_uni_v2.forward_and_loss_v2(
        net,
        imgs1,
        seq1,
        domains=["real_hw_gold"],
        g11_directed_realhw_style=xfer,
    )
    assert torch.isfinite(losses1["loss"]).all()
    assert len(xfer) == 1
    assert xfer.n_applied == 0

    # Second pass: multi-staff synth_hw_3plus receives directed real-HW style transfer
    imgs2 = torch.rand(1, 3, 64, 64)
    losses2, _ = train_uni_v2.forward_and_loss_v2(
        net,
        imgs2,
        seq1,
        domains=["synth_hw_3plus"],
        g11_directed_realhw_style=xfer,
    )
    assert torch.isfinite(losses2["loss"]).all()
    assert xfer.n_applied == 1


# ---------------------------------------------------------------------------
# 3. recipe_iter38() & CLI arg parsing
# ---------------------------------------------------------------------------


def test_recipe_iter38_builds_valid_cli_for_local_and_colab_h100(tmp_path: Path) -> None:
    assert "iter38" in iter_recipe.RECIPES
    rec = iter_recipe.get_recipe("iter38")
    assert rec.tag == "iter38"
    assert rec.preset == "v3_rebalanced_140m"

    parser = train_uni_v2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.g11_directed_realhw_style_prob == 0.0
    assert defaults.online_jit_hwsim_max_parts == 16

    for plat in ("local", "colab_h100"):
        cmd, _warns = iter_recipe.build_train_cmd(
            recipe=rec,
            stage="s2_full",
            platform=plat,
            python_exe=sys.executable,
            train_script=str(_THIS_DIR / "train_uni_v2.py"),
            out_dir=str(tmp_path / f"out_{plat}"),
        )
        parsed = parser.parse_args(cmd[3:])
        assert parsed.stratified_preset == "v15_iter38"
        assert parsed.g11_directed_realhw_style_prob == pytest.approx(0.35)
        assert parsed.online_jit_hwsim_max_parts == 24
        # Audit fixes: bounded JEPA weight, disabled dead heads/learnable-task-weights/part-name-drop
        assert parsed.jepa_loss_weight == pytest.approx(0.15)
        assert parsed.use_upgear_head is False
        assert parsed.use_system_ribbon_head is False
        assert parsed.learnable_task_weights is False
        assert parsed.part_name_drop_prob == pytest.approx(0.0)
        # Inherits active iter37 upgrades
        assert parsed.query_spatial_bias is True
        assert parsed.use_tag_insert_editor is True
        assert parsed.tag_insert_loss_weight == pytest.approx(0.05)
        assert parsed.jepa_prob == pytest.approx(0.125)
        assert parsed.online_jit_hwsim_scorestroke_prob == pytest.approx(0.35)
        assert parsed.online_jit_hwsim_jazz_prob == pytest.approx(0.15)
