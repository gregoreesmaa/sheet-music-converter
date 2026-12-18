"""Tier A Pre-Launch Meta-Guardrails Pytest Suite (< 15s CPU).

Tests every v17 guardrail on ``tiny`` (``d_model=64, n_dec_layers=1`` and
``d_model=128, n_dec_layers=2`` for multi-layer/rewind):
  - Gate 1.1: Isolated stop-grad (TagInsertEditorHead, UpgearHead, SystemRibbonHead)
  - Gate 1.2: Budget-guard mechanics (pass vs inflated-weight fail, warm-start CE ceiling, g11 probe/restore)
  - Gate 1.4: Optimizer + EMA coverage, lazy opt bytes, bs=2 padded + mixed/all-NC finite 0.0 aux losses,
              bit-exact gpu_ema swap/restore
  - Gate 1.5: Checkpoint load integrity & teacher cache vocab check
  - Gate 1.6: Phase-Warp (prefix_corrupt win_gt, WSD cooldown lr_coupled_ema, OnlineHPOController CE-only,
              QAT/CASS/g11_style_adv, <transpose> abbreviated orchestral fixture)
  - Gate 1.7: InLoopCircuitBreaker consecutive streaks, starvation, non-finite + FP16 GradScaler exemption,
              Windows WDDM VRAM guard, and check_tensors_finite
  - Gate 2.2/2.3/2.4: FP32 (allow_tf32=False) linear & post-rewind KV-slice logit parity,
              stage-scoped hooks (InkTokenRouterV2, QueryBoundedSpatialBias), and loop guards
  - Gate 2.5: Canonical bekern + mock-OCR -> assembly-serialize (or Python bekern_canon fallback) smoke (< 50ms)
  - Gate 3:   Startup canary manifest verification + CRLF/LF SHA-256 invariance
  - Gate 4.1: BACKBONE_ATTACHED_CFG_ATTRS field check & head-bundle guard
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bar_kv_rewind  # noqa: E402
import bekern_canon  # noqa: E402
import bekern_full  # noqa: E402
import grammar  # noqa: E402
import ocr_bridge  # noqa: E402
import online_hpo  # noqa: E402
import prelaunch_gates as pg  # noqa: E402
import tag_insert_editor  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr  # noqa: E402
import uni_omr_v2  # noqa: E402
import upgear_ribbon_head  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


def _make_tiny_v2(
    *,
    d_model: int = 64,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    n_dec_layers: int = 1,
    bekern_full_mode: bool = True,
    use_tag_insert_editor: bool = False,
    use_upgear_head: bool = False,
    use_system_ribbon_head: bool = False,
    use_query_spatial_bias: bool = False,
    g11_enable_style_adv_head: bool = False,
    use_scale_id_emb: bool = False,
) -> uni_omr_v2.UniOMRv2Net:
    vocab_size = bekern_full.FULL_VOCAB_SIZE if bekern_full_mode else uni_omr_v2.VOCAB_SIZE
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=n_dec_layers,
        ffn_mult=2.0,
        axial_ffn_mult=1.5,
        dropout=0.0,
        vocab_size=vocab_size,
        pad_id=bekern_full.PAD_ID if bekern_full_mode else uni_omr_v2.PAD_ID,
        bos_id=bekern_full.BOS_ID if bekern_full_mode else uni_omr_v2.BOS_ID,
        eos_id=bekern_full.EOS_ID if bekern_full_mode else uni_omr_v2.EOS_ID,
        sys_id=bekern_full.SYS_ID if bekern_full_mode else uni_omr_v2.SYS_ID,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=128,
        max_dec_len=128,
        mtp_k=2,
        bekern_full=bekern_full_mode,
        use_sys_y_aux=True,
        use_sys_count_aux=True,
        use_staff_seg_aux=True,
        use_stroke_hog_head=True,
        use_tag_insert_editor=use_tag_insert_editor,
        tag_insert_canvas_len=16,
        use_upgear_head=use_upgear_head,
        use_system_ribbon_head=use_system_ribbon_head,
        use_query_spatial_bias=use_query_spatial_bias,
        g11_enable_style_adv_head=g11_enable_style_adv_head,
        use_scale_id_emb=use_scale_id_emb,
        backbone_drop_path=0.0,
        sa_attn_dropout=0.0,
        coord_dropout=0.0,
        p2_pack_drop_prob=0.0,
        p2_lateral_drop_prob=0.0,
    )
    return uni_omr_v2.UniOMRv2Net(cfg)


def _make_valid_music_seq(length: int = 20) -> List[int]:
    t2i = bekern_full.FULL_TOKEN_TO_ID
    base = [
        bekern_full.BOS_ID,
        t2i["<schema:full>"],
        t2i["clef-G-2"],
        t2i["key+0"],
        t2i["time-4-4"],
        t2i["C"],
        t2i["4"],
        t2i["quarter"],
        t2i["D"],
        t2i["4"],
        t2i["quarter"],
        t2i["E"],
        t2i["4"],
        t2i["quarter"],
        t2i["F"],
        t2i["4"],
        t2i["quarter"],
        t2i["bar"],
        bekern_full.EOS_ID,
    ]
    if length <= len(base):
        return base[: length - 1] + [bekern_full.EOS_ID]
    pad_needed = length - len(base)
    return base + [bekern_full.PAD_ID] * pad_needed


def _make_nc_seq(length: int = 20) -> List[int]:
    t2i = bekern_full.FULL_TOKEN_TO_ID
    nc_tok = t2i.get("<no_music>", t2i.get("<empty>", bekern_full.EOS_ID))
    base = [bekern_full.BOS_ID, t2i["<schema:full>"], nc_tok, bekern_full.EOS_ID]
    return base + [bekern_full.PAD_ID] * max(0, length - len(base))


def _make_synth_upgear_targets(bsz: int) -> Dict[str, torch.Tensor]:
    return {
        "oracle_sp_px": torch.full((bsz,), 8.5, dtype=torch.float32),
        "oracle_needs_gear2": torch.ones((bsz,), dtype=torch.float32),
        "oracle_tilt_rad": torch.full((bsz,), 0.02, dtype=torch.float32),
        "has_music": torch.ones((bsz,), dtype=torch.float32),
    }


def _make_synth_ribbon_targets(bsz: int, s_max: int = 16) -> Dict[str, torch.Tensor]:
    gt_ribbons = torch.zeros((bsz, s_max, 4), dtype=torch.float32)
    gt_ribbons[:, 0] = torch.tensor([0.25, 0.25, 0.25, 0.06])
    gt_ribbons[:, 1] = torch.tensor([0.65, 0.65, 0.65, 0.06])
    gt_active = torch.zeros((bsz, s_max), dtype=torch.float32)
    gt_active[:, :2] = 1.0
    gt_mode_a = torch.zeros((bsz, s_max), dtype=torch.float32)
    gt_mode_a[:, :2] = 1.0
    return {
        "gt_ribbons": gt_ribbons,
        "gt_active": gt_active,
        "gt_mode_a": gt_mode_a,
    }


# ---------------------------------------------------------------------------
# Gate 1.1: Isolated Stop-Grad Assertions
# ---------------------------------------------------------------------------


def test_gate11_isolated_stop_grad_detached_heads() -> None:
    torch.manual_seed(42)
    model = _make_tiny_v2(
        use_tag_insert_editor=True,
        use_upgear_head=True,
        use_system_ribbon_head=True,
    ).train()
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    seq = torch.tensor([_make_valid_music_seq(20)], dtype=torch.long)

    # 1. TagInsertEditorHead isolated stop-grad
    def _tag_insert_loss() -> torch.Tensor:
        out = model(img, seq[:, :-1], return_aux=False, return_mtp=False)
        mem_det = out["mem_final"].detach()
        ti_head = model.tag_insert_editor
        assert ti_head is not None
        win_gt = seq[0, 1:13].tolist()
        hyp = list(win_gt)
        hyp[2] = bekern_full.FULL_TOKEN_TO_ID["G"]  # deterministic SUB
        hyp_pad = hyp + [bekern_full.PAD_ID] * (ti_head.canvas_len - len(hyp))
        valid = [i < len(hyp) for i in range(ti_head.canvas_len)]
        tdict = tag_insert_editor.build_levenshtein_edit_targets(
            hyp,
            win_gt,
            pad_id=bekern_full.PAD_ID,
            protected_ids=(bekern_full.PAD_ID, bekern_full.BOS_ID, bekern_full.EOS_ID),
            canvas_len=ti_head.canvas_len,
        )
        targets = {k: v.unsqueeze(0) for k, v in tdict.items()}
        res = tag_insert_editor.compute_tag_insert_loss(
            ti_head,
            model.tok_emb,
            model.lm_head,
            mem_det,
            torch.tensor([hyp_pad], dtype=torch.long),
            targets,
            valid_mask=torch.tensor([valid], dtype=torch.bool),
        )
        return res["loss"]

    rep_ti = pg.check_isolated_stop_grad(
        model,
        head_name="tag_insert_editor",
        head_module=model.tag_insert_editor,
        loss_fn=_tag_insert_loss,
    )
    assert rep_ti["shared_max_grad"] == 0.0
    assert rep_ti["head_grad_norm"] > 0.0

    # 2. UpgearHead isolated stop-grad
    def _upgear_loss() -> torch.Tensor:
        out = model(img, seq[:, :-1], return_aux=True, return_mtp=False)
        return upgear_ribbon_head.compute_upgear_loss(
            out["upgear_pred"], **_make_synth_upgear_targets(1)
        )

    rep_ug = pg.check_isolated_stop_grad(
        model,
        head_name="upgear_head",
        head_module=model.upgear_head,
        loss_fn=_upgear_loss,
    )
    assert rep_ug["shared_max_grad"] == 0.0
    assert rep_ug["head_grad_norm"] > 0.0

    # 3. SystemRibbonHead isolated stop-grad
    def _ribbon_loss() -> torch.Tensor:
        out = model(img, seq[:, :-1], return_aux=True, return_mtp=False)
        return upgear_ribbon_head.compute_system_ribbon_loss(
            out["system_ribbons"], **_make_synth_ribbon_targets(1)
        )

    rep_sr = pg.check_isolated_stop_grad(
        model,
        head_name="system_ribbon_head",
        head_module=model.system_ribbon_head,
        loss_fn=_ribbon_loss,
    )
    assert rep_sr["shared_max_grad"] == 0.0
    assert rep_sr["head_grad_norm"] > 0.0

    # 4. Negative test: un-detached loss leaking into backbone MUST fail
    def _leaking_loss() -> torch.Tensor:
        out = model(img, seq[:, :-1], return_aux=False, return_mtp=False)
        return out["mem_final"].pow(2).mean() + model.upgear_head.p3_proj[0].weight.pow(2).mean()

    with pytest.raises(pg.PrelaunchGateError, match="Gradient leak"):
        pg.check_isolated_stop_grad(
            model,
            head_name="leaking_head",
            head_module=model.upgear_head,
            loss_fn=_leaking_loss,
        )


# ---------------------------------------------------------------------------
# Gate 1.2: Calibrated Loss & Backbone Gradient-Norm Budget
# ---------------------------------------------------------------------------


def test_gate12_budget_guard_pass_and_inflated_fail() -> None:
    torch.manual_seed(7)
    bb = nn.Linear(16, 16)
    aux_head = nn.Linear(16, 4)

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = bb
            self.aux = aux_head

    m = _ToyModel()
    mbs = [torch.randn(2, 16), torch.randn(2, 16)]

    def _ce(x: torch.Tensor) -> torch.Tensor:
        return (m.backbone(x) ** 2).mean()

    def _aux(x: torch.Tensor) -> torch.Tensor:
        return (m.aux(m.backbone(x)) ** 2).mean()

    g11_state = {"progress": 0.0}

    def _pre_g11() -> None:
        g11_state["progress"] = 1.0

    def _post_g11() -> None:
        g11_state["progress"] = 0.0

    # Pass case: small weight stays well inside 30% single / 50% agg budget
    rep = pg.check_loss_and_grad_budget(
        m,
        mbs,
        ce_loss_fn=_ce,
        aux_specs=[
            pg.AuxHeadProbeSpec(
                name="aux_small",
                loss_fn=_aux,
                weight=0.05,
                trigger_prob=1.0,
                head_module=m.aux,
                pre_probe_fn=_pre_g11,
                post_probe_fn=_post_g11,
            )
        ],
        is_warm_start=True,
    )
    assert rep["n_microbatches"] == 2
    assert g11_state["progress"] == 0.0  # restored after probe
    assert 0.25 <= rep["ce_ref"] <= 1.0

    # Fail case 1: inflated weight breaches single-head 0.30 * ||grad_ce|| budget
    with pytest.raises(pg.PrelaunchGateError, match="Grad Budget"):
        pg.check_loss_and_grad_budget(
            m,
            mbs,
            ce_loss_fn=_ce,
            aux_specs=[
                pg.AuxHeadProbeSpec(
                    name="aux_inflated",
                    loss_fn=_aux,
                    weight=5.0,
                    trigger_prob=1.0,
                    head_module=m.aux,
                )
            ],
            is_warm_start=False,
        )

    # Fail case 2: warm-start CE ceiling > 2.5
    with pytest.raises(pg.PrelaunchGateError, match="Warm-Start Ceiling"):
        pg.check_loss_and_grad_budget(
            m,
            mbs,
            ce_loss_fn=lambda x: _ce(x) + 3.0,
            is_warm_start=True,
        )


# ---------------------------------------------------------------------------
# Gate 1.4: Optimizer + EMA Coverage, Padding/NC, Bit-Exact EMA Swap/Restore
# ---------------------------------------------------------------------------


def test_gate14_optimizer_ema_coverage_padding_nc_and_swap_restore() -> None:
    torch.manual_seed(11)
    model = _make_tiny_v2(use_upgear_head=True, use_system_ribbon_head=True).train()
    opt = train_uni_v2.build_optimizer_v2(
        model,
        optimizer_name="adamw",
        lr=1e-3,
        weight_decay=0.01,
    )
    gpu_ema = uni_omr.GPUEmaShadow(model, decay=0.99, update_every=1)

    cov = pg.check_optimizer_and_ema_coverage(model, opt, gpu_ema)
    assert cov["n_trainable_params"] > 0
    assert cov["ema_keys_checked"] == len(model.state_dict())

    # Lazy optimizer bytes must be > 0 before first step and 0 after step()
    lazy_before = pg.estimate_lazy_optimizer_bytes(opt)
    assert lazy_before > 0

    # bs=2 unequal-length padded + mixed (1 music + 1 NC) batch
    img_mix = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    seq_mix = torch.tensor(
        [_make_valid_music_seq(20), _make_nc_seq(20)],
        dtype=torch.long,
    )
    losses_mix, _ = train_uni_v2.forward_and_loss_v2(
        model,
        img_mix,
        seq_mix,
        upgear_loss_weight=0.1,
        system_ribbon_loss_weight=0.1,
        upgear_targets=_make_synth_upgear_targets(2),
        system_ribbon_targets=_make_synth_ribbon_targets(2),
    )
    for k, v in losses_mix.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all(), f"Non-finite loss {k} on mixed batch"

    opt.zero_grad(set_to_none=True)
    losses_mix["loss"].backward()
    opt.step()
    gpu_ema.update(model, step=1)
    assert pg.estimate_lazy_optimizer_bytes(opt) < lazy_before

    # All-NC batch: finite losses and finite/zero-safe aux losses
    seq_all_nc = torch.tensor([_make_nc_seq(20), _make_nc_seq(20)], dtype=torch.long)
    losses_nc, _ = train_uni_v2.forward_and_loss_v2(
        model,
        img_mix,
        seq_all_nc,
        sys_y_loss_weight=0.1,
        sys_count_loss_weight=0.1,
        staff_seg_loss_weight=0.1,
        stroke_hog_weight=0.1,
    )
    for k, v in losses_nc.items():
        if isinstance(v, torch.Tensor):
            assert torch.isfinite(v).all(), f"Non-finite loss {k} on all-NC batch"

    # Bit-exact gpu_ema swap/restore
    live_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        saved_live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(gpu_ema.shadow, strict=True)
        model.load_state_dict(saved_live, strict=True)
    for k, v in model.state_dict().items():
        assert torch.equal(v, live_before[k]), f"EMA swap/restore drifted on {k}"


# ---------------------------------------------------------------------------
# Gate 1.6: Phase-Warp Delayed-Bug Smoke
# ---------------------------------------------------------------------------


def test_gate16_phase_warp_schedules_hpo_qat_cass_g11_and_transpose() -> None:
    torch.manual_seed(19)
    # 1. prefix_corrupt active + TagInsertEditorHead uses unmasked orig_tgt_out_raw
    model = _make_tiny_v2(
        use_tag_insert_editor=True,
        g11_enable_style_adv_head=True,
    ).train()
    img = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    seq = torch.tensor([_make_valid_music_seq(24), _make_valid_music_seq(24)], dtype=torch.long)

    losses_pc, _ = train_uni_v2.forward_and_loss_v2(
        model,
        img,
        seq,
        prefix_corrupt_prob=1.0,
        tag_insert_loss_weight=0.15,
        cass_prob=1.0,
        g11_style_adv_weight=0.05,
        g11_train_progress=1.0,
        domains=["printed", "hw"],
    )
    assert torch.isfinite(losses_pc["loss"])
    assert "tag_insert_loss" in losses_pc and torch.isfinite(losses_pc["tag_insert_loss"])

    # 2. QATInt4ControllerV2 toggle -> 1 forward+backward -> clean restore
    qat_ctrl = model.attach_qat_int4(block_size=32, enabled=True)
    try:
        model.zero_grad(set_to_none=True)
        losses_qat, _ = train_uni_v2.forward_and_loss_v2(model, img[:1], seq[:1])
        assert torch.isfinite(losses_qat["loss"])
        losses_qat["loss"].backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    finally:
        qat_ctrl.disable()
        qat_ctrl.detach()
        model.zero_grad(set_to_none=True)
    assert not qat_ctrl.enabled

    # 3. WSD cooldown + lr_coupled_ema must NOT freeze EMA above 0.999
    total_steps, warmup_steps, wsd_frac = 10000, 500, 0.25
    decay_start, decay_steps = uni_omr.wsd_decay_bounds(total_steps, warmup_steps, wsd_frac)
    for frac in (0.5, 0.9):
        st = decay_start + int(round(frac * decay_steps))
        cur_lr = uni_omr._lr_for_step(
            st,
            total_steps,
            base_lr=3e-4,
            warmup_steps=warmup_steps,
            schedule="wsd",
            wsd_decay_frac=wsd_frac,
        )
        d = train_uni_v2.compute_ema_decay_for_step(
            step=st,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            base_decay=0.997,
            cooldown_decay=0.990,
            schedule="wsd",
            wsd_decay_frac=wsd_frac,
            lr_coupled=True,
            cur_lr=cur_lr,
            max_lr=3e-4,
        )
        assert d < 0.999, f"EMA froze at {d} during WSD cooldown (step={st})"

    # 4. OnlineHPOController step with pure CE loss + state_dict round-trip
    hpo = online_hpo.OnlineHPOController(
        bucket_weights={"printed": 0.5, "hw": 0.5},
        arms=("buckets", "lr_mult"),
        enable_bandit=False,
    )
    dec = hpo.step(
        step=500,
        val_loss=0.42,
        bucket_val_losses={"printed": 0.35, "hw": 0.55},
        train_loss=float(losses_pc["ce_loss"].detach().item()),
    )
    assert "bucket_weights" in dec
    sd = hpo.state_dict()
    hpo2 = online_hpo.OnlineHPOController(
        bucket_weights={"printed": 0.5, "hw": 0.5},
        arms=("buckets", "lr_mult"),
        enable_bandit=False,
    )
    hpo2.load_state_dict(sd)
    assert hpo2.bucket_weights == pytest.approx(hpo.bucket_weights)

    # 5. <transpose> abbreviated orchestral fixture (Cl., Hn., Tpt., <NO_PART_NAME> w/ differing sibling keys)
    for abbr in ("Cl.", "Hn.", "Tpt."):
        toks = [
            "<schema:full>",
            "<part_name>",
            abbr,
            "</text_span>",
            "clef-G-2",
            "key+2",
            "<transpose>",
            "-1",
            "-2",
            "time-4-4",
            "C",
            "4",
            "quarter",
            "bar",
        ]
        out_toks = bekern_canon.strip_unobservable_transpose_tokens(toks)
        assert "<transpose>" in out_toks, f"Chromatic <transpose> wrongly stripped for {abbr!r}"

    # <NO_PART_NAME> with differing sibling key signatures must also retain <transpose>
    toks_sibling = [
        "<schema:full>",
        "clef-G-2",
        "key+0",
        "time-4-4",
        "<staff>",
        "clef-G-2",
        "key+2",
        "<transpose>",
        "-1",
        "-2",
        "time-4-4",
        "C",
        "4",
        "quarter",
        "bar",
    ]
    out_sib = bekern_canon.strip_unobservable_transpose_tokens(toks_sibling)
    assert "<transpose>" in out_sib, "Chromatic <transpose> wrongly stripped with differing sibling keys"


# ---------------------------------------------------------------------------
# Gate 1.7: InLoopCircuitBreaker & check_tensors_finite
# ---------------------------------------------------------------------------


class _FakeGradScaler:
    def __init__(self, scale: float) -> None:
        self._scale = scale

    def get_scale(self) -> float:
        return self._scale


def test_gate17_circuit_breaker_and_tensor_finiteness() -> None:
    # 1. Consecutive loss-breach streak (>= 20 aborts; reset on healthy step does not)
    cb = pg.InLoopCircuitBreaker(
        [pg.HeadBreakerConfig(name="aux_a", trigger_prob=1.0, detached=False)],
        is_warm_start=True,
        loss_breach_streak_limit=20,
    )
    ce = torch.tensor(0.8)
    for _ in range(19):
        cb.record_step(
            ce_loss=ce,
            head_weighted_losses={"aux_a": torch.tensor(0.9)},  # > 0.50 * 0.8
            head_grad_norms={"aux_a": torch.tensor(0.1)},
        )
    # Healthy step resets streak
    cb.record_step(
        ce_loss=ce,
        head_weighted_losses={"aux_a": torch.tensor(0.1)},
        head_grad_norms={"aux_a": torch.tensor(0.1)},
    )
    rep = cb.check_at_log(step=20, platform="linux")
    assert rep["heads"]["aux_a"]["loss_breach_streak"] == 0

    for _ in range(20):
        cb.record_step(
            ce_loss=ce,
            head_weighted_losses={"aux_a": torch.tensor(0.9)},
            head_grad_norms={"aux_a": torch.tensor(0.1)},
        )
    with pytest.raises(pg.CircuitBreakerTripped, match="breaching"):
        cb.check_at_log(step=40, platform="linux")

    # 2. Zero-grad streak >= 20 aborts
    cb_zg = pg.InLoopCircuitBreaker(
        [pg.HeadBreakerConfig(name="aux_zg", trigger_prob=1.0, detached=True)],
        zero_grad_streak_limit=20,
    )
    for _ in range(20):
        cb_zg.record_step(
            ce_loss=ce,
            head_weighted_losses={"aux_zg": torch.tensor(0.1)},
            head_grad_norms={"aux_zg": torch.tensor(0.0)},
        )
    with pytest.raises(pg.CircuitBreakerTripped, match="zero/non-finite grad"):
        cb_zg.check_at_log(step=20, platform="linux")

    # 3. Starvation abort: active_steps == 0 past max(200, ceil(20 / p_i))
    cb_starve = pg.InLoopCircuitBreaker(
        [pg.HeadBreakerConfig(name="jepa", trigger_prob=0.125, head_start_step=0)],
        resume_step=100,
    )
    # Horizon = max(200, ceil(20/0.125)) = 200; step 299 -> elapsed 199 (ok), step 300 -> elapsed 200 (abort)
    cb_starve.check_at_log(step=299, platform="linux")
    with pytest.raises(pg.CircuitBreakerTripped, match="starved"):
        cb_starve.check_at_log(step=300, platform="linux")

    # 4. Non-finite streak >= 3 + FP16 GradScaler exemption while get_scale() > 1.0
    cb_nf = pg.InLoopCircuitBreaker([], nonfinite_streak_limit=3)
    scaler_hi = _FakeGradScaler(1024.0)
    for _ in range(5):
        cb_nf.record_step(
            ce_loss=ce,
            is_nonfinite_loss=False,
            is_nonfinite_grad=True,
            grad_scaler=scaler_hi,
        )
    assert cb_nf.check_at_log(step=5, platform="linux")["nonfinite_streak"] == 0

    scaler_lo = _FakeGradScaler(1.0)
    for _ in range(3):
        cb_nf.record_step(
            ce_loss=ce,
            is_nonfinite_loss=False,
            is_nonfinite_grad=True,
            grad_scaler=scaler_lo,
        )
    with pytest.raises(pg.CircuitBreakerTripped, match="consecutive non-finite"):
        cb_nf.check_at_log(step=8, platform="linux")

    # 5. Windows WDDM VRAM guard (13.8 GiB)
    cb_vram = pg.InLoopCircuitBreaker([])
    cb_vram.check_at_log(step=10, platform="win32", vram_bytes_override=int(13.5 * 1024**3))
    with pytest.raises(pg.CircuitBreakerTripped, match="Windows WDDM VRAM Guard"):
        cb_vram.check_at_log(step=10, platform="win32", vram_bytes_override=int(14.0 * 1024**3))
    # Ignored on Linux
    cb_vram.check_at_log(step=10, platform="linux", vram_bytes_override=int(24.0 * 1024**3))

    # 6. check_tensors_finite
    clean_sd = {"w": torch.ones(4, 4), "nested": {"b": torch.zeros(4)}}
    assert pg.check_tensors_finite(clean_sd) == 2
    bad_sd = {"w": torch.tensor([1.0, float("nan")])}
    with pytest.raises(pg.PrelaunchGateError, match="Non-finite"):
        pg.check_tensors_finite(bad_sd)


# ---------------------------------------------------------------------------
# Gate 2.2 / 2.3 / 2.4: Logit Parity, Post-Rewind KV-Slice, Stage Hooks, Loop Guards
# ---------------------------------------------------------------------------


def test_gate22_23_24_fp32_logit_parity_stage_hooks_and_loop_guards() -> None:
    torch.manual_seed(123)
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        model = _make_tiny_v2(
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            n_dec_layers=2,
            use_query_spatial_bias=True,
            use_scale_id_emb=True,
        ).eval()
        img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
        prefix_ids = _make_valid_music_seq(18)[:-1]  # 17 tokens
        t_in = torch.tensor([prefix_ids], dtype=torch.long)

        # Stage-scoped hook counters
        enc_router_calls = 0
        dec_qbias_calls = 0

        def _enc_hook(_m: nn.Module, _inp: Any, _out: Any) -> None:
            nonlocal enc_router_calls
            enc_router_calls += 1

        def _dec_hook(_m: nn.Module, _inp: Any, _out: Any) -> None:
            nonlocal dec_qbias_calls
            dec_qbias_calls += 1

        handles = []
        for mod in model.encoder.modules():
            if isinstance(mod, uni_omr_v2.InkTokenRouterV2):
                handles.append(mod.register_forward_hook(_enc_hook))
        for mod in model.dec_layers.modules():
            if isinstance(mod, upgear_ribbon_head.QueryBoundedSpatialBias):
                handles.append(mod.register_forward_hook(_dec_hook))

        try:
            with torch.no_grad():
                # Full teacher-forced forward
                tf_out = model(img, t_in, return_aux=False, return_mtp=False)
                tf_logits = tf_out["logits"][0]  # (T, V)

                # Step-by-step KV-cached decode via _decode_tokens_impl
                mem, _, rinfo = model.encode_image(img, return_aux=False)
                kv = model.precompute_cross_kv(mem, coord_feat=rinfo.get("coord_feat"))
                extra = {}
                if rinfo.get("mem_y_norm") is not None:
                    extra["mem_y_norm"] = rinfo["mem_y_norm"]
                step_logits: List[torch.Tensor] = []
                for tok in prefix_ids:
                    lg, _, _, _, kv = model._decode_tokens_impl(
                        torch.tensor([[tok]], dtype=torch.long),
                        memory=None,
                        past_kvs=kv,
                        use_cache=True,
                        out_extra=extra,
                    )
                    step_logits.append(lg[0, -1])
                step_mat = torch.stack(step_logits, dim=0)

                diff = (tf_logits - step_mat).abs()
                assert float(diff.max().item()) <= 1e-3
                assert float(diff.mean().item()) <= 1e-4

                # Post-rewind KV-slice parity against fresh forward on rewound prefix
                rewind_len = 8
                kv_rewound = model._slice_music_prefix_kvs(kv, 0, rewind_len)
                lg_rw, _, _, _, _ = model._decode_tokens_impl(
                    torch.tensor([[prefix_ids[rewind_len]]], dtype=torch.long),
                    memory=None,
                    past_kvs=kv_rewound,
                    use_cache=True,
                    out_extra=extra,
                )
                tf_rw = model(img, t_in[:, : rewind_len + 1], return_aux=False, return_mtp=False)["logits"][0, -1]
                assert float((lg_rw[0, -1] - tf_rw).abs().max().item()) <= 1e-3

                assert enc_router_calls > 0, "InkTokenRouterV2 hook never fired in encoder stage"
                assert dec_qbias_calls > 0, "QueryBoundedSpatialBias hook never fired in decode stage"

                # Also verify stage hooks fire during generate_with_bar_kv_rewind
                enc_router_calls = 0
                dec_qbias_calls = 0
                bar_kv_rewind.generate_with_bar_kv_rewind(
                    model,
                    img,
                    max_len=8,
                    cfg=bar_kv_rewind.BarRewindConfig(enabled=True),
                    use_grammar=True,
                    scale_id=torch.tensor([0], dtype=torch.long),
                    y_range_norm=torch.tensor([[0.0, 1.0]], dtype=torch.float32),
                )
                assert enc_router_calls > 0
                assert dec_qbias_calls > 0
        finally:
            for h in handles:
                h.remove()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    # Gate 2.4: zero_bar_eos rejects content-free bars & grammar Guard 0b catches 1-voice percussion loops
    assert not bar_kv_rewind._has_note_content(["</text_span>", "<staff>", "bar"])
    assert not bar_kv_rewind._has_note_content(["</text_span>", "bar-rest", "bar"])
    assert bar_kv_rewind._has_note_content(["C", "4", "quarter", "bar"])

    st = grammar.PrefixState(allow_percussion_tab=True)
    perc_bar = ["unpitched", "quarter", "C", "4", "unpitched", "quarter", "C", "4", "bar"]
    for tok in ["clef-p-2", "time-2-4"] + perc_bar * (grammar.SINGLE_VOICE_BAR_HASH_CONSEC_LIMIT + 1):
        st.step(tok)
    assert st.sv_bar_consec >= grammar.SINGLE_VOICE_BAR_HASH_CONSEC_LIMIT
    assert st.bar_repeat_forbidden_tok == "unpitched"


# ---------------------------------------------------------------------------
# Gate 2.5: 1-Page End-to-End Mock-OCR -> Rust Smoke (< 50ms)
# ---------------------------------------------------------------------------


class _EmptyMockOCRBackend:
    name = "mock_empty_ocr"

    def recognize_crop(self, crop_rgb: np.ndarray, *, is_handwritten: bool = False) -> Tuple[str, float]:
        return "", 0.0


def test_gate25_mock_ocr_to_rust_smoke() -> None:
    t0 = time.perf_counter()
    canonical_tokens = [
        "<schema:full>",
        "clef-G-2",
        "key+0",
        "time-4-4",
        "<sys_lyr>",
        "v=1",
        "@0",
        "lyr-s",
        "</text_span>",
        "C",
        "4",
        "quarter",
        "D",
        "4",
        "quarter",
        "E",
        "4",
        "quarter",
        "F",
        "4",
        "quarter",
        "bar",
    ]
    img_rgb = np.full((128, 128, 3), 255, dtype=np.uint8)
    ocr_regions = [
        {
            "label": "lyric",
            "bbox": [0.1, 0.4, 0.9, 0.5],
            "conf": 0.92,
            "sys_idx": 0,
        }
    ]
    refined, stats = ocr_bridge.refine_bekern_with_ocr(
        canonical_tokens,
        img_rgb,
        ocr_regions,
        _EmptyMockOCRBackend(),
        use_page_det=False,
        sys_y_norms=[0.35],
    )
    # In-bounds bbox check & zero <lyric> emitted on empty mock OCR
    for reg in ocr_regions:
        x0, y0, x1, y1 = reg["bbox"]
        assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0
    assert "<lyric>" not in refined
    assert stats["backend_name"] == "mock_empty_ocr"

    # Check prebuilt assembly-serialize[.exe] if available, else Python bekern_canon fallback
    repo_root = _THIS_DIR.parent.parent
    exe_candidates = [
        repo_root / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize.exe",
        repo_root / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize",
        repo_root / "converter" / "assembly-serialize" / "target" / "debug" / "assembly-serialize.exe",
        repo_root / "converter" / "assembly-serialize" / "target" / "debug" / "assembly-serialize",
    ]
    exe = next((p for p in exe_candidates if p.is_file()), None)
    if exe is not None:
        proc = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=5)
        assert proc.returncode == 0
    else:
        canon = bekern_canon.canonicalize_bekern_tokens(refined)
        assert len(canon) > 0
    assert (time.perf_counter() - t0) < 2.0


# ---------------------------------------------------------------------------
# Gate 4.1, Gate 1.5, Gate 3: Head-Bundle Guard, Ckpt Integrity, Canary Startup
# ---------------------------------------------------------------------------


def test_gate41_head_bundle_guard_and_fields() -> None:
    cfg_fields = {f.name for f in dataclasses.fields(uni_omr_v2.UniOMRv2Config)}
    assert len(pg.BACKBONE_ATTACHED_CFG_ATTRS) == 16
    assert set(pg.BACKBONE_ATTACHED_CFG_ATTRS) <= cfg_fields

    parent = uni_omr_v2.UniOMRv2Config()
    # Exempt when parent_cfg is None (from scratch)
    r_scratch = pg.check_head_bundle_guard(parent, None, steps=10000)
    assert r_scratch["exempt"] is True

    # Exempt when steps < 4000
    child_two = dataclasses.replace(
        parent, use_query_spatial_bias=True, enable_staff_rectifier=True
    )
    r_short = pg.check_head_bundle_guard(child_two, parent, steps=2000)
    assert r_short["exempt"] is True

    # Single added head allowed at >= 4000 steps
    child_one = dataclasses.replace(parent, use_query_spatial_bias=True)
    r_one = pg.check_head_bundle_guard(child_one, parent, steps=5000)
    assert r_one["added_heads"] == ["use_query_spatial_bias"]

    # >1 added head refused without override
    with pytest.raises(pg.PrelaunchGateError, match="Head-Bundle Guard"):
        pg.check_head_bundle_guard(child_two, parent, steps=5000)

    # Allowed with explicit override
    r_ov = pg.check_head_bundle_guard(
        child_two, parent, steps=5000, allow_multi_head_bundle=True
    )
    assert r_ov["allowed_override"] is True


def test_gate15_ckpt_load_integrity_and_gate3_canary_startup(tmp_path: Path) -> None:
    vocab = ["a", "b", "c"]
    # Exact match passes
    r_ok = pg.check_ckpt_load_integrity(
        {"vocab": vocab},
        vocab,
        missing_keys=["upgear_head.fc.weight"],
        unexpected_keys=["sys_y_head.proj.weight"],
        shape_skipped=[],
        is_resume=True,
    )
    assert r_ok["vocab_status"] == "exact_match"

    # Prefix expansion allowed on --init-from, rejected on --resume
    r_exp = pg.check_ckpt_load_integrity(
        {"vocab": ["a", "b"]},
        vocab,
        missing_keys=[],
        unexpected_keys=["tag_insert_editor.op_head.weight"],  # optional head disabled on init-from
        shape_skipped=[],
        is_resume=False,
    )
    assert r_exp["vocab_status"] == "prefix_expand(2->3)"

    with pytest.raises(pg.PrelaunchGateError, match="Vocab Integrity"):
        pg.check_ckpt_load_integrity(
            {"vocab": ["a", "b"]}, vocab, [], [], [], is_resume=True
        )

    with pytest.raises(pg.PrelaunchGateError, match="Shape Integrity"):
        pg.check_ckpt_load_integrity(
            {"vocab": vocab}, vocab, [], [], ["lm_head.weight"], is_resume=False
        )

    # Gate 3: LF-normalized SHA-256 invariance & 12-row canary verification
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for i in range(12):
        p = img_dir / f"c{i:02d}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n")
        rows.append(
            {
                "id": f"canary_{i:02d}",
                "image": f"imgs/c{i:02d}.png",
                "dhash64": f"{i:016x}",
                "phash_dct": f"{i+1:016x}",
            }
        )
    lf_text = "\n".join(json.dumps(r) for r in rows) + "\n"
    crlf_text = lf_text.replace("\n", "\r\n")
    m_lf = tmp_path / "canary_lf.jsonl"
    m_crlf = tmp_path / "canary_crlf.jsonl"
    m_lf.write_bytes(lf_text.encode("utf-8"))
    m_crlf.write_bytes(crlf_text.encode("utf-8"))

    sha_lf = pg.compute_lf_sha256(m_lf)
    sha_crlf = pg.compute_lf_sha256(m_crlf)
    assert sha_lf == sha_crlf

    res = pg.verify_canary_manifest_at_startup(
        m_crlf, canary_root=tmp_path, expected_sha256=sha_lf
    )
    assert res["n_rows"] == 12

    # Wrong SHA-256 must fail
    with pytest.raises(pg.PrelaunchGateError, match="SHA-256 mismatch"):
        pg.verify_canary_manifest_at_startup(
            m_lf, canary_root=tmp_path, expected_sha256="0" * 64
        )


# ---------------------------------------------------------------------------
# Tier B Orchestrator Smoke & Conftest CLI Options
# ---------------------------------------------------------------------------


def test_tier_b_run_prelaunch_gate_and_conftest_options(request: pytest.FixtureRequest) -> None:
    # Verify conftest.py registered --recipe, --stage, --platform with valid defaults
    assert request.config.getoption("--recipe") == "iter38"
    assert request.config.getoption("--stage") == "s2_full"
    assert request.config.getoption("--platform") == "local"

    torch.manual_seed(99)
    model = _make_tiny_v2(use_upgear_head=True).train()
    opt = train_uni_v2.build_optimizer_v2(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.01)
    gpu_ema = uni_omr.GPUEmaShadow(model, decay=0.99, update_every=1)

    # Exempt when steps < 1000
    r_short = pg.run_prelaunch_gate(model=model, opt=opt, gpu_ema=gpu_ema, steps=500)
    assert r_short["skipped"] is True

    # Exempt in utility modes
    r_dry = pg.run_prelaunch_gate(model=model, opt=opt, gpu_ema=gpu_ema, steps=5000, dry_run=True)
    assert r_dry["skipped"] is True

    # Explicit escape hatch logs unsafe_skip=True
    r_skip = pg.run_prelaunch_gate(
        model=model, opt=opt, gpu_ema=gpu_ema, steps=5000, unsafe_skip_prelaunch_gate=True
    )
    assert r_skip["skipped"] is True and r_skip["unsafe_skip"] is True

    # Active Tier B run on tiny model with 2 microbatches + UpgearHead stop-grad probe
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    seq = torch.tensor([_make_valid_music_seq(20)], dtype=torch.long)

    def _ce_fn(mb: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        im, sq = mb
        losses, _ = train_uni_v2.forward_and_loss_v2(model, im, sq)
        return losses["ce_loss"]

    def _ug_probe() -> torch.Tensor:
        out = model(img, seq[:, :-1], return_aux=True, return_mtp=False)
        return upgear_ribbon_head.compute_upgear_loss(
            out["upgear_pred"], **_make_synth_upgear_targets(1)
        )

    rep = pg.run_prelaunch_gate(
        model=model,
        opt=opt,
        gpu_ema=gpu_ema,
        steps=5000,
        parent_cfg=model.cfg,
        detached_probes=[("upgear_head", model.upgear_head, _ug_probe)],
        microbatches=[(img, seq), (img, seq)],
        ce_loss_fn=_ce_fn,
        is_warm_start=False,
    )
    assert rep["skipped"] is False
    assert rep["opt_ema_coverage"]["n_trainable_params"] > 0
    assert len(rep["stop_grad"]) == 1
    assert rep["stop_grad"][0]["shared_max_grad"] == 0.0
    assert rep["budget"]["n_microbatches"] == 2


# ---------------------------------------------------------------------------
# Gate 3b: In-Process OMR-Only Canary Runner (run_internal_canary12)
# ---------------------------------------------------------------------------


def _write_tiny_canary_png(path: Path, size: Tuple[int, int] = (32, 32)) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(255, 255, 255)).save(path)


class _StubCanaryTokenizer:
    def __init__(self, id_to_tok: Dict[int, str]) -> None:
        self._id_to_tok = dict(id_to_tok)
        self.tok_to_id = {v: k for k, v in id_to_tok.items()}

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> List[str]:
        out: List[str] = []
        for raw_i in ids:
            t = self._id_to_tok.get(int(raw_i))
            if t is None:
                continue
            if skip_special and t in ("<bos>", "<pad>", "<eos>"):
                if t == "<eos>":
                    break
                continue
            out.append(t)
        return out


class _StubCanaryModel(nn.Module):
    def __init__(self, outputs: Sequence[Sequence[int]], *, raise_on_idx: Optional[int] = None) -> None:
        super().__init__()
        self.cfg = uni_omr_v2.UniOMRv2Config(d_model=32, n_heads=2, n_kv_heads=1, n_dec_layers=1)
        self.dummy = nn.Parameter(torch.zeros(1))
        self._outputs = [list(seq) for seq in outputs]
        self._call_idx = 0
        self._raise_on_idx = raise_on_idx
        self.observed_training_flags: List[bool] = []
        self.observed_inference_mode: List[bool] = []

    def generate(self, images: torch.Tensor, max_len: int = 512, return_text_spans: bool = False) -> torch.Tensor:
        del images, return_text_spans
        idx = self._call_idx
        self._call_idx += 1
        self.observed_training_flags.append(bool(self.training))
        self.observed_inference_mode.append(bool(torch.is_inference_mode_enabled()))
        if self._raise_on_idx is not None and idx == self._raise_on_idx:
            raise RuntimeError("injected stub decode failure")
        seq = self._outputs[idx % len(self._outputs)][:max_len]
        return torch.tensor([seq], dtype=torch.long)


def _make_stub_canary_fixture(
    tmp_path: Path,
    *,
    music_bekerns: Sequence[str],
    n_nc: int = 1,
) -> Tuple[Path, _StubCanaryTokenizer]:
    vocab = [
        "<pad>",
        "<bos>",
        "<eos>",
        "clef-G-2",
        "key+0",
        "time-4-4",
        "C",
        "4",
        "quarter",
        "=",
        "<no_music>",
        "D",
    ]
    tok = _StubCanaryTokenizer({i: t for i, t in enumerate(vocab)})
    rows: List[Dict[str, Any]] = []
    for i, bk in enumerate(music_bekerns):
        rel = f"imgs/m_{i:02d}.png"
        _write_tiny_canary_png(tmp_path / rel)
        rows.append(
            {
                "page_id": f"music_{i:02d}",
                "canary_bucket": "printed",
                "image": rel,
                "bekern": bk,
                "is_neg_control": False,
            }
        )
    for j in range(n_nc):
        rel = f"imgs/nc_{j:02d}.png"
        _write_tiny_canary_png(tmp_path / rel)
        rows.append(
            {
                "page_id": f"nc_{j:02d}",
                "canary_bucket": "neg_control",
                "image": rel,
                "bekern": "",
                "is_neg_control": True,
            }
        )
    mpath = tmp_path / "canary_test.jsonl"
    mpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return mpath, tok


def test_run_internal_canary12_pass_metrics_and_out_json(tmp_path: Path) -> None:
    bk = "clef-G-2 key+0 time-4-4 C 4 quarter ="
    mpath, tok = _make_stub_canary_fixture(tmp_path, music_bekerns=[bk, bk], n_nc=1)
    t2i = tok.tok_to_id
    music_ids = [t2i["<bos>"]] + [t2i[t] for t in bk.split()] + [t2i["<eos>"]]
    nc_ids = [t2i["<bos>"], t2i["<no_music>"], t2i["<eos>"]]

    model = _StubCanaryModel([music_ids, music_ids, nc_ids]).train()
    out_json = tmp_path / "canary_result.json"
    out_jsonl = tmp_path / "canary_results.jsonl"

    res = pg.run_internal_canary12(
        model,
        tok,
        mpath,
        torch.device("cpu"),
        max_new_tokens=64,
        out_json=out_json,
    )
    assert model.training is True
    assert model.observed_training_flags == [False, False, False]
    assert model.observed_inference_mode == [True, True, True]
    assert res["passed"] is True
    assert res["reason"] == "ok"
    assert res["n_pages"] == 3
    assert res["n_music_pages"] == 2
    assert res["n_nc_pages"] == 1
    assert res["norm_edit_sim"] == pytest.approx(1.0)
    assert res["token_acc_proxy"] == pytest.approx(1.0)
    assert res["zero_bar_rate"] == pytest.approx(0.0)
    assert res["nc_pass_rate"] == pytest.approx(1.0)
    assert res["repeat_loop_rate"] == pytest.approx(0.0)
    assert res["mean_len"] > 0.0
    assert res["elapsed_sec"] >= 0.0
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["passed"] is True

    # JSONL appends two separate records across calls
    pg.run_internal_canary12(model, tok, mpath, torch.device("cpu"), max_new_tokens=64, out_json=out_jsonl, step=500)
    pg.run_internal_canary12(model, tok, mpath, torch.device("cpu"), max_new_tokens=64, out_json=out_jsonl, step=1000)
    lines = [ln for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert json.loads(lines[0])["step"] == 500
    assert json.loads(lines[1])["step"] == 1000


def test_run_internal_canary12_red_flag_aborts(tmp_path: Path) -> None:
    bk = "clef-G-2 key+0 time-4-4 C 4 quarter ="
    mpath, tok = _make_stub_canary_fixture(tmp_path, music_bekerns=[bk, bk], n_nc=2)
    t2i = tok.tok_to_id
    good_music = [t2i["<bos>"]] + [t2i[t] for t in bk.split()] + [t2i["<eos>"]]
    zero_bar_music = [t2i["<bos>"], t2i["clef-G-2"], t2i["C"], t2i["4"], t2i["quarter"], t2i["<eos>"]]
    nc_empty = [t2i["<bos>"], t2i["<eos>"]]
    nc_hallucinated = [t2i["<bos>"], t2i["C"], t2i["4"], t2i["quarter"], t2i["="], t2i["<eos>"]]
    loop_seq = [t2i["<bos>"]] + [t2i["C"], t2i["4"], t2i["quarter"], t2i["="]] * 5 + [t2i["<eos>"]]

    # 1. zero_bar_rate >= 0.50 (1/2 music pages have 0 barlines)
    m_zb = _StubCanaryModel([zero_bar_music, good_music, nc_empty, nc_empty]).train()
    r_zb = pg.run_internal_canary12(m_zb, tok, mpath, torch.device("cpu"))
    assert r_zb["passed"] is False
    assert r_zb["zero_bar_rate"] == pytest.approx(0.5)
    assert "zero_bar_rate" in r_zb["reason"]
    assert m_zb.training is True

    # 2. nc_pass_rate < 0.50 (0/2 NC pages pass)
    m_nc = _StubCanaryModel([good_music, good_music, nc_hallucinated, nc_hallucinated]).train()
    r_nc = pg.run_internal_canary12(m_nc, tok, mpath, torch.device("cpu"))
    assert r_nc["passed"] is False
    assert r_nc["nc_pass_rate"] == pytest.approx(0.0)
    assert "nc_pass_rate" in r_nc["reason"]

    # 3. repeat_loop_rate >= 0.50 (2/4 pages hit loop)
    m_lp = _StubCanaryModel([loop_seq, loop_seq, nc_empty, nc_empty]).train()
    r_lp = pg.run_internal_canary12(m_lp, tok, mpath, torch.device("cpu"))
    assert r_lp["passed"] is False
    assert r_lp["repeat_loop_rate"] == pytest.approx(0.5)
    assert "repeat_loop_rate" in r_lp["reason"]

    # 4. model.train() restored even if decode raises
    m_err = _StubCanaryModel([good_music], raise_on_idx=1).train()
    with pytest.raises(RuntimeError, match="injected stub decode failure"):
        pg.run_internal_canary12(m_err, tok, mpath, torch.device("cpu"))
    assert m_err.training is True


def test_run_internal_canary12_tiny_v2_query_spatial_bias(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _make_tiny_v2(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_dec_layers=1,
        use_query_spatial_bias=True,
    ).train()

    _write_tiny_canary_png(tmp_path / "m0.png", size=(64, 64))
    _write_tiny_canary_png(tmp_path / "nc0.png", size=(64, 64))
    mpath = tmp_path / "tiny_v2_canary.jsonl"
    mpath.write_text(
        "\n".join(
            [
                json.dumps({"page_id": "m0", "image": "m0.png", "bekern": "clef-G-2 C 4 quarter bar", "is_neg_control": False}),
                json.dumps({"page_id": "nc0", "image": "nc0.png", "bekern": "", "is_neg_control": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    qbias_calls = 0

    def _qbias_hook(_m: nn.Module, _inp: Any, _out: Any) -> None:
        nonlocal qbias_calls
        qbias_calls += 1

    handles = [
        mod.register_forward_hook(_qbias_hook)
        for mod in model.dec_layers.modules()
        if isinstance(mod, upgear_ribbon_head.QueryBoundedSpatialBias)
    ]
    assert handles, "Expected QueryBoundedSpatialBias module on tiny v2 model"
    try:
        res = pg.run_internal_canary12(
            model,
            bekern_full,
            mpath,
            torch.device("cpu"),
            max_new_tokens=6,
        )
    finally:
        for h in handles:
            h.remove()

    assert qbias_calls > 0
    assert model.training is True
    assert res["n_pages"] == 2


def test_train_uni_v2_canary_hook_wiring_and_fallback(tmp_path: Path) -> None:
    bk = "clef-G-2 key+0 time-4-4 C 4 quarter ="
    mpath, tok = _make_stub_canary_fixture(tmp_path, music_bekerns=[bk], n_nc=1)
    t2i = tok.tok_to_id
    good_music = [t2i["<bos>"]] + [t2i[t] for t in bk.split()] + [t2i["<eos>"]]
    zero_bar_music = [t2i["<bos>"], t2i["C"], t2i["4"], t2i["quarter"], t2i["<eos>"]]
    nc_empty = [t2i["<bos>"], t2i["<eos>"]]

    # 1. Missing manifest on stripped CI box -> graceful fallback returning None & restoring model.train()
    m_missing = _StubCanaryModel([good_music, nc_empty]).train()
    res_missing = train_uni_v2._run_inprocess_canary_hook(
        model=m_missing,
        cfg=m_missing.cfg,
        manifest_path=tmp_path / "does_not_exist.jsonl",
        device=torch.device("cpu"),
        step=500,
    )
    assert res_missing is None
    assert m_missing.training is True

    # 2. Manifest present but images absent on stripped CI box -> graceful fallback returning None
    mpath_no_img = tmp_path / "no_imgs.jsonl"
    mpath_no_img.write_text(
        json.dumps({"page_id": "x", "image": "missing_dir/x.png", "bekern": bk, "is_neg_control": False}) + "\n",
        encoding="utf-8",
    )
    res_no_img = train_uni_v2._run_inprocess_canary_hook(
        model=m_missing,
        cfg=m_missing.cfg,
        manifest_path=mpath_no_img,
        device=torch.device("cpu"),
        step=500,
    )
    assert res_no_img is None
    assert m_missing.training is True

    # 3. Wired hook passes via fake pg_mod wrapping pg.run_internal_canary12 with stub tokenizer
    class _PgProxy:
        CircuitBreakerTripped = pg.CircuitBreakerTripped

        @staticmethod
        def run_internal_canary12(model: nn.Module, _tok: Any, canary_path: Path, device: torch.device, **kw: Any) -> Dict[str, Any]:
            return pg.run_internal_canary12(model, tok, canary_path, device, **kw)

    out_dir = tmp_path / "run_out"
    m_pass = _StubCanaryModel([good_music, nc_empty]).train()
    res_pass = train_uni_v2._run_inprocess_canary_hook(
        model=m_pass,
        cfg=m_pass.cfg,
        manifest_path=mpath,
        device=torch.device("cpu"),
        step=500,
        out_dir=out_dir,
        max_dim=64,
        max_new_tokens=32,
        pg_mod=_PgProxy,
    )
    assert res_pass is not None and res_pass["passed"] is True
    assert (out_dir / "canary12_results.jsonl").is_file()
    assert m_pass.training is True

    # 4. Red-flag abort raises CircuitBreakerTripped and STILL restores model.train(True)
    m_fail = _StubCanaryModel([zero_bar_music, nc_empty]).train()
    with pytest.raises(pg.CircuitBreakerTripped, match="ABORT"):
        train_uni_v2._run_inprocess_canary_hook(
            model=m_fail,
            cfg=m_fail.cfg,
            manifest_path=mpath,
            device=torch.device("cpu"),
            step=1000,
            out_dir=out_dir,
            max_dim=64,
            max_new_tokens=32,
            pg_mod=_PgProxy,
        )
    assert m_fail.training is True


def test_canary12_default_max_new_tokens_2560_and_seq_len_cap(tmp_path: Path) -> None:
    """Canary12 default max_new_tokens is raised to 2560 (from 512) and capped by cfg.max_dec_len / max_seq_len."""
    import inspect

    assert inspect.signature(pg.run_internal_canary12).parameters["max_new_tokens"].default == 2560
    assert inspect.signature(train_uni_v2._run_inprocess_canary_hook).parameters["max_new_tokens"].default == 2560

    bk_unit = "clef-G-2 key+0 time-4-4 C 4 quarter ="
    bk_long = " ".join(["C", "4", "quarter", "="] * 250)  # 1000 tokens (> 512, < 2560)
    mpath, tok = _make_stub_canary_fixture(tmp_path, music_bekerns=[bk_long], n_nc=1)
    t2i = tok.tok_to_id
    long_ids = [t2i["<bos>"]] + [t2i[t] for t in bk_long.split()] + [t2i["<eos>"]]
    nc_ids = [t2i["<bos>"], t2i["<no_music>"], t2i["<eos>"]]

    # Default run_internal_canary12 (max_new_tokens=2560) must NOT truncate a 1000-token sequence at 512!
    m_full = _StubCanaryModel([long_ids, nc_ids]).train()
    res_full = pg.run_internal_canary12(m_full, tok, mpath, torch.device("cpu"))
    assert res_full["max_new_tokens"] == 2560
    assert res_full["pages"][0]["pred_len"] == 1000
    assert res_full["pages"][0]["norm_edit_sim"] == pytest.approx(1.0)

    # When cfg.max_dec_len (or max_seq_len) < 2560, max_new_tokens is capped cleanly.
    m_capped = _StubCanaryModel([long_ids, nc_ids]).train()
    m_capped.cfg.max_dec_len = 600
    res_capped = pg.run_internal_canary12(m_capped, tok, mpath, torch.device("cpu"))
    assert res_capped["max_new_tokens"] == 600
    assert res_capped["pages"][0]["pred_len"] <= 600

    # Verify _StubCanaryModel fallback with shorter sequence still works when capped via max_seq_len.
    m_seq = _StubCanaryModel([[t2i["<bos>"]] + [t2i[t] for t in bk_unit.split()] + [t2i["<eos>"]], nc_ids]).train()
    m_seq.cfg.max_seq_len = 700
    res_seq = pg.run_internal_canary12(m_seq, tok, mpath, torch.device("cpu"))
    assert res_seq["max_new_tokens"] == 700


# ---------------------------------------------------------------------------
# High-Staff (20+) & Acuity Pre-Launch Contract Gate
# ---------------------------------------------------------------------------


def test_high_staff_and_acuity_contract_parts_and_dim_and_prose() -> None:
    from types import SimpleNamespace

    # 1. online_jit_render=True with hwsim_max_parts < 24 raises PrelaunchGateError
    bad_parts_args = SimpleNamespace(
        online_jit_render=True,
        online_jit_hwsim_max_parts=16,
        fullpage_max_dim=1280,
    )
    with pytest.raises(pg.PrelaunchGateError, match="online_jit_hwsim_max_parts"):
        pg.check_high_staff_and_acuity_contract(bad_parts_args)

    # strict=False reports failure without raising
    rep_non_strict = pg.check_high_staff_and_acuity_contract(bad_parts_args, strict=False)
    assert rep_non_strict["passed"] is False
    assert any("online_jit_hwsim_max_parts" in e for e in rep_non_strict["errors"])

    # 2. online_jit_render=True with hwsim_max_parts >= 24 (24 and 52) passes
    for ok_parts in (24, 52):
        ok_args = SimpleNamespace(
            online_jit_render=True,
            online_jit_hwsim_max_parts=ok_parts,
            fullpage_max_dim=1280,
        )
        rep = pg.check_high_staff_and_acuity_contract(ok_args)
        assert rep["passed"] is True
        assert rep["errors"] == []

    # When online_jit_render=False, hwsim_max_parts < 24 does not fail
    off_jit_args = SimpleNamespace(
        online_jit_render=False,
        online_jit_hwsim_max_parts=16,
        fullpage_max_dim=1024,
    )
    assert pg.check_high_staff_and_acuity_contract(off_jit_args)["passed"] is True

    # 3. fullpage_max_dim < 1024 raises PrelaunchGateError
    bad_dim_args = SimpleNamespace(
        online_jit_render=False,
        online_jit_hwsim_max_parts=52,
        fullpage_max_dim=768,
    )
    with pytest.raises(pg.PrelaunchGateError, match="fullpage_max_dim"):
        pg.check_high_staff_and_acuity_contract(bad_dim_args)

    # 4. ProseLayoutHead trainability check when use_prose_layout_head=True + prose training requested
    class _FakeProseModel(nn.Module):
        def __init__(self, *, has_head: bool = True, trainable: bool = True) -> None:
            super().__init__()
            self.cfg = uni_omr_v2.UniOMRv2Config(
                d_model=64,
                n_heads=4,
                n_kv_heads=2,
                n_dec_layers=1,
                use_prose_layout_head=True,
            )
            self.encoder = nn.Module()
            if has_head:
                head = nn.Linear(8, 4)
                for p in head.parameters():
                    p.requires_grad_(trainable)
                self.encoder.prose_layout_head = head
            else:
                self.encoder.prose_layout_head = None

    prose_args = SimpleNamespace(
        online_jit_render=True,
        online_jit_hwsim_max_parts=52,
        fullpage_max_dim=1536,
        cotrain_prose_head=True,
        train_prose_head_only=False,
    )
    assert pg.check_high_staff_and_acuity_contract(prose_args, model=_FakeProseModel(has_head=True, trainable=True))["passed"] is True

    with pytest.raises(pg.PrelaunchGateError, match="prose_layout_head is missing"):
        pg.check_high_staff_and_acuity_contract(prose_args, model=_FakeProseModel(has_head=False))

    with pytest.raises(pg.PrelaunchGateError, match="no trainable parameters"):
        pg.check_high_staff_and_acuity_contract(prose_args, model=_FakeProseModel(has_head=True, trainable=False))

    # run_prelaunch_gate invokes check_high_staff_and_acuity_contract when args is provided
    tiny = _make_tiny_v2().train()
    opt = train_uni_v2.build_optimizer_v2(tiny, optimizer_name="adamw", lr=1e-3, weight_decay=0.01)
    with pytest.raises(pg.PrelaunchGateError, match="online_jit_hwsim_max_parts"):
        pg.run_prelaunch_gate(model=tiny, opt=opt, steps=5000, args=bad_parts_args)
    rep_gate = pg.run_prelaunch_gate(model=tiny, opt=opt, steps=5000, args=ok_args)
    assert rep_gate["high_staff_acuity_contract"]["passed"] is True


def test_compute_effective_sp_tableaux_52_gear1_fails_gear2_passes() -> None:
    # 52-staff Mussorgsky/Ravel Tableaux conductor score at 300 DPI (2480x3508) and 420 DPI (3508x4960)
    for raw_sp, raw_h, raw_w in (
        (12.0, 3508, 2480),
        (8.5, 3508, 2480),
        (14.5, 4960, 3508),
    ):
        g1_sp = pg.compute_effective_sp(raw_sp, raw_h, raw_w, max_dim=1536, two_gear=False)
        g2_sp = pg.compute_effective_sp(raw_sp, raw_h, raw_w, max_dim=1536, two_gear=True, target_gear2_sp=14.5)
        assert g1_sp < 10.0, f"Expected Gear-1 to fall below 10px on 52-staff tableaux, got {g1_sp:.2f}"
        assert g2_sp >= 10.0, f"Expected Gear-2 to achieve >=10px on 52-staff tableaux, got {g2_sp:.2f}"

    # Invalid / degenerate inputs return 0.0 cleanly
    assert pg.compute_effective_sp(0.0, 3508, 2480) == 0.0
    assert pg.compute_effective_sp(12.0, 0, 2480) == 0.0
    assert pg.compute_effective_sp(12.0, 3508, 2480, max_dim=0) == 0.0


# ---------------------------------------------------------------------------
# VARIANCE.md v6.5 Pre-Launch Contract Gate (iter39+)
# ---------------------------------------------------------------------------


def test_variance_v65_contract_symbol_soup_orch_stack_parts_and_sim2real() -> None:
    from types import SimpleNamespace

    # 1. Backward-compatible default (symbol_soup=0, strict_iter39_plus=False) passes
    legacy_args = SimpleNamespace(
        online_jit_render=True,
        online_jit_hwsim_max_parts=52,
        online_jit_symbol_soup_prob=0.0,
    )
    rep_legacy = pg.check_variance_v65_contract(legacy_args, strict_iter39_plus=False)
    assert rep_legacy["passed"] is True
    assert rep_legacy["orch_stack_prob"] == pytest.approx(0.05)
    assert rep_legacy["hwsim_max_parts"] == 52

    # 2. strict_iter39_plus=True rejects 0.0 symbol_soup_prob (starvation)
    with pytest.raises(pg.PrelaunchGateError, match="online_jit_symbol_soup_prob"):
        pg.check_variance_v65_contract(legacy_args, strict_iter39_plus=True)

    # 3. Non-zero symbol_soup_prob outside [0.02, 0.08] fails even when strict_iter39_plus=False
    for bad_soup in (0.005, 0.019, 0.081, 0.15, -0.01):
        with pytest.raises(pg.PrelaunchGateError, match="online_jit_symbol_soup_prob"):
            pg.check_variance_v65_contract({"online_jit_symbol_soup_prob": bad_soup})

    # 4. Boundary values [0.02, 0.08] pass under strict_iter39_plus=True
    for ok_soup in (0.02, 0.04, 0.08):
        rep = pg.check_variance_v65_contract(
            {
                "online_jit_symbol_soup_prob": ok_soup,
                "orch_stack_prob": 0.05,
                "online_jit_hwsim_max_parts": 24,
            },
            strict_iter39_plus=True,
        )
        assert rep["passed"] is True
        assert rep["online_jit_symbol_soup_prob"] == pytest.approx(ok_soup)

    # 5. orch_stack_prob <= 0 fails
    for bad_orch in (0.0, -0.05):
        with pytest.raises(pg.PrelaunchGateError, match="orch_stack_prob"):
            pg.check_variance_v65_contract(
                {"online_jit_symbol_soup_prob": 0.04, "orch_stack_prob": bad_orch, "hwsim_max_parts": 52}
            )

    # 6. hwsim_max_parts < 24 fails
    with pytest.raises(pg.PrelaunchGateError, match="hwsim_max_parts"):
        pg.check_variance_v65_contract(
            {"online_jit_symbol_soup_prob": 0.04, "orch_stack_prob": 0.05, "hwsim_max_parts": 16}
        )

    # 7. Sim2Real anchor guard: refined_frac <= 0.65 (raw anchor >= 0.35) passes; > 0.65 fails
    rep_s2r_ok = pg.check_variance_v65_contract(
        {
            "online_jit_symbol_soup_prob": 0.04,
            "orch_stack_prob": 0.05,
            "hwsim_max_parts": 52,
            "sim2real_refined_frac": 0.65,
        },
        strict_iter39_plus=True,
    )
    assert rep_s2r_ok["passed"] is True
    assert rep_s2r_ok["sim2real_active"] is True
    assert rep_s2r_ok["sim2real_raw_anchor_frac"] == pytest.approx(0.35)

    with pytest.raises(pg.PrelaunchGateError, match="Sim2Real raw hw-score-sim anchor fraction"):
        pg.check_variance_v65_contract(
            {
                "online_jit_symbol_soup_prob": 0.04,
                "orch_stack_prob": 0.05,
                "hwsim_max_parts": 52,
                "sim2real_refined_frac": 0.70,
            }
        )

    # Refined shards configured with explicit raw anchor >= 0.35 passes; < 0.35 or omitted fails
    rep_shards_ok = pg.check_variance_v65_contract(
        {
            "sim2real_refined_shards": ["hw_sim_refined_v1.tar"],
            "sim2real_raw_anchor_frac": 0.40,
        }
    )
    assert rep_shards_ok["passed"] is True

    with pytest.raises(pg.PrelaunchGateError, match="Sim2Real refined shards configured without"):
        pg.check_variance_v65_contract({"sim2real_refined_shards": ["hw_sim_refined_v1.tar"]})

    # strict=False returns structured errors without raising
    rep_ns = pg.check_variance_v65_contract(
        {
            "online_jit_symbol_soup_prob": 0.12,
            "orch_stack_prob": 0.0,
            "hwsim_max_parts": 12,
            "sim2real_refined_frac": 0.80,
        },
        strict=False,
    )
    assert rep_ns["passed"] is False
    assert len(rep_ns["errors"]) == 4

    # 8. Wired through run_prelaunch_gate when args is provided
    tiny = _make_tiny_v2().train()
    opt = train_uni_v2.build_optimizer_v2(tiny, optimizer_name="adamw", lr=1e-3, weight_decay=0.01)
    bad_v65_args = SimpleNamespace(
        online_jit_render=True,
        online_jit_hwsim_max_parts=52,
        fullpage_max_dim=1280,
        online_jit_symbol_soup_prob=0.12,
    )
    with pytest.raises(pg.PrelaunchGateError, match="online_jit_symbol_soup_prob"):
        pg.run_prelaunch_gate(model=tiny, opt=opt, steps=5000, args=bad_v65_args)
