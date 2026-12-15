"""CPU unit tests for EXP-DIFF-01..03 live differentiable hyperparameters."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full as bf  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


def _make_tiny_cfg(
    *,
    use_diff_cross_attn: bool = True,
    use_yoco_cla: bool = True,
    bekern_full: bool = True,
    learnable_task_weights: bool = False,
    learnable_coordkey_scale: bool = False,
    learnable_router_temp: bool = False,
) -> v2.UniOMRv2Config:
    extra = {}
    if bekern_full:
        extra.update(
            bekern_full=True,
            vocab_size=bf.FULL_VOCAB_SIZE,
            pad_id=bf.PAD_ID,
            bos_id=bf.BOS_ID,
            eos_id=bf.EOS_ID,
            sys_id=bf.SYS_ID,
            music_vocab_end=bf.MUSIC_VOCAB_END,
            use_text_aux_head=True,
            text_vocab_size=bf.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bf.TEXT_VOCAB_SIZE,
        )
    return v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=128,
        mtp_k=3,
        use_yoco_cla=use_yoco_cla,
        yoco_cross_banks=(0, 2),
        use_diff_cross_attn=use_diff_cross_attn,
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=32,
        coord_n_freqs=8,
        coord_dropout=0.0,
        backbone_drop_path=0.0,
        p2_pack_drop_prob=0.0,
        p2_lateral_drop_prob=0.0,
        sa_attn_dropout=0.0,
        use_sys_y_aux=True,
        use_sys_count_aux=True,
        use_staff_seg_aux=True,
        use_stroke_hog_head=False,
        learnable_task_weights=learnable_task_weights,
        learnable_coordkey_scale=learnable_coordkey_scale,
        learnable_router_temp=learnable_router_temp,
        **extra,
    )


def _make_synthetic_inputs(cfg: v2.UniOMRv2Config, batch: int = 2, seq_len: int = 12):
    torch.manual_seed(1234)
    images = torch.rand(batch, 3, 64, 64)
    # Draw some dark ink lines so ink_target has positive patches
    images[:, :, 16:20, 8:56] = 0.05
    images[:, :, 40:44, 8:56] = 0.05

    bos = cfg.resolved_bos_id()
    sys_id = cfg.resolved_sys_id()
    eos = cfg.resolved_eos_id()
    tgt_in = torch.full((batch, seq_len), bos, dtype=torch.long)
    tgt_out = torch.full((batch, seq_len), 10, dtype=torch.long)
    tgt_in[:, 1] = 10
    tgt_in[:, 2] = sys_id
    tgt_in[:, 3:-1] = 12
    tgt_out[:, 0] = 10
    tgt_out[:, 1] = sys_id
    tgt_out[:, 2:-1] = 12
    tgt_out[:, -1] = eos
    if cfg.bekern_full:
        schema_full_id = bf.FULL_TOKEN_TO_ID["<schema:full>"]
        tgt_in[:, 1] = schema_full_id
        tgt_out[:, 0] = schema_full_id

    sys_y_target = torch.linspace(0.1, 0.9, seq_len).unsqueeze(0).expand(batch, -1).clone()
    sys_y_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    sys_y_mask[:, 2] = True
    sys_count_target = torch.full((batch,), 2.0)
    staff_seg_target = torch.zeros(batch, 1, 16, 16)
    staff_seg_target[:, :, 4:6, 2:14] = 1.0
    return images, tgt_in, tgt_out, sys_y_target, sys_y_mask, sys_count_target, staff_seg_target


@pytest.mark.parametrize("use_diff_cross_attn", [True, False])
def test_step0_equivalence_matches_non_learnable(use_diff_cross_attn: bool) -> None:
    torch.manual_seed(42)
    cfg_base = _make_tiny_cfg(use_diff_cross_attn=use_diff_cross_attn)
    cfg_diff = _make_tiny_cfg(
        use_diff_cross_attn=use_diff_cross_attn,
        learnable_task_weights=True,
        learnable_coordkey_scale=True,
        learnable_router_temp=True,
    )
    m_base = v2.UniOMRv2Net(cfg_base).eval()
    m_diff = v2.UniOMRv2Net(cfg_diff).eval()
    res = tv2.load_state_dict_strict_with_diff_hparam_tolerance(m_diff, m_base.state_dict())
    assert len(res["missing_diff_hparam_keys"]) == 1 + cfg_diff.n_dec_layers + 2

    images, tgt_in, tgt_out, sys_y_t, sys_y_m, sys_cnt_t, seg_t = _make_synthetic_inputs(cfg_base)
    with torch.no_grad():
        out_base = m_base(images, tgt_in, return_aux=True, return_mtp=True, targets=tgt_out)
        out_diff = m_diff(images, tgt_in, return_aux=True, return_mtp=True, targets=tgt_out)

        assert torch.allclose(out_base["logits"], out_diff["logits"], atol=1e-5, rtol=1e-5)
        assert torch.allclose(
            out_base["router_info"]["saliency_logits"],
            out_diff["router_info"]["saliency_logits"],
            atol=1e-5,
            rtol=1e-5,
        )
        loss_kwargs = dict(
            targets=tgt_out,
            sys_y_target=sys_y_t,
            sys_y_mask=sys_y_m,
            sys_count_target=sys_cnt_t,
            staff_seg_target=seg_t,
            images=images,
            mtp_loss_weight=0.20,
            saliency_loss_weight=0.10,
            sys_y_loss_weight=0.25,
            sys_count_loss_weight=0.15,
            staff_seg_loss_weight=0.20,
            stroke_hog_loss_weight=0.0,
            text_gate_loss_weight=0.10,
        )
        l_base = m_base.compute_loss(out_base, **loss_kwargs)
        l_diff = m_diff.compute_loss(out_diff, **loss_kwargs)
        assert torch.allclose(l_base["loss"], l_diff["loss"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_diff_cross_attn", [True, False])
def test_backward_gradient_flow_all_three_diff_hparams(use_diff_cross_attn: bool) -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_cfg(
        use_diff_cross_attn=use_diff_cross_attn,
        learnable_task_weights=True,
        learnable_coordkey_scale=True,
        learnable_router_temp=True,
    )
    model = v2.UniOMRv2Net(cfg).train()
    images, tgt_in, tgt_out, sys_y_t, sys_y_m, sys_cnt_t, seg_t = _make_synthetic_inputs(cfg)

    out = model(images, tgt_in, return_aux=True, return_mtp=True, targets=tgt_out)
    losses = model.compute_loss(
        out,
        targets=tgt_out,
        sys_y_target=sys_y_t,
        sys_y_mask=sys_y_m,
        sys_count_target=sys_cnt_t,
        staff_seg_target=seg_t,
        images=images,
        mtp_loss_weight=0.20,
        saliency_loss_weight=0.10,
        sys_y_loss_weight=0.25,
        sys_count_loss_weight=0.15,
        staff_seg_loss_weight=0.20,
        stroke_hog_loss_weight=0.0,
        text_gate_loss_weight=0.10,
    )
    losses["loss"].backward()

    # 1. EXP-DIFF-01: task_log_vars receives finite non-zero gradients for active tasks, 0 for inactive
    assert model.task_weights is not None
    tw_grad = model.task_weights.task_log_vars.grad
    assert tw_grad is not None
    assert torch.isfinite(tw_grad).all()
    for active_name in ("mtp", "router_sal", "sys_y", "sys_count", "staff_seg"):
        idx = model.task_weights._name_to_idx[active_name]
        assert tw_grad[idx].abs().item() > 0.0, f"Expected non-zero grad for active task {active_name}"
    for inactive_name in ("mode_gate", "text_aux", "stroke_hog", "bd3_repair", "rect_smooth", "vprofile_struct"):
        idx = model.task_weights._name_to_idx[inactive_name]
        assert tw_grad[idx].abs().item() == 0.0, f"Expected zero grad for inactive/fixed task {inactive_name}"

    # 2. EXP-DIFF-02: every decoder layer (both YOCO producers and consumers) gets finite non-zero coordkey_log_scale grad
    for i, layer in enumerate(model.dec_layers):
        p = layer.cross_attn.coordkey_log_scale
        assert p is not None and p.grad is not None, f"Missing coordkey_log_scale grad at layer {i}"
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().item() > 0.0, f"Zero coordkey_log_scale grad at layer {i}"

    # 3. EXP-DIFF-03: router_log_tau and router_thresh_bias both get finite non-zero gradients
    router = model.encoder.router
    assert router.router_log_tau is not None and router.router_log_tau.grad is not None
    assert router.router_thresh_bias is not None and router.router_thresh_bias.grad is not None
    assert torch.isfinite(router.router_log_tau.grad).all()
    assert torch.isfinite(router.router_thresh_bias.grad).all()
    assert router.router_log_tau.grad.abs().item() > 0.0
    assert router.router_thresh_bias.grad.abs().item() > 0.0


def test_clamp_bounds_enforced() -> None:
    # EXP-DIFF-01: s_i in [-1.0, 3.0] => exp(-s_i) in [exp(-3), exp(1)]
    tw = v2.LearnableTaskWeights()
    with torch.no_grad():
        tw.task_log_vars.fill_(-100.0)
    assert torch.allclose(tw.clamped_log_vars(), torch.full_like(tw.task_log_vars, -1.0))
    mults_lo = tw.multipliers()
    for name, v in mults_lo.items():
        if name in tw.fixed_unit_tasks:
            assert v == pytest.approx(1.0, abs=1e-7)
        else:
            assert v == pytest.approx(math.exp(1.0), rel=1e-5)
            assert v <= 2.7183

    with torch.no_grad():
        tw.task_log_vars.fill_(100.0)
    assert torch.allclose(tw.clamped_log_vars(), torch.full_like(tw.task_log_vars, 3.0))
    mults_hi = tw.multipliers()
    for name, v in mults_hi.items():
        if name in tw.fixed_unit_tasks:
            assert v == pytest.approx(1.0, abs=1e-7)
        else:
            assert v == pytest.approx(math.exp(-3.0), rel=1e-5)

    # EXP-DIFF-02: coordkey_scale in [0.1, 4.0]
    gqa = v2.GroupedQueryAttention(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        use_coordkey=True,
        coord_in_dim=32,
        coord_dim=8,
        learnable_coordkey_scale=True,
    )
    assert gqa.coordkey_log_scale is not None
    assert gqa.effective_coordkey_scale() == pytest.approx(1.0, rel=1e-6)
    with torch.no_grad():
        gqa.coordkey_log_scale.fill_(-100.0)
    assert gqa.effective_coordkey_scale() == pytest.approx(0.1, rel=1e-5)
    with torch.no_grad():
        gqa.coordkey_log_scale.fill_(100.0)
    assert gqa.effective_coordkey_scale() == pytest.approx(4.0, rel=1e-5)

    # EXP-DIFF-03: tau in [0.25, 4.0], thresh_bias in [-0.5, 0.5]
    router = v2.InkTokenRouterV2(d_model=64, learnable_router_temp=True)
    assert router.router_log_tau is not None and router.router_thresh_bias is not None
    assert router.effective_tau() == pytest.approx(1.0, rel=1e-6)
    assert router.effective_thresh_bias() == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        router.router_log_tau.fill_(-100.0)
        router.router_thresh_bias.fill_(-100.0)
    assert 0.25 <= router.effective_tau() <= 4.0
    assert router.effective_tau() == pytest.approx(math.exp(-1.386), rel=1e-5)
    assert router.effective_thresh_bias() == pytest.approx(-0.5, abs=1e-6)
    with torch.no_grad():
        router.router_log_tau.fill_(100.0)
        router.router_thresh_bias.fill_(100.0)
    assert 0.25 <= router.effective_tau() <= 4.0
    assert router.effective_tau() == pytest.approx(math.exp(1.386), rel=1e-5)
    assert router.effective_thresh_bias() == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("no_decay_1d", [True, False])
def test_optimizer_routes_diff_hparams_to_adamw_zero_wd(no_decay_1d: bool) -> None:
    cfg = _make_tiny_cfg(
        learnable_task_weights=True,
        learnable_coordkey_scale=True,
        learnable_router_temp=True,
    )
    model = v2.UniOMRv2Net(cfg)
    muon_named, adamw_named = tv2.partition_muon_adamw_params(model)
    muon_names = {n for n, _ in muon_named}
    adamw_names = {n for n, _ in adamw_named}

    diff_params = [
        (n, p) for n, p in model.named_parameters() if tv2.is_diff_hparam_key(n)
    ]
    assert len(diff_params) == 1 + cfg.n_dec_layers + 2
    for n, _ in diff_params:
        assert n not in muon_names, f"{n} must NOT route to Muon"
        assert n in adamw_names, f"{n} must route to AdamW"

    opt = tv2.build_optimizer_v2(
        model,
        optimizer_name="muon",
        lr=3e-4,
        weight_decay=0.05,
        allow_cpu_muon=True,
        no_decay_1d=no_decay_1d,
    )
    diff_ids = {id(p) for _, p in diff_params}
    found_ids = set()
    for sub_opt in opt.optimizers:
        is_adamw = isinstance(sub_opt, torch.optim.AdamW)
        for grp in sub_opt.param_groups:
            for p in grp["params"]:
                if id(p) in diff_ids:
                    assert is_adamw, "Diff hparam must live in AdamW, not Muon"
                    assert float(grp["weight_decay"]) == 0.0, "Diff hparam must have weight_decay=0.0"
                    found_ids.add(id(p))
    assert found_ids == diff_ids


def test_warm_start_strict_diff_hparam_tolerance_and_failure_on_backbone(tmp_path: Path) -> None:
    cfg_base = _make_tiny_cfg()
    cfg_diff = _make_tiny_cfg(
        learnable_task_weights=True,
        learnable_coordkey_scale=True,
        learnable_router_temp=True,
    )
    m_base = v2.UniOMRv2Net(cfg_base)
    base_sd = m_base.state_dict()
    ckpt_path = tmp_path / "base_step0.pt"
    torch.save({"model": base_sd, "cfg": cfg_base.__dict__}, ckpt_path)

    # 1. Baseline -> baseline loads strict=True cleanly
    m_base2 = v2.UniOMRv2Net(cfg_base)
    m_base2.load_state_dict(base_sd, strict=True)

    # 2. Baseline -> diff-hparam model tolerates ONLY the new scalar keys
    m_diff = v2.UniOMRv2Net(cfg_diff)
    meta = tv2.load_v2_checkpoint(m_diff, ckpt_path, encoder_only=False, strict_diff_hparams=True)
    assert len(meta["missing_keys"]) == 1 + cfg_diff.n_dec_layers + 2
    assert all(tv2.is_diff_hparam_key(k) for k in meta["missing_keys"])
    assert torch.equal(m_diff.lm_head.weight, m_base.lm_head.weight)

    # 3. Missing ANY backbone/decoder/head key MUST raise RuntimeError
    bad_sd = dict(base_sd)
    bad_sd.pop("lm_head.weight")
    with pytest.raises(RuntimeError, match="lm_head.weight"):
        tv2.load_state_dict_strict_with_diff_hparam_tolerance(m_diff, bad_sd)

    bad_ckpt = tmp_path / "missing_backbone.pt"
    bad_sd2 = dict(base_sd)
    bad_sd2.pop("dec_layers.0.norm1.weight")
    torch.save({"model": bad_sd2, "cfg": cfg_base.__dict__}, bad_ckpt)
    with pytest.raises(RuntimeError, match="dec_layers.0.norm1.weight"):
        tv2.load_v2_checkpoint(m_diff, bad_ckpt, encoder_only=False, strict_diff_hparams=True)

    # 4. Unexpected key MUST raise RuntimeError
    unexp_sd = dict(base_sd)
    unexp_sd["bogus.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="bogus.weight"):
        tv2.load_state_dict_strict_with_diff_hparam_tolerance(m_diff, unexp_sd)


def test_cli_flags_logging_and_strip_aux_heads() -> None:
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.learnable_task_weights is False
    assert defaults.learnable_coordkey_scale is False
    assert defaults.learnable_router_temp is False
    cfg_def = tv2._build_cfg_from_args(defaults)
    assert cfg_def.learnable_task_weights is False
    assert cfg_def.learnable_coordkey_scale is False
    assert cfg_def.learnable_router_temp is False

    enabled = parser.parse_args([
        "--preset", "v3_rebalanced_140m",
        "--learnable-task-weights",
        "--learnable-coordkey-scale",
        "--learnable-router-temp",
    ])
    assert enabled.learnable_task_weights is True
    assert enabled.learnable_coordkey_scale is True
    assert enabled.learnable_router_temp is True
    cfg_en = tv2._build_cfg_from_args(enabled)
    assert cfg_en.learnable_task_weights is True
    assert cfg_en.learnable_coordkey_scale is True
    assert cfg_en.learnable_router_temp is True

    # Log formatting: empty when off, populated when on
    m_off = v2.UniOMRv2Net(_make_tiny_cfg())
    assert tv2._format_diff_hparams_log(m_off) == ""

    m_on = v2.UniOMRv2Net(_make_tiny_cfg(
        learnable_task_weights=True,
        learnable_coordkey_scale=True,
        learnable_router_temp=True,
    ))
    log_str = tv2._format_diff_hparams_log(m_on)
    assert "tw(" in log_str
    assert "mtp=1.00" in log_str
    assert "ck_scale=1.00" in log_str
    assert "r_tau=1.00" in log_str

    # strip_aux_heads removes training-only task_weights but preserves inference-active scalars
    m_on.strip_aux_heads()
    assert m_on.task_weights is None
    assert m_on.dec_layers[0].cross_attn.coordkey_log_scale is not None
    assert m_on.encoder.router.router_log_tau is not None
    assert m_on.encoder.router.router_thresh_bias is not None


def test_learnable_task_weights_locks_mode_gate_and_text_aux_and_preserves_ckpt_compat() -> None:
    """iter32 forensic fix: mode_gate & text_aux stay locked at 1.0x with iter32 strict=True shape compat."""
    tw = v2.LearnableTaskWeights()
    assert tw.task_log_vars.shape == (len(v2.LearnableTaskWeights.TASK_NAMES),)
    assert tw.task_log_vars.shape == (11,)
    assert "mode_gate" in tw.fixed_unit_tasks
    assert "text_aux" in tw.fixed_unit_tasks

    # Simulate loading an iter32 checkpoint where mode_gate slammed to -1.0 (2.73x) and text_aux drifted to +0.5
    iter32_log_vars = torch.zeros(11, dtype=torch.float32)
    iter32_log_vars[tw._name_to_idx["mode_gate"]] = -1.0
    iter32_log_vars[tw._name_to_idx["text_aux"]] = 0.5
    iter32_log_vars[tw._name_to_idx["mtp"]] = 0.4
    tw.load_state_dict({"task_log_vars": iter32_log_vars}, strict=True)

    # Effective multipliers for mode_gate & text_aux must remain exact 1.0 regardless of task_log_vars
    mults = tw.multipliers()
    assert tw.weight_for("mode_gate") == pytest.approx(1.0, abs=1e-7)
    assert tw.weight_for("text_aux") == pytest.approx(1.0, abs=1e-7)
    assert mults["mode_gate"] == pytest.approx(1.0, abs=1e-7)
    assert mults["text_aux"] == pytest.approx(1.0, abs=1e-7)
    assert tw.weight_for("mtp") == pytest.approx(math.exp(-0.4), rel=1e-5)

    # weight_loss must return exact base_weight * loss with zero 0.5 * bw * s_i penalty and zero grad
    mg_loss = torch.tensor(0.012, requires_grad=True)
    ta_loss = torch.tensor(1.35, requires_grad=True)
    mtp_loss = torch.tensor(0.80, requires_grad=True)
    w_mg = tw.weight_loss("mode_gate", mg_loss, 0.10, active=True)
    w_ta = tw.weight_loss("text_aux", ta_loss, 0.25, active=True)
    w_mtp = tw.weight_loss("mtp", mtp_loss, 0.20, active=True)

    assert w_mg.item() == pytest.approx(0.10 * 0.012, rel=1e-6, abs=1e-7)
    assert w_ta.item() == pytest.approx(0.25 * 1.35, rel=1e-6, abs=1e-7)
    expected_mtp = math.exp(-0.4) * (0.20 * 0.80) + 0.5 * 0.20 * 0.4
    assert w_mtp.item() == pytest.approx(expected_mtp, rel=1e-5)

    (w_mg + w_ta + w_mtp).backward()
    assert tw.task_log_vars.grad is not None
    assert tw.task_log_vars.grad[tw._name_to_idx["mode_gate"]].item() == 0.0
    assert tw.task_log_vars.grad[tw._name_to_idx["text_aux"]].item() == 0.0
    assert tw.task_log_vars.grad[tw._name_to_idx["mtp"]].abs().item() > 0.0


def test_compute_aux_cooldown_scales_preserves_text_aux() -> None:
    """iter32 forensic fix: WSD cooldown decays sys aux to 0.1x but keeps text_aux at 1.0x."""
    # Before cooldown window
    assert tv2.compute_aux_cooldown_scales(75, 100, 10, schedule="wsd", wsd_decay_frac=0.25) == (1.0, 1.0)
    # Mid-cooldown window
    s_mid, t_mid = tv2.compute_aux_cooldown_scales(88, 100, 10, schedule="wsd", wsd_decay_frac=0.25)
    assert 0.1 < s_mid < 1.0
    assert t_mid == pytest.approx(1.0, abs=1e-7)
    # End of cooldown window (final 1,500 steps of 10k run)
    s_end, t_end = tv2.compute_aux_cooldown_scales(10000, 10000, 500, schedule="wsd", wsd_decay_frac=0.15)
    assert s_end == pytest.approx(0.1, rel=1e-6)
    assert t_end == pytest.approx(1.0, abs=1e-7)
