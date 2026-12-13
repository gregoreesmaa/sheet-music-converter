"""CPU unit tests for Iter 31 train_uni_v2.py fixes (Ideas 01, 02, 03, 04, 05, 07, 08, 10, 13, 15)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full as bf  # noqa: E402
import iter_recipe as rec  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


class _MiniV2Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.axial_layers = nn.ModuleList([nn.Linear(16, 16, bias=True)])
        self.dec_layers = nn.ModuleList([nn.Linear(16, 16, bias=False)])
        self.tok_emb = nn.Embedding(32, 16)
        self.dec_norm = nn.LayerNorm(16)
        self.lm_head = nn.Linear(16, 32, bias=True)


# ---------------------------------------------------------------------------
# Idea 01: --help formatting (0 % crashes), iter29 defaults, resume-safe BD3
# ---------------------------------------------------------------------------

def test_idea01_help_formatting_iter29_defaults_and_bd3_gate() -> None:
    parser = tv2.build_arg_parser()
    help_text = parser.format_help()
    assert "--perf-gate" in help_text and "data-wait %" in help_text
    assert "--sys-staff-bar-head" in help_text and "0% infer" in help_text
    assert "--reg-cooldown-decay" in help_text and "15%" in help_text
    assert "v14_iter30" in help_text

    args = parser.parse_args(["--preset", "v3_rebalanced_140m"])
    assert args.use_sys_y_aux is True
    assert args.sys_y_loss_weight == pytest.approx(0.25)
    assert args.sys_count_loss_weight == pytest.approx(0.25)
    assert args.struct_token_loss_weight == pytest.approx(3.0)
    assert args.state_token_loss_weight == pytest.approx(2.5)
    assert args.expr_token_loss_weight == pytest.approx(1.5)
    assert args.logit_z_loss_weight == pytest.approx(1e-4)
    assert args.label_smoothing == pytest.approx(0.0)
    assert args.mtp_loss_weight == pytest.approx(0.05)
    assert args.text_aux_loss_weight == pytest.approx(0.10)
    assert args.stroke_hog_weight == pytest.approx(0.0)
    assert args.bd3_repair_weight == pytest.approx(0.0)

    cfg_off = tv2._build_cfg_from_args(args)
    assert cfg_off.use_bd3_repair_head is False
    assert cfg_off.use_stroke_hog_head is False
    assert cfg_off.use_sys_y_aux is True

    args_bd3_on = parser.parse_args(["--preset", "v3_rebalanced_140m", "--bd3-repair-weight", "0.25"])
    assert tv2._build_cfg_from_args(args_bd3_on).use_bd3_repair_head is True

    cfg_resume_cfg = tv2._build_cfg_from_args(args, resume_ckpt={"cfg": {"use_bd3_repair_head": True}})
    assert cfg_resume_cfg.use_bd3_repair_head is True

    cfg_resume_sd = tv2._build_cfg_from_args(
        args, resume_ckpt={"model": {"bd3_repair_head.proj.weight": torch.zeros(1)}}
    )
    assert cfg_resume_sd.use_bd3_repair_head is True

    for plat in ("local", "colab_a100", "colab_h100"):
        cmd, _ = rec.build_train_cmd(
            recipe=rec.get_recipe("iter31"),
            stage="s2_full",
            platform=plat,
            python_exe="py",
            train_script="train_uni_v2.py",
            out_dir="OUT",
            init_from="step0.pt",
            teacher_ckpt="iter29.pt",
        )
        ns = parser.parse_args(cmd[3:])
        assert ns.preset == "v3_rebalanced_140m"
        assert ns.use_sys_y_aux is True
        assert ns.struct_token_loss_weight == pytest.approx(3.0)
        assert ns.label_smoothing == pytest.approx(0.0)
        assert ns.bd3_repair_weight == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Idea 02: --aug-prob 0.65 default, auto-photo-balance & reg-cooldown-decay
# ---------------------------------------------------------------------------

def test_idea02_aug_prob_and_reg_cooldown_cli() -> None:
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.aug_prob == pytest.approx(0.65)
    assert defaults.auto_photo_balance is True
    assert defaults.real_hw_photo_aug_prob is None
    assert defaults.reg_cooldown_decay is False

    custom = parser.parse_args([
        "--no-auto-photo-balance",
        "--real-hw-photo-aug-prob", "0.50",
        "--reg-cooldown-decay",
    ])
    assert custom.auto_photo_balance is False
    assert custom.real_hw_photo_aug_prob == pytest.approx(0.50)
    assert custom.reg_cooldown_decay is True


# ---------------------------------------------------------------------------
# Idea 03: Optimizer defaults (no_decay_1d, decoupled clip, beta2, muon wd)
# ---------------------------------------------------------------------------

def test_idea03_optimizer_defaults_and_decoupled_clip() -> None:
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.no_decay_1d is True
    assert defaults.grad_clip == pytest.approx(2.0)
    assert defaults.muon_grad_clip == pytest.approx(1.0)
    assert defaults.adamw_beta2 == pytest.approx(0.98)
    assert defaults.muon_weight_decay == pytest.approx(0.03)
    assert defaults.weight_decay == pytest.approx(0.01)
    assert defaults.muon_lr is None

    assert parser.parse_args(["--no-decay-1d"]).no_decay_1d is True
    assert parser.parse_args(["--decay-1d"]).no_decay_1d is False

    model = _MiniV2Model()
    opt = tv2.build_optimizer_v2(
        model,
        optimizer_name="muon",
        lr=3e-4,
        weight_decay=0.01,
        device_type="cpu",
        allow_cpu_muon=True,
    )
    assert opt.mode == "muon+adamw"
    muon_opt, adamw_opt = opt.optimizers
    assert muon_opt.param_groups[0]["weight_decay"] == pytest.approx(0.03)
    assert len(adamw_opt.param_groups) == 2
    assert {pg["weight_decay"] for pg in adamw_opt.param_groups} == {0.01, 0.0}
    for pg in adamw_opt.param_groups:
        assert pg["betas"] == (0.9, 0.98)
    assert "tok_emb.weight" in opt.no_decay_param_names
    assert "dec_norm.weight" in opt.no_decay_param_names
    assert "lm_head.weight" not in opt.no_decay_param_names

    for p in model.parameters():
        p.grad = torch.full_like(p, 5.0)
    norms = opt.clip_grad_norm_(max_norm=2.0, muon_max_norm=1.0)
    assert norms["grad_norm_muon"] > 1.0
    assert norms["grad_norm_adamw"] > 2.0
    muon_post = math.sqrt(sum(float(p.grad.pow(2).sum()) for pg in muon_opt.param_groups for p in pg["params"]))
    adamw_post = math.sqrt(sum(float(p.grad.pow(2).sum()) for pg in adamw_opt.param_groups for p in pg["params"]))
    assert muon_post == pytest.approx(1.0, rel=1e-4)
    assert adamw_post == pytest.approx(2.0, rel=1e-4)

    with pytest.raises(ValueError, match="adamw_beta2"):
        tv2.build_optimizer_v2(model, adamw_beta2=1.0)
    with pytest.raises(ValueError, match="muon_weight_decay"):
        tv2.build_optimizer_v2(model, muon_weight_decay=-0.01)


# ---------------------------------------------------------------------------
# Idea 04: Cooldown EMA anneal, WSD 1-sqrt CLI, pre-cooldown snapshot
# ---------------------------------------------------------------------------

def test_idea04_ema_cooldown_anneal_and_pre_cooldown_snapshot(tmp_path: Path) -> None:
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.wsd_decay_shape == "1-sqrt"
    assert defaults.gpu_ema_warmup is True
    assert defaults.gpu_ema_cooldown_decay == pytest.approx(0.990)
    assert defaults.save_pre_cooldown is True
    assert parser.parse_args(["--no-gpu-ema-warmup"]).gpu_ema_warmup is False
    assert parser.parse_args(["--no-save-pre-cooldown"]).save_pre_cooldown is False

    # Cooldown EMA anneal 0.997 -> 0.990 over steps 75..100
    assert tv2.compute_ema_decay_for_step(75, 100, 10, 0.997, 0.990, "wsd", 0.25) == pytest.approx(0.997)
    assert tv2.compute_ema_decay_for_step(100, 100, 10, 0.997, 0.990, "wsd", 0.25) == pytest.approx(0.990)
    mid = tv2.compute_ema_decay_for_step(87, 100, 10, 0.997, 0.990, "wsd", 0.25)
    assert 0.990 < mid < 0.997

    cfg = tv2._build_cfg_from_args(parser.parse_args(["--preset", "tiny"]))
    model = v2.UniOMRv2Net(cfg)
    opt = tv2.build_optimizer_v2(model, optimizer_name="adamw", lr=1e-3, weight_decay=0.01)
    gpu_ema = tv2.GPUEmaShadow(model, decay=0.997, update_every=1)
    snap_path = tv2.atomic_save_v2_pre_cooldown(
        out_dir=tmp_path,
        model=model,
        cfg=cfg,
        step=75,
        best_val_ser=0.42,
        gpu_ema=gpu_ema,
        best_ema_ser=0.39,
        opt=opt,
        preset="tiny",
    )
    assert snap_path == tmp_path / "pre_cooldown_step75.pt"
    assert snap_path.is_file()
    ck = torch.load(str(snap_path), map_location="cpu", weights_only=False)
    assert ck["step"] == 75
    assert ck["pre_cooldown_snapshot"] is True
    assert "ema_model" in ck
    assert "optimizer_states" in ck


# ---------------------------------------------------------------------------
# Idea 05: kd_alpha_for_step horizon fix & relative-advantage KD gate
# ---------------------------------------------------------------------------

def test_idea05_kd_horizon_and_rel_adv_gate() -> None:
    assert tv2.kd_alpha_for_step(500, 1000, 0.35, 0.25) == pytest.approx(0.35, abs=1e-6)
    assert tv2.kd_alpha_for_step(875, 1000, 0.35, 0.25) == pytest.approx(0.175, abs=1e-6)
    assert tv2.kd_alpha_for_step(1000, 1000, 0.35, 0.25) == pytest.approx(0.0, abs=1e-6)

    # Horizon fix: steps=10000, teacher_drop_step=6000 -> anneal over [4500, 6000]
    assert tv2.kd_alpha_for_step(4500, 10000, 0.35, 0.25, teacher_drop_step=6000) == pytest.approx(0.35, abs=1e-6)
    assert tv2.kd_alpha_for_step(5250, 10000, 0.35, 0.25, teacher_drop_step=6000) == pytest.approx(0.175, abs=1e-6)
    assert tv2.kd_alpha_for_step(5999, 10000, 0.35, 0.25, teacher_drop_step=6000) < 1e-5
    assert tv2.kd_alpha_for_step(6000, 10000, 0.35, 0.25, teacher_drop_step=6000) == 0.0

    # Relative-advantage gate on generalized JSD
    targets = torch.tensor([[1, 2, tv2.PAD_ID]], dtype=torch.long)
    s_logits = torch.tensor(
        [[[0.0, 0.1, 0.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    t_logits = torch.tensor(
        [[[0.0, 5.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.1, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    loss, gate_frac = tv2.compute_generalized_jsd_loss(
        s_logits, t_logits, targets, beta=0.5, temp=2.0, return_gate_frac=True, rel_adv_margin=0.0
    )
    assert gate_frac.item() == pytest.approx(0.5, abs=1e-6)
    loss.backward()
    assert s_logits.grad is not None
    assert s_logits.grad[0, 0].abs().sum().item() > 0.0
    assert s_logits.grad[0, 1].abs().sum().item() == 0.0
    assert s_logits.grad[0, 2].abs().sum().item() == 0.0

    # Sparse top-k JSD relative-advantage gate
    s_sp = torch.tensor(
        [[[0.0, 0.1, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    t_idx = torch.tensor([[[1, 0, 2], [2, 0, 1]]], dtype=torch.long)
    t_vals = torch.tensor([[[5.0, 0.0, 0.0], [0.1, 0.0, 0.0]]], dtype=torch.float32)
    sp_loss, sp_gate = tv2.compute_sparse_topk_jsd_loss(
        s_sp, t_vals, t_idx, torch.tensor([[1, 2]]), beta=0.5, temp=2.0, return_gate_frac=True, rel_adv_margin=0.0
    )
    assert sp_gate.item() == pytest.approx(0.5, abs=1e-6)
    sp_loss.backward()
    assert s_sp.grad[0, 0].abs().sum().item() > 0.0
    assert s_sp.grad[0, 1].abs().sum().item() == 0.0

    parser = tv2.build_arg_parser()
    assert parser.parse_args([]).kd_rel_adv_margin is None
    assert parser.parse_args(["--kd-rel-adv-margin", "0.25"]).kd_rel_adv_margin == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# Idea 07: Single-graph soft_mplm_weights CE/MTP + manifest parsing
# ---------------------------------------------------------------------------

def test_idea07_soft_mplm_single_graph_and_manifest_parse(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = tv2._build_cfg_from_args(
        tv2.build_arg_parser().parse_args(["--preset", "tiny", "--bekern-full", "--mtp-k", "3"])
    )
    model = v2.UniOMRv2Net(cfg).eval()
    imgs = torch.rand(2, 3, 64, 64)
    seq = torch.tensor(
        [
            [bf.BOS_ID, bf.FULL_TOKEN_TO_ID["<schema:full>"], 10, 11, 12, 13, 14, bf.EOS_ID],
            [bf.BOS_ID, bf.FULL_TOKEN_TO_ID["<schema:full>"], 15, 16, 17, 18, 19, bf.EOS_ID],
        ],
        dtype=torch.long,
    )
    lm = torch.tensor([15, 15], dtype=torch.long)

    # Baseline vs uniform soft_token_weights=1.0 -> bit-close loss & grad parity
    model.zero_grad(set_to_none=True)
    l_base, _ = tv2.forward_and_loss_v2(
        model, imgs, seq, kind="fullpage", use_bf16=False,
        mtp_loss_weight=0.3, saliency_loss_weight=0.0, sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0, staff_seg_loss_weight=0.0, stroke_hog_weight=0.0,
        label_smoothing=0.0, layer_masks=lm,
    )
    l_base["loss"].backward()
    g_base = model.lm_head.weight.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    w_one = torch.ones_like(seq, dtype=torch.float32)
    l_one, _ = tv2.forward_and_loss_v2(
        model, imgs, seq, kind="fullpage", use_bf16=False,
        mtp_loss_weight=0.3, saliency_loss_weight=0.0, sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0, staff_seg_loss_weight=0.0, stroke_hog_weight=0.0,
        label_smoothing=0.0, layer_masks=lm, l3_packed={"soft_token_weights": w_one},
    )
    l_one["loss"].backward()
    g_one = model.lm_head.weight.grad.detach().clone()
    assert l_one["ce_loss"].item() == pytest.approx(l_base["ce_loss"].item(), rel=1e-4, abs=1e-5)
    assert l_one["mtp_loss"].item() == pytest.approx(l_base["mtp_loss"].item(), rel=1e-4, abs=1e-5)
    assert torch.allclose(g_one, g_base, rtol=1e-4, atol=1e-5)

    # Half soft_token_weights=0.5 -> exact 0.5x CE & grad scaling (unweighted denom)
    model.zero_grad(set_to_none=True)
    w_half = torch.full_like(seq, 0.5, dtype=torch.float32)
    l_half, _ = tv2.forward_and_loss_v2(
        model, imgs, seq, kind="fullpage", use_bf16=False,
        mtp_loss_weight=0.3, saliency_loss_weight=0.0, sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0, staff_seg_loss_weight=0.0, stroke_hog_weight=0.0,
        label_smoothing=0.0, layer_masks=lm, l3_packed={"soft_token_weights": w_half},
    )
    l_half["loss"].backward()
    g_half = model.lm_head.weight.grad.detach().clone()
    assert l_half["ce_loss"].item() == pytest.approx(0.5 * l_one["ce_loss"].item(), rel=1e-4, abs=1e-5)
    assert torch.allclose(g_half, 0.5 * g_one, rtol=1e-4, atol=1e-5)

    # Manifest loader parses soft M-PLM fields
    img_p = tmp_path / "p1.png"
    img_p.write_bytes(b"fake")
    bk_p = tmp_path / "p1.bekern"
    bk_p.write_text("<schema:full> bar\n", encoding="utf-8")
    man_p = tmp_path / "man.jsonl"
    row = {
        "image": str(img_p),
        "bekerns": [str(bk_p)],
        "domain": "real_hw_pseudo",
        "bekern_version": "full",
        "layer_mask": 15,
        "soft_token_weights": [1.0, 0.5],
        "soft_measure_weights": [0.8],
        "token_logprobs": [-0.1, -0.2],
        "prefix_ok": True,
    }
    man_p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = tv2.load_fullpage_manifest_rows(man_p)
    assert len(loaded) == 1
    meta = loaded[0][5]
    assert meta["soft_token_weights"] == [1.0, 0.5]
    assert meta["soft_measure_weights"] == [0.8]
    assert meta["token_logprobs"] == [-0.1, -0.2]
    assert meta["prefix_ok"] is True


# ---------------------------------------------------------------------------
# Idea 08: --eval-ema-only True, --save-every-minutes 20.0, train_log.jsonl
# ---------------------------------------------------------------------------

def test_idea08_wall_clock_defaults_and_jsonl_log(tmp_path: Path) -> None:
    parser = tv2.build_arg_parser()
    a_def = parser.parse_args([])
    assert a_def.eval_ema_only is True
    assert a_def.save_every_minutes == pytest.approx(20.0)
    assert parser.parse_args(["--no-eval-ema-only"]).eval_ema_only is False

    # Crash-tolerant JSONL append & resume
    jsonl_path = tmp_path / "train_log.jsonl"
    tv2._append_jsonl_rows(jsonl_path, [{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.5}])
    tv2._append_jsonl_rows(jsonl_path, [{"step": 3, "loss": 1.2}, {"step": 99, "loss": 0.5}])
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write('{"step": 100, "truncated_line')
    loaded = tv2._load_train_log_history(tmp_path, max_step=3)
    assert [r["step"] for r in loaded] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Idea 10: v14_iter30 11-bucket weights & routing
# ---------------------------------------------------------------------------

def test_idea10_v14_iter30_weights_and_routing() -> None:
    w = tv2.STRATIFIED_FULLPAGE_WEIGHTS_V14_ITER30
    assert len(w) == 11
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert w["neg_control"] <= 0.040
    assert w["legacy_printed"] + w["synth_hw_1_2"] + w["neg_control"] <= 0.300
    assert w["synth_hw_8plus"] == pytest.approx(0.060)
    assert w["real_hw_archival"] == pytest.approx(0.090)

    assert tv2.build_arg_parser().parse_args(["--stratified-preset", "v14_iter30"]).stratified_preset == "v14_iter30"

    bk_8st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(8)) + " bar"
    bk_4st = "<schema:full> " + " ".join("<staff-def> clef-G-2" for _ in range(4)) + " bar"
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/d/hw_orch.jpg", "hw_sim",
            split_archival_hw=True, support_v3_buckets=True,
            split_synth_hw_staves=True, split_iter24_buckets=True,
            split_iter28_buckets=True, split_iter29_buckets=True,
            split_iter30_buckets=True, beks=[bk_8st],
        )
        == "synth_hw_8plus"
    )
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/d/hw_tier.jpg", "hw_sim",
            split_archival_hw=True, support_v3_buckets=True,
            split_synth_hw_staves=True, split_iter24_buckets=True,
            split_iter28_buckets=True, split_iter29_buckets=True,
            split_iter30_buckets=True, beks=[bk_4st], tier="T6_large_band_orch",
        )
        == "synth_hw_8plus"
    )


# ---------------------------------------------------------------------------
# Idea 13: Dynamic2DBatchPrefetcher packing & _apply_selective_grad_checkpoint
# ---------------------------------------------------------------------------

def test_idea13_dynamic_bs_packing_and_selective_grad_checkpoint() -> None:
    parser = tv2.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.dynamic_bs_max == 0
    assert defaults.dynamic_bs_max_bytes == 14000
    assert defaults.selective_grad_checkpoint is False

    # Test _pack_exact_eff_bs_groups without spawning threads
    dummy_pf = tv2.Dynamic2DBatchPrefetcher.__new__(tv2.Dynamic2DBatchPrefetcher)
    dummy_pf.target_eff_bs = 8
    dummy_pf.shuffle = False
    raw_batches = [[0, 1, 2, 3], [4, 5, 6], [7, 8], [9, 10], [11], [12, 13, 14, 15]]
    packed = dummy_pf._pack_exact_eff_bs_groups(raw_batches)
    assert sum(len(b) for b in packed) == 16
    # Verify exact prefix boundaries at 8 and 16
    s = 0
    hits = set()
    for b in packed:
        s += len(b)
        hits.add(s)
    assert 8 in hits and 16 in hits

    # Test 3-tier _apply_selective_grad_checkpoint
    dummy_model = SimpleNamespace(
        cfg=SimpleNamespace(grad_checkpoint=True),
        backbone=SimpleNamespace(grad_checkpoint=True),
    )
    t0 = tv2._apply_selective_grad_checkpoint(
        dummy_model, torch.empty(1, 3, 500, 500), torch.empty(1, 512),
        px_thr=2_800_000, full_px_thr=4_200_000, bt_thr=2560,
    )
    assert t0 == 0 and dummy_model.cfg.grad_checkpoint is False and dummy_model.backbone.grad_checkpoint is False

    t1 = tv2._apply_selective_grad_checkpoint(
        dummy_model, torch.empty(2, 3, 1400, 1200), torch.empty(2, 512),
        px_thr=2_800_000, full_px_thr=4_200_000, bt_thr=2560,
    )
    assert t1 == 1 and dummy_model.cfg.grad_checkpoint is False and dummy_model.backbone.grad_checkpoint is True

    t2 = tv2._apply_selective_grad_checkpoint(
        dummy_model, torch.empty(2, 3, 500, 500), torch.empty(2, 1500),
        px_thr=2_800_000, full_px_thr=4_200_000, bt_thr=2560,
    )
    assert t2 == 2 and dummy_model.cfg.grad_checkpoint is True and dummy_model.backbone.grad_checkpoint is True


# ---------------------------------------------------------------------------
# Idea 15: Lift forced <= 4096 clamp & opt-in router CLI flags
# ---------------------------------------------------------------------------

def test_idea15_lift_4096_clamp_and_router_cli() -> None:
    parser = tv2.build_arg_parser()
    a_def = parser.parse_args(["--preset", "v3_rebalanced_140m"])
    assert a_def.adaptive_k_train is None
    assert a_def.router_ink_max_weight is None
    assert a_def.router_bg_percentile is None
    cfg_def = tv2._build_cfg_from_args(a_def)
    assert cfg_def.max_mem_tokens == 4096

    a_hi = parser.parse_args(["--preset", "v3_rebalanced_140m", "--max-mem-tokens", "6144"])
    cfg_hi = tv2._build_cfg_from_args(a_hi)
    assert cfg_hi.max_mem_tokens == 6144

    a_opt = parser.parse_args([
        "--preset", "v3_rebalanced_140m",
        "--adaptive-k-train",
        "--router-ink-max-weight", "0.75",
        "--router-bg-percentile", "0.15",
    ])
    assert a_opt.adaptive_k_train is True
    assert a_opt.router_ink_max_weight == pytest.approx(0.75)
    assert a_opt.router_bg_percentile == pytest.approx(0.15)
