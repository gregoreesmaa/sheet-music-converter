"""CPU-only unit & integration tests for G6/G9/G11 wiring in ``train_uni_v2.py``."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_uni_v2 as tr  # noqa: E402
from uni_omr_v2 import UniOMRv2Net  # noqa: E402


def _make_tiny_batch(B: int = 2, H: int = 64, W: int = 96, T: int = 12, vocab_size: int = 64):
    g = torch.Generator().manual_seed(1234)
    images = torch.rand((B, 3, H, W), generator=g, dtype=torch.float32)
    seq = torch.randint(4, vocab_size, (B, T), generator=g, dtype=torch.long)
    seq[:, 0] = 1  # BOS
    seq[:, -1] = 2  # EOS
    return images, seq


def test_cli_defaults_strictly_false_or_zero() -> None:
    parser = tr.build_arg_parser()
    args = parser.parse_args([])

    assert args.enable_g6_visual_aug is False
    assert args.enable_g9_loader_parity is False
    assert args.load_paired_images is False
    assert args.g11_batch_fda_prob == 0.0
    assert args.g11_local_band_mixstyle_prob == 0.0
    assert args.g11_style_norm_drop_prob == 0.0
    assert args.g11_online_polarity_prob == 0.0
    assert args.g11_enc_patch_drop_prob == 0.0
    assert args.g11_style_adv_weight == 0.0
    assert args.g11_dual_view_prob == 0.0
    assert args.g11_visual_group_dro is False

    # Default config keeps every G11 module strictly disabled (0 extra params / bit-exact)
    args_tiny = parser.parse_args(["--preset", "tiny"])
    cfg_default = tr._build_cfg_from_args(args_tiny)
    assert cfg_default.g11_batch_fda_prob == 0.0
    assert cfg_default.g11_local_band_mixstyle_prob == 0.0
    assert cfg_default.g11_style_norm_drop_prob == 0.0
    assert cfg_default.g11_polarity_aug_prob == 0.0
    assert cfg_default.g11_enc_patch_drop_prob == 0.0
    assert cfg_default.g11_enable_style_adv_head is False

    # Enabled flags forward cleanly into UniOMRv2Config
    args_on = parser.parse_args(
        [
            "--preset",
            "tiny",
            "--enable-g6-visual-aug",
            "--enable-g9-loader-parity",
            "--load-paired-images",
            "--g11-batch-fda-prob",
            "0.25",
            "--g11-local-band-mixstyle-prob",
            "0.30",
            "--g11-style-norm-drop-prob",
            "0.15",
            "--g11-online-polarity-prob",
            "0.02",
            "--g11-enc-patch-drop-prob",
            "0.10",
            "--g11-style-adv-weight",
            "0.05",
            "--g11-dual-view-prob",
            "0.50",
            "--g11-visual-group-dro",
        ]
    )
    cfg_on = tr._build_cfg_from_args(args_on)
    assert cfg_on.g11_batch_fda_prob == pytest.approx(0.25)
    assert cfg_on.g11_local_band_mixstyle_prob == pytest.approx(0.30)
    assert cfg_on.g11_style_norm_drop_prob == pytest.approx(0.15)
    assert cfg_on.g11_polarity_aug_prob == pytest.approx(0.02)
    assert cfg_on.g11_enc_patch_drop_prob == pytest.approx(0.10)
    assert cfg_on.g11_enable_style_adv_head is True


def test_visual_group_dro_bounds_and_ema_convergence() -> None:
    meta_easy = {
        "renderer": "leland",
        "capture_profile": "clean",
        "jpeg_q": 95,
        "staff_space_px": 10.0,
        "var10": {"engraver_style": "leland", "capture": "clean", "contrast": "normal"},
    }
    meta_hard = {
        "renderer": "bravura",
        "capture_profile": "phone_photo",
        "jpeg_q": 62,
        "staff_space_px": 5.2,
        "var10": {"engraver_style": "bravura", "capture": "photo", "contrast": "low"},
    }
    k_easy = tr.extract_visual_group_key(meta_easy, domain="printed")
    k_hard = tr.extract_visual_group_key(meta_hard, domain="real_hw")
    assert k_easy == "leland|clean|normal|9_13"
    assert k_hard == "bravura|photo|low|lt6"

    dro = tr.VisualGroupDRO(w_min=0.5, w_max=2.5, ema_decay=0.80, eta=0.5)
    # Unseen groups default to 1.0
    w_init = dro.get_weights([k_easy, k_hard])
    assert torch.allclose(w_init, torch.tensor([1.0, 1.0]))

    # Repeated EMA updates converge: hard group weight > easy group weight, strictly in [0.5, 2.5]
    for _ in range(40):
        dro.update([k_easy, k_hard], [0.5, 4.0])
    assert dro.group_loss_ema[k_easy] == pytest.approx(0.5, abs=1e-2)
    assert dro.group_loss_ema[k_hard] == pytest.approx(4.0, abs=1e-2)

    w_conv = dro.get_weights([k_easy, k_hard])
    assert float(w_conv[1]) > float(w_conv[0])
    assert 0.5 <= float(w_conv[0]) <= 2.5
    assert 0.5 <= float(w_conv[1]) <= 2.5

    # Extreme disparity across 3+ groups stays strictly clamped inside [0.5, 2.5]
    k_easy2 = "petaluma|clean|normal|6_9"
    for _ in range(50):
        dro.update([k_easy, k_easy2, k_hard], [0.01, 0.01, 100.0])
    w_ext = dro.get_weights([k_easy, k_easy2, k_hard])
    assert float(w_ext[0]) == pytest.approx(0.5)
    assert float(w_ext[1]) == pytest.approx(0.5)
    assert float(w_ext[2]) == pytest.approx(2.5)


def test_grl_style_adv_finite_grads_and_polarity_schedule_gating() -> None:
    torch.manual_seed(7)
    cfg = tr.build_v2_config(
        "tiny",
        g11_enable_style_adv_head=True,
        g11_style_adv_num_classes=8,
        g11_style_adv_lambda=1.0,
        g11_polarity_aug_prob=0.02,
    )
    model = UniOMRv2Net(cfg)
    model.train()

    # Check linear GRL lambda warmup schedule
    assert tr.compute_g11_grl_lambda(0.0, max_lambda=1.0, warmup_frac=0.25) == pytest.approx(0.0)
    assert tr.compute_g11_grl_lambda(0.125, max_lambda=1.0, warmup_frac=0.25) == pytest.approx(0.5)
    assert tr.compute_g11_grl_lambda(0.50, max_lambda=1.0, warmup_frac=0.25) == pytest.approx(1.0)

    images, seq = _make_tiny_batch(B=2, H=64, W=96, T=12, vocab_size=cfg.vocab_size)
    telem = [
        {"renderer": "leland", "capture_profile": "clean", "staff_space_px": 10.0},
        {"renderer": "bravura", "capture_profile": "phone_photo", "staff_space_px": 7.0},
    ]

    # Forward + backward with GRL active (progress=0.5 -> lambda=1.0)
    model.zero_grad(set_to_none=True)
    losses, out = tr.forward_and_loss_v2(
        model,
        images,
        seq,
        g11_style_adv_weight=0.15,
        g11_stage=2,
        g11_train_progress=0.50,
        batch_stream_telemetry=telem,
        domains=["printed", "real_hw"],
        device=torch.device("cpu"),
    )
    assert "style_adv_loss" in losses
    assert torch.isfinite(losses["style_adv_loss"])
    assert torch.isfinite(losses["loss"])
    assert model.style_adv_head is not None
    assert model.style_adv_head.lambd == pytest.approx(1.0)
    assert out.get("style_adv_logits") is not None

    losses["loss"].backward()
    adv_grads = [p.grad for p in model.style_adv_head.parameters() if p.grad is not None]
    assert len(adv_grads) > 0
    assert all(torch.isfinite(g).all() for g in adv_grads)
    assert any(float(g.abs().sum().item()) > 0.0 for g in adv_grads)

    # OnlinePolarityAug strict Stage-1 and final-10%-cooldown zero-gating
    assert model.polarity_aug is not None
    # Force p_inv_on to max (0.02) and override internally to 1.0 just to verify schedule gate strictly zeroes it
    orig_p = model.polarity_aug.p_inv_on
    try:
        model.polarity_aug.p_inv_on = 1.0
        # Stage 1 -> strictly 0% inversion (bit-exact identity)
        tr.forward_and_loss_v2(
            model,
            images,
            seq,
            g11_stage=1,
            g11_train_progress=0.50,
            device=torch.device("cpu"),
        )
        assert model.polarity_aug.stage == 1
        out_s1 = model.polarity_aug(images)
        assert torch.equal(out_s1, images)

        # Stage 2, final 10% cooldown (progress >= 0.90) -> strictly 0% inversion
        tr.forward_and_loss_v2(
            model,
            images,
            seq,
            g11_stage=2,
            g11_train_progress=0.92,
            device=torch.device("cpu"),
        )
        assert model.polarity_aug.train_progress == pytest.approx(0.92)
        out_cd = model.polarity_aug(images)
        assert torch.equal(out_cd, images)

        # Stage 2, mid-training (progress = 0.50) -> inversion allowed when p=1.0
        tr.forward_and_loss_v2(
            model,
            images,
            seq,
            g11_stage=2,
            g11_train_progress=0.50,
            device=torch.device("cpu"),
        )
        out_mid = model.polarity_aug(images)
        assert torch.allclose(out_mid, (1.0 - images).clamp(0.0, 1.0))
    finally:
        model.polarity_aug.p_inv_on = orig_p


def test_subbatch_capped_dual_view_kl_finite_grads(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(19)
    cfg = tr.build_v2_config("tiny", use_bd3_repair_head=True)
    model = UniOMRv2Net(cfg)
    model.train()

    images, seq = _make_tiny_batch(B=3, H=64, W=96, T=12, vocab_size=cfg.vocab_size)
    encode_batch_sizes: List[int] = []
    orig_encode = model.encode_image

    def _spy_encode(imgs: torch.Tensor, *args: Any, **kwargs: Any):
        encode_batch_sizes.append(int(imgs.shape[0]))
        return orig_encode(imgs, *args, **kwargs)

    monkeypatch.setattr(model, "encode_image", _spy_encode)

    dro = tr.VisualGroupDRO()
    telem = [
        {"renderer": "leland", "capture_profile": "clean", "staff_space_px": 10.0},
        {"renderer": "bravura", "capture_profile": "phone_photo", "staff_space_px": 6.5},
        {"renderer": "petaluma", "capture_profile": "phone_photo", "staff_space_px": 12.0},
    ]

    model.zero_grad(set_to_none=True)
    losses, _ = tr.forward_and_loss_v2(
        model,
        images,
        seq,
        g11_dual_view_prob=1.0,
        g11_visual_group_dro=dro,
        batch_stream_telemetry=telem,
        domains=["printed", "real_hw", "printed"],
        device=torch.device("cpu"),
    )

    # First encode is full batch (B=3); second encode MUST be strictly capped at 1 sample (B_sub=1)
    assert encode_batch_sizes == [3, 1]
    assert "g11_dual_view_loss" in losses
    assert "g11_dual_view_kl" in losses
    assert "g11_dual_view_cos" in losses
    assert torch.isfinite(losses["g11_dual_view_loss"])
    assert torch.isfinite(losses["g11_dual_view_kl"])
    assert torch.isfinite(losses["g11_dual_view_cos"])
    assert torch.isfinite(losses["loss"])
    assert len(dro.group_loss_ema) == 3

    losses["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_dry_run_2_steps_tiny_cpu_with_g11_enabled(tmp_path: Path) -> None:
    out_dir = tmp_path / "g11_dry_run"
    parser = tr.build_arg_parser()
    args = parser.parse_args(
        [
            "--preset",
            "tiny",
            "--dry-run",
            "--device",
            "cpu",
            "--steps",
            "2",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-len",
            "16",
            "--eval-every",
            "0",
            "--log-every",
            "1",
            "--out-dir",
            str(out_dir),
            "--enable-g6-visual-aug",
            "--enable-g9-loader-parity",
            "--load-paired-images",
            "--g11-batch-fda-prob",
            "0.25",
            "--g11-local-band-mixstyle-prob",
            "0.25",
            "--g11-style-norm-drop-prob",
            "0.15",
            "--g11-online-polarity-prob",
            "0.02",
            "--g11-enc-patch-drop-prob",
            "0.10",
            "--g11-style-adv-weight",
            "0.05",
            "--g11-dual-view-prob",
            "1.0",
            "--g11-visual-group-dro",
        ]
    )
    res = tr.run_train_v2(args)
    assert isinstance(res, dict)
    hist = res.get("history", [])
    assert len(hist) == 2
    for row in hist:
        assert row["loss"] == row["loss"]  # not NaN
        assert row["style_adv_loss"] >= 0.0
        assert row["g11_dual_view_loss"] >= 0.0


def test_visual_group_dro_state_dict_roundtrip_and_checkpoint_persistence(tmp_path: Path) -> None:
    """VisualGroupDRO.state_dict()/load_state_dict() round-trips and persists in latest & pre-cooldown ckpts."""
    dro = tr.VisualGroupDRO(w_min=0.5, w_max=2.5, ema_decay=0.92, eta=0.30, max_groups=64)
    dro.update(["engraver:vrv|cap:photo", "engraver:ms|cap:clean"], [2.8, 0.4])
    dro.update(["engraver:vrv|cap:photo", "engraver:lp|cap:scan"], [2.6, 1.5])
    sd = dro.state_dict()
    assert set(sd["group_loss_ema"].keys()) == {
        "engraver:vrv|cap:photo",
        "engraver:ms|cap:clean",
        "engraver:lp|cap:scan",
    }

    dro_restored = tr.VisualGroupDRO()
    dro_restored.load_state_dict(sd)
    assert dro_restored.group_loss_ema == dro.group_loss_ema
    assert dro_restored.group_weights == dro.group_weights
    assert dro_restored.group_counts == dro.group_counts
    assert dro_restored.ema_decay == pytest.approx(dro.ema_decay)
    assert dro_restored.eta == pytest.approx(dro.eta)

    cfg = tr.build_v2_config("tiny")
    model = tr.UniOMRv2Net(cfg)
    latest_p, _ = tr.atomic_save_v2_latest(
        tmp_path, model, cfg, step=12, visual_group_dro_state=sd
    )
    loaded_latest = torch.load(latest_p, map_location="cpu", weights_only=False)
    assert loaded_latest.get("visual_group_dro_state") == sd

    pc_p = tr.atomic_save_v2_pre_cooldown(
        tmp_path, model, cfg, step=12, visual_group_dro_state=sd
    )
    loaded_pc = torch.load(pc_p, map_location="cpu", weights_only=False)
    assert loaded_pc.get("visual_group_dro_state") == sd


def test_deficit_jit_controller_get_pool_kwargs_includes_aux_weights() -> None:
    """DeficitJitController.get_pool_kwargs() exposes micro_v6_weights and var10_weights for AsyncJitRenderPool."""
    import deficit_jit_controller as djc

    ctrl = djc.DeficitJitController()
    ctrl.update_from_deficits(
        {
            "renderer_signals": {"verovio": 0.6, "lilypond": 0.4, "musescore": 0.2, "hw_sim": 0.8},
            "micro_v6_signals": {"m0_bracket": 0.7, "m3_dyn_style": 0.3},
            "var10_signals": {"domain:hw_sim": 0.8, "tier:T5_vocal_ensemble": 0.2},
        }
    )
    pk = ctrl.get_pool_kwargs()
    assert set(pk.keys()) == {"printed_weights", "hw_sim_prob", "micro_v6_weights", "var10_weights"}
    assert pk["micro_v6_weights"] == ctrl.micro_v6_weights
    assert pk["var10_weights"] == ctrl.var10_weights
    assert "m0_bracket" in pk["micro_v6_weights"]
    assert "domain:hw_sim" in pk["var10_weights"]
