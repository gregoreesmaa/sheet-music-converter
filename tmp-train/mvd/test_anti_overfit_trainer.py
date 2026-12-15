"""CPU unit tests for anti-overfitting fixes in train_uni_v2.py and soup_checkpoints.py."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch
import torch.nn as nn

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

import bekern_full as bf  # noqa: E402
import soup_checkpoints as soup_mod  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr_v2 as v2  # noqa: E402


# ---------------------------------------------------------------------------
# 1. P0 Dead-Token Masking (compute_logit_z_loss & bekern_full CE)
# ---------------------------------------------------------------------------

def test_p0_dead_token_masking_in_logit_z_loss() -> None:
    """Dead tokens (pad_id, 747 <prev_state>, 748 </prev_state>) must NOT create a ln(2)^2 floor."""
    v = bf.FULL_VOCAB_SIZE  # 750
    pad_id = bf.PAD_ID  # 261
    # All active tokens at -20 except target token 10 at 0.0 -> true LSE is ~0.0.
    # Set dead tokens (pad_id, 747, 748) to 0.0 (zero-init dead logits).
    logits = torch.full((1, 2, v), -20.0, dtype=torch.float32)
    logits[0, 0, 10] = 0.0
    logits[0, 0, pad_id] = 0.0
    logits[0, 0, 747] = 0.0
    logits[0, 0, 748] = 0.0
    logits[0, 1, 12] = 0.0
    logits[0, 1, 747] = 5.0  # extreme dead-logit spike must also be masked
    logits[0, 1, 748] = 5.0
    labels = torch.tensor([[10, 12]], dtype=torch.long)

    z_loss = tv2.compute_logit_z_loss(logits, labels, ignore_index=pad_id)
    # Without masking, z[747]=0 creates ln(2)^2 ~= 0.4804 (or 25.0 for +5.0).
    assert float(z_loss.item()) < 1e-6


def test_p0_dead_token_masking_in_bekern_full_ce_and_label_smoothing() -> None:
    """Masking pad_id/747/748 in bekern_full CE keeps loss finite and invariant to dead logits."""
    torch.manual_seed(7)
    cfg = tv2._build_cfg_from_args(
        tv2.build_arg_parser().parse_args(["--preset", "tiny", "--bekern-full", "--mtp-k", "1"])
    )
    model = v2.UniOMRv2Net(cfg).eval()
    imgs = torch.rand(1, 3, 64, 64)
    seq = torch.tensor(
        [[bf.BOS_ID, bf.FULL_TOKEN_TO_ID["<schema:full>"], 10, 11, 12, bf.EOS_ID]],
        dtype=torch.long,
    )
    lm = torch.tensor([15], dtype=torch.long)

    l1, _ = tv2.forward_and_loss_v2(
        model, imgs, seq, kind="fullpage", use_bf16=False,
        mtp_loss_weight=0.0, saliency_loss_weight=0.0, sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0, staff_seg_loss_weight=0.0, stroke_hog_weight=0.0,
        label_smoothing=0.03, layer_masks=lm,
    )
    assert torch.isfinite(l1["ce_loss"])
    assert float(l1["ce_loss"].item()) < 20.0

    # Perturb dead token rows (pad_id, 747, 748) in lm_head by +5.0 -> CE must be identical!
    with torch.no_grad():
        for dead_id in (bf.PAD_ID, bf.PREV_STATE_OPEN_ID, bf.PREV_STATE_CLOSE_ID):
            model.lm_head.weight[dead_id] += 5.0
    l2, _ = tv2.forward_and_loss_v2(
        model, imgs, seq, kind="fullpage", use_bf16=False,
        mtp_loss_weight=0.0, saliency_loss_weight=0.0, sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0, staff_seg_loss_weight=0.0, stroke_hog_weight=0.0,
        label_smoothing=0.03, layer_masks=lm,
    )
    assert float(l2["ce_loss"].item()) == pytest.approx(float(l1["ce_loss"].item()), rel=1e-5, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. Calibrated Defaults & lm_head Spectral-Norm Clamp
# ---------------------------------------------------------------------------

def test_calibrated_anti_overfit_cli_defaults() -> None:
    args = tv2.build_arg_parser().parse_args([])
    assert args.label_smoothing == pytest.approx(0.03)
    assert args.logit_z_loss_weight == pytest.approx(1e-5)
    assert args.tok_dropout == pytest.approx(0.12)
    assert args.mixstyle_prob == pytest.approx(0.30)
    assert args.gpu_ema_decay == pytest.approx(0.9985)
    assert args.gpu_ema_cooldown_decay == pytest.approx(0.0)
    assert args.weight_decay == pytest.approx(0.04)
    assert args.lm_head_weight_decay == pytest.approx(0.05)
    assert args.lm_head_max_sigma == pytest.approx(25.0)
    assert args.cautious_muon is True
    assert args.muon_cooldown_weight_decay == pytest.approx(0.005)
    assert args.aux_cooldown_decay is True
    assert args.backbone_lr_scale == pytest.approx(1.0)
    assert args.encoder_lr_scale == pytest.approx(1.0)
    assert args.early_dec_lr_scale == pytest.approx(1.0)
    assert args.backbone_weight_decay is None
    assert args.max_run_epochs_per_bucket == "0.0"
    assert args.ce_inv_freq_gamma == pytest.approx(0.0)


def test_lm_head_spectral_norm_clamp() -> None:
    torch.manual_seed(0)
    m = nn.Module()
    m.lm_head = nn.Linear(32, 64, bias=True)
    with torch.no_grad():
        # Force a large singular value ~100.0
        m.lm_head.weight.copy_(torch.randn(64, 32) * 15.0)
    pre_sigma = float(torch.linalg.svdvals(m.lm_head.weight)[0].item())
    assert pre_sigma > 50.0

    # Multiple 1-step power iterations converge tightly to <= 25.0
    for _ in range(30):
        tv2.clamp_lm_head_spectral_norm_(m, max_sigma=25.0, n_iters=1)
    post_sigma = float(torch.linalg.svdvals(m.lm_head.weight)[0].item())
    assert post_sigma <= 25.05

    # Below threshold must NOT shrink the matrix
    w_before = m.lm_head.weight.detach().clone()
    tv2.clamp_lm_head_spectral_norm_(m, max_sigma=40.0, n_iters=1)
    assert torch.allclose(m.lm_head.weight, w_before)


# ---------------------------------------------------------------------------
# 3. Muon Geometry: p2_proj Routing, Fused-Proj Cap, Cautious Muon, Discriminative LR
# ---------------------------------------------------------------------------

class _MockMuonModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.conv = nn.Conv2d(3, 8, 3)
        self.encoder = nn.Module()
        self.encoder.patch_merger = nn.Module()
        self.encoder.patch_merger.p2_proj = nn.Linear(16, 16, bias=False)
        self.encoder.patch_merger.proj = nn.Linear(16, 16, bias=False)
        self.encoder.axial_layers = nn.ModuleList([nn.Linear(16, 16, bias=False)])
        self.dec_layers = nn.ModuleList([
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
        ])
        self.lm_head = nn.Linear(16, 32, bias=True)


def test_p2_proj_routed_out_of_muon_and_discriminative_lr() -> None:
    model = _MockMuonModel()
    muon_named, adamw_named = tv2.partition_muon_adamw_params(model)
    muon_names = {n for n, _ in muon_named}
    adamw_names = {n for n, _ in adamw_named}
    assert "encoder.patch_merger.p2_proj.weight" not in muon_names
    assert "encoder.patch_merger.p2_proj.weight" in adamw_names
    assert "encoder.patch_merger.proj.weight" in muon_names

    # Fused-projection match_rms_adamw cap: 3:1 (qkv_proj) capped at 2:1
    lr_2x = tv2._muon_adjust_lr(1e-3, "match_rms_adamw", torch.Size([512, 256]))
    lr_3x = tv2._muon_adjust_lr(1e-3, "match_rms_adamw", torch.Size([768, 256]))
    lr_6x = tv2._muon_adjust_lr(1e-3, "match_rms_adamw", torch.Size([1536, 256]))
    assert lr_3x == pytest.approx(lr_2x, rel=1e-6)
    assert lr_6x == pytest.approx(lr_2x, rel=1e-6)

    # Discriminative layer-wise LR + lm_head/backbone WD
    opt = tv2.build_optimizer_v2(
        model,
        optimizer_name="muon",
        lr=1e-3,
        weight_decay=0.04,
        lm_head_weight_decay=0.05,
        backbone_weight_decay=0.03,
        backbone_lr_scale=0.25,
        encoder_lr_scale=0.35,
        early_dec_lr_scale=0.60,
        device_type="cpu",
        allow_cpu_muon=True,
    )
    muon_opt, adamw_opt = opt.optimizers
    muon_lr_by_param = {
        id(p): pg["lr"] for pg in muon_opt.param_groups for p in pg["params"]
    }
    assert muon_lr_by_param[id(model.encoder.axial_layers[0].weight)] == pytest.approx(1e-3 * 0.35)
    assert muon_lr_by_param[id(model.dec_layers[0].weight)] == pytest.approx(1e-3 * 0.60)
    assert muon_lr_by_param[id(model.dec_layers[1].weight)] == pytest.approx(1e-3 * 0.60)
    assert muon_lr_by_param[id(model.dec_layers[2].weight)] == pytest.approx(1e-3 * 1.0)
    assert muon_lr_by_param[id(model.dec_layers[3].weight)] == pytest.approx(1e-3 * 1.0)

    adamw_meta = {
        id(p): (pg["lr"], pg["weight_decay"])
        for pg in adamw_opt.param_groups
        for p in pg["params"]
    }
    assert adamw_meta[id(model.backbone.conv.weight)] == pytest.approx((1e-3 * 0.25, 0.03))
    assert adamw_meta[id(model.lm_head.weight)] == pytest.approx((1e-3 * 1.0, 0.05))


def test_cautious_muon_masks_disagreeing_entries_and_wd_anneal() -> None:
    torch.manual_seed(42)
    p = nn.Parameter(torch.zeros(8, 8))
    opt = tv2.BatchedMuon([p], lr=0.1, weight_decay=0.0, momentum=0.95, nesterov=True, cautious=True)
    # Step 1: establish strong positive momentum buffer
    p.grad = torch.ones(8, 8)
    opt.step()
    w_after_1 = p.detach().clone()
    # Step 2: flip half of gradient signs to negative while momentum is strongly positive.
    # With Cautious Muon, entries where ortho * grad <= 0 MUST NOT move in the opposing direction.
    g2 = torch.ones(8, 8)
    g2[:4, :] = -0.05  # small negative grad overwhelmed by positive momentum buffer
    p.grad = g2.clone()
    opt.step()
    delta = p.detach() - w_after_1
    # Top 4 rows had negative grad but positive momentum ortho -> cautious mask zeros their update!
    assert torch.allclose(delta[:4, :], torch.zeros_like(delta[:4, :]), atol=1e-6)
    # Bottom 4 rows agreed in sign -> moved negatively (-adj_lr * ortho)
    assert float(delta[4:, :].mean().item()) < -1e-3

    # Cooldown muon_wd anneal 0.03 -> 0.005
    assert tv2.compute_muon_wd_for_step(75, 100, 10, 0.03, 0.005, "wsd", 0.25) == pytest.approx(0.03)
    assert tv2.compute_muon_wd_for_step(100, 100, 10, 0.03, 0.005, "wsd", 0.25) == pytest.approx(0.005)
    # Aux cooldown scales
    assert tv2.compute_aux_cooldown_scales(75, 100, 10, schedule="wsd", wsd_decay_frac=0.25) == (1.0, 1.0)
    s_end, t_end = tv2.compute_aux_cooldown_scales(100, 100, 10, schedule="wsd", wsd_decay_frac=0.25)
    assert s_end == pytest.approx(0.1)
    assert t_end == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Engraver Routing, Epoch Caps & <transpose> Token Weight
# ---------------------------------------------------------------------------

def test_lilypond_osmd_routing_and_transpose_weight() -> None:
    # domain=="pre_engraved" with engraver=="lilypond" routes to non_musescore_engraved
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/d/score_001.png",
            "pre_engraved",
            split_iter28_buckets=True,
            engraver="lilypond",
        )
        == "non_musescore_engraved"
    )
    # Non-lilypond pre_engraved still routes to pre_engraved
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/d/nifc_001.png",
            "pre_engraved",
            split_iter28_buckets=True,
            engraver="nifc",
        )
        == "pre_engraved"
    )
    # OSMD path marker routes to non_musescore_engraved
    assert "osmd" in tv2._NON_MUSESCORE_ENGRAVED_MARKERS
    assert (
        tv2.classify_fullpage_bucket_v2(
            "/d/uni-osmd-iter10/page_01.png",
            "printed",
            split_iter28_buckets=True,
        )
        == "non_musescore_engraved"
    )

    # <transpose> dropped from _STATE_TOKEN_PREFIXES -> CE weight == 1.0 (not 2.5)
    assert "<transpose>" not in tv2._STATE_TOKEN_PREFIXES
    tv2._CE_TOKEN_WEIGHT_CACHE.clear()
    w = tv2.build_ce_token_weights(bf.FULL_VOCAB_SIZE, state_weight=2.5, expr_weight=1.5, struct_weight=3.0)
    tr_id = bf.FULL_TOKEN_TO_ID["<transpose>"]
    assert float(w[tr_id].item()) == pytest.approx(1.0)

    # Power-law inverse-frequency weights capped at 3.5x and zero-count tokens stay 1.0
    counts = torch.tensor([0, 1000, 100, 10, 1], dtype=torch.long)
    inv_w = tv2.build_inv_freq_token_weights(counts, gamma=0.25, max_weight=3.5)
    assert float(inv_w[0].item()) == pytest.approx(1.0)
    assert float(inv_w[1].item()) == pytest.approx(1.0)
    assert float(inv_w[4].item()) <= 3.5 + 1e-6
    assert float(inv_w[4].item()) > float(inv_w[2].item())


def test_archival_repeat_cap_not_exempt_and_run_epoch_caps() -> None:
    pairs = [
        (f"/d/arch_{i}.jpg", ["bar"], "real_hw_archival") for i in range(10)
    ] + [
        (f"/d/printed_{i}.jpg", ["bar"], "printed") for i in range(600)
    ]
    sampler = tv2.ArchivalStratifiedFullPageSampler(
        pairs,
        preset="v14_iter30",
        max_image_repeats=4,
        max_run_epochs_per_bucket="real_hw_archival:6.0,default:4.0",
        planned_total_samples=2000,
    )
    assert "real_hw_archival" not in sampler.repeat_cap_exempt_buckets
    # 10 archival rows * 6.0 max epochs / 2000 planned samples = 0.03 max weight
    assert sampler.active_weights["real_hw_archival"] <= 0.03 + 1e-6


# ---------------------------------------------------------------------------
# 5. soup_checkpoints.py Key Averaging & Base Head Preservation
# ---------------------------------------------------------------------------

def test_soup_checkpoints_averages_common_and_preserves_base_heads(tmp_path: Path) -> None:
    ckpt_a_p = tmp_path / "a.pt"
    ckpt_b_p = tmp_path / "b.pt"
    out_p = tmp_path / "soup.pt"

    sd_a = {
        "shared.weight": torch.full((4, 4), 2.0),
        "mismatch.weight": torch.full((2, 2), 99.0),
        "a_only.weight": torch.full((3,), 7.0),
        "step_buf": torch.tensor(10, dtype=torch.long),
    }
    sd_b = {
        "shared.weight": torch.full((4, 4), 6.0),
        "mismatch.weight": torch.full((3, 3), 5.0),
        "sys_y_head.weight": torch.full((2, 4), 11.0),
        "step_buf": torch.tensor(20, dtype=torch.long),
    }
    torch.save({"model": sd_a, "step": 12000}, ckpt_a_p)
    torch.save({"model": sd_b, "step": 16000, "tag": "iter31"}, ckpt_b_p)

    res = soup_mod.soup_checkpoints(
        [ckpt_a_p, ckpt_b_p],
        [0.5, 0.5],
        base_path=ckpt_b_p,
        out_path=out_p,
    )
    assert out_p.is_file()
    assert res["n_averaged_keys"] == 1
    assert res["n_preserved_exclusive"] == 1
    assert res["n_preserved_shape_mismatch"] == 1
    assert res["n_preserved_nonfloat"] == 1

    loaded = torch.load(str(out_p), map_location="cpu", weights_only=False)
    assert loaded["tag"] == "iter31"
    msd = loaded["model"]
    assert "a_only.weight" not in msd
    assert torch.allclose(msd["shared.weight"], torch.full((4, 4), 4.0))
    assert torch.allclose(msd["sys_y_head.weight"], torch.full((2, 4), 11.0))
    assert torch.allclose(msd["mismatch.weight"], torch.full((3, 3), 5.0))
    assert int(msd["step_buf"].item()) == 20
