"""Unit tests for surgical iter29 (199M) -> v3_rebalanced_140m (144M) warm-start projection
and pretrain_ijepa_rism_v2.py Phase-4 compatibility updates.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net


def _build_mock_iter29_ckpt(path: Path) -> Path:
    """Create a realistic mock iter29 (199M, 747-vocab, 4-reg, 12-dec) checkpoint."""
    torch.manual_seed(1234)
    cfg = UniOMRv2Config.iter16_pro200m(
        vocab_size=747,
        n_register_tokens=4,
        aniso_patch_merger=True,
        p2_subpatch_pack=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_prose_layout_head=False,
        use_scale_id_emb=False,
    )
    model = UniOMRv2Net(cfg)
    # Apply realistic power-law neuron/channel importance decay (as in trained OMR checkpoints)
    # so top-k structured pruning metrics reflect realistic trained spectra.
    with torch.no_grad():
        for name, mod in model.named_modules():
            if hasattr(mod, "pw1") and hasattr(mod, "pw2"):
                hidden = mod.pw1.weight.shape[0]
                decay = torch.linspace(1.0, 0.08, hidden).pow(1.5)
                mod.pw1.weight.mul_(decay.view(-1, 1, 1, 1))
                mod.pw2.weight.mul_(decay.view(1, -1, 1, 1))
            if hasattr(mod, "w_gate_up") and hasattr(mod, "w_down"):
                d_ff = mod.w_down.weight.shape[1]
                decay = torch.linspace(1.0, 0.05, d_ff).pow(1.6)
                mod.w_gate_up.weight[:d_ff].mul_(decay.view(-1, 1))
                mod.w_gate_up.weight[d_ff:].mul_(decay.view(-1, 1))
                mod.w_down.weight.mul_(decay.view(1, -1))
        # Give cross-KV head pairs (2h, 2h+1) a realistic randomly-rotated shared subspace
        # (raw cos ~ 0.0 as in trained iter29, while Orthogonal Procrustes recovers >= 0.85).
        for tb in (0, 3, 7):
            ca = model.dec_layers[tb].cross_attn
            wk = ca.k_proj.weight.view(12, 2, 32, 768)
            wv = ca.v_proj.weight.view(12, 64, 768)
            wks = ca.k_coord_proj.weight.view(12, 2, 8, 128)
            for h in range(6):
                h0, h1 = 2 * h, 2 * h + 1
                for sub_i in (0, 1):
                    q_k, _ = torch.linalg.qr(torch.randn(32, 32))
                    wk[h1, sub_i].copy_(0.85 * (q_k @ wk[h0, sub_i]) + 0.15 * wk[h1, sub_i])
                    q_ks, _ = torch.linalg.qr(torch.randn(8, 8))
                    wks[h1, sub_i].copy_(0.85 * (q_ks @ wks[h0, sub_i]) + 0.15 * wks[h1, sub_i])
                q_v, _ = torch.linalg.qr(torch.randn(64, 64))
                wv[h1].copy_(0.85 * (q_v @ wv[h0]) + 0.15 * wv[h1])
    ckpt = {
        "cfg": dataclasses.asdict(cfg),
        "model": model.state_dict(),
        "step": 4000,
    }
    torch.save(ckpt, path)
    return path


def _build_mock_prose_head_ckpt(path: Path) -> tuple[Path, torch.Tensor]:
    """Create a mock ProseLayoutHead checkpoint with a recognizable sentinel bias."""
    from prose_layout_head import ProseLayoutHead

    torch.manual_seed(4321)
    head = ProseLayoutHead(320)
    sentinel = torch.linspace(-0.5, 0.5, head.heatmap_head.bias.numel())
    with torch.no_grad():
        head.heatmap_head.bias.copy_(sentinel)
    torch.save({"model": head.state_dict()}, path)
    return path, sentinel


def test_project_iter29_to_v3_140m_preserves_step0_subspaces(tmp_path: Path) -> None:
    from project_iter29_to_v3_140m import project_checkpoint

    src_ckpt = _build_mock_iter29_ckpt(tmp_path / "src_mock_199m.pt")
    prose_ckpt, sentinel_bias = _build_mock_prose_head_ckpt(tmp_path / "prose_head_mock.pt")
    out_ckpt = tmp_path / "out_mock_144m.pt"

    metrics = project_checkpoint(src_ckpt, prose_ckpt, out_ckpt)

    assert metrics["pw_stage1_cos"] >= 0.85, f"pw_stage1_cos too low: {metrics['pw_stage1_cos']}"
    assert metrics["ca_procrustes_cos"] >= 0.85, f"ca_procrustes_cos too low: {metrics['ca_procrustes_cos']}"
    assert metrics["swiglu_topk_cos"] >= 0.81, f"swiglu_topk_cos too low: {metrics['swiglu_topk_cos']}"

    out_obj = torch.load(out_ckpt, map_location="cpu", weights_only=False)
    sd = out_obj["model"]

    # Exact ResFormer v_res_alpha=-20.0 on newly-minted bank S[1] (from T[0] which has no v_res_alpha)
    v_res_1 = sd["dec_layers.1.cross_attn.v_res_alpha"]
    assert v_res_1.shape == (1, 6, 1, 1)
    assert torch.allclose(v_res_1, torch.full_like(v_res_1, -20.0))
    assert v_res_1.mean().item() == pytest.approx(-20.0)

    # Register tokens expanded 4 -> 8
    assert sd["encoder.register_tokens"].shape == (1, 8, 768)
    src_sd = torch.load(src_ckpt, map_location="cpu", weights_only=False)["model"]
    assert torch.equal(sd["encoder.register_tokens"][:, :4, :], src_sd["encoder.register_tokens"])

    # Zero-initialized Two-Gear scale_id embeddings & P2 subpatch projection
    assert (sd["encoder.scale_id_emb.weight"] == 0).all()
    assert (sd["encoder.scale_id_coord_emb.weight"] == 0).all()
    assert (sd["encoder.patch_merger.p2_proj.weight"] == 0).all()

    # ProseLayoutHead weights transferred cleanly
    assert torch.allclose(sd["encoder.prose_layout_head.heatmap_head.bias"], sentinel_bias)

    # Strict load into UniOMRv2Net(UniOMRv2Config.v3_rebalanced_140m()) succeeds cleanly
    dst_cfg = UniOMRv2Config.v3_rebalanced_140m()
    dst_model = UniOMRv2Net(dst_cfg)
    dst_model.load_state_dict(sd, strict=True)

    # Forward smoke test on CPU
    dst_model.eval()
    with torch.no_grad():
        img = torch.rand(1, 3, 64, 64)
        feat, p2, _ = dst_model.backbone(img, return_pyramid=True)
        mem_levels, info = dst_model.encoder(feat, images=img, p2=p2)
        assert mem_levels[-1].isfinite().all()
        assert info["routed_coords"].isfinite().all()


def test_pretrain_ijepa_v2_supports_140m_vocab_and_p2_subpatch(tmp_path: Path) -> None:
    import pretrain_ijepa_rism_v2 as ssl
    from project_iter29_to_v3_140m import project_checkpoint

    # 1. Vocab size 750 resolution
    vocab_750 = ssl._resolve_vocab_for_size(750)
    assert len(vocab_750) == 750
    assert vocab_750[747] == "<prev_state>"
    assert vocab_750[748] == "</prev_state>"
    assert vocab_750[749] == "<partial_bar>"

    # 2. load_supervised_warmstart preserves float stage_expand & deepstack_bank_map
    src_ckpt = _build_mock_iter29_ckpt(tmp_path / "src_mock_199m.pt")
    out_ckpt = tmp_path / "out_mock_144m.pt"
    project_checkpoint(src_ckpt, None, out_ckpt)

    model, cfg, init_vocab, report = ssl.load_supervised_warmstart(out_ckpt)
    assert cfg.vocab_size == 750
    assert len(init_vocab) == 750
    assert cfg.stage_expand == (1.0, 1.25, 2.0, 2.0)
    assert cfg.deepstack_bank_map == (0, 0, 1, -1, -1, -1)
    assert cfg.yoco_cross_banks == (0, 1, 3, 4, 6, 7)
    assert report["backbone_tensors"] > 0

    # 3. EMAEncoderTeacherV2.encode & encode_student_aligned_v2 forward with p2_subpatch_pack=True
    teacher = ssl.EMAEncoderTeacherV2(model)
    img = torch.rand(1, 3, 64, 64)
    t_levels, t_coords, t_info = teacher.encode(img)
    assert all(t.isfinite().all() for t in t_levels)
    s_levels, sal_s, p2 = ssl.encode_student_aligned_v2(
        model, img, t_info["kept_idx"], t_coords, t_info
    )
    assert all(s.isfinite().all() for s in s_levels)
    assert p2.shape[1] == 192

    # 4. CLI flags & verso_bleed=0.0 default
    parser = ssl.build_argparser()
    args = parser.parse_args(
        [
            "--image-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--preset",
            "v3_rebalanced_140m",
            "--no-cudnn",
            "--disable-random-gram",
            "--vicreg-var-weight",
            "1.0",
            "--vicreg-cov-weight",
            "0.04",
        ]
    )
    assert args.no_cudnn is True
    assert args.verso_bleed == 0.0
    assert args.disable_random_gram is True
    assert args.vicreg_var_weight == pytest.approx(1.0)
    assert args.vicreg_cov_weight == pytest.approx(0.04)


def test_widened_backbone_channels_escape_zero_grad_saddle_point() -> None:
    """Widened Stage-2/3/4 backbone channels must preserve Step-0 forward parity
    while receiving non-zero Step-1 gradients (and activating all outgoing/DW slices
    on Step 2 under AdamW) rather than sitting at a 0.0 zero-gradient saddle point.
    """
    from project_iter29_to_v3_140m import (
        _complement_indices,
        _group_indices,
        _pixel_unshuffle_indices,
        _project_backbone,
    )

    torch.manual_seed(77)
    src_cfg = UniOMRv2Config.iter16_pro200m(
        vocab_size=747,
        n_register_tokens=4,
        aniso_patch_merger=True,
        p2_subpatch_pack=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_prose_layout_head=False,
        use_scale_id_emb=False,
    )
    src_model = UniOMRv2Net(src_cfg)
    src_sd = src_model.state_dict()

    dst_cfg = UniOMRv2Config.v3_rebalanced_140m()
    dst_model = UniOMRv2Net(dst_cfg)
    dst_sd = {k: v.clone() for k, v in dst_model.state_dict().items()}
    _project_backbone(src_sd, dst_sd, dst_cfg)
    dst_model.load_state_dict(dst_sd, strict=True)

    c_old = [64, 128, 240, 448]
    c_new = [int(c) for c in dst_cfg.backbone_channels]
    old_idx = [_group_indices(co, cn, groups=16) for co, cn in zip(c_old, c_new)]
    new_idx = [_complement_indices(cn, oi) for cn, oi in zip(c_new, old_idx)]
    p2u_old = _pixel_unshuffle_indices(old_idx[1], r=2)
    p2u_new = _complement_indices(c_new[1] * 4, p2u_old)

    # 1. Step-0 forward parity vs pure-zero widened outgoing weights (must be bit-exact)
    zero_sd = {k: v.clone() for k, v in dst_sd.items()}
    zero_sd["backbone.stage3.down.0.weight"][:, new_idx[1]] = 0.0
    zero_sd["backbone.stage4.down.0.weight"][:, new_idx[2]] = 0.0
    for s_i, sname in ((1, "stage2"), (2, "stage3"), (3, "stage4")):
        for b in range(int(dst_cfg.backbone_blocks[s_i])):
            zero_sd[f"backbone.{sname}.blocks.{b}.pw1.weight"][:, new_idx[s_i]] = 0.0
            h_old = int(src_sd[f"backbone.{sname}.blocks.{b}.pw1.weight"].shape[0])
            if zero_sd[f"backbone.{sname}.blocks.{b}.pw2.weight"].shape[1] > h_old:
                zero_sd[f"backbone.{sname}.blocks.{b}.pw2.weight"][:, h_old:] = 0.0
    zero_sd["backbone.p2_to_p3.proj.weight"][:, p2u_new] = 0.0
    zero_sd["backbone.p2_to_p4.proj.weight"][:, p2u_new] = 0.0
    zero_sd["backbone.proj.weight"][:, new_idx[3]] = 0.0

    zero_model = UniOMRv2Net(dst_cfg)
    zero_model.load_state_dict(zero_sd, strict=True)
    dst_model.eval()
    zero_model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out_new, p2_new, p3_new = dst_model.backbone(x, return_pyramid=True)
        out_zero, p2_zero, p3_zero = zero_model.backbone(x, return_pyramid=True)
    assert torch.equal(out_new, out_zero)
    assert torch.equal(p2_new, p2_zero)
    assert torch.equal(p3_new, p3_zero)

    # 2. Step-1 backward: every widened channel in Stage 2/3/4 gets non-zero incoming gradients
    dst_model.train()
    opt = torch.optim.AdamW(dst_model.backbone.parameters(), lr=1e-3, weight_decay=0.0)
    opt.zero_grad()
    out, _, _ = dst_model.backbone(x, return_pyramid=True)
    out.pow(2).mean().backward()

    for s_i, sname in ((1, "stage2"), (2, "stage3"), (3, "stage4")):
        stage = getattr(dst_model.backbone, sname)
        ni = new_idx[s_i]
        assert stage.down[0].weight.grad[ni].abs().max().item() > 0.0
        assert stage.down[1].weight.grad[ni].abs().max().item() > 0.0
        assert stage.down[1].bias.grad[ni].abs().max().item() > 0.0
        h_old = int(src_sd[f"backbone.{sname}.blocks.0.pw1.weight"].shape[0])
        for b, blk in enumerate(stage.blocks):
            assert blk.gn1.weight.grad[ni].abs().max().item() > 0.0, f"{sname}.blocks.{b}.gn1.weight"
            assert blk.gn1.bias.grad[ni].abs().max().item() > 0.0, f"{sname}.blocks.{b}.gn1.bias"
            assert blk.gn2.weight.grad[ni].abs().max().item() > 0.0, f"{sname}.blocks.{b}.gn2.weight"
            assert blk.gn2.bias.grad[ni].abs().max().item() > 0.0, f"{sname}.blocks.{b}.gn2.bias"
            assert blk.pw2.weight.grad[ni, :].abs().max().item() > 0.0, f"{sname}.blocks.{b}.pw2[new]"
            if blk.pw1.weight.shape[0] > h_old:
                assert blk.pw1.weight.grad[h_old:, :].abs().max().item() > 0.0, f"{sname}.blocks.{b}.pw1[new_h]"

    for lat_name, s_i in (("p2_to_p3", 2), ("p2_to_p4", 3)):
        lat = getattr(dst_model.backbone, lat_name)
        ni = new_idx[s_i]
        assert lat.proj.weight.grad[ni, :].abs().max().item() > 0.0
        assert lat.norm.weight.grad[ni].abs().max().item() > 0.0
        assert lat.norm.bias.grad[ni].abs().max().item() > 0.0

    # 3. Step-2 backward (after 1 AdamW step): ALL widened outgoing & DW slices also have > 0 grad
    opt.step()
    opt.zero_grad()
    out2, _, _ = dst_model.backbone(x, return_pyramid=True)
    out2.pow(2).mean().backward()

    for s_i, sname in ((1, "stage2"), (2, "stage3"), (3, "stage4")):
        stage = getattr(dst_model.backbone, sname)
        ni = new_idx[s_i]
        if s_i >= 2:
            assert stage.down[0].weight.grad[:, new_idx[s_i - 1]].abs().max().item() > 0.0
        b_old = _group_indices(c_old[s_i] // 4, c_new[s_i] // 4, groups=4)
        b_new = _complement_indices(c_new[s_i] // 4, b_old)
        h_old = int(src_sd[f"backbone.{sname}.blocks.0.pw1.weight"].shape[0])
        for b, blk in enumerate(stage.blocks):
            assert blk.dw_horiz.weight.grad[b_new].abs().max().item() > 0.0
            assert blk.dw_vert.weight.grad[b_new].abs().max().item() > 0.0
            assert blk.dw_local.weight.grad[b_new].abs().max().item() > 0.0
            assert blk.pw1.weight.grad[:, ni].abs().max().item() > 0.0
            if blk.pw2.weight.shape[1] > h_old:
                assert blk.pw2.weight.grad[:, h_old:].abs().max().item() > 0.0

    assert dst_model.backbone.p2_to_p3.proj.weight.grad[:, p2u_new].abs().max().item() > 0.0
    assert dst_model.backbone.p2_to_p4.proj.weight.grad[:, p2u_new].abs().max().item() > 0.0
    assert dst_model.backbone.proj.weight.grad[:, new_idx[3]].abs().max().item() > 0.0
