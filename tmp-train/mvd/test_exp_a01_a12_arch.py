#!/usr/bin/env python3
"""CPU unit tests for Wave-A Architectural Proxies:
- EXP-A01: ColumnarStaffRectifier (+0.08M, zero-init /8 vertical-only unwarping)
- EXP-A12: Vertical-Profile StructureVerifyHead + zero-init EosProgressGate (+0.55M)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
from uni_omr_v2 import (  # noqa: E402
    ColumnarStaffRectifier,
    EosProgressGate,
    StructureVerifyHead,
    UniOMRv2Config,
    UniOMRv2Net,
)


def _make_tiny_cfg(**overrides) -> UniOMRv2Config:
    kw = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(16, 32, 48, 64),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=16,
        max_mem_tokens=64,
        mtp_k=1,
        use_yoco_cla=True,
        yoco_cross_banks=(0,),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_staff_seg_aux=True,
        use_sys_count_aux=True,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        pad_id=bekern_full.PAD_ID,
        bos_id=bekern_full.BOS_ID,
        eos_id=bekern_full.EOS_ID,
        sys_id=bekern_full.SYS_ID,
        music_vocab_end=bekern_full.MUSIC_VOCAB_END,
        use_text_aux_head=True,
        text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
        text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
    )
    kw.update(overrides)
    return UniOMRv2Config(**kw)


def _make_dummy_inputs():
    torch.manual_seed(17)
    images = torch.rand((2, 3, 64, 96), dtype=torch.float32)
    text = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys> clef-G-2 quarter D 4 bar"
    enc = bekern_full.encode_bekern_full_sequence(text, add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0).repeat(2, 1)
    return images, seq


@pytest.mark.parametrize(
    "enable_rect,enable_vp",
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_step0_exact_zero_diff_warmstart_from_iter23_state_dict(enable_rect: bool, enable_vp: bool):
    """Loading baseline state_dict (strict=False) into EXP-A01/A12 MUST yield exact 0.0 logit diff at step 0."""
    torch.manual_seed(101)
    base_model = UniOMRv2Net(_make_tiny_cfg()).eval()
    aug_model = UniOMRv2Net(
        _make_tiny_cfg(
            enable_staff_rectifier=enable_rect,
            enable_vprofile_struct_head=enable_vp,
        )
    ).eval()

    missing, unexpected = aug_model.load_state_dict(base_model.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0  # new Wave-A params are initialized fresh (zero-init output layers)

    images, seq = _make_dummy_inputs()
    tgt_in = seq[:, :-1]
    with torch.no_grad():
        out_base = base_model(images, tgt_in, return_aux=False, return_mtp=False)
        out_aug = aug_model(images, tgt_in, return_aux=False, return_mtp=False)

    max_diff = float((out_base["logits"] - out_aug["logits"]).abs().max().item())
    assert max_diff == 0.0, f"Expected exact 0.0 step-0 diff for rect={enable_rect}, vp={enable_vp}, got {max_diff}"
    if enable_rect:
        assert "rect_dy" in out_aug
        assert float(out_aug["rect_dy"].abs().max().item()) == 0.0
    if enable_vp:
        assert "vprofile_sys_pred" in out_aug and out_aug["vprofile_sys_pred"].shape == (2,)
        assert "vprofile_staves_pred" in out_aug and out_aug["vprofile_staves_pred"].shape == (2,)


def test_nonzero_finite_gradients_flow_through_a01_and_a12():
    """Both ColumnarStaffRectifier and StructureVerifyHead + EosProgressGate must receive finite nonzero grads."""
    torch.manual_seed(202)
    model = UniOMRv2Net(
        _make_tiny_cfg(
            enable_staff_rectifier=True,
            enable_vprofile_struct_head=True,
        )
    ).train()
    images, seq = _make_dummy_inputs()

    losses, out = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw"],
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        stroke_hog_weight=0.0,
        label_smoothing=0.0,
    )
    assert torch.isfinite(losses["loss"])
    assert "rect_smooth_loss" in losses and torch.isfinite(losses["rect_smooth_loss"])
    assert "vprofile_struct_loss" in losses and torch.isfinite(losses["vprofile_struct_loss"])
    assert float(losses["vprofile_struct_loss"].item()) > 0.0

    losses["loss"].backward()

    # EXP-A01: ColumnarStaffRectifier out_conv receives nonzero finite gradient from CE loss via grid_sample
    rect_out_grad = model.backbone.staff_rectifier.out_conv.weight.grad
    assert rect_out_grad is not None
    assert torch.isfinite(rect_out_grad).all()
    assert float(rect_out_grad.abs().sum().item()) > 0.0

    # EXP-A12: StructureVerifyHead & EosProgressGate both receive nonzero finite gradients
    vp_sys_grad = model.vprofile_struct_head.sys_head.weight.grad
    vp_staves_grad = model.vprofile_struct_head.staves_head.weight.grad
    eos_gate_grad = model.eos_progress_gate.fc2.weight.grad
    for name, g in [
        ("vprofile.sys_head", vp_sys_grad),
        ("vprofile.staves_head", vp_staves_grad),
        ("eos_progress_gate.fc2", eos_gate_grad),
    ]:
        assert g is not None, f"{name} grad is None"
        assert torch.isfinite(g).all(), f"{name} grad is non-finite"
        assert float(g.abs().sum().item()) > 0.0, f"{name} grad is zero"


def test_wave_a_param_counts_and_cli_defaults():
    # Pro200M dimensions: c3=240, d_model=768
    rect = ColumnarStaffRectifier(240, hidden_ch=64)
    vp = StructureVerifyHead(240, hidden_ch=128)
    gate = EosProgressGate(768, hidden_dim=256)
    n_rect = sum(p.numel() for p in rect.parameters())
    n_vp = sum(p.numel() for p in vp.parameters())
    n_gate = sum(p.numel() for p in gate.parameters())
    assert n_rect < 100_000, f"ColumnarStaffRectifier too large: {n_rect}"
    assert 200_000 <= n_vp <= 500_000, f"StructureVerifyHead unexpected size: {n_vp}"
    assert 150_000 <= n_gate <= 250_000, f"EosProgressGate unexpected size: {n_gate}"

    # CLI flags default OFF
    args_def = tv2.build_arg_parser().parse_args([])
    assert args_def.enable_staff_rectifier is False
    assert args_def.enable_vprofile_struct_head is False
    cfg_def = tv2._build_cfg_from_args(args_def)
    assert cfg_def.enable_staff_rectifier is False
    assert cfg_def.enable_vprofile_struct_head is False

    # Opt-in flags propagate into UniOMRv2Config
    args_on = tv2.build_arg_parser().parse_args([
        "--enable-staff-rectifier",
        "--rectifier-max-disp", "0.08",
        "--rectifier-smooth-weight", "0.03",
        "--enable-vprofile-struct-head",
        "--vprofile-struct-loss-weight", "0.25",
    ])
    cfg_on = tv2._build_cfg_from_args(args_on)
    assert cfg_on.enable_staff_rectifier is True
    assert cfg_on.rectifier_max_disp == pytest.approx(0.08)
    assert cfg_on.rectifier_smooth_weight == pytest.approx(0.03)
    assert cfg_on.enable_vprofile_struct_head is True
    assert cfg_on.vprofile_struct_loss_weight == pytest.approx(0.25)
