#!/usr/bin/env python3
"""Focused CPU unit tests for EXP-ARCH-03: SysYHead vertical-progress supervision."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_MVD_DIR = Path(__file__).resolve().parent
if str(_MVD_DIR) not in sys.path:
    sys.path.insert(0, str(_MVD_DIR))

from train_uni_v2 import (
    build_arg_parser,
    build_sys_y_targets,
    forward_and_loss_v2,
)
from uni_omr import BOS_ID, EOS_ID, PAD_ID, SYS_ID, VOCAB_SIZE
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net


def _tiny_v2_model(use_sys_y_aux: bool = True) -> UniOMRv2Net:
    cfg = UniOMRv2Config(
        vocab_size=VOCAB_SIZE,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dropout=0.0,
        tok_dropout=0.0,
        mixstyle_prob=0.0,
        max_mem_tokens=256,
        keep_ratio=0.5,
        mtp_k=2,
        use_sys_y_aux=use_sys_y_aux,
        use_sys_count_aux=True,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    return UniOMRv2Net(cfg)


def test_build_sys_y_targets_1_3_5_systems_and_masking() -> None:
    """Verify exact (k + 0.5) / K targets for 1-sys, 3-sys, 5-sys and masking of <pad> & empty-sys."""
    # Row 0: 1-system (0 <sys> tokens) + <eos> + <pad>
    r1 = [10, 11, 12, EOS_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID, PAD_ID]
    # Row 1: 3-system (2 <sys> tokens) + <eos> + <pad>
    r3 = [10, 11, SYS_ID, 20, 21, SYS_ID, 30, EOS_ID, PAD_ID]
    # Row 2: 5-system (4 <sys> tokens), no pad
    r5 = [10, SYS_ID, 20, SYS_ID, 30, SYS_ID, 40, SYS_ID, 50]
    # Row 3: all-pad (n_systems == 0)
    r_pad = [PAD_ID] * 9
    # Row 4: neg-control empty-sys (<eos> + <pad> only, n_systems == 0 when eos_token_id=EOS_ID)
    r_empty = [EOS_ID] + [PAD_ID] * 8

    target_ids = torch.tensor([r1, r3, r5, r_pad, r_empty], dtype=torch.long)
    y = build_sys_y_targets(
        target_ids,
        sys_token_id=SYS_ID,
        pad_token_id=PAD_ID,
        eos_token_id=EOS_ID,
    )
    assert y.shape == target_ids.shape
    assert y.dtype == torch.float32

    exp_r1 = torch.tensor([0.5, 0.5, 0.5, 0.5, -1.0, -1.0, -1.0, -1.0, -1.0])
    exp_r3 = torch.tensor([
        0.5 / 3.0, 0.5 / 3.0,
        1.5 / 3.0, 1.5 / 3.0, 1.5 / 3.0,
        2.5 / 3.0, 2.5 / 3.0, 2.5 / 3.0,
        -1.0,
    ])
    exp_r5 = torch.tensor([0.1, 0.3, 0.3, 0.5, 0.5, 0.7, 0.7, 0.9, 0.9])
    exp_neg = torch.full((9,), -1.0)

    assert torch.allclose(y[0], exp_r1, atol=1e-6)
    assert torch.allclose(y[1], exp_r3, atol=1e-6)
    assert torch.allclose(y[2], exp_r5, atol=1e-6)
    assert torch.allclose(y[3], exp_neg, atol=1e-6)
    assert torch.allclose(y[4], exp_neg, atol=1e-6)

    # 1D input works identically
    y_1d = build_sys_y_targets(torch.tensor(r3, dtype=torch.long), SYS_ID, PAD_ID, EOS_ID)
    assert y_1d.shape == (9,)
    assert torch.allclose(y_1d, exp_r3, atol=1e-6)

    # 3-arg call (without eos_token_id) still masks all-pad sequences
    y_3arg = build_sys_y_targets(torch.tensor([r3, r_pad], dtype=torch.long), SYS_ID, PAD_ID)
    assert torch.allclose(y_3arg[0], exp_r3, atol=1e-6)
    assert torch.allclose(y_3arg[1], exp_neg, atol=1e-6)


def test_sys_y_aux_forward_backward_and_grad_flow() -> None:
    """Verify forward+backward with use_sys_y_aux=True produces finite non-zero loss & sys_y_head grads."""
    torch.manual_seed(42)
    model = _tiny_v2_model(use_sys_y_aux=True)
    model.train()

    images = torch.rand(2, 3, 128, 128)
    seq = torch.tensor(
        [
            [BOS_ID, 10, 11, SYS_ID, 20, 21, SYS_ID, 30, EOS_ID, PAD_ID],
            [BOS_ID, 12, SYS_ID, 22, SYS_ID, 32, SYS_ID, 42, SYS_ID, EOS_ID],
        ],
        dtype=torch.long,
    )

    losses, out = forward_and_loss_v2(
        model,
        images,
        seq,
        kind="fullpage",
        use_sys_y_aux=True,
        sys_y_loss_weight=0.25,
        stroke_hog_weight=0.0,
        cass_prob=0.0,
        device=torch.device("cpu"),
    )

    assert out["sys_y_pred"] is not None
    assert out["sys_y_pred"].shape == (2, seq.shape[1] - 1)
    assert torch.isfinite(losses["sys_y_loss"]).item()
    assert float(losses["sys_y_loss"].item()) > 0.0
    assert torch.isfinite(losses["loss"]).item()

    model.zero_grad(set_to_none=True)
    losses["loss"].backward()

    assert model.sys_y_head is not None
    for name, param in model.sys_y_head.named_parameters():
        assert param.grad is not None, f"Missing grad on sys_y_head.{name}"
        assert torch.isfinite(param.grad).all().item(), f"Non-finite grad on sys_y_head.{name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad on sys_y_head.{name}"


def test_sys_y_aux_cass_branch_and_strip_skip() -> None:
    """Verify CASS branch computes sys_y_loss on fullpage, while strip batches skip sys_y_head."""
    torch.manual_seed(7)
    model = _tiny_v2_model(use_sys_y_aux=True)
    model.train()

    images = torch.rand(2, 3, 128, 128)
    seq = torch.tensor(
        [
            [BOS_ID, 10, 11, SYS_ID, 20, 21, EOS_ID, PAD_ID],
            [BOS_ID, 12, 13, SYS_ID, 22, 23, SYS_ID, EOS_ID],
        ],
        dtype=torch.long,
    )

    # Fullpage + CASS active -> sys_y_loss > 0
    losses_cass, out_cass = forward_and_loss_v2(
        model,
        images,
        seq,
        kind="fullpage",
        use_sys_y_aux=True,
        sys_y_loss_weight=0.25,
        stroke_hog_weight=0.0,
        cass_prob=0.5,
        device=torch.device("cpu"),
    )
    assert out_cass["sys_y_pred"] is not None
    assert float(losses_cass["sys_y_loss"].item()) > 0.0

    # Strip batch with use_sys_y_aux=True -> sys_y_head skipped
    losses_strip, out_strip = forward_and_loss_v2(
        model,
        images,
        seq,
        kind="strip",
        use_sys_y_aux=True,
        sys_y_loss_weight=0.25,
        stroke_hog_weight=0.0,
        cass_prob=0.0,
        device=torch.device("cpu"),
    )
    assert out_strip["sys_y_pred"] is None
    assert float(losses_strip["sys_y_loss"].item()) == 0.0


def test_sys_y_aux_disabled_by_default_and_unchanged() -> None:
    """Verify CLI defaults to True (iter31) with --no-use-sys-y-aux opt-out and forward/backward unchanged when disabled."""
    parser = build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.use_sys_y_aux is True
    assert abs(float(args_default.sys_y_loss_weight) - 0.25) < 1e-9

    args_on = parser.parse_args(["--use-sys-y-aux", "--sys-y-loss-weight", "0.35"])
    assert args_on.use_sys_y_aux is True
    assert abs(float(args_on.sys_y_loss_weight) - 0.35) < 1e-9

    args_off = parser.parse_args(["--no-use-sys-y-aux"])
    assert args_off.use_sys_y_aux is False

    torch.manual_seed(123)
    model = _tiny_v2_model(use_sys_y_aux=True)
    model.train()

    images = torch.rand(2, 3, 128, 128)
    seq = torch.tensor(
        [
            [BOS_ID, 10, 11, SYS_ID, 20, 21, EOS_ID, PAD_ID],
            [BOS_ID, 12, SYS_ID, 22, SYS_ID, 32, EOS_ID, PAD_ID],
        ],
        dtype=torch.long,
    )

    losses_off, out_off = forward_and_loss_v2(
        model,
        images,
        seq,
        kind="fullpage",
        use_sys_y_aux=False,
        sys_y_loss_weight=0.25,
        stroke_hog_weight=0.0,
        cass_prob=0.0,
        device=torch.device("cpu"),
    )
    assert out_off["sys_y_pred"] is None
    assert float(losses_off["sys_y_loss"].item()) == 0.0

    model.zero_grad(set_to_none=True)
    losses_off["loss"].backward()
    assert model.sys_y_head is not None
    for param in model.sys_y_head.parameters():
        assert param.grad is None
