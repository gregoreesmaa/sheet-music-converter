#!/usr/bin/env python3
"""CPU unit tests for EXP-U05 (M-PLM Measure-Level Partial Loss Masking + KL-Lock Structural Reverse-KL)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bekern_full  # noqa: E402
import train_uni_v2 as tv2  # noqa: E402
import uni_omr  # noqa: E402
from uni_omr_v2 import UniOMRv2Config, UniOMRv2Net  # noqa: E402


def _make_tiny_v2_model(seed: int = 123) -> UniOMRv2Net:
    torch.manual_seed(seed)
    cfg = UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        mtp_k=1,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
    )
    return UniOMRv2Net(cfg)


def test_mplm_trust_mask_builder_and_collate_preserves_tgt_in():
    text = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 bar quarter E 4 quarter F 4 bar"
    enc = bekern_full.encode_bekern_full_sequence(text, add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long)

    # Trust ONLY measure 0 (before first `bar`), mask measure 1 (`quarter E 4 quarter F 4 bar`)
    tm = uni_omr.build_mplm_trust_mask(seq, trusted_measures=[0], bekern_full=True)
    assert tm is not None
    assert tm.shape == seq.shape and tm.dtype == torch.bool
    # <bos>, <schema:full>, measure-0 tokens, and trailing <eos> are trusted
    assert bool(tm[0].item()) is True
    assert bool(tm[-1].item()) is True
    # Locate the first `bar` token — tokens strictly after it (before <eos>) belong to measure 1 -> False
    bar_id = bekern_full.FULL_TOKEN_TO_ID["bar"]
    bar_positions = (seq == bar_id).nonzero(as_tuple=False).view(-1).tolist()
    assert len(bar_positions) == 2
    m0_end, m1_end = bar_positions[0], bar_positions[1]
    assert bool(tm[1 : m0_end + 1].all().item()) is True
    assert bool((~tm[m0_end + 1 : m1_end + 1]).all().item()) is True

    # Collate with a second normal sample (no trust_mask -> defaults to True on real tokens)
    s0 = {
        "image": torch.ones((3, 64, 64), dtype=torch.float32),
        "seq": seq,
        "sample_id": "pseudo_0",
        "kind": "fullpage",
        "domain": "real_hw_pseudo",
        "bekern_version": "full",
        "layer_mask": 15,
        "trust_mask": tm,
    }
    s1 = {
        "image": torch.ones((3, 64, 64), dtype=torch.float32),
        "seq": seq[: m0_end + 2].clone(),
        "sample_id": "printed_1",
        "kind": "fullpage",
        "domain": "printed",
        "bekern_version": "full",
        "layer_mask": 15,
    }
    batch = uni_omr.collate_uni_batch([s0, s1])
    # Untrusted tokens MUST remain intact in batch["seq"] (so tgt_in keeps full prefix context)
    assert torch.equal(batch["seq"][0], seq)
    assert "trust_masks" in batch
    assert torch.equal(batch["trust_masks"][0], tm)
    assert bool(batch["trust_masks"][1, : m0_end + 2].all().item()) is True
    # Normal batch without any trust_mask omits the key (zero overhead)
    batch_normal = uni_omr.collate_uni_batch([s1])
    assert "trust_masks" not in batch_normal


def test_mplm_untrusted_measures_contribute_zero_ce_loss():
    model = _make_tiny_v2_model(seed=42)
    model.eval()

    text = "<schema:full> clef-G-2 quarter C 4 quarter D 4 bar quarter E 4 quarter F 4 bar"
    enc = bekern_full.encode_bekern_full_sequence(text, add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0)
    tm = uni_omr.build_mplm_trust_mask(seq[0], trusted_measures=[0], bekern_full=True).unsqueeze(0)
    images = torch.rand((1, 3, 64, 96), dtype=torch.float32)

    # Forward WITH trust_masks
    losses_masked, out_masked = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["real_hw_pseudo"],
        trust_masks=tm,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_weight=0.0,
        label_smoothing=0.0,
    )

    # Verify untrusted tgt_out positions have 0 gradient wrt CE loss
    logits = out_masked["logits"].detach().clone().requires_grad_(True)
    tgt_out_expected = torch.where(
        tm[:, 1:],
        seq[:, 1:],
        torch.full_like(seq[:, 1:], bekern_full.PAD_ID),
    )
    manual_ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        tgt_out_expected.reshape(-1),
        ignore_index=bekern_full.PAD_ID,
    )
    assert float(torch.abs(losses_masked["ce_loss"] - manual_ce).item()) < 1e-5
    manual_ce.backward()
    untrusted_pos = (~tm[0, 1:]).nonzero(as_tuple=False).view(-1)
    assert untrusted_pos.numel() > 0
    assert float(logits.grad[0, untrusted_pos].abs().max().item()) == 0.0
    trusted_pos = tm[0, 1:].nonzero(as_tuple=False).view(-1)
    assert float(logits.grad[0, trusted_pos].abs().max().item()) > 0.0


def test_pseudo_struct_reverse_kl_lock_behavior():
    student = _make_tiny_v2_model(seed=7)
    ref = copy.deepcopy(student).eval()
    for p in ref.parameters():
        p.requires_grad_(False)

    text = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar <sys> clef-G-2 quarter D 4 bar"
    enc = bekern_full.encode_bekern_full_sequence(text, add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0)
    images = torch.rand((1, 3, 64, 96), dtype=torch.float32)

    # 1. Identical student == ref -> structural Reverse-KL is ~0.0
    student.eval()
    losses_eq, _ = tv2.forward_and_loss_v2(
        student,
        images,
        seq,
        domains=["real_hw_pseudo"],
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=ref,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_weight=0.0,
        label_smoothing=0.0,
    )
    assert "pseudo_struct_rkl_loss" in losses_eq
    assert torch.isfinite(losses_eq["pseudo_struct_rkl_loss"])
    assert float(losses_eq["pseudo_struct_rkl_loss"].item()) < 1e-5

    # 2. Diverged student on `real_hw_pseudo` -> finite, strictly > 0, valid gradients
    with torch.no_grad():
        student.lm_head.weight.add_(0.5 * torch.randn_like(student.lm_head.weight))
    student.zero_grad(set_to_none=True)
    losses_div, _ = tv2.forward_and_loss_v2(
        student,
        images,
        seq,
        domains=["real_hw_pseudo"],
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=ref,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_weight=0.0,
        label_smoothing=0.0,
    )
    rkl_val = float(losses_div["pseudo_struct_rkl_loss"].item())
    assert torch.isfinite(losses_div["pseudo_struct_rkl_loss"])
    assert rkl_val > 1e-3, f"Expected positive structural RKL when student diverges, got {rkl_val}"
    losses_div["pseudo_struct_rkl_loss"].backward()
    assert student.lm_head.weight.grad is not None
    assert torch.isfinite(student.lm_head.weight.grad).all()
    assert float(student.lm_head.weight.grad.abs().sum().item()) > 0.0

    # 3. Non-pseudo domain (`printed`) -> structural Reverse-KL is strictly 0.0
    losses_pr, _ = tv2.forward_and_loss_v2(
        student,
        images,
        seq,
        domains=["printed"],
        pseudo_struct_rkl_weight=0.25,
        pseudo_ref_model=ref,
        mtp_loss_weight=0.0,
        saliency_loss_weight=0.0,
        sys_y_loss_weight=0.0,
        sys_count_loss_weight=0.0,
        staff_seg_loss_weight=0.0,
        stroke_hog_weight=0.0,
        label_smoothing=0.0,
    )
    assert float(losses_pr["pseudo_struct_rkl_loss"].item()) == 0.0


def test_default_flags_zero_diff_parity():
    args = tv2.build_arg_parser().parse_args([])
    assert args.pseudo_struct_rkl_weight == 0.0
    assert args.pseudo_struct_rkl_temp == 1.0

    model = _make_tiny_v2_model(seed=99)
    model.eval()
    text = "<schema:full> clef-G-2 quarter C 4 bar"
    enc = bekern_full.encode_bekern_full_sequence(text, add_bos_eos=True)
    seq = torch.tensor(enc["music_ids"], dtype=torch.long).unsqueeze(0)
    images = torch.rand((1, 3, 64, 96), dtype=torch.float32)

    l1, _ = tv2.forward_and_loss_v2(model, images, seq, domains=["printed"])
    l2, _ = tv2.forward_and_loss_v2(
        model,
        images,
        seq,
        domains=["printed"],
        trust_masks=None,
        pseudo_struct_rkl_weight=0.0,
    )
    assert "pseudo_struct_rkl_loss" not in l1
    assert float(torch.abs(l1["loss"] - l2["loss"]).item()) == 0.0
