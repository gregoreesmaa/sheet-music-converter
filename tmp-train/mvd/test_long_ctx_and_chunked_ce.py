"""CPU unit tests for max_dec_len=12288, NTK dec_rope_base, and --chunked-ce-tokens."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from uni_omr_v2 import (  # type: ignore
    UniOMRv2Config,
    UniOMRv2Net,
    _active_class_label_smoothed_ce,
    _CachedRoPE1D,
    chunked_active_ce_from_logits,
    chunked_lm_head_active_ce,
)
from train_uni_v2 import (  # type: ignore
    _build_cfg_from_args,
    build_arg_parser,
    forward_and_loss_v2,
)


def _tiny_cfg(**overrides) -> UniOMRv2Config:
    kw = dict(
        vocab_size=320,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        sys_id=3,
        max_dec_len=256,
        dec_rope_base=10000.0,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        tok_dropout=0.0,
        rope_jitter=0.0,
        dynamic_routing=False,
        keep_ratio=1.0,
        max_mem_tokens=1024,
        mtp_k=2,
        bekern_full=True,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    kw.update(overrides)
    return UniOMRv2Config(**kw)


def _unchunked_z_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    pad_id: int,
    z_valid_mask: torch.Tensor | None = None,
    z_masked_cols: torch.Tensor | None = None,
) -> torch.Tensor:
    logits_z = logits
    if z_masked_cols is not None:
        logits_z = logits_z.masked_fill(z_masked_cols, -1e9)
    lse = torch.logsumexp(logits_z.float(), dim=-1)
    if z_valid_mask is None:
        z_valid_mask = (targets != pad_id) & (targets >= 0) & (targets < logits.shape[-1])
    zv = z_valid_mask.float()
    return (lse.square() * zv).sum() / zv.sum().clamp(min=1.0)


def test_config_defaults_and_12288_ntk_rope_forward() -> None:
    # iter38 defaults must remain unchanged (4096 / 10000.0).
    default_cfg = UniOMRv2Config()
    assert default_cfg.max_dec_len == 4096
    assert default_cfg.dec_rope_base == 10000.0

    with pytest.raises(ValueError, match="dec_rope_base"):
        UniOMRv2Config(dec_rope_base=0.0)

    # _CachedRoPE1D accepts T=12288 with NTK base=100000.0.
    rope_ntk = _CachedRoPE1D(head_dim=16, base=100000.0)
    rope_std = _CachedRoPE1D(head_dim=16, base=10000.0)
    cos_ntk, sin_ntk = rope_ntk(12288, torch.device("cpu"), torch.float32)
    cos_std, _ = rope_std(12288, torch.device("cpu"), torch.float32)
    assert cos_ntk.shape == (1, 1, 12288, 16)
    assert sin_ntk.shape == (1, 1, 12288, 16)
    assert torch.isfinite(cos_ntk).all() and torch.isfinite(sin_ntk).all()
    assert not torch.allclose(cos_ntk[:, :, 100:, :], cos_std[:, :, 100:, :])

    # Tiny model with max_dec_len=12288 and dec_rope_base=100000.0 runs both
    # encoder+decoder forward and full 12288-token decoder forward+backward on CPU.
    torch.manual_seed(11)
    cfg = _tiny_cfg(max_dec_len=12288, dec_rope_base=100000.0, mtp_k=0)
    model = UniOMRv2Net(cfg)
    model.train()
    expected_inv_freq = 1.0 / (
        100000.0 ** (torch.arange(0, cfg.d_model // cfg.n_heads, 2, dtype=torch.float32) / (cfg.d_model // cfg.n_heads))
    )
    assert torch.allclose(model.rope1d.inv_freq, expected_inv_freq, atol=1e-6)

    B, T_long = 1, 12288
    tgt_ids = torch.randint(4, cfg.vocab_size, (B, T_long), dtype=torch.long)
    tgt_ids[:, -16:] = cfg.resolved_pad_id()
    fake_mem = [
        torch.randn(B, 32, cfg.d_model, requires_grad=True),
        torch.randn(B, 32, cfg.d_model, requires_grad=True),
        torch.randn(B, 32, cfg.d_model, requires_grad=True),
    ]
    extra: dict = {"defer_lm_head": True}
    logits_long, _, _, _, _ = model._decode_tokens_impl(
        tgt_ids,
        fake_mem,
        return_mtp=False,
        return_aux=False,
        out_extra=extra,
    )
    assert logits_long is None
    assert extra["dec_h"].shape == (B, T_long, cfg.d_model)
    assert torch.isfinite(extra["dec_h"]).all()

    loss_long = chunked_lm_head_active_ce(
        extra["dec_h"],
        model.lm_head,
        tgt_ids,
        chunk_tokens=512,
        label_smoothing=0.05,
        pad_id=cfg.resolved_pad_id(),
    )
    assert torch.isfinite(loss_long)
    loss_long.backward()
    assert torch.isfinite(model.lm_head.weight.grad).all()
    assert torch.isfinite(fake_mem[-1].grad).all()

    # Also verify full end-to-end forward(img, tgt) with max_dec_len=12288 config.
    img = torch.randn(1, 3, 64, 128)
    fwd_out = model(img, tgt_ids[:, :128], return_mtp=False, defer_lm_head=False)
    assert fwd_out["logits"].shape == (1, 128, cfg.vocab_size)
    assert torch.isfinite(fwd_out["logits"]).all()


@pytest.mark.parametrize("ls", [0.0, 0.1])
@pytest.mark.parametrize("with_masks", [False, True])
def test_chunked_lm_head_active_ce_exact_parity(ls: float, with_masks: bool) -> None:
    torch.manual_seed(42)
    B, T, D, V = 3, 1300, 32, 64  # T not divisible by chunk_tokens=512
    pad_id = 0

    h_ref = torch.randn(B, T, D, dtype=torch.float32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    head_ref = nn.Linear(D, V, bias=False)
    head_chk = copy.deepcopy(head_ref)

    targets = torch.randint(1, V, (B, T), dtype=torch.long)
    targets[0, 1100:] = pad_id
    targets[1, 150:] = pad_id
    targets[2, 950:] = pad_id

    cls_weight = torch.rand(V, dtype=torch.float32) + 0.2
    cls_weight[pad_id] = 0.0

    masked_cols = None
    if with_masks:
        masked_cols = torch.zeros(B, T, V, dtype=torch.bool)
        masked_cols[0, :, 10:15] = True
        masked_cols[1, :100, 20:28] = True
        masked_cols.scatter_(2, targets.unsqueeze(-1), False)

    z_valid = (targets != pad_id) & (targets != 5)
    z_mask_cols = torch.zeros(B, 1, V, dtype=torch.bool)
    z_mask_cols[0, :, 10:15] = True

    logits_ref = head_ref(h_ref)
    if masked_cols is not None:
        ce_ref = _active_class_label_smoothed_ce(
            logits_ref,
            targets,
            masked_cols,
            label_smoothing=ls,
            pad_id=pad_id,
            weight=cls_weight,
        )
    else:
        ce_ref = F.cross_entropy(
            logits_ref.reshape(-1, V),
            targets.reshape(-1),
            weight=cls_weight,
            ignore_index=pad_id,
            label_smoothing=ls,
        )
    z_ref = _unchunked_z_loss(
        logits_ref, targets, pad_id=pad_id, z_valid_mask=z_valid, z_masked_cols=z_mask_cols
    )
    tot_ref = ce_ref + 1e-3 * z_ref
    tot_ref.backward()

    tot_chk, ce_chk, z_chk = chunked_lm_head_active_ce(
        h_chk,
        head_chk,
        targets,
        masked_cols,
        chunk_tokens=512,
        label_smoothing=ls,
        pad_id=pad_id,
        weight=cls_weight,
        logit_z_loss_weight=1e-3,
        z_masked_cols=z_mask_cols,
        z_valid_mask=z_valid,
        return_z_loss=True,
    )
    tot_chk.backward()

    assert abs(float(ce_chk.item()) - float(ce_ref.item())) < 1e-5
    assert abs(float(z_chk.item()) - float(z_ref.item())) < 1e-5
    assert abs(float(tot_chk.item()) - float(tot_ref.item())) < 1e-5
    assert (h_chk.grad - h_ref.grad).abs().max().item() < 1e-5
    assert (head_chk.weight.grad - head_ref.weight.grad).abs().max().item() < 1e-5

    # Also verify chunked_active_ce_from_logits exact parity.
    h_lgt = h_ref.detach().clone().requires_grad_(True)
    head_lgt = copy.deepcopy(head_ref)
    ce_from_lgt = chunked_active_ce_from_logits(
        head_lgt(h_lgt),
        targets,
        masked_cols,
        chunk_tokens=512,
        label_smoothing=ls,
        pad_id=pad_id,
        weight=cls_weight,
    )
    ce_from_lgt.backward()
    assert abs(float(ce_from_lgt.item()) - float(ce_ref.item())) < 1e-5


def test_chunked_soft_token_weights_parity() -> None:
    torch.manual_seed(7)
    B, T, D, V = 2, 700, 32, 48
    pad_id = 0
    h_ref = torch.randn(B, T, D, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    head_ref = nn.Linear(D, V, bias=False)
    head_chk = copy.deepcopy(head_ref)

    targets = torch.randint(1, V, (B, T), dtype=torch.long)
    targets[:, 620:] = pad_id
    soft_w = torch.rand(B, T)
    masked_cols = torch.zeros(B, 1, V, dtype=torch.bool)
    masked_cols[:, :, 10:14] = True
    masked_cols = masked_cols.expand(B, T, V).clone()
    masked_cols.scatter_(2, targets.unsqueeze(-1), False)

    from soft_mplm_weights import active_class_soft_weighted_ce  # type: ignore

    ce_ref = active_class_soft_weighted_ce(
        head_ref(h_ref),
        targets,
        masked_cols,
        token_weights=soft_w,
        label_smoothing=0.05,
        pad_id=pad_id,
    )
    ce_ref.backward()

    ce_chk = chunked_lm_head_active_ce(
        h_chk,
        head_chk,
        targets,
        masked_cols,
        chunk_tokens=256,
        label_smoothing=0.05,
        pad_id=pad_id,
        token_weights=soft_w,
        token_weight_denom_uses_token_weights=False,
    )
    ce_chk.backward()

    assert abs(float(ce_chk.item()) - float(ce_ref.item())) < 1e-5
    assert (h_chk.grad - h_ref.grad).abs().max().item() < 1e-5
    assert (head_chk.weight.grad - head_ref.weight.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("use_chained_mtp", [False, True])
def test_chunked_mtp_active_ce_parity(use_chained_mtp: bool) -> None:
    torch.manual_seed(99)
    cfg = _tiny_cfg(max_dec_len=128, mtp_k=3, use_chained_mtp=use_chained_mtp)
    m_ref = UniOMRv2Net(cfg)
    m_chk = copy.deepcopy(m_ref)
    m_ref.train()
    m_chk.train()

    B, T = 2, 160
    pad_id = cfg.resolved_pad_id()
    tgt_ids = torch.randint(4, cfg.vocab_size, (B, T), dtype=torch.long)
    tgt_ids[0, 120:] = pad_id
    targets = torch.randint(4, cfg.vocab_size, (B, T), dtype=torch.long)
    targets[0, 120:] = pad_id

    img = torch.randn(B, 3, 64, 96)
    torch.manual_seed(123)
    out_ref = m_ref(img, tgt_ids, return_mtp=True, defer_lm_head=False, targets=targets)
    losses_ref = m_ref.compute_loss(
        out_ref, targets, label_smoothing=0.1, chunked_ce_tokens=0
    )
    losses_ref["loss"].backward()

    torch.manual_seed(123)
    out_chk = m_chk(img, tgt_ids, return_mtp=True, defer_lm_head=True, targets=targets)
    assert out_chk["logits"] is None
    assert "dec_h" in out_chk
    losses_chk = m_chk.compute_loss(
        out_chk, targets, label_smoothing=0.1, chunked_ce_tokens=64
    )
    losses_chk["loss"].backward()

    assert abs(float(losses_chk["ce_loss"].item()) - float(losses_ref["ce_loss"].item())) < 1e-5
    assert abs(float(losses_chk["mtp_loss"].item()) - float(losses_ref["mtp_loss"].item())) < 1e-5
    assert abs(float(losses_chk["loss"].item()) - float(losses_ref["loss"].item())) < 1e-5
    assert (m_chk.lm_head.weight.grad - m_ref.lm_head.weight.grad).abs().max().item() < 1e-5
    for p_chk, p_ref in zip(m_chk.mtp_heads.parameters(), m_ref.mtp_heads.parameters()):
        if p_ref.grad is not None:
            assert (p_chk.grad - p_ref.grad).abs().max().item() < 1e-5


def test_forward_and_loss_v2_chunked_ce_parity_and_cli() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--max-dec-len",
            "12288",
            "--dec-rope-base",
            "100000.0",
            "--chunked-ce-tokens",
            "512",
            "--bekern-full",
        ]
    )
    assert args.max_dec_len == 12288
    assert args.dec_rope_base == 100000.0
    assert args.chunked_ce_tokens == 512
    built_cfg = _build_cfg_from_args(args, resume_ckpt=None)
    assert built_cfg.max_dec_len == 12288
    assert built_cfg.dec_rope_base == 100000.0

    # Preserves default 4096 / 10000.0 when CLI flags omitted.
    args_def = parser.parse_args([])
    cfg_def = _build_cfg_from_args(args_def, resume_ckpt=None)
    assert cfg_def.max_dec_len == 4096
    assert cfg_def.dec_rope_base == 10000.0

    # End-to-end forward_and_loss_v2 parity with label smoothing + logit Z-loss + MTP.
    torch.manual_seed(77)
    cfg = _tiny_cfg(max_dec_len=256, mtp_k=2)
    m_ref = UniOMRv2Net(cfg)
    m_chk = copy.deepcopy(m_ref)
    m_ref.train()
    m_chk.train()

    B, T = 2, 141  # seq[:, :-1] / seq[:, 1:] has length 140 (non-multiple of 48)
    pad_id = cfg.resolved_pad_id()
    img = torch.randn(B, 3, 64, 96)
    seq = torch.randint(4, cfg.vocab_size, (B, T), dtype=torch.long)
    seq[1, 100:] = pad_id
    cls_w = torch.rand(cfg.vocab_size, dtype=torch.float32) + 0.5
    cls_w[pad_id] = 0.0

    torch.manual_seed(321)
    loss_ref, out_ref = forward_and_loss_v2(
        m_ref,
        img,
        seq,
        label_smoothing=0.05,
        ce_inv_freq_weights=cls_w,
        logit_z_loss_weight=1e-4,
        chunked_ce_tokens=0,
    )
    assert out_ref["logits"] is not None
    loss_ref["loss"].backward()

    torch.manual_seed(321)
    loss_chk, out_chk = forward_and_loss_v2(
        m_chk,
        img,
        seq,
        label_smoothing=0.05,
        ce_inv_freq_weights=cls_w,
        logit_z_loss_weight=1e-4,
        chunked_ce_tokens=48,
    )
    assert out_chk["logits"] is None
    loss_chk["loss"].backward()

    for k in ("ce_loss", "mtp_loss", "logit_z_loss", "loss"):
        assert abs(float(loss_chk[k].item()) - float(loss_ref[k].item())) < 1e-5, k
    assert (m_chk.lm_head.weight.grad - m_ref.lm_head.weight.grad).abs().max().item() < 1e-5
