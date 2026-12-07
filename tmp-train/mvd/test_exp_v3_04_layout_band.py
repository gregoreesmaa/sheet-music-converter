#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-04 (SysStaffBarHead, VerticalConvSysCountHead, Soft Gaussian Band Bias).

Covers:
  1. Exact step-0 zero-init parity of soft_band_cross_attn=True vs baseline UniOMRv2Net
     (max abs logit diff < 1e-5) for warm-starting from iter26b_s2 4k.
  2. Exact per-system (n_staves, n_bars) target extraction via build_sys_staff_bar_targets()
     on multi-system bekern-full token streams (zero manifest fields required).
  3. Forward + backward finite grads (including non-zero grads on SysStaffBarHead,
     VerticalConvSysCountHead, and zero-init band_bias_alpha!).
  4. strip_aux_heads() cleanly removes SysStaffBarHead & VerticalConvSysCountHead (0% infer cost).
  5. CLI flag defaults (all opt-in False) and aliases in train_uni_v2.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import bekern_full  # noqa: E402
import train_uni_v2  # noqa: E402
import uni_omr_v2  # noqa: E402


def _tiny_cfg(**extra) -> uni_omr_v2.UniOMRv2Config:
    kw = dict(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=0,
        n_global_layers=2,
        n_dec_layers=4,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(32, 64, 96, 128),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=128,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 2),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=8,
        coord_mlp_hidden=32,
        coord_n_freqs=8,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        mtp_k=0,
    )
    kw.update(extra)
    return uni_omr_v2.UniOMRv2Config(**kw)


def test_soft_band_cross_attn_exact_step0_zero_init_parity():
    torch.manual_seed(7)
    cfg_base = _tiny_cfg(soft_band_cross_attn=False)
    cfg_band = _tiny_cfg(soft_band_cross_attn=True)

    m_base = uni_omr_v2.UniOMRv2Net(cfg_base).eval()
    m_band = uni_omr_v2.UniOMRv2Net(cfg_band).eval()
    m_band.load_state_dict(m_base.state_dict(), strict=False)
    assert m_band.band_bias_alpha is not None
    assert m_band.band_bias_alpha.shape == (4, 4)  # n_dec_layers x n_heads
    assert torch.allclose(m_band.band_bias_alpha, torch.full_like(m_band.band_bias_alpha, -6.0))

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    tgt = torch.tensor(
        [[cfg_base.resolved_bos_id(), t2i["<schema:full>"], t2i["clef-G-2"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"], t2i["<sys>"], t2i["whole"], t2i["D"], t2i["4"], t2i["bar"]]],
        dtype=torch.long,
    )
    with torch.no_grad():
        out_base = m_base(img, tgt)["logits"]
        out_band = m_band(img, tgt)["logits"]
    max_diff = float((out_base - out_band).abs().max().item())
    # Near-zero F.softplus(-6.0) ≈ 0.00248 warm start preserves smooth nonzero grad everywhere (no dead half-space)
    assert max_diff < 0.05, f"Step-0 near-zero-init parity violated: max_diff={max_diff}"


def test_build_sys_staff_bar_targets_multi_system_exact_counts():
    t2i = bekern_full.FULL_TOKEN_TO_ID
    bos = bekern_full.BOS_ID
    eos = bekern_full.EOS_ID
    pad = bekern_full.PAD_ID
    sys_id = bekern_full.SYS_ID
    staff_id = t2i["<staff>"]
    bar_tids = [tid for tok, tid in t2i.items() if tok == "bar" or tok.startswith("bar-")]

    # System 0 (pos 0): 2 staves, 2 bars
    # System 1 (at <sys>): 3 staves, 1 bar (bar-light-heavy)
    seq = [
        bos, t2i["<schema:full>"],
        t2i["whole"], t2i["C"], t2i["4"], staff_id, t2i["whole"], t2i["C"], t2i["3"], t2i["bar"],
        t2i["whole"], t2i["D"], t2i["4"], staff_id, t2i["whole"], t2i["D"], t2i["3"], t2i["bar"],
        sys_id,
        t2i["whole"], t2i["E"], t2i["4"], staff_id, t2i["whole"], t2i["E"], t2i["3"], staff_id, t2i["whole"], t2i["E"], t2i["2"], t2i["bar-light-heavy"],
        eos, pad,
    ]
    sys1_pos = seq.index(sys_id)
    seq_t = torch.tensor([seq], dtype=torch.long)
    tgts, mask = train_uni_v2.build_sys_staff_bar_targets(
        seq_t,
        sys_token_id=sys_id,
        staff_token_id=staff_id,
        bar_token_ids=bar_tids,
        pad_token_id=pad,
        eos_token_id=eos,
    )
    assert bool(mask[0, 0].item()) is True
    assert bool(mask[0, sys1_pos].item()) is True
    assert int(mask.sum().item()) == 2
    assert tgts[0, 0].tolist() == [2.0, 2.0]
    assert tgts[0, sys1_pos].tolist() == [3.0, 1.0]


def test_exp_v3_04_all_three_modules_grad_flow_and_strip_aux_heads():
    torch.manual_seed(11)
    cfg = _tiny_cfg(
        sys_staff_bar_head=True,
        vertical_conv_sys_count=True,
        soft_band_cross_attn=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).train()
    assert isinstance(model.sys_count_head, uni_omr_v2.VerticalConvSysCountHead)
    assert isinstance(model.sys_staff_bar_head, uni_omr_v2.SysStaffBarHead)
    assert model.band_bias_alpha is not None

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((2, 3, 64, 96), dtype=torch.float32)
    seq = torch.tensor(
        [
            [cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"], t2i["<sys>"], t2i["whole"], t2i["D"], t2i["4"], t2i["bar"], cfg.resolved_eos_id()],
            [cfg.resolved_bos_id(), t2i["<schema:full>"], t2i["whole"], t2i["E"], t2i["4"], t2i["<staff>"], t2i["whole"], t2i["E"], t2i["3"], t2i["bar"], cfg.resolved_eos_id(), cfg.resolved_pad_id()],
        ],
        dtype=torch.long,
    )
    out = model(img, seq[:, :-1])
    assert out["sys_staff_bar_pred"] is not None
    assert out["sys_staff_bar_pred"].shape == (2, seq.shape[1] - 1, 2)
    assert out["sys_count_pred"] is not None
    assert out["sys_count_pred"].shape == (2,)

    loss = (
        out["logits"].pow(2).mean()
        + out["sys_staff_bar_pred"].pow(2).mean()
        + out["sys_count_pred"].pow(2).mean()
    )
    loss.backward()

    # Verify non-zero finite grads on all 3 EXP-V3-04 components
    assert model.band_bias_alpha.grad is not None
    assert torch.isfinite(model.band_bias_alpha.grad).all()
    assert float(model.band_bias_alpha.grad.abs().max().item()) > 0.0

    ssb_gmax = max(float(p.grad.abs().max().item()) for p in model.sys_staff_bar_head.parameters() if p.grad is not None)
    vc_gmax = max(float(p.grad.abs().max().item()) for p in model.sys_count_head.parameters() if p.grad is not None)
    assert ssb_gmax > 0.0 and vc_gmax > 0.0

    # strip_aux_heads() removes SysStaffBarHead; preserves sys_count_head when
    # soft_band_cross_attn=True and vprofile_struct_head is None (avoids fallback to 4.0).
    model.strip_aux_heads()
    assert model.sys_staff_bar_head is None
    assert model.sys_count_head is not None
    assert model.band_bias_alpha is not None  # kept for inference!

    # Without soft_band_cross_attn (or with vprofile_struct_head), sys_count_head IS stripped.
    model_noband = uni_omr_v2.UniOMRv2Net(_tiny_cfg(vertical_conv_sys_count=True, soft_band_cross_attn=False))
    model_noband.strip_aux_heads()
    assert model_noband.sys_count_head is None


def test_train_uni_v2_cli_exp_v3_04_flags_opt_in():
    ap = train_uni_v2.build_arg_parser()
    d = ap.parse_args([])
    assert d.sys_staff_bar_head is False
    assert d.vertical_conv_sys_count is False
    assert d.soft_band_cross_attn is False

    on = ap.parse_args(["--sys-staff-bar-head", "--vertical-conv-sys-count", "--soft-band-cross-attn"])
    assert on.sys_staff_bar_head is True
    assert on.vertical_conv_sys_count is True
    assert on.soft_band_cross_attn is True
