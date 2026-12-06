#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-05 (Visual-Evidence-Gated Cross-Attention Residual).

Covers:
  1. Exact step-0 zero-init parity (max_diff < 1e-6) vs baseline UniOMRv2Net
     on both YOCO (return_bank_state) and standard decoder paths.
  2. Param budget: < 10k extra params across 12 decoder layers (exact: 72 params).
  3. Forward + backward non-zero finite gradients on visual_gate.weight & bias
     in every decoder layer.
  4. Autoregressive generate() KV-cache smoke test + CLI flag defaults (False) & aliases.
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


def _tiny_cfg(*, use_yoco_cla: bool = True, visual_gated_xattn: bool = False) -> uni_omr_v2.UniOMRv2Config:
    return uni_omr_v2.UniOMRv2Config(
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
        use_yoco_cla=use_yoco_cla,
        yoco_cross_banks=(0, 2) if use_yoco_cla else (),
        yoco_cross_kv_heads=2,
        yoco_self_kv_heads=2,
        use_diff_cross_attn=use_yoco_cla,
        use_coordkey_ca=use_yoco_cla,
        coord_dim=8,
        coord_mlp_hidden=32,
        coord_n_freqs=8,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        mtp_k=0,
        visual_gated_xattn=visual_gated_xattn,
    )


def test_visual_gated_xattn_exact_step0_parity_and_param_budget():
    # 1. Exact param delta on 12-layer pro200m: 12 * 6 = 72 params (<< 10k)
    with torch.device("meta"):
        c0 = uni_omr_v2.UniOMRv2Config.iter16_pro200m(visual_gated_xattn=False)
        c1 = uni_omr_v2.UniOMRv2Config.iter16_pro200m(visual_gated_xattn=True)
        p0 = sum(p.numel() for p in uni_omr_v2.UniOMRv2Net(c0).parameters())
        p1 = sum(p.numel() for p in uni_omr_v2.UniOMRv2Net(c1).parameters())
    delta = p1 - p0
    assert delta == 72, f"Expected 72 extra params (12 layers * 6), got {delta}"
    assert delta < 10_000

    # 2. Exact step-0 parity on BOTH YOCO and standard non-YOCO decoder paths
    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    tgt = torch.tensor(
        [[bekern_full.BOS_ID, t2i["<schema:full>"], t2i["clef-G-2"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]]],
        dtype=torch.long,
    )
    for use_yoco in (True, False):
        torch.manual_seed(17)
        m_base = uni_omr_v2.UniOMRv2Net(_tiny_cfg(use_yoco_cla=use_yoco, visual_gated_xattn=False)).eval()
        m_gate = uni_omr_v2.UniOMRv2Net(_tiny_cfg(use_yoco_cla=use_yoco, visual_gated_xattn=True)).eval()
        missing, unexpected = m_gate.load_state_dict(m_base.state_dict(), strict=False)
        assert unexpected == []
        assert all("visual_gate" in k for k in missing)

        with torch.no_grad():
            l_base = m_base(img, tgt)["logits"]
            l_gate = m_gate(img, tgt)["logits"]
        max_diff = float((l_base - l_gate).abs().max().item())
        assert max_diff < 1e-6, f"Step-0 parity failed (use_yoco={use_yoco}): max_diff={max_diff}"


def test_visual_gated_xattn_grad_flow_and_generate_smoke():
    torch.manual_seed(23)
    cfg = _tiny_cfg(use_yoco_cla=True, visual_gated_xattn=True)
    model = uni_omr_v2.UniOMRv2Net(cfg).train()
    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((2, 3, 64, 96), dtype=torch.float32)
    tgt = torch.tensor(
        [
            [bekern_full.BOS_ID, t2i["<schema:full>"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]],
            [bekern_full.BOS_ID, t2i["<schema:full>"], t2i["whole"], t2i["D"], t2i["4"], t2i["bar"]],
        ],
        dtype=torch.long,
    )
    out = model(img, tgt)
    loss = out["logits"].pow(2).mean()
    loss.backward()

    for idx, layer in enumerate(model.dec_layers):
        assert layer.visual_gate is not None
        assert layer.visual_gate.weight.grad is not None
        assert layer.visual_gate.bias.grad is not None
        assert torch.isfinite(layer.visual_gate.weight.grad).all()
        assert torch.isfinite(layer.visual_gate.bias.grad).all()
        assert float(layer.visual_gate.weight.grad.abs().max().item()) > 0.0, f"zero weight grad at layer {idx}"
        assert float(layer.visual_gate.bias.grad.abs().max().item()) > 0.0, f"zero bias grad at layer {idx}"

    # Autoregressive KV-cache generate() smoke test
    model.eval()
    with torch.no_grad():
        seq = model.generate(img[:1], max_len=8)
    assert seq.shape[0] == 1 and seq.shape[1] >= 2


def test_train_uni_v2_cli_visual_gated_xattn_flag():
    ap = train_uni_v2.build_arg_parser()
    assert ap.parse_args([]).visual_gated_xattn is False
    assert ap.parse_args(["--visual-gated-xattn"]).visual_gated_xattn is True
    assert ap.parse_args(["--use-visual-evidence-gate"]).visual_gated_xattn is True
