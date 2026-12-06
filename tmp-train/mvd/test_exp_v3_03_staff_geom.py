#!/usr/bin/env python3
"""CPU unit tests for EXP-V3-03 (Anisotropic Y-RoPE coord_scale_y + Inference-Active StaffGeometryField).

Covers:
  1. rope_coord_scale_y=256.0 changes Y-RoPE phase while keeping X-RoPE identical and adding 0 params.
  2. staff_geometry_field=True adds <= 0.6M params, is preserved across strip_aux_heads(),
     and has exact step-0 zero-init FiLM parity (max_diff < 1e-5) vs baseline UniOMRv2Net.
  3. Forward + backward non-zero finite gradients through StaffGeometryField + geom_film,
     plus autoregressive generate() smoke test.
  4. train_uni_v2.py CLI flags --rope-coord-scale-y (default None) & --staff-geometry-field (default False).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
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
        n_dec_layers=2,
        ffn_mult=2.0,
        dec_ffn_mult=2.0,
        backbone_channels=(32, 64, 96, 128),
        backbone_blocks=(1, 1, 1, 1),
        max_mem_tokens=128,
        use_yoco_cla=False,
        bekern_full=True,
        vocab_size=bekern_full.FULL_VOCAB_SIZE,
        mtp_k=0,
    )
    kw.update(extra)
    return uni_omr_v2.UniOMRv2Config(**kw)


def test_rope_coord_scale_y_changes_y_phase_preserves_x_and_zero_params():
    rope_base = uni_omr_v2.AspectNormalizedRoPE2D(head_dim=32, coord_scale=128.0, coord_scale_y=None)
    rope_y256 = uni_omr_v2.AspectNormalizedRoPE2D(head_dim=32, coord_scale=128.0, coord_scale_y=256.0)
    assert sum(p.numel() for p in rope_base.parameters()) == 0
    assert sum(p.numel() for p in rope_y256.parameters()) == 0

    # Grid coords (y, x) on (8, 8): interleaved [y0, x0, y1, x1, ...]
    coords = torch.tensor([[[1.0, 2.0], [3.0, 5.0], [6.0, 1.0]]], dtype=torch.float32)
    cos0, sin0 = rope_base(coords, grid_hw=(8, 8), dtype=torch.float32)
    cos1, sin1 = rope_y256(coords, grid_hw=(8, 8), dtype=torch.float32)

    # X channels (odd indices in half-dim 0..15) MUST be bit-identical!
    assert torch.allclose(cos0[..., 1:16:2], cos1[..., 1:16:2], atol=1e-6)
    assert torch.allclose(sin0[..., 1:16:2], sin1[..., 1:16:2], atol=1e-6)
    # Y channels (even indices in half-dim 0..15) MUST differ!
    assert float((cos0[..., 0:16:2] - cos1[..., 0:16:2]).abs().max().item()) > 0.1

    # Also verify cached _get_grid_cos_sin path matches forward()
    cg0, sg0 = rope_y256._get_grid_cos_sin(8, 8, coords.device, torch.float32)
    idx_1_2 = 1 * 8 + 2
    assert torch.allclose(cg0[idx_1_2], cos1[0, 0, 0], atol=1e-5)
    assert torch.allclose(sg0[idx_1_2], sin1[0, 0, 0], atol=1e-5)


def test_staff_geometry_field_param_budget_strip_aux_and_step0_parity():
    # 1. Param delta on full pro200m (vs use_staff_seg_aux=False) must be <= 0.6M
    with torch.device("meta"):
        c0 = uni_omr_v2.UniOMRv2Config.iter16_pro200m(use_staff_seg_aux=False, staff_geometry_field=False)
        c1 = uni_omr_v2.UniOMRv2Config.iter16_pro200m(use_staff_seg_aux=False, staff_geometry_field=True)
        m0 = uni_omr_v2.UniOMRv2Net(c0)
        m1 = uni_omr_v2.UniOMRv2Net(c1)
        delta = sum(p.numel() for p in m1.parameters()) - sum(p.numel() for p in m0.parameters())
        assert delta <= 600_000, f"StaffGeometryField + FiLM delta={delta:,} exceeds 0.6M budget"
        # strip_aux_heads() MUST preserve staff_seg_head when staff_geometry_field=True!
        m1.strip_aux_heads()
        assert isinstance(m1.staff_seg_head, uni_omr_v2.StaffGeometryField)

    # 2. Exact step-0 zero-init FiLM parity (max_diff < 1e-5) vs baseline
    torch.manual_seed(31)
    m_base = uni_omr_v2.UniOMRv2Net(_tiny_cfg(use_staff_seg_aux=False, staff_geometry_field=False)).eval()
    m_geom = uni_omr_v2.UniOMRv2Net(_tiny_cfg(use_staff_seg_aux=False, staff_geometry_field=True)).eval()
    m_geom.load_state_dict(m_base.state_dict(), strict=False)

    t2i = bekern_full.FULL_TOKEN_TO_ID
    img = torch.rand((1, 3, 64, 96), dtype=torch.float32)
    tgt = torch.tensor(
        [[bekern_full.BOS_ID, t2i["<schema:full>"], t2i["clef-G-2"], t2i["whole"], t2i["C"], t2i["4"], t2i["bar"]]],
        dtype=torch.long,
    )
    with torch.no_grad():
        l_base = m_base(img, tgt)["logits"]
        l_geom = m_geom(img, tgt)["logits"]
    max_diff = float((l_base - l_geom).abs().max().item())
    assert max_diff < 1e-5, f"Step-0 zero-init FiLM parity failed: max_diff={max_diff}"


def test_staff_geometry_field_grad_flow_and_generate_smoke():
    torch.manual_seed(37)
    cfg = _tiny_cfg(rope_coord_scale_y=256.0, staff_geometry_field=True)
    model = uni_omr_v2.UniOMRv2Net(cfg).train()
    assert isinstance(model.staff_seg_head, uni_omr_v2.StaffGeometryField)
    assert model.encoder.geom_film is not None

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
    assert out["staff_seg_logits"] is not None
    assert out["staff_seg_logits"].shape == (2, 1, 16, 24)
    loss = out["logits"].pow(2).mean() + out["staff_seg_logits"].pow(2).mean()
    loss.backward()

    assert model.encoder.geom_film.weight.grad is not None
    assert torch.isfinite(model.encoder.geom_film.weight.grad).all()
    assert float(model.encoder.geom_film.weight.grad.abs().max().item()) > 0.0
    sf_gmax = max(float(p.grad.abs().max().item()) for p in model.staff_seg_head.parameters() if p.grad is not None)
    assert sf_gmax > 0.0

    # Strip aux heads (keeps StaffGeometryField!) and verify generate() runs cleanly
    model.strip_aux_heads()
    assert isinstance(model.staff_seg_head, uni_omr_v2.StaffGeometryField)
    model.eval()
    with torch.no_grad():
        seq = model.generate(img[:1], max_len=8)
    assert seq.shape[0] == 1 and seq.shape[1] >= 2


def test_train_uni_v2_cli_exp_v3_03_flags():
    ap = train_uni_v2.build_arg_parser()
    d = ap.parse_args([])
    assert d.rope_coord_scale_y is None
    assert d.staff_geometry_field is False

    on = ap.parse_args(["--rope-coord-scale-y", "256.0", "--staff-geometry-field"])
    assert on.rope_coord_scale_y == pytest.approx(256.0)
    assert on.staff_geometry_field is True
