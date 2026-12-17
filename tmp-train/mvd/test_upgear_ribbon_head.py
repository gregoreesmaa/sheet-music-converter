"""Unit tests for SystemRibbonHead, UpgearHead, QueryBoundedSpatialBias, and losses."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from upgear_ribbon_head import (  # noqa: E402
    QueryBoundedSpatialBias,
    SystemRibbonHead,
    UpgearHead,
    compute_system_ribbon_loss,
    compute_upgear_loss,
    evaluate_ribbon_centerline,
)


def _export_and_verify_opset(
    module: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    tmp_path: Path,
    name: str,
    opset_version: int = 17,
) -> list[np.ndarray]:
    module = module.eval()
    onnx_path = tmp_path / f"{name}_opset{opset_version}.onnx"
    with torch.no_grad():
        pt_outs = module(*inputs)
        if not isinstance(pt_outs, tuple):
            pt_outs = (pt_outs,)

    export_kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(module, inputs, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, inputs, str(onnx_path), **export_kwargs)

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    inferred = onnx.shape_inference.infer_shapes(model_proto)

    op_types = {node.op_type for node in inferred.graph.node}
    assert "TopK" not in op_types, f"Forbidden TopK op in {name}: {sorted(op_types)}"
    assert "Loop" not in op_types, f"Forbidden Loop op in {name}: {sorted(op_types)}"

    # Check every known tensor shape in graph has rank <= 4
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        ttype = vi.type.tensor_type
        if ttype.HasField("shape"):
            rank = len(ttype.shape.dim)
            assert rank <= 4, f"Tensor {vi.name} in {name} has rank {rank} > 4"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {k: v.detach().cpu().numpy() for k, v in zip(input_names, inputs)}
    ort_outs = sess.run(None, feed)
    assert len(ort_outs) == len(pt_outs)
    for pt_o, ort_o in zip(pt_outs, ort_outs):
        max_diff = float(np.max(np.abs(pt_o.detach().cpu().numpy() - ort_o)))
        assert max_diff < 1e-4, f"{name} (opset {opset_version}) ORT parity diff too large: {max_diff}"
    return ort_outs


def test_param_counts_and_shapes():
    torch.manual_seed(0)
    ribbon_head = SystemRibbonHead(in_ch=320, hidden_ch=96, s_max=16)
    upgear_head = UpgearHead(p3_ch=320, d_model=768, hidden_ch=128)
    spatial_bias = QueryBoundedSpatialBias(d_model=768, n_heads=12, floor_weight=0.70)

    n_ribbon = sum(p.numel() for p in ribbon_head.parameters())
    n_upgear = sum(p.numel() for p in upgear_head.parameters())
    n_bias = sum(p.numel() for p in spatial_bias.parameters())

    assert n_ribbon < 100_000, f"SystemRibbonHead too large: {n_ribbon}"
    assert n_upgear < 300_000, f"UpgearHead too large: {n_upgear}"
    assert n_ribbon + n_upgear <= 400_000, f"Combined params exceed 0.40M: {n_ribbon + n_upgear}"
    assert n_bias <= 2_000, f"QueryBoundedSpatialBias too large: {n_bias}"

    p3 = torch.randn(2, 320, 48, 32)
    content_hw = torch.tensor([[320.0, 240.0], [384.0, 256.0]])
    mem_final = torch.randn(2, 64, 768)
    enc_mask = torch.ones(2, 64)
    enc_mask[0, 40:] = 0.0

    ribbons = ribbon_head(p3, content_hw_px=content_hw)
    assert ribbons.shape == (2, 16, 6)

    p3_summary = upgear_head.encode_p3_summary(p3, content_hw_px=content_hw)
    assert p3_summary.shape == (2, 128)

    upgear_out = upgear_head(p3, mem_final, content_hw_px=content_hw, enc_valid_mask=enc_mask)
    assert upgear_out.shape == (2, 4)

    q_in = torch.randn(2, 10, 768)
    mem_y = torch.rand(2, 64)
    q_bias = spatial_bias(q_in, mem_y)
    assert q_bias.shape == (2, 12, 10, 64)


def test_zero_init_exact_values():
    torch.manual_seed(1)
    ribbon_head = SystemRibbonHead()
    upgear_head = UpgearHead()
    spatial_bias = QueryBoundedSpatialBias()

    p3 = torch.randn(2, 320, 24, 16)
    content_hw = torch.tensor([[160.0, 120.0], [192.0, 128.0]])
    mem_final = torch.randn(2, 32, 768)
    q_in = torch.randn(2, 8, 768)
    mem_y = torch.rand(2, 32)

    with torch.no_grad():
        ribbons = ribbon_head(p3, content_hw_px=content_hw)
        upgear = upgear_head(p3, mem_final, content_hw_px=content_hw)
        q_bias = spatial_bias(q_in, mem_y)

    # UpgearHead zero-init exact checks
    assert torch.allclose(upgear[:, 0], torch.full_like(upgear[:, 0], 12.0), atol=0.0, rtol=0.0)
    assert torch.equal(upgear[:, 1], torch.zeros_like(upgear[:, 1]))
    assert torch.equal(upgear[:, 2], torch.zeros_like(upgear[:, 2]))
    assert torch.equal(upgear[:, 3], torch.zeros_like(upgear[:, 3]))

    # SystemRibbonHead zero-init exact checks
    assert torch.allclose(ribbons[..., 0], torch.full_like(ribbons[..., 0], 0.5), atol=0.0, rtol=0.0)
    assert torch.allclose(ribbons[..., 1], torch.full_like(ribbons[..., 1], 0.5), atol=0.0, rtol=0.0)
    assert torch.equal(ribbons[..., 2], torch.zeros_like(ribbons[..., 2]))
    assert torch.allclose(ribbons[..., 3], torch.full_like(ribbons[..., 3], 0.04), atol=0.0, rtol=0.0)
    assert torch.equal(ribbons[..., 4], torch.zeros_like(ribbons[..., 4]))
    assert torch.equal(ribbons[..., 5], torch.zeros_like(ribbons[..., 5]))

    # QueryBoundedSpatialBias bit-exact 0.0 at alpha == 0
    assert torch.equal(q_bias, torch.zeros_like(q_bias))
    assert q_bias.abs().max().item() == 0.0


def test_evaluate_ribbon_centerline():
    y_L = torch.tensor([[0.2, 0.7]])
    y_R = torch.tensor([[0.3, 0.6]])
    curve_mid = torch.tensor([[0.05, -0.04]])

    assert torch.allclose(evaluate_ribbon_centerline(y_L, y_R, curve_mid, 0.0), y_L)
    assert torch.allclose(evaluate_ribbon_centerline(y_L, y_R, curve_mid, 1.0), y_R)
    expected_mid = 0.5 * (y_L + y_R) + curve_mid
    assert torch.allclose(evaluate_ribbon_centerline(y_L, y_R, curve_mid, 0.5), expected_mid)


def test_split_upgear_parity_and_padding_invariance():
    torch.manual_seed(2)
    upgear_head = UpgearHead().eval()
    ribbon_head = SystemRibbonHead().eval()

    p3_small = torch.randn(1, 320, 24, 16)
    p3_padded = torch.zeros(1, 320, 40, 32)
    p3_padded[:, :, :24, :16] = p3_small
    # Fill padded region beyond content_hw_px=(192, 128) -> (24, 16) with huge noise
    p3_padded[:, :, 24:, :] = 50.0
    p3_padded[:, :, :, 16:] = -50.0
    content_hw = torch.tensor([[192.0, 128.0]])

    mem_small = torch.randn(1, 20, 768)
    mem_padded = torch.zeros(1, 32, 768)
    mem_padded[:, :20, :] = mem_small
    mem_padded[:, 20:, :] = 100.0
    enc_mask = torch.zeros(1, 32)
    enc_mask[:, :20] = 1.0

    with torch.no_grad():
        s_small = upgear_head.encode_p3_summary(p3_small, content_hw_px=content_hw)
        s_padded = upgear_head.encode_p3_summary(p3_padded, content_hw_px=content_hw)
        assert torch.allclose(s_small, s_padded, atol=1e-5)

        out_full = upgear_head(p3_padded, mem_padded, content_hw_px=content_hw, enc_valid_mask=enc_mask)
        out_split = upgear_head.forward_from_summary(s_padded, mem_padded, enc_valid_mask=enc_mask)
        assert torch.allclose(out_full, out_split, atol=1e-6)

        out_unpadded = upgear_head(p3_small, mem_small, content_hw_px=content_hw)
        assert torch.allclose(out_full, out_unpadded, atol=1e-5)

        # SystemRibbonHead returns finite predictions when padded cells contain extremes
        rib = ribbon_head(p3_padded, content_hw_px=content_hw)
        assert torch.isfinite(rib).all()


def test_query_bounded_spatial_bias_bounds_and_step0_grad():
    torch.manual_seed(3)
    bias_mod = QueryBoundedSpatialBias(d_model=768, n_heads=12, floor_weight=0.70)
    q_in = torch.randn(2, 16, 768, requires_grad=True)
    mem_y = torch.linspace(0.0, 1.0, 48).unsqueeze(0).expand(2, 48)

    # Step 0 (alpha == 0): bit-exact 0.0 bias AND non-zero grad on spatial_bias_alpha
    q_bias0 = bias_mod(q_in, mem_y)
    assert torch.equal(q_bias0, torch.zeros_like(q_bias0))
    q_bias0.sum().backward()
    assert bias_mod.spatial_bias_alpha.grad is not None
    assert (bias_mod.spatial_bias_alpha.grad.abs() > 0).all()

    # Large positive alpha: strictly in [-0.357, 0.0] and exp(q_bias) >= 0.70
    with torch.no_grad():
        bias_mod.spatial_bias_alpha.fill_(10.0)
    q_bias_pos = bias_mod(q_in.detach(), mem_y)
    assert (q_bias_pos <= 0.0).all()
    assert (q_bias_pos >= -0.357).all()
    assert (torch.exp(q_bias_pos) >= 0.70 - 1e-6).all()
    assert q_bias_pos.min().item() < -0.05  # non-trivial spatial attenuation

    # Negative alpha: clamped cleanly to 0.0
    with torch.no_grad():
        bias_mod.spatial_bias_alpha.fill_(-10.0)
    q_bias_neg = bias_mod(q_in.detach(), mem_y)
    assert torch.equal(q_bias_neg, torch.zeros_like(q_bias_neg))


def test_losses_and_nonzero_backward_grads_across_all_params():
    torch.manual_seed(4)
    ribbon_head = SystemRibbonHead(in_ch=320, hidden_ch=96, s_max=16, detach_input=True)
    upgear_head = UpgearHead(p3_ch=320, d_model=768, hidden_ch=128, detach_p3=True)
    bias_mod = QueryBoundedSpatialBias(d_model=768, n_heads=12, floor_weight=0.70)

    params = list(ribbon_head.parameters()) + list(upgear_head.parameters()) + list(bias_mod.parameters())
    opt = torch.optim.SGD(params, lr=0.1)

    p3 = torch.randn(2, 320, 24, 16, requires_grad=True)
    content_hw = torch.tensor([[192.0, 128.0], [160.0, 120.0]])
    mem_final = torch.randn(2, 32, 768, requires_grad=True)
    q_in = torch.randn(2, 8, 768, requires_grad=True)
    mem_y = torch.rand(2, 32)

    oracle_sp_px = torch.tensor([16.0, 0.0])
    oracle_needs_gear2 = torch.tensor([1.0, 0.0])
    oracle_tilt_rad = torch.tensor([0.04, 0.0])
    has_music = torch.tensor([1.0, 0.0])

    gt_ribbons = torch.zeros(2, 16, 4)
    gt_ribbons[0, :3, 0] = torch.tensor([0.2, 0.5, 0.8])
    gt_ribbons[0, :3, 1] = torch.tensor([0.22, 0.48, 0.81])
    gt_ribbons[0, :3, 2] = torch.tensor([0.01, -0.02, 0.0])
    gt_ribbons[0, :3, 3] = torch.tensor([0.05, 0.05, 0.05])
    gt_active = torch.zeros(2, 16)
    gt_active[0, :3] = 1.0
    gt_mode_a = torch.zeros(2, 16)
    gt_mode_a[0, 1] = 1.0

    # Step 0 backward: detaches p3, non-zero grads on final heads + spatial_bias_alpha
    opt.zero_grad()
    ribbons = ribbon_head(p3, content_hw_px=content_hw)
    upgear = upgear_head(p3, mem_final, content_hw_px=content_hw)
    q_bias = bias_mod(q_in, mem_y)

    loss_r = compute_system_ribbon_loss(ribbons, gt_ribbons=gt_ribbons, gt_active=gt_active, gt_mode_a=gt_mode_a)
    loss_u = compute_upgear_loss(
        upgear,
        oracle_sp_px=oracle_sp_px,
        oracle_needs_gear2=oracle_needs_gear2,
        oracle_tilt_rad=oracle_tilt_rad,
        has_music=has_music,
    )
    loss_b = q_bias.mean()
    total = loss_r + loss_u + loss_b
    assert torch.isfinite(total)
    total.backward()

    assert p3.grad is None, "Both detached heads must not backprop into backbone p3"
    assert mem_final.grad is None, "UpgearHead(detach_mem=True) must not backprop into global encoder mem_final"
    assert bias_mod.spatial_bias_alpha.grad is not None
    assert (bias_mod.spatial_bias_alpha.grad.abs() > 0).all()
    assert ribbon_head.head_mlp[2].weight.grad.abs().sum() > 0
    assert ribbon_head.head_mlp[2].bias.grad.abs().sum() > 0
    assert upgear_head.head_mlp[2].weight.grad.abs().sum() > 0
    assert upgear_head.head_mlp[2].bias.grad.abs().sum() > 0

    opt.step()

    # Step 1 backward: after zero-init heads take 1 step, EVERY param receives non-zero gradient
    opt.zero_grad()
    ribbons = ribbon_head(p3, content_hw_px=content_hw)
    upgear = upgear_head(p3, mem_final, content_hw_px=content_hw)
    q_bias = bias_mod(q_in, mem_y)

    loss_r = compute_system_ribbon_loss(ribbons, gt_ribbons=gt_ribbons, gt_active=gt_active, gt_mode_a=gt_mode_a)
    loss_u = compute_upgear_loss(
        upgear,
        oracle_sp_px=oracle_sp_px,
        oracle_needs_gear2=oracle_needs_gear2,
        oracle_tilt_rad=oracle_tilt_rad,
        has_music=has_music,
    )
    loss_b = (q_bias ** 2).mean()
    total2 = loss_r + loss_u + loss_b
    assert torch.isfinite(total2)
    total2.backward()

    for mod_name, mod in [
        ("SystemRibbonHead", ribbon_head),
        ("UpgearHead", upgear_head),
        ("QueryBoundedSpatialBias", bias_mod),
    ]:
        for pname, p in mod.named_parameters():
            assert p.grad is not None, f"{mod_name}.{pname} has None grad"
            assert p.grad.abs().sum().item() > 0.0, f"{mod_name}.{pname} has zero grad"

    # Negative-control-only batch must stay finite
    loss_u_nc = compute_upgear_loss(
        upgear,
        oracle_sp_px=torch.zeros(2),
        oracle_needs_gear2=torch.zeros(2),
        oracle_tilt_rad=torch.zeros(2),
        has_music=torch.zeros(2),
    )
    loss_r_nc = compute_system_ribbon_loss(
        ribbons,
        gt_ribbons=torch.zeros(2, 16, 4),
        gt_active=torch.zeros(2, 16),
        gt_mode_a=torch.zeros(2, 16),
    )
    assert torch.isfinite(loss_u_nc)
    assert torch.isfinite(loss_r_nc)


def test_upgear_head_detach_mem_toggle():
    torch.manual_seed(42)
    p3_summary = torch.randn(2, 128)
    # Default detach_mem=True blocks gradients into mem_final even after non-zero head weights
    head_detached = UpgearHead(p3_ch=320, d_model=768, hidden_ch=128)
    with torch.no_grad():
        head_detached.head_mlp[2].weight.fill_(0.1)
    assert head_detached.detach_mem is True
    mem_a = torch.randn(2, 16, 768, requires_grad=True)
    out_a = head_detached.forward_from_summary(p3_summary, mem_a)
    out_a.sum().backward()
    assert mem_a.grad is None

    # detach_mem=False allows gradients into mem_final
    head_attached = UpgearHead(p3_ch=320, d_model=768, hidden_ch=128, detach_mem=False)
    with torch.no_grad():
        head_attached.head_mlp[2].weight.fill_(0.1)
    mem_b = torch.randn(2, 16, 768, requires_grad=True)
    out_b = head_attached.forward_from_summary(p3_summary, mem_b)
    out_b.sum().backward()
    assert mem_b.grad is not None and mem_b.grad.abs().sum().item() > 0.0


def test_opset17_onnx_export_and_ort_parity():
    torch.manual_seed(5)
    ribbon_head = SystemRibbonHead()
    upgear_head = UpgearHead()
    bias_mod = QueryBoundedSpatialBias()
    with torch.no_grad():
        bias_mod.spatial_bias_alpha.fill_(1.2)

    p3 = torch.randn(1, 320, 24, 16)
    content_hw = torch.tensor([[160.0, 120.0]])
    mem_final = torch.randn(1, 32, 768)
    enc_mask = torch.ones(1, 32)
    enc_mask[:, 24:] = 0.0
    q_in = torch.randn(1, 8, 768)
    mem_y = torch.rand(1, 32)

    class _P3SummaryWrapper(torch.nn.Module):
        def __init__(self, mod: UpgearHead) -> None:
            super().__init__()
            self.mod = mod

        def forward(self, x: torch.Tensor, hw: torch.Tensor) -> torch.Tensor:
            return self.mod.encode_p3_summary(x, hw)

    class _FromSummaryWrapper(torch.nn.Module):
        def __init__(self, mod: UpgearHead) -> None:
            super().__init__()
            self.mod = mod

        def forward(self, s: torch.Tensor, mem: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return self.mod.forward_from_summary(s, mem, mask)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for opset in (17, 19):
            _export_and_verify_opset(
                ribbon_head,
                (p3, content_hw),
                ["p3", "content_hw_px"],
                ["system_ribbons"],
                tmp,
                "system_ribbon_head",
                opset_version=opset,
            )
            _export_and_verify_opset(
                upgear_head,
                (p3, mem_final, content_hw, enc_mask),
                ["p3", "mem_final", "content_hw_px", "enc_valid_mask"],
                ["upgear_pred"],
                tmp,
                "upgear_head_full",
                opset_version=opset,
            )
            ort_summary = _export_and_verify_opset(
                _P3SummaryWrapper(upgear_head),
                (p3, content_hw),
                ["p3", "content_hw_px"],
                ["p3_summary"],
                tmp,
                "upgear_p3_summary",
                opset_version=opset,
            )[0]
            _export_and_verify_opset(
                _FromSummaryWrapper(upgear_head),
                (torch.from_numpy(ort_summary), mem_final, enc_mask),
                ["p3_summary", "mem_final", "enc_valid_mask"],
                ["upgear_pred"],
                tmp,
                "upgear_from_summary",
                opset_version=opset,
            )
            _export_and_verify_opset(
                bias_mod,
                (q_in, mem_y),
                ["q_in", "mem_y_norm"],
                ["q_bias"],
                tmp,
                "query_bounded_spatial_bias",
                opset_version=opset,
            )
