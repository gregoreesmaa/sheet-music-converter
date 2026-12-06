"""Fast CPU tests for WebUI-P3 ONNX export upgrades in export_uni_v2_onnx.py.

Verifies:
  1. WebGPU target enables chunked SDPA (`chunked_sdpa_q=256` by default,
     configurable via `webgpu_chunked_sdpa_q`, `0` disables) and records
     `chunked_sdpa_q` in `manifest.json` so `computeSafeWebGpuMaxDim` unlocks
     full `maxDim=1536`.
  2. Optional `sys_count_pred` export from `UniOMRv2EncoderONNX` (default True
     when `model.sys_count_head` exists, preserved by `load_v2_model(...,
     keep_sys_count_head=True)`), with FP32 numerical parity vs PyTorch.
  3. `--exclude-encoder-conv-from-int8` keeps encoder `Conv` ops in FP32 on
     CPU `int8_dynamic` (`QUInt8`) while still quantizing `MatMul`/`Gemm`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

MVD_DIR = Path(__file__).resolve().parent
if str(MVD_DIR) not in sys.path:
    sys.path.insert(0, str(MVD_DIR))

import export_uni_v2_onnx as exp  # noqa: E402
import uni_omr_v2  # noqa: E402


def _collect_op_types(onnx_path: Path) -> Dict[str, int]:
    model = onnx.load(str(onnx_path))
    counts: Dict[str, int] = {}

    def _walk(graph: onnx.GraphProto) -> None:
        for node in graph.node:
            counts[node.op_type] = counts.get(node.op_type, 0) + 1
            for attr in node.attribute:
                if attr.g is not None and len(attr.g.node) > 0:
                    _walk(attr.g)
                for sg in attr.graphs:
                    _walk(sg)

    _walk(model.graph)
    return counts


def _build_tiny_with_sys_count(seed: int = 123) -> tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    torch.manual_seed(seed)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 24, 32, 48),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        n_bg_summary=4,
        mtp_k=2,
        irope_nope_every=2,
        n_register_tokens=2,
        use_sys_y_aux=True,
        use_sys_count_aux=True,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


def test_webgpu_chunked_sdpa_default_override_and_parity(tmp_path: Path) -> None:
    model, cfg = exp.build_tiny_test_model(seed=42)

    # 1. Default webgpu export -> chunked_sdpa_q=256 + Loop op in encoder
    out_default = tmp_path / "wg_default"
    manifest_default = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=out_default,
        targets=("webgpu",),
        quantize=False,
        dummy_hw=(64, 64),
    )
    disk_manifest = json.loads((out_default / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_default["targets"]["webgpu"]["chunked_sdpa_q"] == 256
    assert disk_manifest["targets"]["webgpu"]["chunked_sdpa_q"] == 256

    enc_path = out_default / manifest_default["targets"]["webgpu"]["encoder_file"]
    ops = _collect_op_types(enc_path)
    assert ops.get("Loop", 0) > 0
    assert "SpaceToDepth" not in ops

    # Verify FP32 parity on a non-dummy dynamic image shape (96x128)
    torch.manual_seed(7)
    img = torch.rand(1, 3, 96, 128, dtype=torch.float32)
    with torch.no_grad():
        pt_mem_levels, _, _ = model.encode_image(img, return_aux=False)
        pt_cross_kvs = model.precompute_cross_kv(pt_mem_levels)

    sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"image": img.numpy()})
    n_dec = cfg.n_dec_layers
    assert len(outs) == 2 * n_dec
    for i in range(n_dec):
        np.testing.assert_allclose(outs[i], pt_cross_kvs[i][1][0].numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(outs[n_dec + i], pt_cross_kvs[i][1][1].numpy(), rtol=1e-4, atol=1e-4)

    # 2. Custom chunk size (128) & disabled (0)
    out_128 = tmp_path / "wg_128"
    m128 = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=out_128,
        targets=("webgpu",),
        quantize=False,
        dummy_hw=(64, 64),
        webgpu_chunked_sdpa_q=128,
    )
    assert m128["targets"]["webgpu"]["chunked_sdpa_q"] == 128

    out_off = tmp_path / "wg_off"
    moff = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=out_off,
        targets=("webgpu",),
        quantize=False,
        dummy_hw=(64, 64),
        webgpu_chunked_sdpa_q=0,
    )
    assert moff["targets"]["webgpu"]["chunked_sdpa_q"] is None
    off_ops = _collect_op_types(out_off / moff["targets"]["webgpu"]["encoder_file"])
    assert "Loop" not in off_ops


def test_sys_count_pred_export_parity_and_ckpt_loading(tmp_path: Path) -> None:
    model, cfg = _build_tiny_with_sys_count(seed=123)
    assert model.sys_count_head is not None
    assert model.sys_y_head is not None

    # Save a dummy checkpoint and verify load_v2_model preserves sys_count_head by default
    ckpt_path = tmp_path / "tiny_sys_count.pt"
    torch.save({"config": cfg, "model": model.state_dict(), "step": 10}, ckpt_path)

    loaded_keep, _, _ = exp.load_v2_model(ckpt_path=ckpt_path, keep_sys_count_head=True)
    assert loaded_keep.sys_count_head is not None
    assert loaded_keep.sys_y_head is None

    loaded_strip, _, _ = exp.load_v2_model(ckpt_path=ckpt_path, keep_sys_count_head=False)
    assert loaded_strip.sys_count_head is None
    assert loaded_strip.sys_y_head is None

    # Export all 3 targets with sys_count_head enabled (default)
    out_on = tmp_path / "sys_count_on"
    manifest_on = exp.export_all_targets(
        model=loaded_keep,
        cfg=cfg,
        out_dir=out_on,
        targets=("webgpu", "cpu", "npu"),
        quantize=False,
        dummy_hw=(64, 64),
        npu_hw=(96, 128),
        npu_k_mem=32,
        npu_kv_max_len=16,
    )
    assert manifest_on["model"]["has_sys_count_head"] is True
    for tname in ("webgpu", "cpu", "npu"):
        assert manifest_on["targets"][tname]["has_sys_count_head"] is True

    # Parity check on (96, 128)
    torch.manual_seed(99)
    img = torch.rand(1, 3, 96, 128, dtype=torch.float32)
    with torch.no_grad():
        _, aux_enc, _ = loaded_keep.encode_image(img, return_aux=True)
        pt_sys_count = aux_enc["sys_count_pred"].numpy()
    assert pt_sys_count.shape == (1,)
    assert float(pt_sys_count[0]) > 0.0

    for tname in ("webgpu", "cpu"):
        enc_path = out_on / manifest_on["targets"][tname]["encoder_file"]
        sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        out_names = [o.name for o in sess.get_outputs()]
        assert "sys_count_pred" in out_names
        out_map = dict(zip(out_names, sess.run(None, {"image": img.numpy()})))
        assert out_map["sys_count_pred"].shape == (1,)
        np.testing.assert_allclose(out_map["sys_count_pred"], pt_sys_count, rtol=1e-4, atol=1e-4)

    # NPU static target also emits finite positive sys_count_pred of shape (1,)
    npu_enc_path = out_on / manifest_on["targets"]["npu"]["encoder_file"]
    npu_sess = ort.InferenceSession(str(npu_enc_path), providers=["CPUExecutionProvider"])
    npu_out_names = [o.name for o in npu_sess.get_outputs()]
    assert "sys_count_pred" in npu_out_names
    npu_out_map = dict(zip(npu_out_names, npu_sess.run(None, {"image": img.numpy()})))
    assert npu_out_map["sys_count_pred"].shape == (1,)
    assert np.isfinite(npu_out_map["sys_count_pred"]).all()
    assert float(npu_out_map["sys_count_pred"][0]) > 0.0

    # Opt-out: export_sys_count_head=False omits sys_count_pred even when head exists
    out_off = tmp_path / "sys_count_off"
    manifest_off = exp.export_all_targets(
        model=loaded_keep,
        cfg=cfg,
        out_dir=out_off,
        targets=("webgpu",),
        quantize=False,
        dummy_hw=(64, 64),
        export_sys_count_head=False,
    )
    assert manifest_off["model"]["has_sys_count_head"] is False
    assert manifest_off["targets"]["webgpu"]["has_sys_count_head"] is False
    sess_off = ort.InferenceSession(
        str(out_off / manifest_off["targets"]["webgpu"]["encoder_file"]),
        providers=["CPUExecutionProvider"],
    )
    assert "sys_count_pred" not in [o.name for o in sess_off.get_outputs()]


def test_exclude_encoder_conv_from_int8(tmp_path: Path) -> None:
    model, cfg = exp.build_tiny_test_model(seed=42)

    out_with_conv = tmp_path / "cpu_int8_with_conv"
    m_with = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=out_with_conv,
        targets=("cpu",),
        quantize=True,
        cpu_quant="int8_dynamic",
        dummy_hw=(64, 64),
        exclude_encoder_conv_from_int8=False,
    )
    assert m_with["targets"]["cpu"]["exclude_encoder_conv_from_int8"] is False
    ops_with = _collect_op_types(out_with_conv / m_with["targets"]["cpu"]["encoder_file"])
    assert ops_with.get("ConvInteger", 0) > 0

    out_no_conv = tmp_path / "cpu_int8_no_conv"
    m_no = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=out_no_conv,
        targets=("cpu",),
        quantize=True,
        cpu_quant="int8_dynamic",
        dummy_hw=(64, 64),
        exclude_encoder_conv_from_int8=True,
    )
    assert m_no["targets"]["cpu"]["exclude_encoder_conv_from_int8"] is True
    assert m_no["targets"]["cpu"]["quant_format"] == "int8_dynamic_quint8"
    enc_no_path = out_no_conv / m_no["targets"]["cpu"]["encoder_file"]
    ops_no = _collect_op_types(enc_no_path)
    assert ops_no.get("ConvInteger", 0) == 0
    assert ops_no.get("QLinearConv", 0) == 0
    assert ops_no.get("Conv", 0) > 0
    assert ops_no.get("MatMulInteger", 0) > 0

    # Verify quantized encoder runs cleanly in ORT
    sess = ort.InferenceSession(str(enc_no_path), providers=["CPUExecutionProvider"])
    img = np.random.RandomState(0).rand(1, 3, 64, 64).astype(np.float32)
    outs = sess.run(None, {"image": img})
    assert len(outs) == 2 * cfg.n_dec_layers
    assert all(np.isfinite(o).all() for o in outs)
