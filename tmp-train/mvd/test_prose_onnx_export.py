#!/usr/bin/env python3
"""CPU unit tests for ProseLayoutHead ONNX export in export_uni_v2_onnx.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import export_uni_v2_onnx as exp  # noqa: E402
from prose_layout_head import ORIENTATION_CLASSES, PROSE_CLASSES  # noqa: E402
import uni_omr_v2  # noqa: E402


def _build_tiny_prose_model(
    use_prose_layout_head: bool = True,
    seed: int = 1234,
) -> tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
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
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_prose_layout_head=use_prose_layout_head,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


def _make_dummy_image(h: int = 96, w: int = 128, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((1, 3, h, w), 0.92, dtype=np.float32)
    img[:, :, :4, :] = 0.05
    img[:, :, -4:, :] = 0.05
    for y in range(20, min(h - 8, 80), 12):
        img[:, :, y : y + 2, 12 : max(16, w - 12)] = 0.08
    img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def _make_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _check_no_dynamic_dims(model_path: Path) -> list[str]:
    proto = onnx.load(str(model_path))
    dyn: list[str] = []
    for vi in list(proto.graph.input) + list(proto.graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            dyn.append(f"{vi.name}:<no_shape>")
            continue
        for idx, dim in enumerate(tt.shape.dim):
            if dim.dim_param or dim.dim_value <= 0:
                dyn.append(f"{vi.name}[{idx}]={dim.dim_param or dim.dim_value}")
    return dyn


def test_prose_layout_head_dynamic_webgpu_and_cpu_parity(tmp_path: Path) -> None:
    model, cfg = _build_tiny_prose_model(use_prose_layout_head=True, seed=101)
    assert model.encoder.prose_layout_head is not None

    manifest = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=tmp_path,
        targets=("webgpu", "cpu"),
        opset=17,
        quantize=False,
        attn_chunk_q=8,
        dummy_hw=(64, 64),
    )

    assert manifest["model"]["prose_layout_head"] is True
    assert manifest["model"]["prose_layout_outputs"] == list(exp.PROSE_LAYOUT_OUTPUT_NAMES)
    assert manifest["model"]["prose_layout_classes"] == list(PROSE_CLASSES)
    assert manifest["model"]["prose_layout_orientations"] == list(ORIENTATION_CLASSES)

    # Evaluate at a different dynamic resolution (96x128 vs dummy 64x64) to prove no shape baking.
    img_np = _make_dummy_image(96, 128, seed=11)
    img_t = torch.from_numpy(img_np)
    with torch.no_grad():
        _, _, p3 = model.backbone(img_t, return_pyramid=True)
        pt_hm, pt_boxes, pt_orient = model.encoder.prose_layout_head.forward_onnx_tuple(p3)

    h8, w8 = 96 // 8, 128 // 8
    expected_shapes = {
        "prose_heatmap": (1, len(PROSE_CLASSES), h8, w8),
        "prose_boxes_norm": (1, h8, w8, 4),
        "prose_orient_logits": (1, h8, w8, len(ORIENTATION_CLASSES)),
    }
    pt_map = {
        "prose_heatmap": pt_hm.numpy(),
        "prose_boxes_norm": pt_boxes.numpy(),
        "prose_orient_logits": pt_orient.numpy(),
    }

    for target in ("webgpu", "cpu"):
        entry = manifest["targets"][target]
        assert entry["has_prose_layout_head"] is True
        assert entry["prose_layout_outputs"] == list(exp.PROSE_LAYOUT_OUTPUT_NAMES)

        enc_path = tmp_path / entry["encoder_file"]
        sess = _make_ort_session(enc_path)
        out_names = [o.name for o in sess.get_outputs()]
        for pname in exp.PROSE_LAYOUT_OUTPUT_NAMES:
            assert pname in out_names, f"{target} encoder missing output {pname}"

        raw_outs = sess.run(None, {"image": img_np})
        out_dict = dict(zip(out_names, raw_outs))
        for pname, exp_shape in expected_shapes.items():
            arr = out_dict[pname]
            assert arr.ndim <= 4
            assert arr.shape == exp_shape, f"{target} {pname} shape {arr.shape} != {exp_shape}"
            np.testing.assert_allclose(arr, pt_map[pname], atol=1e-4, rtol=1e-4)


def test_prose_layout_head_static_npu_parity_and_hygiene(tmp_path: Path) -> None:
    model, cfg = _build_tiny_prose_model(use_prose_layout_head=True, seed=202)
    h_st, w_st = 96, 128
    manifest = exp.export_all_targets(
        model=model,
        cfg=cfg,
        out_dir=tmp_path,
        targets=("npu",),
        opset=17,
        quantize=False,
        npu_hw=(h_st, w_st),
        npu_k_mem=20,
        npu_kv_max_len=16,
        npu_dec_t=2,
    )

    entry = manifest["targets"]["npu"]
    assert entry["has_prose_layout_head"] is True
    enc_path = tmp_path / entry["encoder_file"]
    assert _check_no_dynamic_dims(enc_path) == []

    img_np = _make_dummy_image(h_st, w_st, seed=13)
    with torch.no_grad():
        _, _, p3 = model.backbone(torch.from_numpy(img_np), return_pyramid=True)
        pt_hm, pt_boxes, pt_orient = model.encoder.prose_layout_head.forward_onnx_tuple(p3)

    sess = _make_ort_session(enc_path)
    out_names = [o.name for o in sess.get_outputs()]
    out_dict = dict(zip(out_names, sess.run(None, {"image": img_np})))
    for pname, pt_t in (
        ("prose_heatmap", pt_hm),
        ("prose_boxes_norm", pt_boxes),
        ("prose_orient_logits", pt_orient),
    ):
        assert pname in out_dict
        assert out_dict[pname].ndim <= 4
        assert out_dict[pname].shape == tuple(pt_t.shape)
        np.testing.assert_allclose(out_dict[pname], pt_t.numpy(), atol=1e-4, rtol=1e-4)


def test_prose_layout_head_v2_bundle_unquantized_and_content_mask(tmp_path: Path) -> None:
    model, cfg = _build_tiny_prose_model(use_prose_layout_head=True, seed=303)
    ckpt_path = tmp_path / "tiny_prose.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)

    out_dir = tmp_path / "bundle"
    manifest = exp.export_v2_bundle(
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        targets=("webgpu", "npu"),
        opset_webgpu=19,
        opset_npu=17,
        block_size=32,
        is_symmetric=True,
        npu_buckets={"B1": (96, 128)},
        npu_k_buckets=(20,),
        npu_kv_max_len=16,
        npu_dec_t=2,
        dummy_hw=(64, 64),
    )

    disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert disk_manifest["schema_version"] == 3
    assert disk_manifest["model"]["prose_layout_head"] is True
    assert disk_manifest["model"]["prose_layout_outputs"] == list(exp.PROSE_LAYOUT_OUTPUT_NAMES)
    assert disk_manifest["model"]["prose_layout_classes"] == list(PROSE_CLASSES)
    assert disk_manifest["targets"]["webgpu"]["has_prose_layout_head"] is True
    assert disk_manifest["targets"]["npu"]["has_prose_layout_head"] is True

    # Verify prose_layout_head weights stay unquantized (no DequantizeLinear / MatMulNBits on prose_layout_head).
    wg_enc_path = out_dir / manifest["targets"]["webgpu"]["encoder_file"]
    npu_stem_path = out_dir / manifest["targets"]["npu"]["stem_routers"]["B1"]
    for mpath in (wg_enc_path, npu_stem_path):
        proto = onnx.load(str(mpath))
        quant_prose_nodes = [
            n.name
            for n in proto.graph.node
            if n.op_type in ("DequantizeLinear", "MatMulNBits", "DynamicQuantizeLinear")
            and (
                "prose_layout_head" in (n.name or "").lower()
                or any("prose_layout_head" in inp.lower() for inp in n.input)
            )
        ]
        assert quant_prose_nodes == [], f"{mpath.name} quantized prose_layout_head nodes: {quant_prose_nodes}"

    # Verify NPU stem router static shapes and exact content_hw_px masking on padded bucket.
    assert _check_no_dynamic_dims(npu_stem_path) == []
    img_np = _make_dummy_image(96, 128, seed=17)
    content_hw_np = np.array([[64, 96]], dtype=np.int32)
    stem_sess = _make_ort_session(npu_stem_path)
    stem_out_names = [o.name for o in stem_sess.get_outputs()]
    for pname in exp.PROSE_LAYOUT_OUTPUT_NAMES:
        assert pname in stem_out_names
    stem_outs = dict(
        zip(
            stem_out_names,
            stem_sess.run(
                None,
                {
                    "image": img_np,
                    "p90_luma": np.array([0.9], dtype=np.float32),
                    "content_hw_px": content_hw_np,
                },
            ),
        )
    )
    hm = stem_outs["prose_heatmap"]
    boxes = stem_outs["prose_boxes_norm"]
    orient = stem_outs["prose_orient_logits"]
    assert hm.shape == (1, len(PROSE_CLASSES), 12, 16)
    assert boxes.shape == (1, 12, 16, 4)
    assert orient.shape == (1, 12, 16, len(ORIENTATION_CLASSES))
    # Content is 64x96 -> valid /8 grid is y < 8, x < 12; padded cells must be masked.
    assert np.allclose(hm[:, :, 8:, :], -1e4, atol=1e-1)
    assert np.allclose(hm[:, :, :, 12:], -1e4, atol=1e-1)
    assert np.allclose(boxes[:, 8:, :, :], 0.0, atol=1e-5)
    assert np.allclose(boxes[:, :, 12:, :], 0.0, atol=1e-5)

    # Verify WebGPU quantized encoder runs in ORT CPU and emits finite rank-4 prose outputs.
    wg_sess = _make_ort_session(wg_enc_path)
    wg_out_names = [o.name for o in wg_sess.get_outputs()]
    wg_outs = dict(zip(wg_out_names, wg_sess.run(None, {"image": img_np})))
    for pname in exp.PROSE_LAYOUT_OUTPUT_NAMES:
        assert pname in wg_outs
        assert wg_outs[pname].ndim <= 4
        assert np.isfinite(wg_outs[pname]).all()


def test_prose_layout_head_backward_compat_disabled(tmp_path: Path) -> None:
    # 1. Model with use_prose_layout_head=False emits no prose_* outputs.
    model_off, cfg_off = _build_tiny_prose_model(use_prose_layout_head=False, seed=404)
    assert model_off.encoder.prose_layout_head is None
    out_off = tmp_path / "off"
    manifest_off = exp.export_all_targets(
        model=model_off,
        cfg=cfg_off,
        out_dir=out_off,
        targets=("webgpu", "npu"),
        opset=17,
        quantize=False,
        npu_hw=(96, 128),
        npu_k_mem=20,
        npu_kv_max_len=16,
        npu_dec_t=2,
        dummy_hw=(64, 64),
    )
    assert manifest_off["model"]["prose_layout_head"] is False
    assert manifest_off["model"]["prose_layout_outputs"] == []
    assert manifest_off["model"]["prose_layout_classes"] == []
    for target in ("webgpu", "npu"):
        entry = manifest_off["targets"][target]
        assert entry["has_prose_layout_head"] is False
        assert entry["prose_layout_outputs"] == []
        sess = _make_ort_session(out_off / entry["encoder_file"])
        out_names = [o.name for o in sess.get_outputs()]
        for pname in exp.PROSE_LAYOUT_OUTPUT_NAMES:
            assert pname not in out_names

    # 2. Model with use_prose_layout_head=True + export_prose_head=False also suppresses outputs.
    model_on, cfg_on = _build_tiny_prose_model(use_prose_layout_head=True, seed=505)
    out_suppressed = tmp_path / "suppressed"
    manifest_sup = exp.export_all_targets(
        model=model_on,
        cfg=cfg_on,
        out_dir=out_suppressed,
        targets=("webgpu",),
        opset=17,
        quantize=False,
        dummy_hw=(64, 64),
        export_prose_head=False,
    )
    assert manifest_sup["model"]["prose_layout_head"] is False
    sess = _make_ort_session(out_suppressed / manifest_sup["targets"]["webgpu"]["encoder_file"])
    out_names = [o.name for o in sess.get_outputs()]
    for pname in exp.PROSE_LAYOUT_OUTPUT_NAMES:
        assert pname not in out_names
