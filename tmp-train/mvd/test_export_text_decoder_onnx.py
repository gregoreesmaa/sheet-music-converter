"""Unit tests for `export_text_decoder_onnx.py` (WebUI-P1 Layer-3 UTF-8 text decoder ONNX)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import bekern_full
import export_text_decoder_onnx as td_exp
import uni_omr_v2


def test_export_fp32_standard_gqa_parity(tmp_path: Path) -> None:
    """FP32 export matches PyTorch UniOMRv2Net._decode_tokens_impl(..., use_text_emb=True) across 6 steps."""
    model, cfg = td_exp.build_tiny_text_test_model(seed=42, use_yoco_cla=False)
    meta = td_exp.export_text_decoder_onnx(model, tmp_path, quant_mode="fp32")

    onnx_path = Path(meta["path"])
    assert onnx_path.exists()
    assert meta["quant_format"] == "fp32"
    assert meta["text_vocab_size"] == bekern_full.TEXT_VOCAB_SIZE == 259
    assert meta["d_model"] == cfg.d_model
    assert meta["n_dec_layers"] == cfg.n_dec_layers
    assert meta["input_names"][:2] == ["text_tok_id", "step_pos"]
    assert meta["output_names"][:2] == ["text_logits", "next_text_emb"]

    onnx.checker.check_model(str(onnx_path))

    for open_tok in ("<dir>", "<sys_lyr>", "<part_name>"):
        res = td_exp.verify_text_decoder_parity(
            model, onnx_path, seed=101, n_steps=6, atol=1e-4, open_tok_name=open_tok
        )
        assert res["passed"], f"Parity failed for {open_tok}: {res}"
        assert res["argmax_match"], f"Argmax mismatch for {open_tok}: {res}"
        assert res["max_logit_diff"] < 1e-4
        assert res["max_emb_diff"] < 1e-4
        assert res["max_kv_diff"] < 1e-4


def test_export_fp32_yoco_cla_parity(tmp_path: Path) -> None:
    """FP32 export with YOCO-CLA bank routing matches PyTorch step-by-step."""
    model, _ = td_exp.build_tiny_text_test_model(seed=77, use_yoco_cla=True)
    meta = td_exp.export_text_decoder_onnx(
        model, tmp_path, filename="text_decoder_yoco.onnx", quant_mode="fp32"
    )
    assert meta["use_yoco_cla"] is True

    res = td_exp.verify_text_decoder_parity(
        model, meta["path"], seed=202, n_steps=5, atol=1e-4, open_tok_name="<harm>"
    )
    assert res["passed"], f"YOCO parity failed: {res}"
    assert res["argmax_match"]


def test_export_dynamic_seq_len_gt_1(tmp_path: Path) -> None:
    """Verify dynamic seq_len > 1 produces exact [1, T, 259] text_logits & [1, T, D] next_text_emb."""
    model, cfg = td_exp.build_tiny_text_test_model(seed=17, use_yoco_cla=False)
    meta = td_exp.export_text_decoder_onnx(model, tmp_path, quant_mode="fp32")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(meta["path"], sess_options=so, providers=["CPUExecutionProvider"])

    T = 3
    past_len = 2
    n_mem = 10
    head_dim = cfg.d_model // cfg.n_heads
    rng = np.random.default_rng(7)
    toks = np.array([[bekern_full.TEXT_BOS_ID, ord("A"), ord("l")]], dtype=np.int64)
    pos = np.array([past_len], dtype=np.int64)
    feeds = {"text_tok_id": toks, "step_pos": pos}
    for i in range(cfg.n_dec_layers):
        feeds[f"past_k_{i}"] = rng.standard_normal((1, cfg.n_kv_heads, past_len, head_dim)).astype(np.float32)
        feeds[f"past_v_{i}"] = rng.standard_normal((1, cfg.n_kv_heads, past_len, head_dim)).astype(np.float32)
        feeds[f"cross_k_{i}"] = rng.standard_normal((1, cfg.n_kv_heads, n_mem, head_dim)).astype(np.float32)
        feeds[f"cross_v_{i}"] = rng.standard_normal((1, cfg.n_kv_heads, n_mem, head_dim)).astype(np.float32)

    outs = sess.run(None, feeds)
    text_logits, next_text_emb = outs[0], outs[1]
    assert text_logits.shape == (1, T, bekern_full.TEXT_VOCAB_SIZE)
    assert next_text_emb.shape == (1, T, cfg.d_model)
    assert outs[2].shape == (1, cfg.n_kv_heads, past_len + T, head_dim)
    assert np.all(np.isfinite(text_logits))
    assert np.all(np.isfinite(next_text_emb))


def test_export_fp16_and_int8_quantization(tmp_path: Path) -> None:
    """Verify FP16, dynamic INT8, and opset-17 INT8 DequantizeLinear exports load and run cleanly."""
    model, _ = td_exp.build_tiny_text_test_model(seed=99, use_yoco_cla=False)

    # FP16
    fp16_meta = td_exp.export_text_decoder_onnx(
        model, tmp_path / "fp16", filename="text_decoder_fp16.onnx", quant_mode="fp16"
    )
    assert Path(fp16_meta["path"]).exists()
    assert fp16_meta["quant_format"] in ("fp16_mixed", "fp32_fallback")
    fp16_res = td_exp.verify_text_decoder_parity(
        model, fp16_meta["path"], seed=303, n_steps=4, atol=5e-2
    )
    assert fp16_res["passed"], f"FP16 parity failed: {fp16_res}"

    # Dynamic INT8 (CPU)
    int8_meta = td_exp.export_text_decoder_onnx(
        model, tmp_path / "int8", filename="text_decoder_int8.onnx", quant_mode="int8"
    )
    assert Path(int8_meta["path"]).exists()
    assert int8_meta["quant_format"] == "int8_dynamic"
    int8_res = td_exp.verify_text_decoder_parity(
        model, int8_meta["path"], seed=303, n_steps=4, atol=5e-1
    )
    assert int8_res["passed"], f"INT8 dynamic parity failed: {int8_res}"

    # Opset-17 DequantizeLinear INT8 (WebGPU/NPU)
    dq_meta = td_exp.export_text_decoder_onnx(
        model, tmp_path / "int8_dq", filename="text_decoder_int8_dq.onnx", quant_mode="int8_dequant"
    )
    assert Path(dq_meta["path"]).exists()
    assert dq_meta["quant_format"] == "int8_dequant"
    dq_res = td_exp.verify_text_decoder_parity(
        model, dq_meta["path"], seed=303, n_steps=4, atol=5e-1
    )
    assert dq_res["passed"], f"INT8 dequant parity failed: {dq_res}"


def test_rejects_model_without_text_head() -> None:
    """Export wrapper fails loudly if UniOMRv2Net has no Layer-3 text head."""
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=2,
        bekern_full=False,
        text_vocab_size=0,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    with pytest.raises(ValueError, match="Layer-3 text head"):
        td_exp.UniOMRv2TextDecoderDynamicONNX(model)
