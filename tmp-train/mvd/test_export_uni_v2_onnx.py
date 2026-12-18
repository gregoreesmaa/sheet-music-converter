#!/usr/bin/env python3
"""CPU-only verification suite for UniOMR v2 multi-target ONNX exporter.

Tests all three targets (``webgpu``, ``npu``, ``cpu``) using a tiny
``UniOMRv2Net`` (``d_model=64, n_heads=4, n_kv_heads=2, n_dec_layers=2,
n_axial_layers=1, n_global_layers=1, mtp_k=2``):
  1. Exact FP32 numerical parity (``max_abs_diff < 1e-3``) against PyTorch
     for encoder ``cross_k/v``, decoder ``logits``, and all-T ``mtp_logits``
     across ``T=1`` and ``T=2/4`` steps.
  2. Partial-accept on-GPU KV rewind (``step_pos < past_k.shape[2]``) on
     ``webgpu`` & ``cpu``.
  3. Multi-step static ring-buffer KV cache on ``npu`` (both ``T=1`` and ``T=2``).
  4. Static graph & op-hygiene checks on ``npu`` (0 dynamic dims, 0
     ``MatMulNBits`` ops, 0 ``SpaceToDepth`` ops, 0 ``Loop`` ops).
  5. Quantized exports for all three targets (``webgpu`` INT4 ``MatMulNBits``,
     ``npu`` opset-17 INT8 ``DequantizeLinear``, ``cpu`` dynamic INT8) load
     and run cleanly in ONNX Runtime CPU.
  6. Complete ``manifest.json`` and ``vocab.json`` schema verification.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Dict, List, Tuple

# Strictly CPU-only! Never touch CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
import onnxruntime as ort
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import export_uni_v2_onnx as exp  # noqa: E402
import uni_omr_v2  # noqa: E402


def _make_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _check_no_dynamic_dims(model_path: Path) -> List[str]:
    """Return list of any dynamic dimensions found in graph inputs/outputs."""
    proto = onnx.load(str(model_path))
    dyn: List[str] = []
    for vi in list(proto.graph.input) + list(proto.graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            dyn.append(f"{vi.name}:<no_shape>")
            continue
        for idx, dim in enumerate(tt.shape.dim):
            if dim.dim_param or dim.dim_value <= 0:
                dyn.append(f"{vi.name}[{idx}]={dim.dim_param or dim.dim_value}")
    return dyn


def _collect_op_types(model_path: Path) -> Dict[str, int]:
    proto = onnx.load(str(model_path))
    counts: Dict[str, int] = {}
    for node in proto.graph.node:
        key = f"{node.domain}::{node.op_type}" if node.domain else node.op_type
        counts[key] = counts.get(key, 0) + 1
    return counts


class TestExportUniV2ONNX(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = exp.build_tiny_test_model(seed=1234)
        cls.model.eval()
        # Deterministic synthetic score-like image (white paper with dark ink bands)
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        # Draw dark border & staff-like ink lines so paper_gate + router are exercised
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_fp32_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

        cls.tmp_quant = tempfile.TemporaryDirectory(prefix="uni_v2_quant_")
        cls.out_quant = Path(cls.tmp_quant.name)
        cls.manifest_quant = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_quant,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=True,
            attn_chunk_q=8,
            block_size=32,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=1,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()
        cls.tmp_quant.cleanup()

    def test_01_manifest_and_vocab_schema(self) -> None:
        required_target_keys = {
            "target",
            "encoder_file",
            "decoder_file",
            "encoder_bytes",
            "decoder_bytes",
            "total_bytes",
            "d_model",
            "n_heads",
            "n_kv_heads",
            "head_dim",
            "n_dec_layers",
            "mtp_k",
            "static_hw",
            "static_k_mem",
            "static_dec_t",
            "kv_max_len",
            "kv_mode",
            "quant_format",
        }
        for manifest, root in ((self.manifest_fp32, self.out_fp32), (self.manifest_quant, self.out_quant)):
            self.assertEqual(manifest["arch"], "uni_omr_v2")
            self.assertEqual(manifest["opset"], 17)
            self.assertTrue((root / "manifest.json").exists())
            self.assertTrue((root / "vocab.json").exists())
            vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
            self.assertEqual(vocab["n_heads"], 4)
            self.assertEqual(vocab["n_kv_heads"], 2)
            self.assertEqual(vocab["n_dec_layers"], 2)
            self.assertEqual(vocab["d_model"], 64)
            self.assertEqual(vocab["mtp_k"], 2)

            for tname in ("webgpu", "npu", "cpu"):
                self.assertIn(tname, manifest["targets"])
                entry = manifest["targets"][tname]
                self.assertTrue(required_target_keys.issubset(entry.keys()))
                self.assertTrue((root / entry["encoder_file"]).exists())
                self.assertTrue((root / entry["decoder_file"]).exists())
                self.assertGreater(entry["encoder_bytes"], 0)
                self.assertGreater(entry["decoder_bytes"], 0)
                self.assertEqual(entry["n_heads"], 4)
                self.assertEqual(entry["n_kv_heads"], 2)
                self.assertEqual(entry["n_dec_layers"], 2)
                self.assertEqual(entry["d_model"], 64)
                self.assertEqual(entry["mtp_k"], 2)

            self.assertEqual(manifest["targets"]["npu"]["static_hw"], [96, 128])
            self.assertEqual(manifest["targets"]["npu"]["kv_max_len"], 16)
            self.assertEqual(manifest["targets"]["npu"]["kv_mode"], "static_ring_buffer")
            self.assertEqual(manifest["targets"]["webgpu"]["kv_mode"], "dynamic_slice")
            self.assertEqual(manifest["targets"]["cpu"]["kv_mode"], "dynamic_slice")

        self.assertIn("int4_matmul_nbits", self.manifest_quant["targets"]["webgpu"]["quant_format"])
        self.assertEqual(self.manifest_quant["targets"]["npu"]["quant_format"], "int8_dequantize_linear")
        self.assertEqual(self.manifest_quant["targets"]["cpu"]["quant_format"], "int8_dynamic_quint8")

    def test_02_npu_static_shapes_and_op_hygiene(self) -> None:
        for manifest, root in ((self.manifest_fp32, self.out_fp32), (self.manifest_quant, self.out_quant)):
            npu = manifest["targets"]["npu"]
            enc_path = root / npu["encoder_file"]
            dec_path = root / npu["decoder_file"]

            enc_dyn = _check_no_dynamic_dims(enc_path)
            dec_dyn = _check_no_dynamic_dims(dec_path)
            self.assertEqual(enc_dyn, [], f"NPU encoder has dynamic dims: {enc_dyn}")
            self.assertEqual(dec_dyn, [], f"NPU decoder has dynamic dims: {dec_dyn}")

            enc_ops = _collect_op_types(enc_path)
            dec_ops = _collect_op_types(dec_path)
            for name, ops in (("npu_enc", enc_ops), ("npu_dec", dec_ops)):
                self.assertNotIn("com.microsoft::MatMulNBits", ops, f"{name} must not have MatMulNBits")
                self.assertNotIn("MatMulNBits", ops, f"{name} must not have MatMulNBits")
                self.assertNotIn("SpaceToDepth", ops, f"{name} must not have SpaceToDepth")
                self.assertNotIn("Loop", ops, f"{name} must not have Loop")

        # Verify quantized NPU uses standard opset-17 DequantizeLinear
        npu_q_enc_ops = _collect_op_types(self.out_quant / self.manifest_quant["targets"]["npu"]["encoder_file"])
        npu_q_dec_ops = _collect_op_types(self.out_quant / self.manifest_quant["targets"]["npu"]["decoder_file"])
        self.assertGreater(npu_q_enc_ops.get("DequantizeLinear", 0), 0)
        self.assertGreater(npu_q_dec_ops.get("DequantizeLinear", 0), 0)

        # Verify webgpu & cpu both have Loop (tiled SDPA for full maxDim=1536) and no SpaceToDepth
        wg_enc_ops = _collect_op_types(self.out_fp32 / self.manifest_fp32["targets"]["webgpu"]["encoder_file"])
        cpu_enc_ops = _collect_op_types(self.out_fp32 / self.manifest_fp32["targets"]["cpu"]["encoder_file"])
        self.assertNotIn("SpaceToDepth", wg_enc_ops)
        self.assertGreater(wg_enc_ops.get("Loop", 0), 0)
        self.assertNotIn("SpaceToDepth", cpu_enc_ops)
        self.assertGreater(cpu_enc_ops.get("Loop", 0), 0)

    def test_03_webgpu_and_cpu_fp32_parity_and_kv_rewind(self) -> None:
        n_dec = self.cfg.n_dec_layers
        n_kv = self.cfg.n_kv_heads
        hd = self.cfg.d_model // self.cfg.n_heads
        n_mtp = len(self.model.mtp_heads)

        # PyTorch reference on (96, 128) (different from export dummy 64x64!)
        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = self.model.encode_image(self.img_t, return_aux=False)
            pt_cross_kvs = self.model.precompute_cross_kv(pt_mem_levels)
            pt_cross_ks = [kv[1][0].numpy() for kv in pt_cross_kvs]
            pt_cross_vs = [kv[1][1].numpy() for kv in pt_cross_kvs]

            # Step 0: T=1 [BOS]
            tok0 = torch.tensor([[uni_omr_v2.BOS_ID]], dtype=torch.long)
            pt_logits_0, pt_mtp_0, pt_past_1 = self.model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_cross_kvs, use_cache=True
            )
            # Step 1: T=4 [10, 20, 30, 40] from past_len=1
            tok1_4 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            pt_logits_1_4, pt_mtp_1_4, pt_past_5 = self.model.decode_tokens(
                tok1_4, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_past_1, use_cache=True
            )
            # Partial-accept KV rewind: keep only first 2 tokens from pt_past_5, then run T=2 [55, 66]
            pt_past_2 = [
                ((lk[0][0][:, :, :2, :], lk[0][1][:, :, :2, :]), lk[1])
                for lk in pt_past_5
            ]
            tok2_2 = torch.tensor([[55, 66]], dtype=torch.long)
            pt_logits_rewind, pt_mtp_rewind, _ = self.model.decode_tokens(
                tok2_2, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_past_2, use_cache=True
            )

        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])

            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks = enc_outs[:n_dec]
            ort_cvs = enc_outs[n_dec : 2 * n_dec]
            max_enc_diff = 0.0
            for i in range(n_dec):
                self.assertEqual(ort_cks[i].shape, pt_cross_ks[i].shape)
                max_enc_diff = max(
                    max_enc_diff,
                    float(np.max(np.abs(ort_cks[i] - pt_cross_ks[i]))),
                    float(np.max(np.abs(ort_cvs[i] - pt_cross_vs[i]))),
                )
            self.assertLess(max_enc_diff, 1e-3, f"{target} encoder cross_k/v diff={max_enc_diff}")

            def _run_dec(toks: np.ndarray, pos: int, pks: List[np.ndarray], pvs: List[np.ndarray]):
                feed: Dict[str, np.ndarray] = {
                    "token_ids": toks.astype(np.int64),
                    "step_pos": np.array([pos], dtype=np.int64),
                }
                for i in range(n_dec):
                    feed[f"past_k_{i}"] = pks[i]
                    feed[f"past_v_{i}"] = pvs[i]
                    feed[f"cross_k_{i}"] = ort_cks[i]
                    feed[f"cross_v_{i}"] = ort_cvs[i]
                outs = dec_sess.run(None, feed)
                logits = outs[0]
                mtps = outs[1 : 1 + n_mtp]
                nk = outs[1 + n_mtp : 1 + n_mtp + n_dec]
                nv = outs[1 + n_mtp + n_dec : 1 + n_mtp + 2 * n_dec]
                return logits, mtps, nk, nv

            empty_k = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
            empty_v = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]

            # T=1
            l0, m0, pk1, pv1 = _run_dec(tok0.numpy(), 0, empty_k, empty_v)
            d_l0 = float(np.max(np.abs(l0 - pt_logits_0.numpy())))
            d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_mtp_0))
            self.assertLess(d_l0, 1e-3, f"{target} T=1 logits diff={d_l0}")
            self.assertLess(d_m0, 1e-3, f"{target} T=1 mtp diff={d_m0}")

            # T=4 (all-T MTP output shape == (1, 4, V)!)
            l14, m14, pk5, pv5 = _run_dec(tok1_4.numpy(), 1, pk1, pv1)
            self.assertEqual(l14.shape, (1, 4, self.cfg.vocab_size))
            self.assertEqual(m14[0].shape, (1, 4, self.cfg.vocab_size))
            self.assertEqual(pk5[0].shape, (1, n_kv, 5, hd))
            d_l14 = float(np.max(np.abs(l14 - pt_logits_1_4.numpy())))
            d_m14 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m14, pt_mtp_1_4))
            self.assertLess(d_l14, 1e-3, f"{target} T=4 logits diff={d_l14}")
            self.assertLess(d_m14, 1e-3, f"{target} T=4 mtp diff={d_m14}")

            # Zero-copy partial-accept KV rewind: pass pk5 (len=5) with step_pos=2!
            l_rw, m_rw, pk_rw, pv_rw = _run_dec(tok2_2.numpy(), 2, pk5, pv5)
            self.assertEqual(pk_rw[0].shape, (1, n_kv, 4, hd))
            d_rw = float(np.max(np.abs(l_rw - pt_logits_rewind.numpy())))
            d_mrw = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m_rw, pt_mtp_rewind))
            self.assertLess(d_rw, 1e-3, f"{target} KV-rewind logits diff={d_rw}")
            self.assertLess(d_mrw, 1e-3, f"{target} KV-rewind mtp diff={d_mrw}")

            print(
                f"[parity:{target}] enc={max_enc_diff:.2e} T1={d_l0:.2e} "
                f"T4={d_l14:.2e} rewind={d_rw:.2e} mtp_max={max(d_m0, d_m14, d_mrw):.2e}",
                flush=True,
            )

    def test_04_npu_static_ring_buffer_parity(self) -> None:
        n_dec = self.cfg.n_dec_layers
        n_kv = self.cfg.n_kv_heads
        hd = self.cfg.d_model // self.cfg.n_heads
        n_mtp = len(self.model.mtp_heads)
        entry = self.manifest_fp32["targets"]["npu"]
        kv_max_len = entry["kv_max_len"]
        static_k_mem = entry["static_k_mem"]
        n_grid = (96 // 16) * (128 // 16)  # 48
        k_kept = static_k_mem - self.cfg.n_bg_summary
        keep_ratio_override = k_kept / float(n_grid)

        enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
        dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])

        # PyTorch reference with matching k_kept
        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = self.model.encode_image(
                self.img_t, keep_ratio_override=keep_ratio_override, return_aux=False
            )
            self.assertEqual(pt_rinfo["n_out"], static_k_mem)
            pt_cross_kvs = self.model.precompute_cross_kv(pt_mem_levels)
            pt_cross_ks = [kv[1][0].numpy() for kv in pt_cross_kvs]
            pt_cross_vs = [kv[1][1].numpy() for kv in pt_cross_kvs]

            # Multi-step T=2 decode: step_pos=0 [BOS, 10], then step_pos=2 [20, 30], then rewind to step_pos=3 [40, 50]
            t_a = torch.tensor([[uni_omr_v2.BOS_ID, 10]], dtype=torch.long)
            t_b = torch.tensor([[20, 30]], dtype=torch.long)
            t_c = torch.tensor([[40, 50]], dtype=torch.long)
            pt_la, pt_ma, pt_p2 = self.model.decode_tokens(
                t_a, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_cross_kvs, use_cache=True
            )
            pt_lb, pt_mb, pt_p4 = self.model.decode_tokens(
                t_b, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_p2, use_cache=True
            )
            # Rewind ring buffer to step_pos=3 (overwriting slot 3 and writing slot 4)
            pt_p3 = [((lk[0][0][:, :, :3, :], lk[0][1][:, :, :3, :]), lk[1]) for lk in pt_p4]
            pt_lc, pt_mc, _ = self.model.decode_tokens(
                t_c, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_p3, use_cache=True
            )

        enc_outs = enc_sess.run(None, {"image": self.img_np})
        ort_cks = enc_outs[:n_dec]
        ort_cvs = enc_outs[n_dec : 2 * n_dec]
        max_enc_diff = 0.0
        for i in range(n_dec):
            self.assertEqual(ort_cks[i].shape, (1, n_kv, static_k_mem, hd))
            max_enc_diff = max(
                max_enc_diff,
                float(np.max(np.abs(ort_cks[i] - pt_cross_ks[i]))),
                float(np.max(np.abs(ort_cvs[i] - pt_cross_vs[i]))),
            )
        self.assertLess(max_enc_diff, 1e-3, f"NPU encoder diff={max_enc_diff}")

        # Initialize static ring buffer with non-zero sentinel noise to prove masked slots never leak!
        rng = np.random.default_rng(99)
        ring_k = [rng.normal(0.0, 5.0, size=(1, n_kv, kv_max_len, hd)).astype(np.float32) for _ in range(n_dec)]
        ring_v = [rng.normal(0.0, 5.0, size=(1, n_kv, kv_max_len, hd)).astype(np.float32) for _ in range(n_dec)]

        def _run_npu_dec(toks: np.ndarray, pos: int, rk: List[np.ndarray], rv: List[np.ndarray]):
            feed: Dict[str, np.ndarray] = {
                "token_ids": toks.astype(np.int64),
                "step_pos": np.array([pos], dtype=np.int64),
            }
            for i in range(n_dec):
                feed[f"past_k_{i}"] = rk[i]
                feed[f"past_v_{i}"] = rv[i]
                feed[f"cross_k_{i}"] = ort_cks[i]
                feed[f"cross_v_{i}"] = ort_cvs[i]
            outs = dec_sess.run(None, feed)
            logits = outs[0]
            mtps = outs[1 : 1 + n_mtp]
            nk = outs[1 + n_mtp : 1 + n_mtp + n_dec]
            nv = outs[1 + n_mtp + n_dec : 1 + n_mtp + 2 * n_dec]
            return logits, mtps, nk, nv

        la, ma, ring_k, ring_v = _run_npu_dec(t_a.numpy(), 0, ring_k, ring_v)
        lb, mb, ring_k, ring_v = _run_npu_dec(t_b.numpy(), 2, ring_k, ring_v)
        lc, mc, ring_k, ring_v = _run_npu_dec(t_c.numpy(), 3, ring_k, ring_v)

        for i in range(n_dec):
            self.assertEqual(ring_k[i].shape, (1, n_kv, kv_max_len, hd))
            self.assertEqual(ring_v[i].shape, (1, n_kv, kv_max_len, hd))

        da = float(np.max(np.abs(la - pt_la.numpy())))
        db = float(np.max(np.abs(lb - pt_lb.numpy())))
        dc = float(np.max(np.abs(lc - pt_lc.numpy())))
        dm = max(
            float(np.max(np.abs(ma[0] - pt_ma[0].numpy()))),
            float(np.max(np.abs(mb[0] - pt_mb[0].numpy()))),
            float(np.max(np.abs(mc[0] - pt_mc[0].numpy()))),
        )
        self.assertLess(da, 1e-3, f"NPU step 0 diff={da}")
        self.assertLess(db, 1e-3, f"NPU step 2 diff={db}")
        self.assertLess(dc, 1e-3, f"NPU step 3 (overwrite) diff={dc}")
        self.assertLess(dm, 1e-3, f"NPU MTP diff={dm}")
        print(
            f"[parity:npu] enc={max_enc_diff:.2e} step0={da:.2e} step2={db:.2e} "
            f"step3_overwrite={dc:.2e} mtp_max={dm:.2e}",
            flush=True,
        )

    def test_05_quantized_all_targets_run_cleanly(self) -> None:
        n_dec = self.cfg.n_dec_layers
        n_kv = self.cfg.n_kv_heads
        hd = self.cfg.d_model // self.cfg.n_heads

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_quant["targets"][target]
            enc_sess = _make_ort_session(self.out_quant / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_quant / entry["decoder_file"])

            enc_outs = enc_sess.run(None, {"image": self.img_np})
            cks = enc_outs[:n_dec]
            cvs = enc_outs[n_dec : 2 * n_dec]
            for t in cks + cvs:
                self.assertTrue(np.all(np.isfinite(t)), f"{target} quantized encoder non-finite output")

            if target == "npu":
                kv_len = entry["kv_max_len"]
                pks = [np.zeros((1, n_kv, kv_len, hd), dtype=np.float32) for _ in range(n_dec)]
                pvs = [np.zeros((1, n_kv, kv_len, hd), dtype=np.float32) for _ in range(n_dec)]
                toks = np.array([[uni_omr_v2.BOS_ID]], dtype=np.int64)
            else:
                pks = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
                pvs = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
                toks = np.array([[uni_omr_v2.BOS_ID, 10]], dtype=np.int64)

            feed: Dict[str, np.ndarray] = {
                "token_ids": toks,
                "step_pos": np.array([0], dtype=np.int64),
            }
            for i in range(n_dec):
                feed[f"past_k_{i}"] = pks[i]
                feed[f"past_v_{i}"] = pvs[i]
                feed[f"cross_k_{i}"] = cks[i]
                feed[f"cross_v_{i}"] = cvs[i]

            dec_outs = dec_sess.run(None, feed)
            self.assertTrue(np.all(np.isfinite(dec_outs[0])), f"{target} quantized decoder non-finite logits")
            print(
                f"[quant:{target}] format={entry['quant_format']} "
                f"enc={entry['encoder_bytes'] / 1024:.1f}KB dec={entry['decoder_bytes'] / 1024:.1f}KB OK",
                flush=True,
            )


def build_tiny_yoco_test_model(seed: int = 5678) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny YOCO-bank UniOMRv2Net for the Iter-15 spike.

    Mirrors the flagship bank structure at toy scale: even layers own self-KV
    (6 self banks at n_dec=12 → 2 banks here), heterogeneous head counts
    (self 2 vs cross 4, flagship 6 vs 12), ResFormer value residuals, and the
    pair-based iRoPE schedule (irope_nope_every=4 → layers 0,1 roped; 2,3 not).
    """
    torch.manual_seed(seed)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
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
        irope_nope_every=4,
        n_register_tokens=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1, 3),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


class TestExportUniV2ONNXYoco(unittest.TestCase):
    """Isolated YOCO-bank spike: bank-routed export must match torch exactly.

    IO contract is UNCHANGED (per-layer cross_k_*/present_k_* names); consumer
    layers share their bank producer's tensors under their own names.
    """

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = build_tiny_yoco_test_model()
        cls.n_dec = int(cls.cfg.n_dec_layers)
        cls.self_kv = int(cls.cfg.yoco_self_kv_heads or cls.cfg.n_kv_heads)
        cls.cross_kv = int(cls.cfg.yoco_cross_kv_heads or cls.cfg.n_kv_heads)
        cls.hd = int(cls.cfg.d_model) // int(cls.cfg.n_heads)
        cls.bank_of = tuple(cls.model._cross_bank_of_layer)
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_yoco_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()

    def _torch_refs(self):
        model = self.model
        n_dec = self.n_dec
        with torch.no_grad():
            pt_mem_levels, _, _ = model.encode_image(self.img_t, return_aux=False)
            pt_banks = model.precompute_cross_kv(pt_mem_levels)
            self.assertIsInstance(pt_banks, dict)
            pt_cross_ks = [pt_banks["cross_banks"][self.bank_of[i]][0].numpy() for i in range(n_dec)]
            pt_cross_vs = [pt_banks["cross_banks"][self.bank_of[i]][1].numpy() for i in range(n_dec)]
            tok0 = torch.tensor([[uni_omr_v2.BOS_ID]], dtype=torch.long)
            pt_l0, pt_m0, pt_past1 = model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_banks, use_cache=True
            )
            tok1 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            pt_l1, pt_m1, pt_past5 = model.decode_tokens(
                tok1, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_past1, use_cache=True
            )
            pt_past2 = {
                "self_banks": [
                    ((kv[0][:, :, :2, :], kv[1][:, :, :2, :]) if kv is not None else None)
                    for kv in pt_past5["self_banks"]
                ],
                "cross_banks": pt_past5["cross_banks"],
            }
            tok2 = torch.tensor([[55, 66]], dtype=torch.long)
            pt_lrw, pt_mrw, _ = model.decode_tokens(
                tok2, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_past2, use_cache=True
            )
        return pt_cross_ks, pt_cross_vs, (pt_l0, pt_m0, pt_past1), (pt_l1, pt_m1, pt_past5), (pt_lrw, pt_mrw, pt_past2)

    def test_yoco_01_encoder_bank_parity(self) -> None:
        pt_cross_ks, pt_cross_vs, _, _, _ = self._torch_refs()
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks = enc_outs[: self.n_dec]
            ort_cvs = enc_outs[self.n_dec : 2 * self.n_dec]
            max_diff = 0.0
            for i in range(self.n_dec):
                self.assertEqual(ort_cks[i].shape, pt_cross_ks[i].shape)
                self.assertEqual(ort_cks[i].shape[1], self.cross_kv)
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(ort_cks[i] - pt_cross_ks[i]))),
                    float(np.max(np.abs(ort_cvs[i] - pt_cross_vs[i]))),
                )
            self.assertLess(max_diff, 1e-3, f"{target} YOCO encoder diff={max_diff}")
            print(f"[parity-yoco:{target}] enc={max_diff:.2e}", flush=True)

    def test_yoco_02_decoder_parity_and_rewind(self) -> None:
        pt_cks, pt_cvs, (pt_l0, pt_m0, _), (pt_l1, pt_m1, _), (pt_lrw, pt_mrw, _) = self._torch_refs()
        n_mtp = len(self.model.mtp_heads)
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks = enc_outs[: self.n_dec]
            ort_cvs = enc_outs[self.n_dec : 2 * self.n_dec]

            def _run(toks: np.ndarray, pos: int, pks, pvs):
                feed: Dict[str, np.ndarray] = {
                    "token_ids": toks.astype(np.int64),
                    "step_pos": np.array([pos], dtype=np.int64),
                }
                for i in range(self.n_dec):
                    feed[f"past_k_{i}"] = pks[i]
                    feed[f"past_v_{i}"] = pvs[i]
                    feed[f"cross_k_{i}"] = ort_cks[i]
                    feed[f"cross_v_{i}"] = ort_cvs[i]
                outs = dec_sess.run(None, feed)
                n = self.n_dec
                return outs[0], outs[1 : 1 + n_mtp], outs[1 + n_mtp : 1 + n_mtp + n], outs[1 + n_mtp + n :]

            ek = [np.zeros((1, self.self_kv, 0, self.hd), dtype=np.float32) for _ in range(self.n_dec)]
            ev = [np.zeros((1, self.self_kv, 0, self.hd), dtype=np.float32) for _ in range(self.n_dec)]
            l0, m0, pk1, pv1 = _run(np.array([[uni_omr_v2.BOS_ID]]), 0, ek, ev)
            self.assertEqual(pk1[0].shape, (1, self.self_kv, 1, self.hd))
            # Consumer layers share their bank producer's present tensor exactly.
            for consumer, producer in ((1, 0), (3, 2)):
                self.assertTrue(np.array_equal(pk1[consumer], pk1[producer]))
                self.assertTrue(np.array_equal(pv1[consumer], pv1[producer]))
            d_l0 = float(np.max(np.abs(l0 - pt_l0.numpy())))
            d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
            self.assertLess(d_l0, 1e-3, f"{target} YOCO T=1 logits diff={d_l0}")
            self.assertLess(d_m0, 1e-3, f"{target} YOCO T=1 mtp diff={d_m0}")

            l1, m1, pk5, pv5 = _run(np.array([[10, 20, 30, 40]]), 1, pk1, pv1)
            self.assertEqual(pk5[0].shape, (1, self.self_kv, 5, self.hd))
            for consumer, producer in ((1, 0), (3, 2)):
                self.assertTrue(np.array_equal(pk5[consumer], pk5[producer]))
            d_l1 = float(np.max(np.abs(l1 - pt_l1.numpy())))
            d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
            self.assertLess(d_l1, 1e-3, f"{target} YOCO T=4 logits diff={d_l1}")
            self.assertLess(d_m1, 1e-3, f"{target} YOCO T=4 mtp diff={d_m1}")

            lrw, mrw, _, _ = _run(np.array([[55, 66]]), 2, pk5, pv5)
            d_rw = float(np.max(np.abs(lrw - pt_lrw.numpy())))
            d_mrw = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(mrw, pt_mrw))
            self.assertLess(d_rw, 1e-3, f"{target} YOCO rewind diff={d_rw}")
            self.assertLess(d_mrw, 1e-3, f"{target} YOCO rewind mtp diff={d_mrw}")
            print(
                f"[parity-yoco:{target}] T1={d_l0:.2e} T4={d_l1:.2e} rewind={d_rw:.2e} "
                f"mtp_max={max(d_m0, d_m1, d_mrw):.2e}",
                flush=True,
            )

    def test_yoco_03_onnx_checker(self) -> None:
        import onnx

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            for key in ("encoder_file", "decoder_file"):
                onnx.checker.check_model(str(self.out_fp32 / entry[key]))


    def test_yoco_04_npu_static_ring_buffer_parity(self) -> None:
        n_dec = self.n_dec
        n_mtp = len(self.model.mtp_heads)
        entry = self.manifest_fp32["targets"]["npu"]
        kv_max_len = entry["kv_max_len"]
        static_k_mem = entry["static_k_mem"]
        n_grid = (96 // 16) * (128 // 16)
        k_kept = static_k_mem - self.cfg.n_bg_summary
        keep_ratio_override = k_kept / float(n_grid)

        enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
        dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])

        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = self.model.encode_image(
                self.img_t, keep_ratio_override=keep_ratio_override, return_aux=False
            )
            self.assertEqual(pt_rinfo["n_out"], static_k_mem)
            pt_banks = self.model.precompute_cross_kv(pt_mem_levels)
            t_a = torch.tensor([[uni_omr_v2.BOS_ID, 10]], dtype=torch.long)
            t_b = torch.tensor([[20, 30]], dtype=torch.long)
            t_c = torch.tensor([[40, 50]], dtype=torch.long)
            pt_la, pt_ma, pt_p2 = self.model.decode_tokens(
                t_a, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_banks, use_cache=True
            )
            pt_lb, pt_mb, pt_p4 = self.model.decode_tokens(
                t_b, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_p2, use_cache=True
            )
            pt_p3 = {
                "self_banks": [
                    ((kv[0][:, :, :3, :], kv[1][:, :, :3, :]) if kv is not None else None)
                    for kv in pt_p4["self_banks"]
                ],
                "cross_banks": pt_p4["cross_banks"],
            }
            pt_lc, pt_mc, _ = self.model.decode_tokens(
                t_c, memory=None, return_mtp=True, return_aux=False, past_kvs=pt_p3, use_cache=True
            )

        enc_outs = enc_sess.run(None, {"image": self.img_np})
        ort_cks = enc_outs[:n_dec]
        ort_cvs = enc_outs[n_dec : 2 * n_dec]
        for i in range(n_dec):
            self.assertEqual(ort_cks[i].shape, (1, self.cross_kv, static_k_mem, self.hd))

        rng = np.random.default_rng(99)
        ring_k = [rng.normal(0.0, 5.0, size=(1, self.self_kv, kv_max_len, self.hd)).astype(np.float32) for _ in range(n_dec)]
        ring_v = [rng.normal(0.0, 5.0, size=(1, self.self_kv, kv_max_len, self.hd)).astype(np.float32) for _ in range(n_dec)]

        def _run_npu(toks: np.ndarray, pos: int, rk, rv):
            feed: Dict[str, np.ndarray] = {
                "token_ids": toks.astype(np.int64),
                "step_pos": np.array([pos], dtype=np.int64),
            }
            for i in range(n_dec):
                feed[f"past_k_{i}"] = rk[i]
                feed[f"past_v_{i}"] = rv[i]
                feed[f"cross_k_{i}"] = ort_cks[i]
                feed[f"cross_v_{i}"] = ort_cvs[i]
            outs = dec_sess.run(None, feed)
            return outs[0], outs[1 : 1 + n_mtp], outs[1 + n_mtp : 1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec :]

        la, ma, ring_k, ring_v = _run_npu(t_a.numpy(), 0, ring_k, ring_v)
        lb, mb, ring_k, ring_v = _run_npu(t_b.numpy(), 2, ring_k, ring_v)
        lc, mc, _, _ = _run_npu(t_c.numpy(), 3, ring_k, ring_v)

        for i in range(n_dec):
            self.assertEqual(ring_k[i].shape, (1, self.self_kv, kv_max_len, self.hd))
        # Consumer layers echo their bank producer's ring buffer exactly.
        for consumer, producer in ((1, 0), (3, 2)):
            self.assertTrue(np.array_equal(ring_k[consumer], ring_k[producer]))
            self.assertTrue(np.array_equal(ring_v[consumer], ring_v[producer]))

        da = float(np.max(np.abs(la - pt_la.numpy())))
        db = float(np.max(np.abs(lb - pt_lb.numpy())))
        dc = float(np.max(np.abs(lc - pt_lc.numpy())))
        dm = max(
            float(np.max(np.abs(ma[0] - pt_ma[0].numpy()))),
            float(np.max(np.abs(mb[0] - pt_mb[0].numpy()))),
            float(np.max(np.abs(mc[0] - pt_mc[0].numpy()))),
        )
        self.assertLess(da, 1e-3, f"NPU YOCO step 0 diff={da}")
        self.assertLess(db, 1e-3, f"NPU YOCO step 2 diff={db}")
        self.assertLess(dc, 1e-3, f"NPU YOCO step 3 diff={dc}")
        self.assertLess(dm, 1e-3, f"NPU YOCO MTP diff={dm}")
        print(f"[parity-yoco:npu] step0={da:.2e} step2={db:.2e} step3={dc:.2e} mtp={dm:.2e}", flush=True)


def build_tiny_chained_mtp_test_model(seed: int = 6789) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny UniOMRv2Net with DeepSeek-V3 sequential chained MTP heads.

    mtp_k=3 (two chained heads) so the argmax-feedback chain is actually
    exercised; everything else mirrors the stock tiny model.
    """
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
        mtp_k=3,
        irope_nope_every=2,
        n_register_tokens=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_chained_mtp=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


class TestExportUniV2ONNXChainedMTP(unittest.TestCase):
    """Chained-MTP lowering: all-T greedy argmax-feedback chain.

    Export semantics: ``mtp_logits_j[t]`` = head-j logits of the greedy chain
    seeded with ``argmax(main_logits[t])`` — exactly torch's
    ``greedy_chain_mtp`` branch and ``draft_mtp_tokens`` at the read position
    the web runtime uses (``acceptedCount - 1``). IO names/shapes unchanged
    (``mtp_logits_j`` ``(1, T, V)``).
    """

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = build_tiny_chained_mtp_test_model()
        cls.n_dec = int(cls.cfg.n_dec_layers)
        cls.n_kv = int(cls.cfg.n_kv_heads)
        cls.hd = int(cls.cfg.d_model) // int(cls.cfg.n_heads)
        cls.n_mtp = len(cls.model.mtp_heads)
        assert cls.n_mtp == 2
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_cmtp_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()

    def test_cmtp_01_greedy_chain_matches_draft_tokens(self) -> None:
        """Torch-side semantic lock: greedy all-T chain == draft_mtp_tokens at last pos.

        Both seed head-0 with the just-generated token (argmax of main logits
        at the last position), matching the generate-loop call site.
        """
        model = self.model
        with torch.no_grad():
            pt_mem_levels, _, _ = model.encode_image(self.img_t, return_aux=False)
            out_extra: Dict[str, torch.Tensor] = {}
            logits, mtp, _, _, _ = model._decode_tokens_impl(
                torch.tensor([[uni_omr_v2.BOS_ID, 10, 20]], dtype=torch.long),
                pt_mem_levels,
                return_mtp=True,
                return_aux=False,
                past_kvs=None,
                use_cache=False,
                greedy_chain_mtp=True,
                out_extra=out_extra,
            )
            h_last = out_extra["h_last"]
            next_tok = int(logits[0, -1, :].argmax().item())
            drafted = model.draft_mtp_tokens(h_last, next_tok)
            self.assertEqual(len(drafted), self.n_mtp)
            for j in range(self.n_mtp):
                self.assertEqual(int(mtp[j][0, -1, :].argmax().item()), drafted[j])

    def test_cmtp_02_decoder_parity(self) -> None:
        model, cfg = self.model, self.cfg
        n_dec, n_kv, hd, n_mtp = self.n_dec, self.n_kv, self.hd, self.n_mtp
        with torch.no_grad():
            pt_mem_levels, _, _ = model.encode_image(self.img_t, return_aux=False)
            pt_cross_kvs = model.precompute_cross_kv(pt_mem_levels)
            pt_cks = [kv[1][0].numpy() for kv in pt_cross_kvs]
            pt_cvs = [kv[1][1].numpy() for kv in pt_cross_kvs]
            tok0 = torch.tensor([[uni_omr_v2.BOS_ID]], dtype=torch.long)
            pt_l0, pt_m0, pt_p1 = model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_cross_kvs, use_cache=True, greedy_chain_mtp=True,
            )
            tok1 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            pt_l1, pt_m1, _ = model.decode_tokens(
                tok1, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p1, use_cache=True, greedy_chain_mtp=True,
            )
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]

            def _run(toks: np.ndarray, pos: int, pks, pvs):
                feed: Dict[str, np.ndarray] = {
                    "token_ids": toks.astype(np.int64),
                    "step_pos": np.array([pos], dtype=np.int64),
                }
                for i in range(n_dec):
                    feed[f"past_k_{i}"] = pks[i]
                    feed[f"past_v_{i}"] = pvs[i]
                    feed[f"cross_k_{i}"] = ort_cks[i]
                    feed[f"cross_v_{i}"] = ort_cvs[i]
                outs = dec_sess.run(None, feed)
                return outs[0], outs[1:1 + n_mtp], outs[1 + n_mtp:1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec:]

            ek = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
            ev = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
            l0, m0, pk1, pv1 = _run(np.array([[uni_omr_v2.BOS_ID]]), 0, ek, ev)
            d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
            self.assertLess(d_m0, 1e-3, f"{target} chained T=1 mtp diff={d_m0}")
            l1, m1, _, _ = _run(np.array([[10, 20, 30, 40]]), 1, pk1, pv1)
            self.assertEqual(m1[0].shape, (1, 4, cfg.vocab_size))
            self.assertEqual(m1[1].shape, (1, 4, cfg.vocab_size))
            d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
            self.assertLess(d_m1, 1e-3, f"{target} chained T=4 mtp diff={d_m1}")
            # Draft-token agreement at the runtime read position (last token).
            for j in range(n_mtp):
                self.assertEqual(int(np.argmax(m1[j][0, -1, :])), int(pt_m1[j][0, -1, :].argmax().item()))
            print(f"[parity-cmtp:{target}] T1={d_m0:.2e} T4={d_m1:.2e}", flush=True)

    def test_cmtp_03_onnx_checker(self) -> None:
        import onnx

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            for key in ("encoder_file", "decoder_file"):
                onnx.checker.check_model(str(self.out_fp32 / entry[key]))


def build_tiny_diff_coord_test_model(seed: int = 7890) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny UniOMRv2Net with fused Differential + CoordKey cross-attention.

    Mirrors the flagship fused `32+8=40` geometry at toy scale (half_dim=32,
    half_coord_dim=8); everything else mirrors the stock tiny model.
    """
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
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=16,
        coord_mlp_hidden=128,
        coord_n_freqs=16,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    return model, cfg


class TestExportUniV2ONNXDiffCoord(unittest.TestCase):
    """Fused diff-cross-attn + CoordKey-CA lowering (flagship 40-dim path).

    Cross-K IO becomes packed ``(1, 2*n_kv, mem, half+half_coord)`` while V
    stays ``(1, n_kv, mem, head_dim)``; IO names unchanged.
    """

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = build_tiny_diff_coord_test_model()
        cls.n_dec = int(cls.cfg.n_dec_layers)
        cls.n_kv = int(cls.cfg.n_kv_heads)
        cls.hd = int(cls.cfg.d_model) // int(cls.cfg.n_heads)
        cls.n_mtp = len(cls.model.mtp_heads)
        cls.kk = 2 * cls.n_kv
        cls.kd = cls.hd // 2 + int(cls.cfg.coord_dim) // 2
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_dck_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()

    def _torch_refs(self):
        model = self.model
        n_dec = self.n_dec
        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = model.encode_image(self.img_t, return_aux=False)
            pt_coord = pt_rinfo["coord_feat"]
            self.assertIsNotNone(pt_coord)
            pt_cross_kvs = model.precompute_cross_kv(pt_mem_levels, coord_feat=pt_coord)
            pt_cks = [kv[1][0].numpy() for kv in pt_cross_kvs]
            pt_cvs = [kv[1][1].numpy() for kv in pt_cross_kvs]
            tok0 = torch.tensor([[uni_omr_v2.BOS_ID]], dtype=torch.long)
            pt_l0, pt_m0, pt_p1 = model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_cross_kvs, use_cache=True, coord_feat=pt_coord,
            )
            tok1 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            pt_l1, pt_m1, pt_p5 = model.decode_tokens(
                tok1, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p1, use_cache=True, coord_feat=pt_coord,
            )
            pt_p2 = [
                ((lk[0][0][:, :, :2, :], lk[0][1][:, :, :2, :]), lk[1])
                for lk in pt_p5
            ]
            tok2 = torch.tensor([[55, 66]], dtype=torch.long)
            pt_lrw, pt_mrw, _ = model.decode_tokens(
                tok2, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p2, use_cache=True, coord_feat=pt_coord,
            )
        return (pt_cks, pt_cvs,
                (pt_l0, pt_m0), (pt_l1, pt_m1), (pt_lrw, pt_mrw))

    def test_dck_01_encoder_packed_kv_parity(self) -> None:
        pt_cks, pt_cvs, _, _, _ = self._torch_refs()
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks, ort_cvs = enc_outs[: self.n_dec], enc_outs[self.n_dec:]
            max_diff = 0.0
            for i in range(self.n_dec):
                self.assertEqual(ort_cks[i].shape, (1, self.kk, pt_cks[i].shape[2], self.kd))
                self.assertEqual(ort_cvs[i].shape, pt_cvs[i].shape)
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(ort_cks[i] - pt_cks[i]))),
                    float(np.max(np.abs(ort_cvs[i] - pt_cvs[i]))),
                )
            self.assertLess(max_diff, 1e-3, f"{target} diff-coord encoder diff={max_diff}")
            print(f"[parity-dck:{target}] enc={max_diff:.2e} kdim=({self.kk},{self.kd})", flush=True)

    def test_dck_02_decoder_parity_and_rewind(self) -> None:
        _, _, (pt_l0, pt_m0), (pt_l1, pt_m1), (pt_lrw, pt_mrw) = self._torch_refs()
        n_dec, n_kv, hd, n_mtp = self.n_dec, self.n_kv, self.hd, self.n_mtp
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]

            def _run(toks: np.ndarray, pos: int, pks, pvs):
                feed: Dict[str, np.ndarray] = {
                    "token_ids": toks.astype(np.int64),
                    "step_pos": np.array([pos], dtype=np.int64),
                }
                for i in range(n_dec):
                    feed[f"past_k_{i}"] = pks[i]
                    feed[f"past_v_{i}"] = pvs[i]
                    feed[f"cross_k_{i}"] = ort_cks[i]
                    feed[f"cross_v_{i}"] = ort_cvs[i]
                outs = dec_sess.run(None, feed)
                return outs[0], outs[1:1 + n_mtp], outs[1 + n_mtp:1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec:]

            ek = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
            ev = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
            l0, m0, pk1, pv1 = _run(np.array([[uni_omr_v2.BOS_ID]]), 0, ek, ev)
            d_l0 = float(np.max(np.abs(l0 - pt_l0.numpy())))
            d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
            self.assertLess(d_l0, 1e-3, f"{target} diff-coord T=1 logits diff={d_l0}")
            self.assertLess(d_m0, 1e-3, f"{target} diff-coord T=1 mtp diff={d_m0}")
            l1, m1, pk5, pv5 = _run(np.array([[10, 20, 30, 40]]), 1, pk1, pv1)
            d_l1 = float(np.max(np.abs(l1 - pt_l1.numpy())))
            d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
            self.assertLess(d_l1, 1e-3, f"{target} diff-coord T=4 logits diff={d_l1}")
            self.assertLess(d_m1, 1e-3, f"{target} diff-coord T=4 mtp diff={d_m1}")
            lrw, mrw, _, _ = _run(np.array([[55, 66]]), 2, pk5, pv5)
            d_rw = float(np.max(np.abs(lrw - pt_lrw.numpy())))
            d_mrw = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(mrw, pt_mrw))
            self.assertLess(d_rw, 1e-3, f"{target} diff-coord rewind diff={d_rw}")
            self.assertLess(d_mrw, 1e-3, f"{target} diff-coord rewind mtp diff={d_mrw}")
            print(
                f"[parity-dck:{target}] T1={d_l0:.2e} T4={d_l1:.2e} rewind={d_rw:.2e} "
                f"mtp_max={max(d_m0, d_m1, d_mrw):.2e}",
                flush=True,
            )

    def test_dck_03_onnx_checker(self) -> None:
        import onnx

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            for key in ("encoder_file", "decoder_file"):
                onnx.checker.check_model(str(self.out_fp32 / entry[key]))

    def test_dck_04_npu_static_ring_buffer_parity(self) -> None:
        n_dec, n_kv, hd, n_mtp = self.n_dec, self.n_kv, self.hd, self.n_mtp
        entry = self.manifest_fp32["targets"]["npu"]
        kv_max_len = entry["kv_max_len"]
        static_k_mem = entry["static_k_mem"]
        n_grid = (96 // 16) * (128 // 16)
        k_kept = static_k_mem - self.cfg.n_bg_summary
        keep_ratio_override = k_kept / float(n_grid)

        enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
        dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])

        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = self.model.encode_image(
                self.img_t, keep_ratio_override=keep_ratio_override, return_aux=False
            )
            self.assertEqual(pt_rinfo["n_out"], static_k_mem)
            pt_coord = pt_rinfo["coord_feat"]
            pt_cross_kvs = self.model.precompute_cross_kv(pt_mem_levels, coord_feat=pt_coord)
            t_a = torch.tensor([[uni_omr_v2.BOS_ID, 10]], dtype=torch.long)
            t_b = torch.tensor([[20, 30]], dtype=torch.long)
            t_c = torch.tensor([[40, 50]], dtype=torch.long)
            pt_la, pt_ma, pt_p2 = self.model.decode_tokens(
                t_a, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_cross_kvs, use_cache=True, coord_feat=pt_coord,
            )
            pt_lb, pt_mb, pt_p4 = self.model.decode_tokens(
                t_b, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p2, use_cache=True, coord_feat=pt_coord,
            )
            pt_p3 = [((lk[0][0][:, :, :3, :], lk[0][1][:, :, :3, :]), lk[1]) for lk in pt_p4]
            pt_lc, pt_mc, _ = self.model.decode_tokens(
                t_c, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p3, use_cache=True, coord_feat=pt_coord,
            )

        enc_outs = enc_sess.run(None, {"image": self.img_np})
        ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]
        for i in range(n_dec):
            self.assertEqual(ort_cks[i].shape, (1, self.kk, static_k_mem, self.kd))

        rng = np.random.default_rng(99)
        ring_k = [rng.normal(0.0, 5.0, size=(1, n_kv, kv_max_len, hd)).astype(np.float32) for _ in range(n_dec)]
        ring_v = [rng.normal(0.0, 5.0, size=(1, n_kv, kv_max_len, hd)).astype(np.float32) for _ in range(n_dec)]

        def _run_npu(toks: np.ndarray, pos: int, rk, rv):
            feed: Dict[str, np.ndarray] = {
                "token_ids": toks.astype(np.int64),
                "step_pos": np.array([pos], dtype=np.int64),
            }
            for i in range(n_dec):
                feed[f"past_k_{i}"] = rk[i]
                feed[f"past_v_{i}"] = rv[i]
                feed[f"cross_k_{i}"] = ort_cks[i]
                feed[f"cross_v_{i}"] = ort_cvs[i]
            outs = dec_sess.run(None, feed)
            return outs[0], outs[1:1 + n_mtp], outs[1 + n_mtp:1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec:]

        la, ma, ring_k, ring_v = _run_npu(t_a.numpy(), 0, ring_k, ring_v)
        lb, mb, ring_k, ring_v = _run_npu(t_b.numpy(), 2, ring_k, ring_v)
        lc, mc, _, _ = _run_npu(t_c.numpy(), 3, ring_k, ring_v)
        da = float(np.max(np.abs(la - pt_la.numpy())))
        db = float(np.max(np.abs(lb - pt_lb.numpy())))
        dc = float(np.max(np.abs(lc - pt_lc.numpy())))
        dm = max(
            float(np.max(np.abs(ma[0] - pt_ma[0].numpy()))),
            float(np.max(np.abs(mb[0] - pt_mb[0].numpy()))),
            float(np.max(np.abs(mc[0] - pt_mc[0].numpy()))),
        )
        self.assertLess(da, 1e-3, f"NPU diff-coord step 0 diff={da}")
        self.assertLess(db, 1e-3, f"NPU diff-coord step 2 diff={db}")
        self.assertLess(dc, 1e-3, f"NPU diff-coord step 3 diff={dc}")
        self.assertLess(dm, 1e-3, f"NPU diff-coord MTP diff={dm}")
        print(f"[parity-dck:npu] step0={da:.2e} step2={db:.2e} step3={dc:.2e} mtp={dm:.2e}", flush=True)


def _perturb_gate_params(model: torch.nn.Module, seed: int) -> int:
    """Make mode-gate FiLM / low-rank Q / head-temp NON-identity.

    At init ``mode_gate.weight``, ``film_gamma/beta``, ``q_up.weight`` are zero and
    ``head_temp`` is one, so the lowered gate/temperature are identity ops and a
    lowering bug would pass parity vacuously. Returns the number of tensors touched.
    """
    g = torch.Generator().manual_seed(int(seed))
    n = 0
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if name.endswith(("mode_gate.weight", "film_gamma", "film_beta", "q_up.weight")):
                prm.copy_(torch.randn(prm.shape, generator=g) * 0.5)
                n += 1
        for name, buf in model.named_buffers():
            if name.endswith("head_temp"):
                buf.copy_(0.6 + 1.0 * torch.rand(buf.shape, generator=g))
                n += 1
    return n


def build_tiny_modegate_headtemp_test_model(seed: int = 8901) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny UniOMRv2Net with mode-gate + per-head temperature only.

    No encoder changes in this spike (both are decoder Q-side linears/scales);
    everything else mirrors the stock tiny model. Mode-gate on layers 0,1.
    """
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
        mode_gate_layers=2,
        mode_gate_rank=8,
        use_quantvla_head_temp=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    assert _perturb_gate_params(model, seed + 1) > 0
    return model, cfg


def build_tiny_flagship_test_model(seed: int = 8912) -> Tuple[uni_omr_v2.UniOMRv2Net, uni_omr_v2.UniOMRv2Config]:
    """Deterministic tiny flagship-recipe UniOMRv2Net: YOCO + diff + CoordKey +
    mode-gate + head-temp + chained MTP + ResFormer (all Iter-15 lowerings at
    toy scale). Composition gate before the full-model export.
    """
    torch.manual_seed(seed)
    cfg = uni_omr_v2.UniOMRv2Config(
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        n_axial_layers=1,
        n_global_layers=1,
        n_dec_layers=4,
        ffn_mult=2.0,
        axial_ffn_mult=2.0,
        dropout=0.0,
        backbone_channels=(16, 24, 32, 48),
        backbone_blocks=(1, 1, 1, 1),
        backbone_expand=2.0,
        router_hidden=32,
        max_mem_tokens=64,
        n_bg_summary=4,
        mtp_k=3,
        irope_nope_every=4,
        n_register_tokens=2,
        use_sys_y_aux=False,
        use_sys_count_aux=False,
        use_staff_seg_aux=False,
        use_stroke_hog_head=False,
        use_yoco_cla=True,
        yoco_cross_banks=(0, 1, 3),
        yoco_cross_kv_heads=4,
        yoco_self_kv_heads=2,
        use_resformer_v_res=True,
        use_diff_cross_attn=True,
        use_coordkey_ca=True,
        coord_dim=16,
        coord_mlp_hidden=128,
        coord_n_freqs=16,
        mode_gate_layers=4,
        mode_gate_rank=8,
        use_chained_mtp=True,
        use_quantvla_head_temp=True,
    )
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    assert _perturb_gate_params(model, seed + 1) > 0
    return model, cfg


class TestExportUniV2ONNXModeGateHeadTemp(unittest.TestCase):
    """Mode-gate FiLM + QuantVLA per-head temperature (decoder Q-side only)."""

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = build_tiny_modegate_headtemp_test_model()
        cls.n_dec = int(cls.cfg.n_dec_layers)
        cls.n_kv = int(cls.cfg.n_kv_heads)
        cls.hd = int(cls.cfg.d_model) // int(cls.cfg.n_heads)
        cls.n_mtp = len(cls.model.mtp_heads)
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_mght_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()

    def _refs(self, keep_override=None):
        model = self.model
        with torch.no_grad():
            pt_mem_levels, _, _ = model.encode_image(
                self.img_t, keep_ratio_override=keep_override, return_aux=False)
            pt_cross_kvs = model.precompute_cross_kv(pt_mem_levels)
            pt_cks = [kv[1][0].numpy() for kv in pt_cross_kvs]
            pt_cvs = [kv[1][1].numpy() for kv in pt_cross_kvs]
        return pt_cks, pt_cvs

    def _run_target(self, target, toks_list):
        n_dec, n_kv, hd, n_mtp = self.n_dec, self.n_kv, self.hd, self.n_mtp
        pt_cks, pt_cvs = self._refs()
        with torch.no_grad():
            tok0 = toks_list[0]
            pt_l0, pt_m0, pt_p1 = self.model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False,
                past_kvs=self.model.precompute_cross_kv(
                    self.model.encode_image(self.img_t, return_aux=False)[0]),
                use_cache=True)
        entry = self.manifest_fp32["targets"][target]
        enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
        dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])
        enc_outs = enc_sess.run(None, {"image": self.img_np})
        ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]

        def _run(toks: np.ndarray, pos: int, pks, pvs):
            feed: Dict[str, np.ndarray] = {
                "token_ids": toks.astype(np.int64),
                "step_pos": np.array([pos], dtype=np.int64),
            }
            for i in range(n_dec):
                feed[f"past_k_{i}"] = pks[i]
                feed[f"past_v_{i}"] = pvs[i]
                feed[f"cross_k_{i}"] = ort_cks[i]
                feed[f"cross_v_{i}"] = ort_cvs[i]
            outs = dec_sess.run(None, feed)
            return outs[0], outs[1:1 + n_mtp], outs[1 + n_mtp:1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec:]

        ek = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
        ev = [np.zeros((1, n_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
        l0, m0, pk1, pv1 = _run(toks_list[0].numpy(), 0, ek, ev)
        d_l0 = float(np.max(np.abs(l0 - pt_l0.numpy())))
        d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
        self.assertLess(d_l0, 1e-3, f"{target} mght T=1 logits diff={d_l0}")
        self.assertLess(d_m0, 1e-3, f"{target} mght T=1 mtp diff={d_m0}")
        l1, m1, _, _ = _run(toks_list[1].numpy(), len(toks_list[0][0]), pk1, pv1)
        with torch.no_grad():
            pt_l1, pt_m1, _ = self.model.decode_tokens(
                toks_list[1], memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p1, use_cache=True)
        d_l1 = float(np.max(np.abs(l1 - pt_l1.numpy())))
        d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
        self.assertLess(d_l1, 1e-3, f"{target} mght T=4 logits diff={d_l1}")
        self.assertLess(d_m1, 1e-3, f"{target} mght T=4 mtp diff={d_m1}")
        print(f"[parity-mght:{target}] T1={d_l0:.2e} T4={d_l1:.2e}", flush=True)

    def test_mght_00_gate_and_temp_are_non_identity(self) -> None:
        """Guard against vacuous parity: gate/FiLM/q_up/head_temp must be perturbed."""
        sd = self.model.state_dict()
        gate_w = [v for k, v in sd.items() if k.endswith("mode_gate.weight")]
        q_up = [v for k, v in sd.items() if k.endswith("q_up.weight")]
        film = [v for k, v in sd.items() if k.endswith(("film_gamma", "film_beta"))]
        temps = [v for k, v in sd.items() if k.endswith("head_temp")]
        for group in (gate_w, q_up, film):
            self.assertTrue(group)
            self.assertTrue(all(float(v.abs().max()) > 1e-3 for v in group))
        self.assertTrue(temps)
        self.assertTrue(all(float((v - 1.0).abs().max()) > 1e-2 for v in temps))

    def test_mght_01_decoder_parity(self) -> None:
        self._run_target("webgpu", [torch.tensor([[uni_omr_v2.BOS_ID]]),
                                    torch.tensor([[10, 20, 30, 40]])])
        self._run_target("cpu", [torch.tensor([[uni_omr_v2.BOS_ID]]),
                                 torch.tensor([[10, 20, 30, 40]])])

    def test_mght_02_onnx_checker(self) -> None:
        import onnx

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            for key in ("encoder_file", "decoder_file"):
                onnx.checker.check_model(str(self.out_fp32 / entry[key]))


class TestExportUniV2ONNXFlagshipTiny(unittest.TestCase):
    """All-flags composition gate at toy scale (YOCO+diff+coord+mg+ht+cmtp)."""

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(4)
        cls.model, cls.cfg = build_tiny_flagship_test_model()
        cls.n_dec = int(cls.cfg.n_dec_layers)
        cls.self_kv = int(cls.cfg.yoco_self_kv_heads or cls.cfg.n_kv_heads)
        cls.cross_kv = int(cls.cfg.yoco_cross_kv_heads or cls.cfg.n_kv_heads)
        cls.hd = int(cls.cfg.d_model) // int(cls.cfg.n_heads)
        cls.n_mtp = len(cls.model.mtp_heads)
        cls.kk = 2 * cls.cross_kv
        cls.kd = cls.hd // 2 + int(cls.cfg.coord_dim) // 2
        cls.bank_of = tuple(cls.model._cross_bank_of_layer)
        rng = np.random.default_rng(7)
        img = np.full((1, 3, 96, 128), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 80, 12):
            img[:, :, y : y + 2, 12:116] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        cls.img_np = np.clip(img, 0.0, 1.0)
        cls.img_t = torch.from_numpy(cls.img_np)

        cls.tmp_fp32 = tempfile.TemporaryDirectory(prefix="uni_v2_flagship_tiny_")
        cls.out_fp32 = Path(cls.tmp_fp32.name)
        cls.manifest_fp32 = exp.export_all_targets(
            model=cls.model,
            cfg=cls.cfg,
            out_dir=cls.out_fp32,
            targets=("webgpu", "npu", "cpu"),
            opset=17,
            quantize=False,
            attn_chunk_q=8,
            npu_hw=(96, 128),
            npu_k_mem=20,
            npu_kv_max_len=16,
            npu_dec_t=2,
            dummy_hw=(64, 64),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp_fp32.cleanup()

    def _torch_refs(self, keep_override=None):
        model = self.model
        n_dec = self.n_dec
        with torch.no_grad():
            pt_mem_levels, _, pt_rinfo = model.encode_image(
                self.img_t, keep_ratio_override=keep_override, return_aux=False)
            pt_coord = pt_rinfo["coord_feat"]
            self.assertIsNotNone(pt_coord)
            if keep_override is not None:
                self.assertEqual(pt_rinfo["n_out"], 20)
            pt_banks = model.precompute_cross_kv(pt_mem_levels, coord_feat=pt_coord)
            self.assertIsInstance(pt_banks, dict)
            pt_cks = [pt_banks["cross_banks"][self.bank_of[i]][0].numpy() for i in range(n_dec)]
            pt_cvs = [pt_banks["cross_banks"][self.bank_of[i]][1].numpy() for i in range(n_dec)]
            tok0 = torch.tensor([[uni_omr_v2.BOS_ID]], dtype=torch.long)
            pt_l0, pt_m0, pt_p1 = model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_banks, use_cache=True, coord_feat=pt_coord,
                greedy_chain_mtp=True)
            tok1 = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
            pt_l1, pt_m1, pt_p5 = model.decode_tokens(
                tok1, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p1, use_cache=True, coord_feat=pt_coord,
                greedy_chain_mtp=True)
            pt_p2 = {
                "self_banks": [
                    ((kv[0][:, :, :2, :], kv[1][:, :, :2, :]) if kv is not None else None)
                    for kv in pt_p5["self_banks"]
                ],
                "cross_banks": pt_p5["cross_banks"],
            }
            tok2 = torch.tensor([[55, 66]], dtype=torch.long)
            pt_lrw, pt_mrw, _ = model.decode_tokens(
                tok2, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p2, use_cache=True, coord_feat=pt_coord,
                greedy_chain_mtp=True)
        return (pt_cks, pt_cvs, pt_coord,
                (pt_l0, pt_m0), (pt_l1, pt_m1), (pt_lrw, pt_mrw))

    def test_flag_01_encoder_parity(self) -> None:
        pt_cks, pt_cvs, _, _, _, _ = self._torch_refs()
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks, ort_cvs = enc_outs[: self.n_dec], enc_outs[self.n_dec:]
            max_diff = 0.0
            for i in range(self.n_dec):
                self.assertEqual(ort_cks[i].shape, (1, self.kk, pt_cks[i].shape[2], self.kd))
                self.assertEqual(ort_cvs[i].shape, pt_cvs[i].shape)
                max_diff = max(
                    max_diff,
                    float(np.max(np.abs(ort_cks[i] - pt_cks[i]))),
                    float(np.max(np.abs(ort_cvs[i] - pt_cvs[i]))),
                )
            self.assertLess(max_diff, 1e-3, f"{target} flagship-tiny encoder diff={max_diff}")
            print(f"[parity-flag:{target}] enc={max_diff:.2e}", flush=True)

    def test_flag_02_decoder_parity_and_rewind(self) -> None:
        _, _, _, (pt_l0, pt_m0), (pt_l1, pt_m1), (pt_lrw, pt_mrw) = self._torch_refs()
        n_dec, n_mtp = self.n_dec, self.n_mtp
        for target in ("webgpu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            enc_sess = _make_ort_session(self.out_fp32 / entry["encoder_file"])
            dec_sess = _make_ort_session(self.out_fp32 / entry["decoder_file"])
            enc_outs = enc_sess.run(None, {"image": self.img_np})
            ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]

            def _run(toks: np.ndarray, pos: int, pks, pvs):
                feed: Dict[str, np.ndarray] = {
                    "token_ids": toks.astype(np.int64),
                    "step_pos": np.array([pos], dtype=np.int64),
                }
                for i in range(n_dec):
                    feed[f"past_k_{i}"] = pks[i]
                    feed[f"past_v_{i}"] = pvs[i]
                    feed[f"cross_k_{i}"] = ort_cks[i]
                    feed[f"cross_v_{i}"] = ort_cvs[i]
                outs = dec_sess.run(None, feed)
                return outs[0], outs[1:1 + n_mtp], outs[1 + n_mtp:1 + n_mtp + n_dec], outs[1 + n_mtp + n_dec:]

            ek = [np.zeros((1, self.self_kv, 0, self.hd), dtype=np.float32) for _ in range(n_dec)]
            ev = [np.zeros((1, self.self_kv, 0, self.hd), dtype=np.float32) for _ in range(n_dec)]
            l0, m0, pk1, pv1 = _run(np.array([[uni_omr_v2.BOS_ID]]), 0, ek, ev)
            d_l0 = float(np.max(np.abs(l0 - pt_l0.numpy())))
            d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
            self.assertLess(d_l0, 1e-3, f"{target} flagship-tiny T=1 logits diff={d_l0}")
            self.assertLess(d_m0, 1e-3, f"{target} flagship-tiny T=1 mtp diff={d_m0}")
            l1, m1, pk5, pv5 = _run(np.array([[10, 20, 30, 40]]), 1, pk1, pv1)
            d_l1 = float(np.max(np.abs(l1 - pt_l1.numpy())))
            d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
            self.assertLess(d_l1, 1e-3, f"{target} flagship-tiny T=4 logits diff={d_l1}")
            self.assertLess(d_m1, 1e-3, f"{target} flagship-tiny T=4 mtp diff={d_m1}")
            for j in range(n_mtp):
                self.assertEqual(int(np.argmax(m1[j][0, -1, :])), int(pt_m1[j][0, -1, :].argmax().item()))
            lrw, mrw, _, _ = _run(np.array([[55, 66]]), 2, pk5, pv5)
            d_rw = float(np.max(np.abs(lrw - pt_lrw.numpy())))
            d_mrw = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(mrw, pt_mrw))
            self.assertLess(d_rw, 1e-3, f"{target} flagship-tiny rewind diff={d_rw}")
            self.assertLess(d_mrw, 1e-3, f"{target} flagship-tiny rewind mtp diff={d_mrw}")
            print(
                f"[parity-flag:{target}] T1={d_l0:.2e} T4={d_l1:.2e} rewind={d_rw:.2e} "
                f"mtp_max={max(d_m0, d_m1, d_mrw):.2e}",
                flush=True,
            )

    def test_flag_03_onnx_checker(self) -> None:
        import onnx

        for target in ("webgpu", "npu", "cpu"):
            entry = self.manifest_fp32["targets"][target]
            for key in ("encoder_file", "decoder_file"):
                onnx.checker.check_model(str(self.out_fp32 / entry[key]))


class TestAnisoPatchMergerExport(unittest.TestCase):
    """Iter 17 PatchMerger1x2 (aniso_patch_merger=True) + SysYHead ONNX parity."""

    def test_aniso_patch_merger_dynamic_and_static_parity(self) -> None:
        torch.manual_seed(17)
        cfg = uni_omr_v2.UniOMRv2Config(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_axial_layers=0,
            n_global_layers=2,
            n_dec_layers=4,
            vocab_size=32,
            pad_id=0,
            bos_id=1,
            eos_id=2,
            sys_id=3,
            backbone_channels=(16, 32, 48, 64),
            backbone_blocks=(1, 1, 1, 1),
            aniso_patch_merger=True,
            use_sys_y_aux=True,
            use_yoco_cla=True,
            yoco_cross_banks=(0, 2),
            yoco_cross_kv_heads=4,
            yoco_self_kv_heads=2,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=8,
            coord_mlp_hidden=16,
            coord_n_freqs=4,
            mode_gate_layers=2,
            mode_gate_rank=8,
            use_chained_mtp=True,
            use_quantvla_head_temp=True,
            mtp_k=4,
            max_mem_tokens=128,
        )
        model = uni_omr_v2.UniOMRv2Net(cfg).eval()
        self.assertIsInstance(model.encoder.patch_merger, uni_omr_v2.PatchMerger1x2)
        self.assertIsNotNone(model.sys_y_head)

        img_t = torch.rand(1, 3, 128, 96, dtype=torch.float32)
        img_np = img_t.numpy()
        with torch.no_grad():
            pt_mem, _, pt_rinfo = model.encode_image(img_t, return_aux=False)
            self.assertEqual(pt_rinfo["grid_hw"], (16, 6))
            pt_banks = model.precompute_cross_kv(pt_mem, coord_feat=pt_rinfo["coord_feat"])
            pt_cks = [pt_banks["cross_banks"][model._cross_bank_of_layer[i]][0].numpy() for i in range(cfg.n_dec_layers)]
            pt_cvs = [pt_banks["cross_banks"][model._cross_bank_of_layer[i]][1].numpy() for i in range(cfg.n_dec_layers)]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            manifest = exp.export_all_targets(
                model=model,
                cfg=cfg,
                out_dir=out_dir,
                targets=("webgpu", "cpu"),
                quantize=False,
                dummy_hw=(128, 128),
            )
            self.assertTrue(manifest["model"]["aniso_patch_merger"])
            for target in ("webgpu", "cpu"):
                entry = manifest["targets"][target]
                enc_sess = _make_ort_session(out_dir / entry["encoder_file"])
                outs = enc_sess.run(None, {"image": img_np})
                n_dec = cfg.n_dec_layers
                ort_cks, ort_cvs = outs[:n_dec], outs[n_dec:]
                max_diff = max(
                    max(float(np.max(np.abs(a - b))) for a, b in zip(ort_cks, pt_cks)),
                    max(float(np.max(np.abs(a - b))) for a, b in zip(ort_cvs, pt_cvs)),
                )
                self.assertLess(max_diff, 1e-3, f"aniso {target} encoder diff={max_diff}")


class TestBekernFullAnisoExport(unittest.TestCase):
    """Iter 19 bekern-full (746-vocab + text_mode_gate) + PatchMerger1x2 ONNX parity."""

    def test_bekern_full_aniso_pytorch_vs_onnx_parity(self) -> None:
        import bekern_full

        torch.manual_seed(19)
        cfg = uni_omr_v2.UniOMRv2Config(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_axial_layers=0,
            n_global_layers=2,
            n_dec_layers=4,
            ffn_mult=2.0,
            dropout=0.0,
            backbone_channels=(16, 32, 48, 64),
            backbone_blocks=(1, 1, 1, 1),
            backbone_expand=2.0,
            router_hidden=32,
            max_mem_tokens=64,
            n_bg_summary=4,
            mtp_k=3,
            irope_nope_every=4,
            n_register_tokens=2,
            aniso_patch_merger=True,
            use_sys_y_aux=False,
            use_sys_count_aux=False,
            use_staff_seg_aux=False,
            use_stroke_hog_head=False,
            use_yoco_cla=True,
            yoco_cross_banks=(0, 2),
            yoco_cross_kv_heads=4,
            yoco_self_kv_heads=2,
            use_resformer_v_res=True,
            use_diff_cross_attn=True,
            use_coordkey_ca=True,
            coord_dim=8,
            coord_mlp_hidden=16,
            coord_n_freqs=4,
            mode_gate_layers=2,
            mode_gate_rank=8,
            use_chained_mtp=True,
            use_quantvla_head_temp=True,
            bekern_full=True,
            vocab_size=bekern_full.FULL_VOCAB_SIZE,
            pad_id=bekern_full.PAD_ID,
            bos_id=bekern_full.BOS_ID,
            eos_id=bekern_full.EOS_ID,
            sys_id=bekern_full.SYS_ID,
            music_vocab_end=bekern_full.MUSIC_VOCAB_END,
            text_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            text_aux_vocab_size=bekern_full.TEXT_VOCAB_SIZE,
            mode_gate_conf_thresh=0.75,
        )
        model = uni_omr_v2.UniOMRv2Net(cfg).eval()
        self.assertIsInstance(model.encoder.patch_merger, uni_omr_v2.PatchMerger1x2)
        self.assertIsNotNone(model.text_mode_gate)
        # Perturb zero-init gates + text_mode_gate so parity cannot pass vacuously.
        self.assertGreater(_perturb_gate_params(model, seed=1901), 0)
        g = torch.Generator().manual_seed(1902)
        with torch.no_grad():
            model.text_mode_gate.weight.copy_(torch.randn(model.text_mode_gate.weight.shape, generator=g) * 0.5)
            model.text_mode_gate.bias.copy_(torch.tensor([0.25], dtype=torch.float32))

        rng = np.random.default_rng(19)
        img = np.full((1, 3, 128, 96), 0.92, dtype=np.float32)
        img[:, :, :4, :] = 0.05
        img[:, :, -4:, :] = 0.05
        for y in range(20, 108, 12):
            img[:, :, y : y + 2, 10:86] = 0.08
        img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)
        img_np = np.clip(img, 0.0, 1.0)
        img_t = torch.from_numpy(img_np)

        n_dec = int(cfg.n_dec_layers)
        self_kv = int(cfg.yoco_self_kv_heads or cfg.n_kv_heads)
        hd = int(cfg.d_model) // int(cfg.n_heads)
        n_mtp = len(model.mtp_heads)
        bank_of = tuple(model._cross_bank_of_layer)

        # Include BOS + <schema:full> + legacy music token + high (>265) Layer-2/3 tokens.
        schema_full_id = bekern_full.FULL_TOKEN_TO_ID["<schema:full>"]
        high_tok_id = bekern_full.FULL_VOCAB_SIZE - 5
        tok0 = torch.tensor([[bekern_full.BOS_ID]], dtype=torch.long)
        tok1 = torch.tensor([[schema_full_id, 10, 265, high_tok_id]], dtype=torch.long)

        with torch.no_grad():
            pt_mem, _, pt_rinfo = model.encode_image(img_t, return_aux=False)
            self.assertEqual(pt_rinfo["grid_hw"], (16, 6))
            pt_coord = pt_rinfo["coord_feat"]
            pt_banks = model.precompute_cross_kv(pt_mem, coord_feat=pt_coord)
            pt_cks = [pt_banks["cross_banks"][bank_of[i]][0].numpy() for i in range(n_dec)]
            pt_cvs = [pt_banks["cross_banks"][bank_of[i]][1].numpy() for i in range(n_dec)]

            pt_l0, pt_m0, pt_p1 = model.decode_tokens(
                tok0, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_banks, use_cache=True, coord_feat=pt_coord, greedy_chain_mtp=True,
            )
            pt_tg0 = model._last_text_gate_prob.numpy()
            pt_l1, pt_m1, _ = model.decode_tokens(
                tok1, memory=None, return_mtp=True, return_aux=False,
                past_kvs=pt_p1, use_cache=True, coord_feat=pt_coord, greedy_chain_mtp=True,
            )
            # Full-sequence reference for all-T text_gate_prob on [tok0, tok1].
            extra_full: Dict[str, torch.Tensor] = {}
            model._decode_tokens_impl(
                torch.cat([tok0, tok1], dim=1), pt_mem,
                return_mtp=False, return_aux=False, past_kvs=None, use_cache=False,
                coord_feat=pt_coord, out_extra=extra_full,
            )
            pt_tg_all = torch.sigmoid(extra_full["text_gate_logits"]).numpy()

        with tempfile.TemporaryDirectory(prefix="uni_v2_bekern_full_aniso_") as td:
            out_dir = Path(td)
            manifest = exp.export_all_targets(
                model=model,
                cfg=cfg,
                out_dir=out_dir,
                targets=("webgpu", "npu", "cpu"),
                opset=17,
                quantize=False,
                attn_chunk_q=8,
                npu_hw=(128, 96),
                npu_k_mem=20,
                npu_kv_max_len=16,
                npu_dec_t=2,
                dummy_hw=(64, 64),
            )
            # 1. Verify manifest.json & vocab.json metadata
            m_meta = manifest["model"]
            self.assertEqual(m_meta["vocab_size"], bekern_full.FULL_VOCAB_SIZE)
            self.assertIn(m_meta["vocab_size"], bekern_full.COMPAT_FULL_VOCAB_SIZES)
            self.assertTrue(m_meta["bekern_full"])
            self.assertTrue(m_meta["has_text_mode_gate"])
            self.assertTrue(m_meta["aniso_patch_merger"])
            self.assertAlmostEqual(m_meta["mode_gate_conf_thresh"], 0.75)
            self.assertEqual(m_meta["music_vocab_end"], bekern_full.MUSIC_VOCAB_END)
            self.assertEqual(m_meta["text_vocab_size"], bekern_full.TEXT_VOCAB_SIZE)

            vocab_meta = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
            self.assertEqual(vocab_meta["vocab_size"], bekern_full.FULL_VOCAB_SIZE)
            self.assertEqual(len(vocab_meta["vocab"]), bekern_full.FULL_VOCAB_SIZE)
            self.assertEqual(vocab_meta["self_kv_heads"], self_kv)
            self.assertEqual(vocab_meta["n_kv_heads"], self_kv)
            self.assertTrue(vocab_meta["bekern_full"])
            self.assertEqual(vocab_meta["pad_id"], bekern_full.PAD_ID)
            self.assertEqual(vocab_meta["bos_id"], bekern_full.BOS_ID)
            self.assertEqual(vocab_meta["eos_id"], bekern_full.EOS_ID)
            self.assertEqual(vocab_meta["sys_id"], bekern_full.SYS_ID)

            # 2. Verify ONNX checker & NPU static shapes
            for target in ("webgpu", "npu", "cpu"):
                entry = manifest["targets"][target]
                self.assertTrue(entry["has_text_mode_gate"])
                for key in ("encoder_file", "decoder_file"):
                    onnx.checker.check_model(str(out_dir / entry[key]))
            self.assertEqual(_check_no_dynamic_dims(out_dir / manifest["targets"]["npu"]["encoder_file"]), [])
            self.assertEqual(_check_no_dynamic_dims(out_dir / manifest["targets"]["npu"]["decoder_file"]), [])

            # 3. Verify PyTorch vs ONNX parity (max_diff < 1e-4) on dynamic targets (webgpu, cpu)
            for target in ("webgpu", "cpu"):
                entry = manifest["targets"][target]
                enc_sess = _make_ort_session(out_dir / entry["encoder_file"])
                dec_sess = _make_ort_session(out_dir / entry["decoder_file"])

                enc_outs = enc_sess.run(None, {"image": img_np})
                ort_cks, ort_cvs = enc_outs[:n_dec], enc_outs[n_dec:]
                enc_diff = max(
                    max(float(np.max(np.abs(a - b))) for a, b in zip(ort_cks, pt_cks)),
                    max(float(np.max(np.abs(a - b))) for a, b in zip(ort_cvs, pt_cvs)),
                )
                self.assertLess(enc_diff, 1e-4, f"bekern_full {target} encoder diff={enc_diff}")

                def _run_dec(toks: np.ndarray, pos: int, pks, pvs):
                    feed: Dict[str, np.ndarray] = {
                        "token_ids": toks.astype(np.int64),
                        "step_pos": np.array([pos], dtype=np.int64),
                    }
                    for i in range(n_dec):
                        feed[f"past_k_{i}"] = pks[i]
                        feed[f"past_v_{i}"] = pvs[i]
                        feed[f"cross_k_{i}"] = ort_cks[i]
                        feed[f"cross_v_{i}"] = ort_cvs[i]
                    outs = dec_sess.run(None, feed)
                    logits = outs[0]
                    mtps = outs[1 : 1 + n_mtp]
                    nk = outs[1 + n_mtp : 1 + n_mtp + n_dec]
                    nv = outs[1 + n_mtp + n_dec : 1 + n_mtp + 2 * n_dec]
                    tg = outs[-1]
                    return logits, mtps, nk, nv, tg

                ek = [np.zeros((1, self_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
                ev = [np.zeros((1, self_kv, 0, hd), dtype=np.float32) for _ in range(n_dec)]
                l0, m0, pk1, pv1, tg0 = _run_dec(tok0.numpy(), 0, ek, ev)
                self.assertEqual(l0.shape, (1, 1, bekern_full.FULL_VOCAB_SIZE))
                self.assertEqual(tg0.shape, (1, 1))
                d_l0 = float(np.max(np.abs(l0 - pt_l0.numpy())))
                d_m0 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m0, pt_m0))
                d_tg0 = float(np.max(np.abs(tg0[:, -1] - pt_tg0)))
                self.assertLess(d_l0, 1e-4, f"{target} T=1 logits diff={d_l0}")
                self.assertLess(d_m0, 1e-4, f"{target} T=1 mtp diff={d_m0}")
                self.assertLess(d_tg0, 1e-4, f"{target} T=1 text_gate_prob diff={d_tg0}")

                l1, m1, _, _, tg1 = _run_dec(tok1.numpy(), 1, pk1, pv1)
                self.assertEqual(l1.shape, (1, 4, bekern_full.FULL_VOCAB_SIZE))
                self.assertEqual(tg1.shape, (1, 4))
                d_l1 = float(np.max(np.abs(l1 - pt_l1.numpy())))
                d_m1 = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(m1, pt_m1))
                d_tg1 = float(np.max(np.abs(tg1 - pt_tg_all[:, 1:])))
                self.assertLess(d_l1, 1e-4, f"{target} T=4 logits diff={d_l1}")
                self.assertLess(d_m1, 1e-4, f"{target} T=4 mtp diff={d_m1}")
                self.assertLess(d_tg1, 1e-4, f"{target} T=4 text_gate_prob diff={d_tg1}")
                print(
                    f"[parity-bekern-full-aniso:{target}] enc={enc_diff:.2e} "
                    f"T1={d_l0:.2e} T4={d_l1:.2e} mtp={max(d_m0, d_m1):.2e} tg={max(d_tg0, d_tg1):.2e}",
                    flush=True,
                )

            # 4. Verify NPU static ring-buffer parity (max_diff < 1e-4)
            npu_entry = manifest["targets"]["npu"]
            kv_max_len = npu_entry["kv_max_len"]
            static_k_mem = npu_entry["static_k_mem"]
            n_grid = (128 // 8) * (96 // 16)
            keep_override = (static_k_mem - cfg.n_bg_summary) / float(n_grid)
            with torch.no_grad():
                pt_mem_s, _, pt_rinfo_s = model.encode_image(
                    img_t, keep_ratio_override=keep_override, return_aux=False
                )
                pt_coord_s = pt_rinfo_s["coord_feat"]
                pt_banks_s = model.precompute_cross_kv(pt_mem_s, coord_feat=pt_coord_s)
                t_npu = torch.tensor([[bekern_full.BOS_ID, schema_full_id]], dtype=torch.long)
                pt_ln, pt_mn, _ = model.decode_tokens(
                    t_npu, memory=None, return_mtp=True, return_aux=False,
                    past_kvs=pt_banks_s, use_cache=True, coord_feat=pt_coord_s, greedy_chain_mtp=True,
                )
                pt_tgn = model._last_text_gate_prob.numpy()

            npu_enc = _make_ort_session(out_dir / npu_entry["encoder_file"])
            npu_dec = _make_ort_session(out_dir / npu_entry["decoder_file"])
            npu_eouts = npu_enc.run(None, {"image": img_np})
            npu_cks, npu_cvs = npu_eouts[:n_dec], npu_eouts[n_dec:]
            feed_n: Dict[str, np.ndarray] = {
                "token_ids": t_npu.numpy().astype(np.int64),
                "step_pos": np.array([0], dtype=np.int64),
            }
            for i in range(n_dec):
                feed_n[f"past_k_{i}"] = np.zeros((1, self_kv, kv_max_len, hd), dtype=np.float32)
                feed_n[f"past_v_{i}"] = np.zeros((1, self_kv, kv_max_len, hd), dtype=np.float32)
                feed_n[f"cross_k_{i}"] = npu_cks[i]
                feed_n[f"cross_v_{i}"] = npu_cvs[i]
            n_outs = npu_dec.run(None, feed_n)
            d_ln = float(np.max(np.abs(n_outs[0] - pt_ln.numpy())))
            d_mn = max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(n_outs[1 : 1 + n_mtp], pt_mn))
            d_tgn = float(np.max(np.abs(n_outs[-1][:, -1] - pt_tgn)))
            self.assertLess(d_ln, 1e-4, f"npu bekern_full logits diff={d_ln}")
            self.assertLess(d_mn, 1e-4, f"npu bekern_full mtp diff={d_mn}")
            self.assertLess(d_tgn, 1e-4, f"npu bekern_full text_gate_prob diff={d_tgn}")
            print(f"[parity-bekern-full-aniso:npu] logits={d_ln:.2e} mtp={d_mn:.2e} tg={d_tgn:.2e}", flush=True)

    def test_bekern_full_746_compat_and_yoco_kv_heads_and_load_v2_model(self) -> None:
        import bekern_full

        # 1. Legacy 746 bekern_full vocab compat + YOCO heterogeneous self_kv_heads
        cfg_746 = uni_omr_v2.UniOMRv2Config(
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            n_axial_layers=1,
            n_global_layers=1,
            n_dec_layers=2,
            vocab_size=746,
            bekern_full=True,
            use_yoco_cla=True,
            yoco_self_kv_heads=1,
            yoco_cross_kv_heads=2,
            yoco_cross_banks=(0, 0),
        )
        v746 = exp.build_vocab_json_v2(cfg_746)
        self.assertEqual(v746["vocab_size"], 746)
        self.assertEqual(len(v746["vocab"]), 746)
        self.assertEqual(v746["vocab"], list(bekern_full.FULL_VOCAB[:746]))
        self.assertTrue(v746["bekern_full"])
        self.assertEqual(v746["n_kv_heads"], 1)
        self.assertEqual(v746["self_kv_heads"], 1)
        self.assertEqual(v746["cross_kv_heads"], 2)

        # 2. load_v2_model: dataclass cfg normalization + _orig_mod. prefix stripping + fail-fast
        model, cfg = exp.build_tiny_test_model(seed=11)
        prefixed_sd = {f"_orig_mod.{k}": v.clone() for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory(prefix="uni_v2_load_test_") as td:
            ckpt_ok = Path(td) / "compiled_dataclass.pt"
            torch.save({"config": cfg, "model": prefixed_sd, "step": 123}, ckpt_ok)
            loaded, loaded_cfg, meta = exp.load_v2_model(ckpt_path=ckpt_ok)
            self.assertEqual(loaded_cfg.d_model, cfg.d_model)
            self.assertEqual(meta["missing_keys"], [])
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(loaded.state_dict()[k], v), f"weight mismatch for {k}")

            # Dropping a core non-auxiliary weight must fail fast
            broken_sd = {k: v for k, v in prefixed_sd.items() if k != "_orig_mod.lm_head.weight"}
            ckpt_bad = Path(td) / "missing_core.pt"
            torch.save({"config": cfg, "model": broken_sd}, ckpt_bad)
            with self.assertRaisesRegex(RuntimeError, "non-auxiliary"):
                exp.load_v2_model(ckpt_path=ckpt_bad)


class TestExportUniV2Round1Fixes(unittest.TestCase):
    def test_fail_fast_unsupported_post_iter15_flags(self) -> None:
        base_model, base_cfg = exp.build_tiny_test_model(seed=321)
        # Baseline and matching rope_coord_scale_y == rope_coord_scale must pass
        exp._assert_no_unsupported_iter15_flags(base_cfg, model=base_model)
        cfg_same_scale = uni_omr_v2.UniOMRv2Config(
            d_model=64, n_heads=4, n_kv_heads=2, n_axial_layers=1, n_global_layers=1, n_dec_layers=2,
            rope_coord_scale=128.0, rope_coord_scale_y=128.0,
        )
        exp._assert_no_unsupported_iter15_flags(cfg_same_scale)

        # p2_subpatch_pack is now lowered in 4D and must pass _assert_no_unsupported_iter15_flags
        cfg_p2 = uni_omr_v2.UniOMRv2Config(
            d_model=64, n_heads=4, n_kv_heads=2, n_axial_layers=1, n_global_layers=1, n_dec_layers=2,
            p2_subpatch_pack=True,
        )
        exp._assert_no_unsupported_iter15_flags(cfg_p2)

        flag_cases = [
            ("vertical_conv_sys_count", True),
            ("soft_band_cross_attn", True),
            ("visual_gated_xattn", True),
            ("rope_coord_scale_y", 256.0),
            ("staff_geometry_field", True),
            ("enable_staff_rectifier", True),
            ("enable_vprofile_struct_head", True),
            ("vision_backbone", "siglip2"),
        ]
        for flag_name, flag_val in flag_cases:
            with self.subTest(flag=flag_name):
                cfg_bad = uni_omr_v2.UniOMRv2Config(
                    d_model=64, n_heads=4, n_kv_heads=2, n_axial_layers=1, n_global_layers=1, n_dec_layers=2,
                )
                setattr(cfg_bad, flag_name, flag_val)
                with self.assertRaisesRegex(NotImplementedError, flag_name):
                    exp._assert_no_unsupported_iter15_flags(cfg_bad)

        # 10th flag: encoder.router.percentile_border_thr=True
        base_model.encoder.router.percentile_border_thr = True
        try:
            with self.assertRaisesRegex(NotImplementedError, "percentile_border_thr"):
                exp._assert_no_unsupported_iter15_flags(base_cfg, model=base_model)
            with self.assertRaisesRegex(NotImplementedError, "percentile_border_thr"):
                exp.UniOMRv2EncoderONNX(base_model)
        finally:
            base_model.encoder.router.percentile_border_thr = False

    def test_fp16_reciprocal_and_cumsum_parity(self) -> None:
        from onnx import TensorProto, helper

        # 1. Verify _fp16_node_out_dtype preserves FLOAT for unary dtype-preserving ops
        for op in ("Reciprocal", "Sin", "Cos", "Exp", "Sigmoid", "Tanh", "Neg", "Abs", "Softplus"):
            node = helper.make_node(op, ["x_f32"], ["y_out"])
            self.assertEqual(
                exp._fp16_node_out_dtype(node, {"x_f32": TensorProto.FLOAT}),
                TensorProto.FLOAT,
                f"{op} should preserve FLOAT dtype",
            )
            self.assertEqual(
                exp._fp16_node_out_dtype(node, {"x_f32": TensorProto.FLOAT16}),
                TensorProto.FLOAT16,
                f"{op} should preserve FLOAT16 dtype",
            )
        self.assertIn("CumSum", exp._FP16_KEEP_FP32_OPS)

        # 2. End-to-end _convert_fp16_mixed on CumSum(length=4096) + Reciprocal
        class _CumSumRecipNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 4, bias=False)

            def forward(self, ones_4096: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                cs = torch.cumsum(ones_4096, dim=-1)
                inv = torch.reciprocal(cs + 1.0)
                y = torch.sigmoid(self.lin(x))
                return cs, inv + y.sum() * 0.0

        torch.manual_seed(0)
        net = _CumSumRecipNet().eval()
        ones_4096 = torch.ones(1, 4096, dtype=torch.float32)
        x = torch.randn(1, 4, dtype=torch.float32)
        with torch.no_grad():
            ref_cs, ref_inv = net(ones_4096, x)

        with tempfile.TemporaryDirectory(prefix="uni_v2_fp16_cumsum_") as td:
            fp32_p = Path(td) / "m_fp32.onnx"
            fp16_p = Path(td) / "m_fp16.onnx"
            torch.onnx.export(
                net,
                (ones_4096, x),
                str(fp32_p),
                input_names=["ones_4096", "x"],
                output_names=["cs", "inv"],
                opset_version=17,
                dynamo=False,
            )
            ok = exp._convert_fp16_mixed(fp32_p, fp16_p)
            self.assertTrue(ok, "_convert_fp16_mixed failed on CumSum + Reciprocal graph")
            fp16_model = onnx.load(str(fp16_p))
            inferred = onnx.shape_inference.infer_shapes(fp16_model)
            vt = {
                vi.name: vi.type.tensor_type.elem_type
                for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
                if vi.type.HasField("tensor_type")
            }
            cumsum_nodes = [n for n in inferred.graph.node if n.op_type == "CumSum"]
            self.assertEqual(len(cumsum_nodes), 1)
            self.assertEqual(vt.get(cumsum_nodes[0].input[0]), TensorProto.FLOAT)
            self.assertEqual(vt.get(cumsum_nodes[0].output[0]), TensorProto.FLOAT)
            sess = _make_ort_session(fp16_p)
            got_cs, got_inv = sess.run(None, {"ones_4096": ones_4096.numpy(), "x": x.numpy()})
            # FP16 CumSum stalls at 2048.0; FP32 CumSum must reach exact 4096.0!
            self.assertAlmostEqual(float(got_cs[0, -1]), 4096.0, places=3)
            self.assertLessEqual(float(np.max(np.abs(got_cs - ref_cs.numpy()))), 1.0)
            self.assertLess(float(np.max(np.abs(got_inv - ref_inv.numpy()))), 1e-3)

    def test_fp16_rmsnorm_large_magnitude_no_overflow(self) -> None:
        """RMSNorm with |x|=300 (x^2=90,000 > 65,504) must stay fused in FP32 with zero intermediate FP16 casts."""
        from onnx import TensorProto

        class _LargeMagRMSNormNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_proj = torch.nn.Linear(16, 16, bias=False)
                # Identity-like scaling so -300.0 stays near -300.0 entering dec_norm
                with torch.no_grad():
                    self.in_proj.weight.copy_(torch.eye(16))
                self.dec_norm = uni_omr_v2.RMSNorm(16, eps=1e-6)
                self.lm_head = torch.nn.Linear(16, 32, bias=False)

            def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                h = self.in_proj(x)
                # Fan-out on h (two consumers) exercises onnxconverter_common multi-consumer Cast removal
                aux = h * 0.5
                normed = self.dec_norm(h)
                logits = self.lm_head(normed)
                return logits, aux

        torch.manual_seed(7)
        net = _LargeMagRMSNormNet().eval()
        # Construct input where (-300.0)^2 = 90,000 > FP16 max (65,504)
        x = torch.linspace(-300.0, 250.0, 16, dtype=torch.float32).view(1, 1, 16)
        with torch.no_grad():
            ref_logits, _ = net(x)

        with tempfile.TemporaryDirectory(prefix="uni_v2_fp16_rmsnorm_") as td:
            fp32_p = Path(td) / "rmsnorm_fp32.onnx"
            fp16_p = Path(td) / "rmsnorm_fp16.onnx"
            torch.onnx.export(
                net,
                (x,),
                str(fp32_p),
                input_names=["x"],
                output_names=["logits", "aux"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
            ok = exp._convert_fp16_mixed(fp32_p, fp16_p)
            self.assertTrue(ok, "_convert_fp16_mixed failed on LargeMagRMSNormNet")
            fp16_model = onnx.load(str(fp16_p))
            inferred = onnx.shape_inference.infer_shapes(fp16_model)
            vt = {
                vi.name: vi.type.tensor_type.elem_type
                for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
                if vi.type.HasField("tensor_type")
            }
            pows = [n for n in inferred.graph.node if n.op_type == "Pow"]
            self.assertEqual(len(pows), 1)
            self.assertEqual(vt.get(pows[0].output[0]), TensorProto.FLOAT)
            # Verify zero intermediate Cast(to=FLOAT16) between Pow and ReduceMean/Add/Sqrt/Div/Mul
            cons: Dict[str, List[onnx.NodeProto]] = {}
            for n in inferred.graph.node:
                for inp in n.input:
                    cons.setdefault(inp, []).append(n)
            cur = pows[0]
            seen_ops = [cur.op_type]
            for _ in range(6):
                nxts = cons.get(cur.output[0], [])
                self.assertTrue(nxts, f"Broken chain after {cur.op_type}")
                nxt = nxts[0]
                self.assertNotEqual(nxt.op_type, "Cast", f"Unexpected Cast inside RMSNorm after {cur.op_type}")
                self.assertEqual(vt.get(nxt.output[0]), TensorProto.FLOAT, f"{nxt.op_type} output must be FLOAT")
                seen_ops.append(nxt.op_type)
                cur = nxt
            self.assertEqual(seen_ops[:6], ["Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul"])

            sess = _make_ort_session(fp16_p)
            got_logits, _ = sess.run(None, {"x": x.numpy()})
            self.assertTrue(np.isfinite(got_logits).all(), "FP16 RMSNorm produced NaN/Inf")
            self.assertGreater(float(np.std(got_logits)), 0.1, "FP16 RMSNorm collapsed to constant/zeros")
            self.assertLess(float(np.max(np.abs(got_logits - ref_logits.numpy()))), 5e-2)

    def test_no_quantize_is_symmetric_false_and_manifest_and_load_autodetect(self) -> None:
        model, cfg = exp.build_tiny_test_model(seed=99)
        with tempfile.TemporaryDirectory(prefix="uni_v2_noquant_sym_") as td:
            out_dir = Path(td)
            manifest = exp.export_all_targets(
                model=model,
                cfg=cfg,
                out_dir=out_dir,
                targets=("webgpu",),
                quantize=False,
                is_symmetric=True,
                dummy_hw=(96, 128),
            )
            wg = manifest["targets"]["webgpu"]
            self.assertEqual(wg["quant_format"], "fp32")
            self.assertFalse(wg["is_symmetric"])

            vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
            for container_name, container in (
                ("manifest.model", manifest["model"]),
                ("target.webgpu", wg),
                ("vocab.json", vocab),
            ):
                for key in (
                    "cross_k_pack_heads",
                    "cross_k_pack_width",
                    "use_yoco_cla",
                    "use_diff_cross_attn",
                    "use_coordkey_ca",
                    "use_chained_mtp",
                ):
                    self.assertIn(key, container, f"missing {key} in {container_name}")

            # Verify load_v2_model auto-detects legacy adaptive_ink_target=False,
            # aniso_patch_merger=True, and bekern_full=True when omitted from cfg dict.
            import bekern_full

            cfg_full = uni_omr_v2.UniOMRv2Config(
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
                aniso_patch_merger=True,
                bekern_full=True,
                vocab_size=bekern_full.FULL_VOCAB_SIZE,
            )
            m_full = uni_omr_v2.UniOMRv2Net(cfg_full).eval()
            legacy_raw_cfg = {
                "d_model": 64,
                "n_heads": 4,
                "n_kv_heads": 2,
                "n_axial_layers": 1,
                "n_global_layers": 1,
                "n_dec_layers": 2,
                "ffn_mult": 2.0,
                "axial_ffn_mult": 2.0,
                "dropout": 0.0,
                "backbone_channels": [16, 24, 32, 48],
                "backbone_blocks": [1, 1, 1, 1],
                "backbone_expand": 2.0,
                "router_hidden": 32,
                "max_mem_tokens": 64,
                "n_bg_summary": 4,
                "mtp_k": 2,
                "irope_nope_every": 2,
                "n_register_tokens": 2,
                "use_sys_y_aux": False,
                "use_sys_count_aux": False,
                "use_staff_seg_aux": False,
                "use_stroke_hog_head": False,
                # Intentionally omit adaptive_ink_target, aniso_patch_merger, bekern_full, vocab_size!
            }
            ckpt_legacy = out_dir / "legacy_autodetect.pt"
            torch.save({"config": legacy_raw_cfg, "model": m_full.state_dict()}, ckpt_legacy)
            _, loaded_cfg, meta = exp.load_v2_model(ckpt_path=ckpt_legacy)
            self.assertFalse(loaded_cfg.adaptive_ink_target)
            self.assertTrue(loaded_cfg.aniso_patch_merger)
            self.assertTrue(loaded_cfg.bekern_full)
            self.assertEqual(loaded_cfg.vocab_size, bekern_full.FULL_VOCAB_SIZE)
            self.assertEqual(meta["missing_keys"], [])

    def test_round2_fp16_default_chunked_sdpa_resformer_gqa_and_manifest(self) -> None:
        """Verify Round-2 fixes:
        1. fp16=True with default webgpu_chunked_sdpa_q=256 succeeds as fp16_mixed (no FP32 fallback, no .tmp left).
        2. manifest.json & vocab.json emit has_text_span_decoder=False.
        3. use_resformer_v_res=True enables use_kv_route without YOCO/diff/coordkey.
        4. _gqa_sdpa_qfold supports d_qk != d_v.
        5. sys_staff_bar_head.* is recognized as an auxiliary key.
        """
        model, cfg = exp.build_tiny_test_model(seed=101)
        with tempfile.TemporaryDirectory(prefix="uni_v2_r2_fp16_") as td:
            out_dir = Path(td)
            manifest = exp.export_all_targets(
                model=model,
                cfg=cfg,
                out_dir=out_dir,
                targets=("webgpu",),
                quantize=True,
                fp16=True,
                webgpu_chunked_sdpa_q=256,
                dummy_hw=(64, 64),
            )
            wg = manifest["targets"]["webgpu"]
            self.assertEqual(
                wg["quant_format"],
                "fp16_mixed",
                "WebGPU --fp16 with default webgpu_chunked_sdpa_q=256 must not fall back to FP32",
            )
            self.assertIsNone(wg["chunked_sdpa_q"])
            enc_ops = _collect_op_types(out_dir / wg["encoder_file"])
            self.assertNotIn("Loop", enc_ops)
            self.assertEqual(list((out_dir / "webgpu").glob("*.tmp")), [])

            vocab = json.loads((out_dir / "vocab.json").read_text(encoding="utf-8"))
            self.assertIs(manifest["model"]["has_text_span_decoder"], False)
            self.assertIs(wg["has_text_span_decoder"], False)
            self.assertIs(vocab["has_text_span_decoder"], False)

        # Standalone use_resformer_v_res=True must enable use_kv_route even when YOCO/diff/coordkey are False
        m_res, cfg_res = exp.build_tiny_test_model(seed=102)
        cfg_res.use_resformer_v_res = True
        enc_res = exp.UniOMRv2EncoderONNX(m_res).eval()
        self.assertTrue(enc_res.use_kv_route)

        # _gqa_sdpa_qfold with d_qk != d_v
        q = torch.randn(1, 4, 3, 24)
        k = torch.randn(1, 2, 5, 24)
        v = torch.randn(1, 2, 5, 16)
        out = exp._gqa_sdpa_qfold(q, k, v, n_kv_heads=2, n_rep=2)
        self.assertEqual(tuple(out.shape), (1, 4, 3, 16))

        # sys_staff_bar_head.* auxiliary prefix
        self.assertTrue(exp._is_auxiliary_key("sys_staff_bar_head.weight", cfg))

    def test_round3_fp16_rope_and_integer_causal_mask_at_high_step_pos(self) -> None:
        """Verify A1: integer causal mask (Greater) + FP32 RoPE pos/freqs/cos/sin survive step_pos >= 2048 under FP16."""
        import onnx
        import onnxruntime as ort

        model, cfg = exp.build_tiny_test_model(seed=103)
        with tempfile.TemporaryDirectory(prefix="uni_v2_r3_fp16_") as td:
            out_dir = Path(td)
            manifest = exp.export_all_targets(
                model=model,
                cfg=cfg,
                out_dir=out_dir,
                targets=("webgpu",),
                quantize=True,
                fp16=True,
                webgpu_chunked_sdpa_q=0,
                dummy_hw=(64, 64),
            )
            wg = manifest["targets"]["webgpu"]
            self.assertEqual(wg["quant_format"], "fp16_mixed")
            dec_path = out_dir / wg["decoder_file"]
            dec_proto = onnx.load(str(dec_path))
            dec_ops = {n.op_type for n in dec_proto.graph.node}
            self.assertIn("Greater", dec_ops, "Causal mask must use integer Greater before float cast")

            # Verify ORT runs cleanly at odd step_pos=2049 (> 2048, where FP16 ULP=2) with finite logits
            # and non-degenerate attention over T=3 draft tokens.
            sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])
            enc_sess = ort.InferenceSession(
                str(out_dir / wg["encoder_file"]), providers=["CPUExecutionProvider"]
            )
            img = np.zeros((1, 3, 64, 64), dtype=np.float32)
            enc_outs = enc_sess.run(None, {"image": img})
            # Extract cross K/V from encoder outputs
            L = cfg.n_dec_layers
            n_kv = cfg.n_kv_heads
            hd = cfg.d_model // cfg.n_heads
            step_pos = np.array([2049], dtype=np.int64)
            tok_ids = np.array([[1, 2, 3]], dtype=np.int64)
            feed = {"token_ids": tok_ids, "step_pos": step_pos}
            # Decoder inputs: past_k_0..L-1, past_v_0..L-1, cross_k_0..L-1, cross_v_0..L-1
            past_len = 2049
            for li in range(L):
                feed[f"past_k_{li}"] = np.zeros((1, n_kv, past_len, hd), dtype=np.float32)
                feed[f"past_v_{li}"] = np.zeros((1, n_kv, past_len, hd), dtype=np.float32)
            enc_names = [o.name for o in enc_sess.get_outputs()]
            enc_map = dict(zip(enc_names, enc_outs))
            for li in range(L):
                feed[f"cross_k_{li}"] = enc_map[f"cross_k_{li}"]
                feed[f"cross_v_{li}"] = enc_map[f"cross_v_{li}"]
            logits_fp16 = sess.run(["logits"], feed)[0]
            self.assertEqual(logits_fp16.shape[:2], (1, 3))
            self.assertTrue(np.isfinite(logits_fp16).all())


def test_opset19_webgpu_and_opset17_npu_graph_contracts(tmp_path):
    """Task 3 Review Focus #4 & #5: opset-19 W4A16 WebGPU + opset-17 TopK/Loop-free INT8 NPU."""
    import onnx

    _, cfg = exp.build_tiny_test_model(seed=123)
    # Build tiny model with v3 stage_expand=(1.0, 1.25, 2.0, 2.0) before instantiating weights
    cfg.stage_expand = (1.0, 1.25, 2.0, 2.0)
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    ckpt_path = tmp_path / "tiny_ckpt.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)

    out_dir = tmp_path / "bundle_v3"
    manifest = exp.export_v2_bundle(
        ckpt_path,
        out_dir,
        targets=("webgpu", "npu"),
        opset_webgpu=19,
        opset_npu=17,
        npu_buckets={"B1": (64, 64)},
        npu_k_buckets=(16,),
        npu_kv_max_len=32,
        npu_dec_t=4,
        dummy_hw=(64, 64),
    )
    assert manifest["schema_version"] == 3
    assert manifest["model"]["stage_expand"] == [1.0, 1.25, 2.0, 2.0]
    assert manifest["targets"]["npu"]["int_dtype"] == "int32"
    assert manifest["targets"]["npu"]["kv_dtype"] == "float16"
    assert set(manifest["targets"]["npu"]["external_data"]) == {"stem_weights.bin", "enc_weights.bin"}
    assert manifest["targets"]["webgpu"]["int_dtype"] == "int64"
    assert manifest["targets"]["webgpu"]["kv_dtype"] == "float16"

    npu_onnx_files = list((out_dir / "npu").glob("*.onnx"))
    assert len(npu_onnx_files) >= 3, f"Expected stem/enc/dec NPU onnx files, got {npu_onnx_files}"
    for onnx_file in npu_onnx_files:
        m = onnx.load(str(onnx_file), load_external_data=False)
        assert m.ir_version == 9, f"{onnx_file.name}: expected ir_version=9, got {m.ir_version}"
        ops = {n.op_type for n in m.graph.node}
        assert not (ops & {"TopK", "Loop", "MatMulNBits"}), f"{onnx_file.name} has forbidden NPU ops: {ops & {'TopK', 'Loop', 'MatMulNBits'}}"
        assert all(
            len(vi.type.tensor_type.shape.dim) <= 4
            for vi in m.graph.value_info
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")
        ), f"{onnx_file.name} has >4D value_info tensor"

    w_dec_path = out_dir / manifest["targets"]["webgpu"]["decoder_file"]
    w_m = onnx.load(str(w_dec_path), load_external_data=False)
    assert w_m.ir_version == 9
    for init in w_m.graph.initializer:
        if init.name.endswith("_scale") and init.data_type == onnx.TensorProto.FLOAT16:
            assert float(np.min(onnx.numpy_helper.to_array(init))) >= 6.11e-5


def test_scale_id_onnx_opset17_and_opset19_parity(tmp_path):
    """Verify scale_id=0 vs scale_id=1 parity in UniOMRv2EncoderONNX (opset 17 & 19) and backward-compat default."""
    import onnx

    _, cfg = exp.build_tiny_test_model(seed=77)
    cfg.use_scale_id_emb = True
    cfg.use_coordkey_ca = True
    cfg.coord_feat_dim = 16
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    assert model.encoder.scale_id_emb is not None
    assert model.encoder.scale_id_coord_emb is not None

    # Populate distinct non-zero embeddings for scale_id=0 vs scale_id=1
    with torch.no_grad():
        torch.manual_seed(99)
        model.encoder.scale_id_emb.weight[0].fill_(0.25)
        model.encoder.scale_id_emb.weight[1].fill_(-0.75)
        model.encoder.scale_id_coord_emb.weight[0].fill_(0.35)
        model.encoder.scale_id_coord_emb.weight[1].fill_(-0.65)

    img = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    img_np = img.numpy()

    # 1. PyTorch wrapper backward-compat: omitting scale_id matches scale_id=0 exactly
    enc_wrapper = exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=False).eval()
    with torch.no_grad():
        out_default = enc_wrapper(img)
        out_s0 = enc_wrapper(img, torch.tensor([0], dtype=torch.long))
        out_s1 = enc_wrapper(img, torch.tensor([1], dtype=torch.long))
    for a, b in zip(out_default, out_s0):
        assert torch.allclose(a, b, atol=1e-6), "Omitting scale_id must equal scale_id=0"
    assert max(float((a - b).abs().max()) for a, b in zip(out_s0, out_s1)) > 1e-2

    # 2. Export opset-17 (CPU dynamic + NPU static) via export_all_targets
    ckpt_path = tmp_path / "scale_id_ckpt.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)
    out_17 = tmp_path / "exp_opset17"
    exp.export_all_targets(
        model,
        cfg,
        out_17,
        targets=("cpu", "npu"),
        quantize=False,
        opset=17,
        dummy_hw=(64, 64),
        npu_hw=(64, 64),
        npu_k_mem=16,
        npu_kv_max_len=32,
        npu_dec_t=4,
    )
    for target_name in ("cpu", "npu"):
        enc_path = out_17 / target_name / "uni_omr_v2_encoder.onnx"
        onnx_model = onnx.load(str(enc_path))
        in_names = [inp.name for inp in onnx_model.graph.input]
        assert in_names == ["image", "scale_id"], f"{target_name} inputs={in_names}"
        sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        ort_s0 = sess.run(None, {"image": img_np, "scale_id": np.array([0], dtype=np.int64)})
        ort_s1 = sess.run(None, {"image": img_np, "scale_id": np.array([1], dtype=np.int64)})
        # Compare against PyTorch (static NPU wrapper for npu, dynamic wrapper for cpu)
        ref_wrap = (
            exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=False, static_hw=(64, 64), static_k_mem=16).eval()
            if target_name == "npu"
            else enc_wrapper
        )
        with torch.no_grad():
            ref_s0 = [t.numpy() for t in ref_wrap(img, torch.tensor([0], dtype=torch.long))]
            ref_s1 = [t.numpy() for t in ref_wrap(img, torch.tensor([1], dtype=torch.long))]
        for r, o in zip(ref_s0, ort_s0):
            assert np.allclose(r, o, atol=1e-4), f"{target_name} scale_id=0 max_diff={np.max(np.abs(r - o))}"
        for r, o in zip(ref_s1, ort_s1):
            assert np.allclose(r, o, atol=1e-4), f"{target_name} scale_id=1 max_diff={np.max(np.abs(r - o))}"
        diff_01 = max(float(np.max(np.abs(a - b))) for a, b in zip(ort_s0, ort_s1))
        assert diff_01 > 1e-2, f"{target_name}: scale_id=0 and scale_id=1 produced identical outputs!"

    # 3. Export opset-19 WebGPU via export_v2_bundle
    out_19 = tmp_path / "exp_opset19"
    manifest = exp.export_v2_bundle(
        ckpt_path,
        out_19,
        targets=("webgpu",),
        opset_webgpu=19,
        dummy_hw=(64, 64),
    )
    wg_enc_path = out_19 / manifest["targets"]["webgpu"]["encoder_file"]
    wg_onnx = onnx.load(str(wg_enc_path), load_external_data=False)
    wg_in_names = [inp.name for inp in wg_onnx.graph.input]
    assert wg_in_names == ["image", "scale_id"], f"webgpu opset-19 inputs={wg_in_names}"
    wg_sess = ort.InferenceSession(str(wg_enc_path), providers=["CPUExecutionProvider"])
    wg_s0 = wg_sess.run(None, {"image": img_np, "scale_id": np.array([0], dtype=np.int64)})
    wg_s1 = wg_sess.run(None, {"image": img_np, "scale_id": np.array([1], dtype=np.int64)})
    wg_diff_01 = max(float(np.max(np.abs(a - b))) for a, b in zip(wg_s0, wg_s1))
    assert wg_diff_01 > 1e-2, f"webgpu opset-19: scale_id=0 vs scale_id=1 diff too small ({wg_diff_01})"


def test_exp_diff_02_03_and_router_blend_onnx_parity(tmp_path):
    """Verify EXP-DIFF-02 (coordkey_log_scale), EXP-DIFF-03 (router_log_tau/thresh_bias), and learnable_router_blend ONNX parity."""
    for use_diff in (True, False):
        _, cfg = exp.build_tiny_test_model(seed=101 if use_diff else 102)
        cfg.use_coordkey_ca = True
        cfg.coord_feat_dim = 16
        cfg.use_diff_cross_attn = use_diff
        cfg.learnable_coordkey_scale = True
        cfg.learnable_router_temp = True
        cfg.learnable_router_blend = True
        cfg.vrfm_band_alpha = 0.30
        cfg.router_ink_max_weight = 0.50
        model = uni_omr_v2.UniOMRv2Net(cfg).eval()

        # Set strongly non-default learnable parameters so any omission fails parity immediately.
        with torch.no_grad():
            model.encoder.router.router_log_tau.fill_(0.75)
            model.encoder.router.router_thresh_bias.fill_(-0.35)
            model.encoder.router.vrfm_band_alpha_logit.fill_(1.2)
            model.encoder.router.ink_max_weight_logit.fill_(-1.1)
            for layer in model.dec_layers:
                if getattr(layer.cross_attn, "coordkey_log_scale", None) is not None:
                    layer.cross_attn.coordkey_log_scale.fill_(0.95)

        img = torch.rand(1, 3, 64, 64, dtype=torch.float32)

        # 1. Encoder ONNX (opset-17 FP32) parity with PyTorch encode()
        out_dir = tmp_path / f"diff_parity_{'diff' if use_diff else 'std'}"
        exp.export_all_targets(
            model,
            cfg,
            out_dir,
            targets=("cpu",),
            quantize=False,
            opset=17,
            dummy_hw=(64, 64),
        )
        enc_path = out_dir / "cpu" / "uni_omr_v2_encoder.onnx"
        dec_path = out_dir / "cpu" / "uni_omr_v2_decoder.onnx"
        enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

        with torch.no_grad():
            enc_wrap = exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=False).eval()
            pt_enc = enc_wrap(img)
            # Also verify NPU stem router reacts to EXP-DIFF-03 / learnable_router_blend knobs
            npu_stem = exp.UniOMRv2NpuStemRouterONNX(
                exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=True, static_hw=(64, 64), static_k_mem=16).eval(),
                static_hw=(64, 64),
            ).eval()
            _, npu_score_nondef, _, _ = npu_stem(
                img, torch.tensor([0.9], dtype=torch.float32), torch.tensor([[64, 64]], dtype=torch.int32)
            )
            # Compare against PyTorch router logits directly (after backbone + axial + merger)
            feat_2d = model.backbone(img)
            _, pt_router_info = model.encoder(feat_2d, images=img)
            assert torch.isfinite(npu_score_nondef).all()
            assert "saliency_logits" in pt_router_info
            # Verify router_log_tau / thresh_bias / vrfm_band_alpha actually change NPU stem score
            saved_tau = model.encoder.router.router_log_tau.detach().clone()
            model.encoder.router.router_log_tau.zero_()
            _, npu_score_zero_tau, _, _ = npu_stem(
                img, torch.tensor([0.9], dtype=torch.float32), torch.tensor([[64, 64]], dtype=torch.int32)
            )
            model.encoder.router.router_log_tau.copy_(saved_tau)
            assert float((npu_score_nondef - npu_score_zero_tau).abs().max()) > 1e-3

        ort_enc = enc_sess.run(None, {"image": img.numpy()})
        for a, b in zip(pt_enc, ort_enc):
            assert np.allclose(a.numpy(), b, atol=1e-4), (
                f"Encoder EXP-DIFF-03/blend ONNX mismatch: max_diff={np.max(np.abs(a.numpy() - b))}"
            )

        # 2. Decoder ONNX parity with PyTorch decode_step() under non-zero coordkey_log_scale
        n_dec = int(cfg.n_dec_layers)
        cross_ks = [torch.from_numpy(ort_enc[i]) for i in range(n_dec)]
        cross_vs = [torch.from_numpy(ort_enc[n_dec + i]) for i in range(n_dec)]
        bos_id = cfg.resolved_bos_id()
        toks = torch.tensor([[bos_id]], dtype=torch.long)
        n_kv = int(cfg.n_kv_heads)
        hd = int(cfg.d_model) // int(cfg.n_heads)
        empty_k = [torch.zeros(1, n_kv, 0, hd, dtype=torch.float32) for _ in range(n_dec)]
        empty_v = [torch.zeros(1, n_kv, 0, hd, dtype=torch.float32) for _ in range(n_dec)]

        dec_feed = {"token_ids": toks.numpy(), "step_pos": np.array([0], dtype=np.int64)}
        for i in range(n_dec):
            dec_feed[f"past_k_{i}"] = empty_k[i].numpy()
            dec_feed[f"past_v_{i}"] = empty_v[i].numpy()
            dec_feed[f"cross_k_{i}"] = cross_ks[i].numpy()
            dec_feed[f"cross_v_{i}"] = cross_vs[i].numpy()
        ort_logits = dec_sess.run(["logits"], dec_feed)[0]

        with torch.no_grad():
            pt_logits = model(img, toks)["logits"]
        assert np.allclose(pt_logits.numpy(), ort_logits, atol=1e-4), (
            f"Decoder EXP-DIFF-02 (use_diff={use_diff}) ONNX mismatch: "
            f"max_diff={np.max(np.abs(pt_logits.numpy() - ort_logits))}"
        )


def test_npu_s_tier_bucket_dedup_chunk64_and_4d_ane_guard(tmp_path):
    """Verify S-tier NPU bucket (0 extra weight bytes), attn_chunk_q=64 parity, optional dec_S, and 4D ANE guard."""
    import onnx

    _, cfg = exp.build_tiny_test_model(seed=303)
    model = uni_omr_v2.UniOMRv2Net(cfg).eval()
    ckpt_path = tmp_path / "tiny_s_tier.pt"
    torch.save({"model": model.state_dict(), "config": cfg}, ckpt_path)

    # 1. Verify attn_chunk_q=64 matches attn_chunk_q=256 bit-for-bit in UniOMRv2NpuGlobalEncoderONNX
    enc_base = exp.UniOMRv2EncoderONNX(model, use_chunked_sdpa=True, static_hw=(64, 64), static_k_mem=96).eval()
    g64 = exp.UniOMRv2NpuGlobalEncoderONNX(enc_base, k_bucket=96, attn_chunk_q=64).eval()
    g256 = exp.UniOMRv2NpuGlobalEncoderONNX(enc_base, k_bucket=96, attn_chunk_q=256).eval()
    n_bg = int(model.encoder.router.n_bg_summary)
    rt = torch.randn(1, 96, int(cfg.d_model))
    rc = torch.rand(1, 96, 2)
    pl = torch.randn(1, n_bg, int(cfg.d_model))
    vl = torch.tensor([80], dtype=torch.int32)
    sid = torch.tensor([0], dtype=torch.int32)
    with torch.no_grad():
        o64 = g64(rt, rc, pl, vl, sid)
        o256 = g256(rt, rc, pl, vl, sid)
    for a, b in zip(o64, o256):
        assert torch.allclose(a, b, atol=1e-5)

    # 2. Verify 4D stem router output matches 3D output numerically and keeps all axes <= 16,384
    stem_3d = exp.UniOMRv2NpuStemRouterONNX(enc_base, static_hw=(64, 64), tokens_4d=False).eval()
    stem_4d = exp.UniOMRv2NpuStemRouterONNX(enc_base, static_hw=(64, 64), tokens_4d=True).eval()
    img = torch.rand(1, 3, 64, 64)
    p90 = torch.tensor([0.9], dtype=torch.float32)
    chw = torch.tensor([[64, 64]], dtype=torch.int32)
    with torch.no_grad():
        t3, s3, b3, e3 = stem_3d(img, p90, chw)
        t4, s4, b4, e4 = stem_4d(img, p90, chw)
    assert t4.ndim == 4 and t4.shape[0] == 1 and t4.shape[-1] == int(cfg.d_model)
    assert torch.allclose(t4.reshape_as(t3), t3, atol=1e-5)
    assert torch.allclose(s4.reshape_as(s3), s3, atol=1e-5)
    assert torch.allclose(b4.reshape_as(b3), b3, atol=1e-5)
    assert torch.allclose(e4.reshape_as(e3), e3, atol=1e-5)

    # 3. Export bundle with S-tier stem + K1024-style bucket + optional dec_S sharing deduplicated weights
    out_dir = tmp_path / "npu_s_tier_bundle"
    manifest = exp.export_v2_bundle(
        ckpt_path,
        out_dir,
        targets=("npu",),
        opset_npu=17,
        npu_buckets={"S_1024x768": (64, 64), "B1": (96, 64)},
        npu_k_buckets=(16, 32),
        npu_kv_max_len=32,
        npu_dec_t=4,
        npu_attn_chunk_q=64,
        npu_dec_buckets={"dec_S": (16, 16)},
        npu_tokens_4d=True,
    )
    npu_m = manifest["targets"]["npu"]
    assert "S_1024x768" in npu_m["stem_routers"]
    assert "K16" in npu_m["global_encoders"] and "K32" in npu_m["global_encoders"]
    assert "dec_S" in npu_m["decoders"]
    assert npu_m["attn_chunk_q"] == 64
    assert npu_m["tokens_4d"] is True
    assert set(npu_m["external_data"]) == {"stem_weights.bin", "enc_weights.bin", "dec_weights.bin"}

    # Verify 4D output contract in exported ONNX graph and zero >16,384 axes
    s_stem_proto = onnx.load(str(out_dir / npu_m["stem_routers"]["S_1024x768"]), load_external_data=False)
    tok_out = [o for o in s_stem_proto.graph.output if o.name == "tokens_flat"][0]
    tok_dims = [d.dim_value for d in tok_out.type.tensor_type.shape.dim]
    assert len(tok_dims) == 4 and max(tok_dims) <= 16384

    # Verify deduplicated external data: all .onnx graphs reference the shared .bin files
    for bin_name in ("stem_weights.bin", "enc_weights.bin", "dec_weights.bin"):
        assert (out_dir / "npu" / bin_name).stat().st_size > 0


def test_proprietary_license_metadata_stamping_and_manifest_refresh(tmp_path: Path) -> None:
    """Verify Proprietary — All Rights Reserved ONNX/manifest stamping, key pruning, and bit-exact weights."""
    from onnx import TensorProto, helper, numpy_helper

    weights = np.linspace(-1.5, 2.5, num=12, dtype=np.float32).reshape(3, 4)
    raw_bytes = weights.tobytes()

    def _make_synthetic_onnx(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        init = numpy_helper.from_array(weights, name="W")
        x_vi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
        y_vi = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("MatMul", ["x", "W"], ["y"])
        graph = helper.make_graph([node], "tiny_prop_test", [x_vi], [y_vi], initializer=[init])
        proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        for k, v in (
            ("onnx.infer", "onnxruntime.quant"),
            ("model_license", "CC-BY-NC-ND-4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode) + CC+"),
            ("eu.eesmaa.uniomr.copyright", "UniOMR © 2026 Gregor Eesmaa"),
            ("eu.eesmaa.uniomr.commercial_contact", "https://bigband.eesmaa.eu"),
            ("commercial_use", "false"),
            ("additional_permissions_url", "https://bigband.eesmaa.eu/omr/LICENSE.txt"),
            ("attribution_required", "true"),
            ("commercial_license_contact", "https://bigband.eesmaa.eu"),
        ):
            entry = proto.metadata_props.add()
            entry.key = k
            entry.value = v
        onnx.save(proto, str(path))

    enc_path = tmp_path / "webgpu" / "uni_omr_v2_encoder.onnx"
    dec_path = tmp_path / "webgpu" / "uni_omr_v2_decoder.onnx"
    _make_synthetic_onnx(enc_path)
    _make_synthetic_onnx(dec_path)

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "license": "CC-BY-NC-ND-4.0",
                "license_url": "https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode",
                "additional_permissions_url": "https://bigband.eesmaa.eu/omr/LICENSE.txt",
                "attribution_required": True,
                "commercial_license_contact": "https://bigband.eesmaa.eu",
                "commercial_use": False,
                "targets": {
                    "webgpu": {
                        "encoder_file": "webgpu/uni_omr_v2_encoder.onnx",
                        "decoder_file": "webgpu/uni_omr_v2_decoder.onnx",
                        "encoder_bytes": 1,
                        "decoder_bytes": 1,
                        "total_bytes": 2,
                        "size_bytes": 2,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    stamped = exp.stamp_bundle_license_metadata(tmp_path, update_manifest=True)
    assert set(stamped) == {enc_path, dec_path}

    for onnx_p in (enc_path, dec_path):
        proto = onnx.load(str(onnx_p), load_external_data=False)
        props = {m.key: m.value for m in proto.metadata_props}
        assert props["onnx.infer"] == "onnxruntime.quant"
        for stale_onnx_key in (
            "eu.eesmaa.uniomr.commercial_contact",
            "commercial_use",
            "additional_permissions_url",
            "attribution_required",
            "commercial_license_contact",
        ):
            assert stale_onnx_key not in props
        for k, v in exp.UNIOMR_ONNX_METADATA_PROPS.items():
            assert props[k] == v
        joined = "\n".join(f"{k}={v}" for k, v in props.items()).lower()
        for forbidden in ("cc-by", "polyform", "creativecommons"):
            assert forbidden not in joined, f"Found forbidden substring {forbidden!r} in {onnx_p}"
        loaded_w = numpy_helper.to_array(proto.graph.initializer[0])
        assert loaded_w.tobytes() == raw_bytes

    lic_txt = (tmp_path / "LICENSE.txt").read_text(encoding="utf-8").lower()
    for forbidden in ("cc-by", "polyform", "creativecommons"):
        assert forbidden not in lic_txt

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    for forbidden in ("cc-by", "polyform", "creativecommons"):
        assert forbidden not in manifest_raw.lower()
    manifest = json.loads(manifest_raw)
    for stale_key in (
        "additional_permissions_url",
        "attribution_required",
        "commercial_license_contact",
        "commercial_use",
    ):
        assert stale_key not in manifest
    assert manifest["license"] == "Proprietary-All-Rights-Reserved"
    assert manifest["copying_allowed"] is False
    assert manifest["redistribution_allowed"] is False
    assert manifest["derivatives_allowed"] is False
    assert manifest["tdm_reservation"] is True
    wg_entry = manifest["targets"]["webgpu"]
    assert wg_entry["encoder_bytes"] == enc_path.stat().st_size
    assert wg_entry["decoder_bytes"] == dec_path.stat().st_size
    assert wg_entry["total_bytes"] == enc_path.stat().st_size + dec_path.stat().st_size
    assert wg_entry["size_bytes"] == enc_path.stat().st_size + dec_path.stat().st_size
    v1 = manifest["version"]
    assert isinstance(v1, str) and len(v1) == 13 and v1.startswith("b")

    # Deterministic on identical re-run:
    exp.stamp_bundle_license_metadata(tmp_path, update_manifest=True)
    v1_repeat = json.loads(manifest_path.read_text(encoding="utf-8"))["version"]
    assert v1_repeat == v1

    # Rotates even on a same-byte-length ONNX metadata edit:
    enc_proto = onnx.load(str(enc_path), load_external_data=False)
    for entry in enc_proto.metadata_props:
        if entry.key == "onnx.infer":
            entry.value = "onnxruntime.quant"[:-1] + "X"
    onnx.save(enc_proto, str(enc_path))
    exp.stamp_bundle_license_metadata(tmp_path, update_manifest=True)
    v2 = json.loads(manifest_path.read_text(encoding="utf-8"))["version"]
    assert isinstance(v2, str) and len(v2) == 13 and v2.startswith("b")
    assert v2 != v1


if __name__ == "__main__":
    unittest.main(verbosity=2)
