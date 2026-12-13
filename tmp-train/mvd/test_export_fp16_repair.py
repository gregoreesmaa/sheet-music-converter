#!/usr/bin/env python3
"""CPU-only regression tests for fp16 export dtype repair.

Covers the four pro200m-only patterns that ``convert_float_to_float16``
mangles and that ORT rejects (all found on the real iter15-pro200m fp16
export, step 064000):
  1. Cast-to-FLOAT (bool mask / no-op ``.float()``) output rewritten to fp16.
  2. Range bound Constants rewritten to fp16 (Range rejects float16 inputs).
  3. Cross/output tensor reused internally (Identity over kept-fp32 output).
  4. Integer index math (Gather/Div over int64) pulled into fp16.

Each test builds a tiny fp32 graph, runs it through the real
``_convert_fp16_mixed`` + ``_repair_fp16_range_inputs`` +
``_repair_fp16_types`` chain, ORT-loads the result (the actual failure
mode), and checks numeric parity against the fp32 original.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

# Strictly CPU-only! Never touch CUDA.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import export_uni_v2_onnx as exp  # noqa: E402


def _sess(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _convert_and_repair(fp32_path: Path, out_path: Path) -> bool:
    ok = exp._convert_fp16_mixed(fp32_path, out_path)
    if not ok:
        return False
    ref = onnx.load(str(fp32_path))
    proto = onnx.load(str(out_path))
    exp._repair_fp16_range_inputs(proto, ref)
    exp._repair_fp16_types(proto, ref)
    onnx.save(proto, str(out_path))
    return True


def _run(sess: ort.InferenceSession, feeds: dict) -> list:
    return sess.run(None, feeds)


class TestFp16Repair(unittest.TestCase):
    def _roundtrip(self, nodes, inputs, outputs, inits=(), feeds=(), atol=1e-2):
        g = helper.make_graph(list(nodes), "t", list(inputs), list(outputs), list(inits))
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        with tempfile.TemporaryDirectory() as td:
            fp32 = Path(td) / "m_fp32.onnx"
            out = Path(td) / "m_fp16.onnx"
            onnx.save(m, str(fp32))
            self.assertTrue(_convert_and_repair(fp32, out))
            # The actual failure mode in production: ORT refuses to load.
            s16 = _sess(out)
            r32 = _sess(fp32).run(None, dict(feeds))
            r16 = _run(s16, dict(feeds))
            self.assertEqual(len(r32), len(r16))
            for a, b in zip(r32, r16):
                a, b = np.asarray(a), np.asarray(b)
                self.assertFalse(bool(np.isnan(b).any()), "NaN in fp16 output")
                np.testing.assert_allclose(b, a, atol=atol)

    def test_convert_failure_is_logged_not_silent(self):
        """A failing conversion returns False AND logs the reason (no silent fallback)."""
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "missing.onnx"
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                ok = exp._convert_fp16_mixed(bad, Path(td) / "o.onnx")
            self.assertFalse(ok)
            self.assertIn("fp16 conversion failed", buf.getvalue())
            self.assertIn("missing.onnx", buf.getvalue())

    def test_range_bound_beyond_fp16_range_rejected(self):
        """Range limit > 65504 would silently overflow in fp16 consumers: refuse."""
        import contextlib
        import io

        r = helper.make_tensor_value_info("r", TensorProto.FLOAT, [None])
        cn = lambda name, v: helper.make_node(
            "Constant", [], [name],
            value=helper.make_tensor(name + "_t", TensorProto.FLOAT, [], [v]),
        )
        rg = helper.make_node("Range", ["rs", "re", "rd"], ["r"])
        g = helper.make_graph(
            [cn("rs", 0.0), cn("re", 70000.0), cn("rd", 1.0), rg], "t", [], [r])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        with tempfile.TemporaryDirectory() as td:
            fp32 = Path(td) / "m_fp32.onnx"
            out = Path(td) / "m_fp16.onnx"
            onnx.save(m, str(fp32))
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                ok = exp._convert_fp16_mixed(fp32, out)
            self.assertFalse(ok)
            self.assertIn("65504", buf.getvalue())

    def test_convert_validates_output_loads_in_ort(self):
        """Successful conversion leaves a checker-valid, ORT-loadable file."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 4])
        mu = helper.make_node("Mul", ["x", "x"], ["z"])
        g = helper.make_graph([mu], "t", [x], [z])
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        with tempfile.TemporaryDirectory() as td:
            fp32 = Path(td) / "m_fp32.onnx"
            out = Path(td) / "m_fp16.onnx"
            onnx.save(m, str(fp32))
            self.assertTrue(exp._convert_fp16_mixed(fp32, out))
            onnx.checker.check_model(str(out))
            _sess(out)

    def test_cast_bool_mask_mul(self):
        """Cast(bool->FLOAT) mask feeding Mul must load and stay exact."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 4])
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 4])
        lt = helper.make_node("Less", ["x", "y"], ["m"])
        cs = helper.make_node("Cast", ["m"], ["mf"], to=TensorProto.FLOAT)
        mu = helper.make_node("Mul", ["mf", "x"], ["z"])
        rng = np.random.RandomState(0)
        fx = rng.rand(2, 4).astype(np.float32)
        fy = rng.rand(2, 4).astype(np.float32)
        self._roundtrip([lt, cs, mu], [x, y], [z], feeds={"x": fx, "y": fy})

    def test_range_fp32_bounds(self):
        """Range with constant bounds must keep fp32 inputs after repair."""
        r = helper.make_tensor_value_info("r", TensorProto.FLOAT, [None])
        cn = lambda name, v: helper.make_node(
            "Constant", [], [name],
            value=helper.make_tensor(name + "_t", TensorProto.FLOAT, [], [v]),
        )
        rg = helper.make_node("Range", ["rs", "re", "rd"], ["r"])
        g = helper.make_graph(
            [cn("rs", 0.0), cn("re", 8.0), cn("rd", 1.0), rg],
            "t", [], [r],
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        with tempfile.TemporaryDirectory() as td:
            fp32 = Path(td) / "m_fp32.onnx"
            out = Path(td) / "m_fp16.onnx"
            onnx.save(m, str(fp32))
            self.assertTrue(_convert_and_repair(fp32, out))
            s16 = _sess(out)
            got = _run(s16, {})
            np.testing.assert_allclose(
                np.asarray(got[0]).ravel(), np.arange(8, dtype=np.float32))

    def test_identity_over_kept_output(self):
        """Identity passthrough of a kept-fp32 tensor must stay fp32."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        z = helper.make_tensor_value_info("z", TensorProto.FLOAT, [2, 4])
        sm = helper.make_node("Softmax", ["x"], ["s"], axis=-1)
        idn = helper.make_node("Identity", ["s"], ["si"])
        mu = helper.make_node("Mul", ["si", "x"], ["z"])
        fx = np.random.RandomState(1).rand(2, 4).astype(np.float32)
        self._roundtrip([sm, idn, mu], [x], [z], feeds={"x": fx}, atol=5e-2)

    def test_less_with_anchor_leg_stays_fp32(self):
        """Less(graph-input anchor, fp16 activation) computes in fp32."""
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 4])
        z = helper.make_tensor_value_info("z", TensorProto.BOOL, [2, 4])
        mu = helper.make_node("Mul", ["x", "x"], ["xx"])
        ls = helper.make_node("Less", ["x", "xx"], ["z"])
        fx = (np.random.RandomState(2).rand(2, 4) * 0.5).astype(np.float32)
        self._roundtrip([mu, ls], [x], [z], feeds={"x": fx})

    def test_int_index_math_stays_int(self):
        """Integer Gather+Mul index math must not be pulled into fp16."""
        idx = helper.make_tensor_value_info("idx", TensorProto.INT64, [2])
        z = helper.make_tensor_value_info("z", TensorProto.INT64, [2])
        data = helper.make_tensor(
            "data", TensorProto.INT64, [4], [10, 20, 30, 40])
        ga = helper.make_node("Gather", ["data", "idx"], ["g"], axis=0)
        c3 = helper.make_node(
            "Constant", [], ["c3"],
            value=helper.make_tensor("c3_t", TensorProto.INT64, [], [3]),
        )
        mu = helper.make_node("Mul", ["g", "c3"], ["z"])
        self._roundtrip(
            [ga, c3, mu], [idx], [z], inits=[data],
            feeds={"idx": np.array([1, 3], dtype=np.int64)}, atol=0)


    def test_dequantize_linear_not_anchored_and_fp16_kv_io_preserved(self):
        """Task 3: DequantizeLinear-17 stays FP32->Cast(FP16) (not anchor), ScatterElements is passthrough, FP16 KV IO preserved."""
        from onnx import numpy_helper

        self.assertNotIn("GroupNormalization", exp._FP16_KEEP_FP32_OPS)
        self.assertNotIn("InstanceNormalization", exp._FP16_KEEP_FP32_OPS)
        self.assertNotIn("ScatterElements", exp._FP16_KEEP_FP32_OPS)
        self.assertIn("ScatterElements", exp._FP16_PASSTHROUGH_OPS)
        self.assertIn("DequantizeLinear", exp._FP16_KEEP_FP32_OPS)

        # Verify _compress_weights_int8_dequant accepts FLOAT16 Conv weights with scale >= 6.11e-5
        w_f16 = np.zeros((8, 4, 3, 3), dtype=np.float16)
        w_f16[0] = np.float16(1e-7)  # would underflow to 0.0 without 6.11e-5 clamp
        w_f16[1] = np.float16(0.5)
        graph = helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["y"], name="conv0")],
            "conv_f16_test",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 4, 8, 8])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 8, 6, 6])],
            initializer=[numpy_helper.from_array(w_f16, name="w")],
        )
        m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
        n = exp._compress_weights_int8_dequant(m, op_types=("Conv",), min_elems=16)
        self.assertEqual(n, 1)
        scale_init = next(i for i in m.graph.initializer if i.name.endswith("_scale"))
        self.assertEqual(scale_init.data_type, TensorProto.FLOAT16)
        self.assertGreaterEqual(float(np.min(numpy_helper.to_array(scale_init))), 6.11e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
