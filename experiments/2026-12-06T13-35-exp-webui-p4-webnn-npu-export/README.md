# `2026-12-06T13-35-exp-webui-p4-webnn-npu-export` — WebUI-P4: WebNN NPU Static-Shape Export Target (`targets.npu` / `webnn`)

- **Experiment ID:** `2026-12-06T13-35-exp-webui-p4-webnn-npu-export` (`WebUI-P4`)
- **Status:** `PLANNED (QUEUED, POST-GOAL)`
- **DAG Dependencies:** `depends_on: ["goal-85hw-80ns"]` *(deferred per `todo.md:444` until post-`85 HW / 80 NS` goal clearance or explicit browser/NPU release slot; independent of `WebUI-P1..P3`)*
- **Baseline Git SHA:** `5f5ba4d` (`master`)
- **Baseline Checkpoint & WebUI Bundle:**
  - **Live WebUI Default:** `iter26b_s2 step_006000_ema.pt` (`web/models/iter26b_s2_6k/manifest.json`) — `NS v0.3 = 55.17`, `24/24 NC PASS`, `HWM = 43.13 / 25.0% CFR`, `delta_hwm_photo = +1.14`, `0/0` trunc. *(When executed post-goal, swap `--ckpt` to the winning post-goal flagship or distilled `edge85m` checkpoint and record its exact PyTorch baseline table in `PLAN.md` before launch.)*
  - **Baseline Browser CPU Target (`targets.cpu`):** `web/models/iter26b_s2_6k/cpu/uni_omr_v2_{encoder,decoder}.onnx` (`int8_dynamic_quint8`, `chunked_sdpa_q = 256`, `200.3 MB` total, WASM SIMD EP).

---

## Summary & Hypothesis

**Single Variable Tested:** Exporting and wiring a **100% static-shape WebNN NPU target** (`targets.npu` in `manifest.json`, resolved to `executionProvider: 'webnn'` by `selectV2Target` in `web/v2_runtime.js`) — combining fixed **aspect-preserving paper-white letterbox encoder shapes** (`static_hw`, `static_k_mem`) with a **static ring-buffer KV-cache decoder** (`(1, self_kv_heads, kv_max_len, head_dim)` updated via opset-17 `ScatterElements`) and **opset-17 quantization** (`int8_dequantize_linear` vs `fp16_mixed`, zero `com.microsoft` contrib ops) — gated by an accuracy calibration check on `suite31_hw` (`90p`) & `OMR-NorthStar v0.3` (`261p`).

**Why We Expect It to Help:** Modern laptop/edge NPUs (Intel OpenVINO NPU, AMD XDNA, Qualcomm Snapdragon QNN/Hexagon, Apple CoreML ANE) exposed via browser **WebNN** (`navigator.ml`) require 100% static tensor shapes to compile a single AOT graph with zero per-step or per-page recompilation. Today, `web/models/iter26b_s2_6k/manifest.json` ships only dynamic `webgpu` (`fp16_mixed`, `390.8 MB`) and `cpu` (`int8_dynamic_quint8`, `200.3 MB`) targets — so devices without discrete WebGPU fall back to slow CPU/WASM SIMD (`1×` baseline). Both `tmp-train/mvd/export_uni_v2_onnx.py` (`_export_npu_target`, `UniOMRv2DecoderNPUONNX`) and `web/v2_runtime.js` (`selectV2Target`, `runV2NpuStaticDecodeLoop`) already implement the core static-graph scaffolding; completing static letterbox preprocessing, WebNN EP session wiring, and strict INT8/FP16 calibration should unlock **`>= 2×` end-to-end speedup over CPU/WASM** while keeping accuracy drift **`<= 0.5 pp`** vs PyTorch across both printed and handwritten OOD benchmarks.

---

## Quick Links

- **Execution Plan, Schemas, Calibration Gate & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Target Code Modules:**
  - `tmp-train/mvd/export_uni_v2_onnx.py` (`UniOMRv2EncoderONNX(static_hw, static_k_mem)`, `UniOMRv2DecoderNPUONNX`, `_export_npu_target`, `_quantize_npu_int8_dequant`, `_convert_fp16_mixed`)
  - `web/v2_runtime.js` (`selectV2Target`, `runV2NpuStaticDecodeLoop`)
  - `web/worker.js` (`detectWebNn`, static letterbox preprocessing for `state.v2Target.staticHw`, ORT Web `webnn` EP creation + graceful fallback)
  - `web/models/iter26b_s2_6k/manifest.json` (and post-goal active model bundle `manifest.json`)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-35-exp-webui-p4-webnn-npu-export.json`
  - Exported NPU ONNX artifacts: `exports/2026-12-06T13-35-exp-webui-p4-webnn-npu-export/`
  - Calibration eval JSONs:
    - `evals/exp_webui_p4_npu_int8_suite31_hw.json` & `evals/exp_webui_p4_npu_int8_northstar_v03.json`
    - `evals/exp_webui_p4_npu_fp16_suite31_hw.json` & `evals/exp_webui_p4_npu_fp16_northstar_v03.json`
