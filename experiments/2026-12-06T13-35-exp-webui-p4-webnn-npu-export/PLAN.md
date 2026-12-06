# PLAN — `2026-12-06T13-35-exp-webui-p4-webnn-npu-export` (`WebUI-P4`)

- **Status:** `PLANNED (QUEUED, POST-GOAL)`
- **DAG:** `depends_on: ["goal-85hw-80ns"]` *(post-goal WebUI/edge deployment track; `todo.md:444`)*
- **Baseline Git SHA:** `5f5ba4d` (`master`)
- **Standard Benchmark Protocol (STRICT):** `suite31_hw` (`90p`, `suite31_hw_manifest.json`) + **OMR-NorthStar v0.3** (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY. Assert `rust_pages == n_pages` (Rust `assembly-serialize.exe --release`, never Python fallback) and `0` missing NC files.

---

## 1. Platform Chosen & Rationale

| Stage | Platform | Precision / EP | Est. Wall-Clock | Est. Cost | Rationale |
|---|---|---|---|---|---|
| **Stage 1 — Static NPU ONNX Export** | **Local Workstation (Ryzen 7 7800X3D, 64 GB RAM, CPU-only)** | Export FP32 → Opset-17 `int8_dequantize_linear` & `fp16_mixed` | `~8–15 min` (both arms) | **`0 CU` ($0)** | `export_uni_v2_onnx.py` forces `CUDA_VISIBLE_DEVICES=""` (CPU-only deterministic export); `TMP`/`TEMP` on `D:\tmp`. |
| **Stage 2 — Accuracy Calibration Gate (`suite31_hw` + `NorthStar v0.3`)** | **Local Workstation (ORT CPU / DirectML / OpenVINO EP) + Optional Local RTX 4080S PyTorch Ref** | Exact exported NPU ONNX graphs (`int8_dequantize_linear` & `fp16_mixed`) | `~45–90 min` per arm (`90p` + `261p` with resumable per-page cache) | **`0 CU` ($0)** | Verifies strict `<= 0.5 pp` drift vs PyTorch FP32/BF16 reference on full OOD benchmarks before shipping. |
| **Stage 3 — Browser WebNN NPU E2E & Speedup Bench** | **WebNN-Capable Client (Edge/Chromium with `navigator.ml` on Windows NPU — Intel/AMD XDNA/Qualcomm QNN — or macOS CoreML ANE)** | ORT Web `executionProvider: 'webnn'` (`deviceType: 'npu'`) vs `wasm` (`targets.cpu`) | `~20 min` (10-page portrait + landscape + dense multi-staff timing suite) | **`0 CU` ($0)** | Measures real browser compile time, zero-recompile invariance, peak memory, and `>= 2×` speedup vs `targets.cpu` WASM SIMD. |

---

## 2. Identifiers for Follow-Up Queries

*(Populate live `taskId`, hardware NPU SKU, browser version, and exact post-goal checkpoint SHA on launch and commit immediately.)*

- **Local Export & Calibration Runs:**
  - `taskId`: `TBD (populate on launch)`
  - Staging & export dir (outside git): `D:\tmp\exp-webui-p4-npu-export\`
  - Local calibration eval JSONs:
    - `D:\tmp\uni-omr-suite31-ood\exp_webui_p4_npu_int8\report.json`
    - `D:\tmp\northstar-eval-runs-v0.3\exp_webui_p4_npu_int8\report.json`
    - `D:\tmp\uni-omr-suite31-ood\exp_webui_p4_npu_fp16\report.json`
    - `D:\tmp\northstar-eval-runs-v0.3\exp_webui_p4_npu_fp16\report.json`
  - Browser WebNN benchmark report: `D:\tmp\exp-webui-p4-npu-export\webnn_bench_report.json`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-35-exp-webui-p4-webnn-npu-export.json`
  - Exported ONNX archive: `exports/2026-12-06T13-35-exp-webui-p4-webnn-npu-export/`
  - Eval JSONs: `evals/exp_webui_p4_npu_{int8,fp16}_{suite31_hw,northstar_v03}.json`

---

## 3. Exact Static Architecture, Ring-Buffer KV Layout & Manifest Schema

### A. Static Letterbox Encoder Shapes (`UniOMRv2EncoderONNX`)
Current live model (`iter26b_s2_6k`, `web/models/iter26b_s2_6k/manifest.json`) uses `aniso_patch_merger: true` (`patch_stride_h = 8`, `patch_stride_w = 16`, `d_model = 768`, `n_heads = 12`, `self_kv_heads = 6`, `cross_kv_heads = 12`, `head_dim = 64`, `n_dec_layers = 12`, `vocab_size = 747`, `mtp_k = 4`, `n_bg_summary = 4`).

| Bucket | Static Input `image` `[B, C, H, W]` | Merged Grid `(H/8, W/16)` (`n_grid`) | `static_k_mem` (`kept + 4 bg`) | Keep Ratio | Role |
|---|---|---|---|---|---|
| **Primary (Portrait Default)** | `[1, 3, 1280, 960]` (`--npu-hw 1280x960`) | `160 × 60 = 9,600` | `2048` (`2044 + 4`) *(or `3072` if dense-page ablation needed)* | `21.3%` (`32.0%` at `3072`) | Default single-graph WebNN NPU bucket (4:3 / A4 portrait scores). |
| **Square Fallback (Ablation Arm)** | `[1, 3, 1280, 1280]` (`--npu-hw 1280x1280`) | `160 × 80 = 12,800` | `3072` (`3068 + 4`) | `24.0%` | Activated only if `1280×960` loses `> 0.5 pp` on landscape pages (`RWP` / landscape HW). |

**Static Letterbox Preprocessing Contract (JS `web/worker.js` & Python calibration parity):**
- Aspect-preserving resize so `scaledW = floor(origW * min(W_st / origW, H_st / origH))`, `scaledH = floor(origH * min(W_st / origW, H_st / origH))` (no anisotropic stretching).
- Pad remaining right/bottom margins to exact `(H_st, W_st)` with **paper-white (`1.0` in `[0, 1]` float32 RGB)** — **NEVER `0.0` black padding**, because `InkTokenRouterV2._compute_ink_and_paper_gate_f32` treats edge-connected dark pixels as desk border and white padding guarantees zero ink saliency (`local_ink == 0`) on padded margins.
- Encoder outputs (`dynamic_axes=None`, 100% static):
  - `cross_k_0..11`: `float32 [1, 12, static_k_mem, 64]`
  - `cross_v_0..11`: `float32 [1, 12, static_k_mem, 64]`

### B. Static Ring-Buffer KV-Cache Decoder Layout (`UniOMRv2DecoderNPUONNX`)
Already scaffolded in `tmp-train/mvd/export_uni_v2_onnx.py:1340-1672` and consumed by `runV2NpuStaticDecodeLoop` in `web/v2_runtime.js:876-1041`:
- **100% Static Inputs (`dynamic_axes=None`, zero ONNX `Loop` ops, zero graph recompiles):**
  - `token_ids`: `int64 [1, static_dec_t]` (`static_dec_t = 1` primary; optional `static_dec_t = 4` speculative follow-up).
  - `step_pos`: `int64 [1]` (monotonic write cursor `0, 1, ..., kv_max_len - 1`).
  - `past_k_0..11`, `past_v_0..11`: `float32 [1, self_kv_heads=6, kv_max_len, head_dim=64]` allocated **once** per page before decode (`kv_max_len = 2048` default = `75.5 MiB` total KV footprint across 12 layers; `kv_max_len = 4096` = `151.0 MiB` ablation if truncation occurs on dense multi-staff pages).
  - `cross_k_0..11`, `cross_v_0..11`: `float32 [1, cross_kv_heads=12, static_k_mem, head_dim=64]`.
- **In-Graph Ring-Buffer Update & Masking:**
  - `write_idx = (step_pos.view(1, 1, 1, 1) + t_arange_i).expand(1, self_kv_heads, T, head_dim)` -> opset-17 `ScatterElements` along axis `2` (`past_ks[idx].scatter(2, write_idx, k)`).
  - Static pure-float32 additive causal + unwritten-slot mask: `causal_bias = clamp(kv_pos_idx - row_pos, 0.0, 1.0) * (-1e9)` (masks both future tokens and unwritten ring-buffer slots `>= step_pos + T`).
  - 4D Q-fold GQA (`_gqa_sdpa_qfold`) with `n_rep_self = 12 / 6 = 2` (zero K/V copy/expand).
- **100% Static Outputs:**
  - `logits`: `float32 [1, T, 747]`
  - `mtp_logits_0..2`: `float32 [1, T, 747]`
  - `present_k_0..11`, `present_v_0..11`: `float32 [1, 6, kv_max_len, 64]` (passed back directly as `past_k_*/past_v_*`, zero CPU copies).
  - `text_gate_prob`: `float32 [1, T]` (`has_text_mode_gate: true`).

### C. Target `manifest.json` Schema (`targets.npu` / `executionProvider: 'webnn'`)
Matches `export_uni_v2_onnx.py:2856-2878` and `selectV2Target` in `web/v2_runtime.js:49-72, 204-219`:

```json
{
  "targets": {
    "npu": {
      "target": "npu",
      "execution_provider": "webnn",
      "encoder_file": "npu/uni_omr_v2_encoder.onnx",
      "decoder_file": "npu/uni_omr_v2_decoder.onnx",
      "encoder_bytes": 0,
      "decoder_bytes": 0,
      "total_bytes": 0,
      "d_model": 768,
      "n_heads": 12,
      "n_kv_heads": 6,
      "self_kv_heads": 6,
      "cross_kv_heads": 12,
      "head_dim": 64,
      "n_dec_layers": 12,
      "mtp_k": 4,
      "static_hw": [1280, 960],
      "static_k_mem": 2048,
      "static_dec_t": 1,
      "kv_max_len": 2048,
      "kv_mode": "static_ring_buffer",
      "letterbox_pad_value": 1.0,
      "quant_format": "int8_dequantize_linear",
      "has_text_mode_gate": true
    }
  }
}
```

### D. Scoped Code Changes Before Launch
1. **`tmp-train/mvd/export_uni_v2_onnx.py`:**
   - Add `--npu-quant {int8_dequant,fp16_mixed,fp32}` option to `_export_npu_target` so both `int8_dequantize_linear` (Arm A) and `fp16_mixed` (Arm B) can be exported cleanly with zero `com.microsoft` contrib ops; include `"execution_provider": "webnn"` and `"letterbox_pad_value": 1.0` in the emitted `targets.npu` manifest entry.
   - Add a static-shape / zero-contrib-op assertion test in `tmp-train/mvd/test_export_uni_v2_onnx.py` verifying every input/output dim is a concrete integer (`dim_value > 0`, no `dim_param`) and `domain == ""` (opset-17 standard ops only).
2. **`web/worker.js` & `web/v2_runtime.js`:**
   - Add paper-white (`1.0`) aspect-preserving `letterboxToStaticHw(imageData, staticHw)` preprocessing when `state.v2Target?.staticHw` is non-null.
   - Wire ORT Web `webnn` EP creation (`executionProviders: [{ name: 'webnn', deviceType: 'npu', powerPreference: 'default' }, 'wasm']`) when `selected.executionProvider === 'webnn'`, with automatic fallback to `targets.cpu` (`wasm`) if WebNN session creation or warmup throws.
   - Expose `'webnn'` / `'npu'` in the WebUI backend/precision selector when `capabilities.webnn && manifest.targets.npu` is present.
3. **Python Calibration Harness (`tmp-train/mvd/eval_uni_v2_onnx_npu.py` or flag in existing eval runners):**
   - Run exact static-letterbox + ring-buffer KV ONNX inference over `suite31_hw` (`90p`) and `OMR-NorthStar v0.3` (`261p`) with per-page checkpointing/resume so calibration is apples-to-apples with PyTorch `eval_uni_suite31.py` and `eval_northstar_runner.py`.

---

## 4. Required Data & Baseline Checkpoints

- **Checkpoint (`--ckpt`):**
  - Current reference: `D:\tmp\iter26b-s2-milestones\step_006000_ema.pt` (`web/models/iter26b_s2_6k/`, `NS v0.3 = 55.17`, `24/24 NC PASS`).
  - Post-goal execution: substitute the winning post-goal flagship or distilled `edge85m` checkpoint and record its exact PyTorch reference metrics before running calibration.
- **Calibration & Parity Datasets (Eval-Only, Permissive/Internal Eval Standard):**
  - `suite31_hw`: `D:\tmp\suite31_hw\suite31_hw_manifest.json` (`45` pieces × `clean` + `photo` = `90` pages; `31` printed + `14` real HW).
  - **OMR-NorthStar v0.3:** `261` pages (`CDR` / `RWP` / `ALS` / `HWM` + `24/24` Negative Controls), `--no-strict-validate` on `dev-v1`, Rust `assembly-serialize.exe --release`.
- **Training Data:** None (pure export + calibration + browser runtime experiment; zero training steps).

---

## 5. Exact Launch Commands

### Step 1 — Unit Tests & Static NPU Export (Local CPU, PowerShell)
```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"

# 1. Verify opset-17 static-shape & parity unit tests first
.\.venv\Scripts\python.exe -m pytest tmp-train\mvd\test_export_uni_v2_onnx.py -q
node --test web\v2_runtime.test.mjs

# 2. Export Arm A: NPU static INT8 DequantizeLinear (opset-17, zero contrib ops)
.\.venv\Scripts\python.exe -u tmp-train\mvd\export_uni_v2_onnx.py `
  --ckpt D:\tmp\iter26b-s2-milestones\step_006000_ema.pt `
  --out-dir D:\tmp\exp-webui-p4-npu-export\armA_int8 `
  --targets npu `
  --opset 17 `
  --npu-hw 1280x960 `
  --npu-k-mem 2048 `
  --npu-kv-max-len 2048 `
  --npu-dec-t 1 `
  --npu-quant int8_dequant

# 3. Export Arm B: NPU static FP16 Mixed (fallback if INT8 drift > 0.5 pp)
.\.venv\Scripts\python.exe -u tmp-train\mvd\export_uni_v2_onnx.py `
  --ckpt D:\tmp\iter26b-s2-milestones\step_006000_ema.pt `
  --out-dir D:\tmp\exp-webui-p4-npu-export\armB_fp16 `
  --targets npu `
  --opset 17 `
  --npu-hw 1280x960 `
  --npu-k-mem 2048 `
  --npu-kv-max-len 2048 `
  --npu-dec-t 1 `
  --npu-quant fp16_mixed
```

### Step 2 — Calibration Gate on `suite31_hw` & `OMR-NorthStar v0.3` (Resumable)
```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"

# Arm A (INT8 DequantizeLinear) — suite31_hw (90p) + NorthStar v0.3 (261p, 24/24 NC)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_v2_onnx_npu.py `
  --model-dir D:\tmp\exp-webui-p4-npu-export\armA_int8 `
  --suite31-manifest D:\tmp\suite31_hw\suite31_hw_manifest.json `
  --suite31-out D:\tmp\uni-omr-suite31-ood\exp_webui_p4_npu_int8 `
  --northstar-out D:\tmp\northstar-eval-runs-v0.3\exp_webui_p4_npu_int8 `
  --no-strict-validate --resume

# Repeat for Arm B (FP16 Mixed) -> exp_webui_p4_npu_fp16
```

### Step 3 — Browser WebNN NPU E2E Latency & Zero-Recompile Verification
Serve `web/` locally (`npx serve web` or `python -m http.server`) on a WebNN NPU-capable browser (Edge/Chromium with `navigator.ml`) and run the 10-page timing harness comparing `?backend=webnn` (`targets.npu`) vs `?backend=cpu` (`targets.cpu`, WASM SIMD), recording:
- Cold session compile time (ms) & warm per-page encode/decode time (ms)
- Speedup ratio `T_cpu_wasm / T_webnn_npu` across portrait, landscape, and multi-staff pages
- Graph recompile count (must be `0` after session init) and peak browser tab memory (MB)

---

## 6. Checkpointing, Resumability & HF Sync Plan

- **Export Artifacts:** Atomic `.tmp` -> `os.replace` writes under `D:\tmp\exp-webui-p4-npu-export\`; never commit `.onnx` weights to git.
- **Resumable Calibration Eval (`--resume`):** Persist per-page predicted `.bekern` + `.musicxml` outputs every page (and sync summary JSONs every `<= 15 min` / 25 pages to `gregoreesmaa/sheet-music-converter-omr` under `evals/exp_webui_p4_*` + `runs/2026-12-06T13-35-exp-webui-p4-webnn-npu-export.json`) so an interrupted calibration sweep resumes cleanly from the last completed page with zero lost work.
- **Resume Command:** Re-run the exact Step 2 command with `--resume` (skips any page whose output `.bekern` + `.musicxml` already exists on disk).

---

## 7. Evaluation Gate & Hard Decision Tree

### Primary Metrics & Gates (Apples-to-Apples vs PyTorch Reference & `targets.cpu` WASM)
1. **Accuracy Parity Gate (`suite31_hw` `90p`):**
   - `|Strict Note F1 (NPU) - Strict Note F1 (PyTorch)| <= 0.5 pp` across `printed_clean`, `printed_photo`, `hw_clean`, `hw_photo`, and `HW11_valid`.
2. **Accuracy Parity Gate (`OMR-NorthStar v0.3` `261p`):**
   - `|NS v0.3 (NPU) - NS v0.3 (PyTorch)| <= 0.5 pp`, `24/24 NC PASS` (zero missing NC files), `rust_pages == n_pages`, and no individual pillar (`CDR`, `RWP`, `ALS`, `HWM`) drifts by `> 1.0 pp`.
3. **Speedup & Stability Gate (Real WebNN NPU Browser):**
   - End-to-end per-page latency **`>= 2.0×` faster** than `targets.cpu` (WASM SIMD `int8_dynamic_quint8`).
   - **Zero** graph recompiles across variable-aspect pages, **zero** unhandled WebNN EP crashes, and clean automatic fallback to `wasm` when `navigator.ml` / NPU is absent.

### Hard Decision Tree (`PROMOTE / ITERATE / DISCARD`)

- **`PROMOTE`** *(merge & ship `targets.npu` in `manifest.json` + WebUI)* if **ALL** of the following hold for Arm A (`int8_dequantize_linear`) or Arm B (`fp16_mixed`, preferring Arm A if both pass due to `~2×` smaller footprint):
  1. Both `suite31_hw` (`90p`) and `OMR-NorthStar v0.3` (`261p`) drift are **`<= 0.5 pp`** vs PyTorch reference, with **`24/24 NC PASS`** and `rust_pages == n_pages`.
  2. Real WebNN NPU browser inference achieves **`>= 2.0×` speedup** over `targets.cpu` WASM SIMD with `0` recompiles and verified graceful fallback.
  - *Action:* Publish `npu/uni_omr_v2_{encoder,decoder}.onnx` to the active WebUI model bundle & HF Hub, update `manifest.json` with `targets.npu` (`execution_provider: 'webnn'`), merge `web/worker.js` + `export_uni_v2_onnx.py` changes, run full tests, commit & push.

- **`ITERATE`** *(spawn targeted follow-up `depends_on: ["2026-12-06T13-35-exp-webui-p4-webnn-npu-export"]`)* if **ANY** of the following occur:
  1. **INT8 Drift Only (`Arm A > 0.5 pp`, `Arm B <= 0.5 pp`):** If Arm B (`fp16_mixed`) passes accuracy & speedup but exceeds target download size, spawn a follow-up for **mixed-precision sensitive-layer sensitivity calibration** (keep router/lm_head/cross_attn in FP16, rest INT8 `DequantizeLinear`) or **QAT / SmoothQuant**.
  2. **Letterbox / `k_mem` / `kv_max_len` Truncation Bottleneck (`1280×960` or `kv_max_len=2048` causes `> 0.5 pp` loss on landscape or dense multi-staff pages):** Spawn a follow-up testing `1280×1280` + `static_k_mem = 3072` and/or `kv_max_len = 4096` (or dual portrait/landscape buckets `1280×960` + `960×1280`).
  3. **Speedup `1.2× – 1.99×` (Below `2.0×` Gate) due to `T=1` Decode Overhead:** Spawn a follow-up enabling **`--npu-dec-t 4`** (static MTP-4 speculative verification on NPU) or YOCO-CLA bank sharing to cut decoder NPU dispatches by `~2.5×`.
  4. **WebNN Operator Partitioning / CPU Fallback on Specific Ops (e.g., `ScatterElements` or `TopK`):** Diagnose with ORT Web profiling, replace the offending op with WebNN-native equivalents (e.g., static one-hot mask blend for KV write instead of `ScatterElements`), and re-run.

- **`DISCARD`** *(close cleanly, do NOT ship `targets.npu` in `manifest.json`)* if **ANY** of the following hold:
  1. Both `int8_dequantize_linear` and `fp16_mixed` fail WebNN NPU compilation or partition `> 50%` of compute back to CPU, yielding **`< 1.2×` speedup** over `targets.cpu` WASM SIMD even after operator-level check.
  2. Even static FP16 at `1280×1280` / `k_mem=3072` / `kv_max_len=4096` exhibits irreconcilable `> 1.5 pp` accuracy loss vs PyTorch or breaks `24/24 NC PASS`.
  - *Action:* Document root cause & WebNN EP limitations in `OUTCOME.md`, keep `targets.npu` omitted from production `manifest.json`, and retain `WebGPU` + `WASM SIMD` as the supported browser backends until WebNN EP matures.
