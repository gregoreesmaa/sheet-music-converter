# UniOMR — Unified On-Device Full-Page Optical Music Recognition

**Code:** [`tmp-train/mvd/uni_omr_v2.py`](../tmp-train/mvd/uni_omr_v2.py) · **RLVR-Next:** [`tmp-train/mvd/train_grpo_rlvr.py`](../tmp-train/mvd/train_grpo_rlvr.py) · **FSA Grammar:** [`tmp-train/mvd/bekern_full.py`](../tmp-train/mvd/bekern_full.py) · **Evaluators:** [`tmp-train/mvd/eval_uni_suite31.py`](../tmp-train/mvd/eval_uni_suite31.py) · [`tmp-train/mvd/eval_uni_northstar_infer.py`](../tmp-train/mvd/eval_uni_northstar_infer.py) · **Design Spec:** [`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](superpowers/specs/2026-12-13-practical-edge-omr-library-design.md)

`UniOMR` is a single-stage optical music recognition and score-intelligence model that reads printed scores, phone photos, archival scans, and handwritten manuscripts directly—without a Stage-1 staff cropper—emitting 4-layer `bekern-full` (`<sys>`-delimited) notation plus structured layout/OCR-need diagnostics for `.mscz`, MusicXML 3.1, and `ScoreConversionResponse` JSON output.

---

## 1. Current Production Architecture (`UniOMR-v2` `pro200m`, `198.8M`)

Deployed today in [`web/models/iter27_s2_6k/`](../web/models/iter27_s2_6k/) (`iter27_s2 step_006000_ema.pt`: **`117.82 MB`** `int4_sym_b64` WebGPU / **`200.86 MB`** `int8_dynamic_quint8` CPU; live WebUI default) and [`tmp-train/mvd/uni_omr_v2.py`](../tmp-train/mvd/uni_omr_v2.py) (`iter16_pro200m` family):

```text
Input RGB (B, 3, H, W)  [dynamic aspect ratio, up to max_dim=1408/1536]
   │
   ▼
Anisotropic Conv Backbone + PatchMerger1x2
   ├─ Stages: backbone_channels=(64, 128, 240, 448), blocks=(1, 2, 3, 3), expand=2.0
   └─ Output grid: /8 vertical × /16 horizontal → d_model=768
   ▼
InkTokenRouterV2 + FourierCoordMLP
   ├─ 31×31 local high-pass ink prior + learned saliency head (BCE supervised)
   ├─ Dynamic top-k ink tokens + n_bg_summary=4 learned background summary tokens
   └─ AspectNormalizedRoPE2D + pos2d + FourierCoordMLP (coord_dim=16, hidden=128, n_freqs=16)
   ▼
Sparse Global Encoder (0 axial + 8 global layers, d_model=768, n_heads=12, n_kv_heads=6, ffn_mult=3.5)
   ├─ n_register_tokens=8
   └─ Aux Heads: SysYHead (training-only) + SysCountHead (eos/early-stop guard)
   ▼
YOCO-CLA Decoder (12 layers, d_model=768, dec_ffn_mult=3.5, yoco_self_kv_heads=6)
   ├─ YOCO cross-KV banks: (0, 3, 7) with yoco_cross_kv_heads=12
   ├─ ResFormer v_res + DiffCrossAttn + CoordKey-CA (ca_xy_stats)
   ├─ Fused 1006-Token Vocab: 747 music + 259 inline ModeGate UTF-8 Layer-3 text spans (p >= 0.75)
   ├─ Chained MTP-4 speculative heads (disabled on ModeGate switch tokens)
   └─ BD3 aux repair head (training-only when stripped)
   ▼
bekern-full + <sys>  ──▶  mscz-rs (assembly-serialize / mscz_wasm.wasm)  ──▶  .mscz / MusicXML 3.1
```

---

## 2. Active Flagship Target (`UniOMR-144M` Unified Two-Gear Edge Architecture, Spec Final v14)

Phase 4 transitions from monolithic `1536 px` `pro200m` (`198.8M`) to **`v3_rebalanced_140m`** (**`~141M` deployed params** after `strip_aux_heads(strip_bd3=True)` removes the `2.43M` `bd3_repair_head`). One single model serves both browser (`WebGPU` / `WebNN` / `WASM`) and native app (`CoreML ANE` / `Qualcomm QNN` / `DirectML`) runtimes.

### 2.1 Adaptive Two-Gear Native-Acuity Buckets (`14.5–16 px/sp`)

Using [`tmp-train/mvd/staff_space_norm.py`](../tmp-train/mvd/staff_space_norm.py) (`12 ms` CPU, `0/24` NC false splits), pages are scaled uniformly anchored at top-left `(0, 0)` with `#ffffff` right/bottom padding and routed by orientation (`H >= W` vs `W > H`) and fitted staff spacing `sp_at_B = sp_px * min(H_b / H, W_b / W)`:

| Gear & Static Bucket | Trigger Condition | Static Canvas `(H × W)` | Stage-1 / Stage-2 FP16 Buffer (`<= 72 MiB`) | Routed `k_cap` (`K_total <= 4096`) | Scale `s` |
|---|---|---|---|---|---|
| **Gear 1 — `B1`** | `H >= W` and (`conf < 0.25` or `sp_px <= 0` or `sp_at_B1 >= 9.5`) | `1408 × 1024` | `44.00 MiB` / `41.25 MiB` | `3072` | `min(16.0/sp_px or 1.0, 1408/H, 1024/W)` |
| **Gear 1 — `B2`** | `H >= W` and `sp_at_B1 < 9.5` and `sp_at_B2 >= 9.5` | `1664 × 1152` | `58.50 MiB` / `54.84 MiB` | `4096` | `min(16.0/sp_px, 1664/H, 1152/W)` |
| **Gear 1 — `B3`** | `W > H` and (`conf < 0.25` or `sp_px <= 0` or `sp_at_B3 >= 9.5`) | `1152 × 1664` | `58.50 MiB` / `54.84 MiB` | `4096` | `min(16.0/sp_px or 1.0, 1152/H, 1664/W)` |
| **Gear 2 — `Thumb` + `B4p`** | `H >= W` and `sp_at_B2 < 9.5` *(8–30st dense portrait)* | `Thumb`: `512 × 512`<br>`B4p`: `896 × 2496` | `Thumb`: `8.00 MiB`<br>`B4p`: **`68.25 MiB`** / `63.98 MiB` | `512 + 3072 = 3584` | `s_gear2 = min(14.5 / sp_px, 2496 / W)` |
| **Gear 2 — `Thumb` + `B4l`** | `W > H` and `sp_at_B3 < 9.5` *(wide landscape scores)* | `Thumb`: `512 × 512`<br>`B4l`: `704 × 3072` | `Thumb`: `8.00 MiB`<br>`B4l`: `66.00 MiB` / `61.88 MiB` | `512 + 3072 = 3584` | `s_gear2 = min(14.5 / sp_px, 3072 / W)` |

- **Gutter-Partitioned Band Planner & Two-Mode Stitcher (`band_tiler.py`):**
  - Splits systems along whitespace gutters (`gap > 2.5 * sp_px` without continuous left-edge barline/bracket ink; fallback `1.65×` intra-system pitch).
  - **Mode A (Vertical `<staff>` Zipper):** Tall systems (`height > H_b4`) tile internally with `1–2` overlap staves; monotonic DP over overlap duration/note LCS + per-barline `ca_xy_stats` `E[x]` merges measures, prunes discarded-overlap Layer-3 spans prior to `@i_global` remapping, emits system-opening `<tempo>`/`<reh>` marks in standalone unanchored spans, and deduplicates `<sys_lyr>` by `(verse, @i_global)`.
  - **Mode B (Temporal `<sys>` Stitcher):** Whole systems (`height <= H_b4`) group with `>= 1`-system overlap and stitch via `ca_xy_stats` `[y_p10, y_p90]` bounds (`0` strophic/ostinato deletions).
- **Padding Hygiene, `scale_id` & FP32 `ca_xy_stats`:**
  - `content_hw_px` zeros `bright_f` outside unpadded pixels *before* cumulative sums in `_compute_ink_and_paper_gate`, masks out padding tokens, and normalizes `(y_local, x_local)` strictly to `[0, 1]` before affine `y_page` mapping.
  - Zero-initialized `scale_id_emb(2, 768)` and `scale_id_coord_emb(2, 128)` distinguish page-global views (`scale_id=0`: Gear 1 & `Thumb`) from `Gear-2 Band_m` (`scale_id=1`).
  - `coord_moments_fg: float32[1, K_mem, 5]` masks `Thumb` and `bg_tokens` to `0.0` so `ca_xy_stats: float32[1, T, 4]` tracks spatial moments strictly over `Band_m` foreground ink tokens.

### 2.2 Rebalanced `144M` Backbone, Encoder, Decoder & `750 + 259 = 1009` Vocab

- **Safari-Safe High-Capacity Stem:** `backbone_channels = (64, 192, 320, 512)`, `stage_expand = (1.0, 1.25, 2.0, 2.0)` (`<= 32 B/px` FP16 across all 4 stages), split even/odd `_patch_merger_4d_onnx` (`PatchMerger1x2`) RMSNorm (`51.19 MiB` vs `102.38 MiB` FP32 `Pow`/`ReduceMean`), and strictly `<= 4D` `p2_subpatch_pack` horizontal+vertical packing (`12.80 MiB` FP16). Peak conv buffer on `B4p` is **`68.25 MiB`** (`<= 72.0 MiB` iOS Safari single-buffer cap).
- **Encoder & Detached OCR-Need Flagger:** `0` axial + `8` global layers (`max_mem_tokens = 4096`, `Q_pad = 4352` Python-unrolled `chunk_q = 256` SDPA at `48.10 MiB` peak Softmax, `n_register_tokens = 8`, `--mixstyle-prob 0.0`, `SysYHead` training-only, `Band_m`-scoped `SysCountHead`). A detached `<0.4M` **`ProseLayoutHead`** (`p3.detach()`) predicts normalized boxes across **11 semantic classes** (`title`, `subtitle`, `composer`, `lyricist_arranger`, `part_label`, `section_header`, `tempo_prose`, `verbal_directive_comment`, `copyright_footer`, `lyric_block`, `page_number`) + `orientation_deg ∈ {0, 90, 270}`, feeding `ocr_regions[]` + `extractCleanOcrCrop` and `splitAndStitchPacketPages` (auto multi-part PDF splitting + `tacet_sheet` handling).
- **8-Layer YOCO-CLA 4D-GQA Decoder (`750 + 259 = 1009` Fused Transient-KV Vocab):** `d_model = 768`, `dec_ffn_mult = 2.0`, `yoco_self_kv_heads = 6`, `yoco_cross_kv_heads = 6` (lowered strictly in `<= 4D` via `_gqa_sdpa_qfold`), `yoco_cross_banks = (0, 1, 3, 4, 6, 7)`, `deepstack_bank_map = (0, 0, 1, -1, -1, -1)`, `ResFormer v_res`, `DiffCrossAttn`, `CoordKey-CA`, `ModeGate` (`p >= 0.75`), and Chained `MTP-4`. Non-shifting vocab append `747..749` adds `<prev_state>` / `</prev_state>` (`LAYER_PROMPT_ONLY = -2`, cross-page `<staff>`-delimited carryover) and `<partial_bar>` (`749`, `TOKEN_LAYER_ID = 0`).
- **Monotonic Bar Verifier & Literal Errata Isolation (`BarAnchorMonitor`):** Runs inside the `MTP-4` verification loop (`in_leading_bar_header` `BarAnchor`), triggers bar-local KV rewind on meter/staff/`>= 24`-semitone errors, and preserves genuine printed errata verbatim inside isolated numbered `actual_beats` measures flagged with `"printed_meter_mismatch"`.

### 2.3 Surgical Warm-Start & Edge ONNX Exports

- **Surgical Warm-Start (`project_iter29_to_v3_140m.py`, `cos_sim = 0.81–0.99` at Step 0):**
  - Copies global encoder layers, router, `FourierCoordMLP`, embeddings, `lm_head`s, `ModeGate`, and `MTP-4` 1-to-1; expands `register_tokens` `4 → 8`; places expanded Stage-2/3/4 conv channels per `GroupNorm(16)` group and selects Stage-1/2 `pw1/pw2` via structured channel importance `topk`.
  - Maps pair-aligned decoder layers `[0, 1, 2, 3, 8, 9, 10, 11] → [0..7]`, broadcasts teacher cross-KV banks `0 → (0, 1)`, `3 → (3,)`, `7 → (4, 6, 7)` using per-pair **Orthogonal Procrustes** rotation before `(2h, 2h+1)` MHA→GQA averaging, sets `S[1].cross_attn.v_res_alpha = -20.0`, and prunes `SwiGLU` `2688 → 1536` via structured neuron importance.
- **Target Bundles:**
  - **WebGPU (`<= 90 MB`, `~84.5 MB` OMR + `1.2 MB` `mscz_wasm.wasm`):** Opset-19 `fp16_int4` W4A16 (`DequantizeLinear-19`, `ir_version=9`, `manifest.json` `schema_version: 3`, `shader-f16` + `isSymmetricInt4` guard, `<= 72.0 MiB` Safari single buffer, `<= 260 MB` worker peak RAM via OPFS chunk streaming & vendored `./vendor/{ort,pdfjs}` + `web/sw.js`).
  - **Native / WebNN NPU (`<= 155 MB` CoreML ANE / QNN / DirectML / WASM fallback):** Opset-17 `FLOAT16`-internal static buckets (`npu_stem_router_{B1,B2,B3,Thumb,B4p,B4l}.onnx` + host `argpartition`/`p10_masked` & 4-row masked softmax + `npu_global_enc_{K512,K3072,K4096}.onnx` + `npu_decoder_K4096_T4.onnx` with `kv_buf_len = 4224`, `static_dec_t = 4` `MTP-4`, `INT32` indices, deduplicated `stem_weights.bin` & `enc_weights.bin`, zero `TopK`/`Loop`, `<= 280 MB` worker RAM).

---

## 3. Training, Evaluation & Windows RTX 4080 SUPER Guide

### 3.1 Critical Runtime & Calendar Rules
- **December 2026 Calendar Compute Rule:** `0.00` Colab CU burn during December 2026 (preserve all `301.79 CU` untouched). Train and ablate on **Local RTX 4080 SUPER (`16 GB` WDDM, `--no-cudnn` + CUTLASS SDPA + `--grad-checkpoint`, `~7.36–8.65 GiB <= 13.5 GiB` VRAM)** and **Kaggle (`30h/wk` free `2×T4` FP16 + 30 CPU shards)**. Colab A100/H100 bursts unlock January 2027+.
- **Windows + RTX 4080 SUPER Gotchas (Do Not Regress):**
  1. Always pass **`--no-cudnn`** and omit `--channels-last` on variable `(H, W)` multi-scale full-page training runs on Windows cuDNN 9.10 (avoids `~5.12 s`/shape `convolution_backward` CPU stalls = `33.3×` faster).
  2. Keep **CUTLASS `EFFICIENT_ATTENTION`** for SDPA (never force `CUDNN_ATTENTION`, which causes a `49×` stall on variable `(mem, T)` batches).
  3. Never call `.pin_memory()` inside `ThreadPoolExecutor` background threads on Windows WDDM (`cudaHostAlloc` takes a global driver lock).
  4. Launch Python GPU jobs unbuffered (`.\.venv\Scripts\python.exe -u`) and keep VRAM `< 14 GB`.

### 3.2 Benchmark & Verification Commands

```bash
# suite31_hw (45 pieces, 90 pages: 31 printed + 14 real historical HW)
.\.venv\Scripts\python.exe tmp-train/mvd/eval_uni_suite31.py \
    --ckpt D:/tmp/iter29-milestones/step_004000_ema.pt \
    --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json \
    --max-dim 1408 --max-len 4096 --use-grammar --use-mtp-spec --no-cudnn --device cuda \
    --out D:/tmp/uni-omr-suite31-ood/iter29_4k.json

# OMR-NorthStar v0.3 (261 pages, 24/24 negative controls, Rust assembly-serialize)
.\.venv\Scripts\python.exe tmp-train/mvd/eval_uni_northstar_infer.py \
    --ckpt D:/tmp/iter29-milestones/step_004000_ema.pt \
    --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json \
    --pred-dir D:/tmp/northstar-eval-runs-v0.3/iter29_4k/musicxml \
    --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --no-cudnn --device cuda

.\.venv\Scripts\python.exe tmp-train/mvd/eval_northstar_runner.py \
    --manifest D:/tmp/northstar-eval-pack-v0.3/manifest.json \
    --pred-dir D:/tmp/northstar-eval-runs-v0.3/iter29_4k/musicxml \
    --system-name iter29_4k --no-strict-validate \
    --out D:/tmp/northstar-eval-runs-v0.3/iter29_4k/report.json
```

---

## 4. Measured Benchmarks (`OMR-NorthStar v0.3` & `suite31_hw`)

| Checkpoint | Role / Recipe | NorthStar `NS` | `M_geom` | `Tier-W` | `CDR` | `RWP` | `ALS` | `HWM` (`CFR`) | `NC` (`NMHR`) | `suite31_hw` PR (`C/P`) | `suite31_hw` `HW11v` (`C/P`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iter27_s2 6k` EMA** | **Live WebUI Default (`117.8 MB` W4A16)** | **`59.88`** | **`71.19`** | `65.26` | `78.13` | `78.56` | **`90.09`** (`0.0%`) | `46.46` (**`15.0%`**) | **`24/24` (`0.0%`)** | `0.9428` / `0.9410` | `0.5792` / `0.4937` |
| **`iter29_s2 4k` EMA** | **ATH HW & `HWM Q`** *(pre-`f40ffea`/`Resume-1`)* | `57.32` | `71.10` | — | — | `77.33` | `88.74` (`0.0%`) | **`48.72`** (`25.0%`) | **`24/24` (`0.0%`)** | `0.9413` / `0.9398` | **`0.6425` / `0.5780`** |
| **`EXP-L5c 400`** | RLVR `v23` Dr. GRPO on `iter26b 4k` | `58.29` | `70.27` | `64.93` | `79.72` | `79.39` | `89.07` (`2.3%`) | `43.26` (**`15.0%`**) | **`24/24` (`0.0%`)** | `0.9431` / **`0.9422`** | `0.5233` / `0.4699` |
| **`EXP-L6b 400` EMA** | `RLVR-Next` Pure-HW (`200_ema` `HW11v` `0.5581/0.5015`) | `57.75` | `70.81` | **`65.74`** | **`79.91`** | **`79.48`** | `89.48` | `44.23` (`20.0%`) | **`24/24` (`0.0%`)** | **`0.9436` / `0.9422`** | `0.5451` / `0.4933` |
| **`iter26b_s2 6k` EMA** | Pure-SFT Base (`delta_hwm_photo = +1.14`) | `55.17` | `69.70` | `65.42` | — | — | — | `43.13` (`25.0%`) | **`24/24` (`0.0%`)** | `0.9431` / `0.9412` | `0.5459` / `0.4362` |
| **`EXP-L5b 200`** | `v23` Dr. GRPO on `iter25_s2 6k` | `55.06` | `69.91` | `65.10` | `79.95` | `79.26` | `89.75` | `41.99` (`25.0%`) | **`24/24` (`0.0%`)** | — | `0.5252` / `0.4658` |
| **`EXP-L3 400`** | Legacy `iter23_s2` RLVR WebUI Baseline | `55.77` | — | `57.71` | — | — | — | `42.27` (`15.0%`) | `22/24` *(NC-FAIL)* | **`0.9739` / `0.9477`** | `0.5212` / `0.4368` |

---

## 5. Compact Historical Milestone Summary

- **Iter 5–6 (`43.5M`, `182` vocab):** Proved single-stage full-page OMR (`PR 0.7014 / 0.7213`), diagnosed `1 - luma` router border inversion, `128×` `pos2d` aliasing, `CHORD` FSA infinite loops, and `80.8%` `hw-sim-v03` barline corruption.
- **Iter 15–19 (`pro200m`, `746/747` `bekern-full`):** Introduced `PatchMerger1x2` (`8×16` anisotropic), `InkTokenRouterV2`, `FourierCoordMLP`, YOCO-CLA + `ResFormer v_res` + `DiffCrossAttn` + `CoordKey-CA`, Chained `MTP-4`, `<schema:*>` unannotated-layer CE masking (curing Iter 14's `43.9%` false-negative poisoning), and `ModeGate` inline UTF-8 Layer-3 text.
- **RLVR-Next (`EXP-L1..L6b`):** Demonstrated strong RLVR boosts on `iter23..iter26b` (`400`-step hard cap), while `EXP-L6c` / `EXP-L5d` proved post-WSD proxy RLVR degrades cooled `NS ~60` SFT checkpoints (`iter27_s2 6k`).
- **Architectural Eliminations (`EXP-Z0`, `EXP-V3-01..05`):** `EXP-Z0` proved `InkTokenRouterV2` + `PatchMerger1x2` beats both router-less Pure-CE (`-6.1 NS`) and `SigLIP2-NaFlex` (`-52.4 pp`). `EXP-V3-01` proved `v3_rebalanced_140m` beats `198.5M` `pro200m` across every `suite31_hw` slice while being `27.3%` smaller and `+50–61%` faster.
- **Iter 25–29 (`VARIANCE.md v4/v5` & `Font10x`):** Scaled commercial-clean training across `62` SMuFL × `115` text fonts, `mask_expressive_ce` (`8a03879`), and visual `SysYHead` targets, pushing `iter27_s2 6k` to `NS = 59.88` and `iter29_s2 4k` to `HW11v = 0.6425 / 0.5780` (`HWM Q = 48.72`).
