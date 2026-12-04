# PLAN — EXP-A05: `SysZoomROI` Differentiable `P2/P3` High-Res System-Zoom (`2026-12-04T09-15-exp-a05-syszoom-roi-align`)

- **Experiment ID:** `EXP-A05` (`2026-12-04T09-15-exp-a05-syszoom-roi-align`)
- **Tier:** Tier 1 — High-Resolution Per-System Visual Grounding (`+4.2M` params on `UniOMRv2` `pro200m`)
- **Status:** `PLANNED (BLOCKED ON EXP-A04 — OR READY FOR PHASE-0 GT-BOX ISOLATION)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** **`EXP-A04`** (`SystemLayoutDetector` predicted system boxes `(y_top, y_bot, x_l, x_r, S_k)`); **Phase-0 isolation** can run immediately using GT system boxes to measure pure zoom headroom decoupled from detector error.
- **Benchmark Anchor (STRICT):** **NorthStar v0.3 (`261p`, `24/24` NC)** + **`suite31_hw` (`90p`, `clean` + `photo`) ONLY**.

---

## 1. Hypothesis & Architectural Mechanism

Even with `PatchMerger1x2` (`/8 × /16` effective memory stride), full-page `1536px` encoding leaves dense handwritten manuscripts, crowded orchestral pages (`S_k >= 6`), and phone-photo perspectives starved of fine vertical pitch/accidental/dot/beam resolution — yet `AnisotropicMusicBackbone` (`tmp-train/mvd/uni_omr_v2.py`) **already computes high-resolution `p2 (/4, 128ch)` and `p3 (/8, 240ch)` feature maps** on every forward pass before pooling/routing. **EXP-A05 (`SysZoomROI`, `+4.2M` params)** harvests those existing high-res feature pyramids per active system using a strictly **ONNX/WebGPU-safe** differentiable ROI-Align path:

1. **ONNX/WebGPU-Safe `F.grid_sample` System ROI-Align (`0` custom CUDA ops):**
   - Given the active system's normalized bounding box `(y_top, y_bot, x_l, x_r)` and predicted/GT staff count `S_k` (from `EXP-A04`, or GT boxes in Phase-0 isolation), construct a regular bilinear sampling grid in `[-1, 1]^2` for that system strip:
     - Standard systems (`S_k < 6`): **`(H_z, W_z) = (16, 96)`** (`1,536` spatial cells, native `2×–4×` vertical zoom over `/8×/16` page memory).
     - Dense/orchestral systems (`S_k >= 6`): **`(H_z, W_z) = (24, 96)`** (`2,304` spatial cells, preserving fine inter-staff separation).
   - Sample **`p2` (`/4`, `128 ch`)** and **`p3` (`/8`, `240 ch`)** independently via `F.grid_sample(..., mode="bilinear", align_corners=False)` and concatenate along channels → **`(B_sys, 368, H_z, 96)`**.
   - Runs **once per system** (not per token), so KV projections are cached across all tokens emitted inside system `k` — keeping end-to-end latency overhead **`< 6%`**.
2. **System-Strip Zoom Encoder (`+2.4M` params):**
   - 2-block **`AnisoConv`** (`AnisotropicMusicBlock`-style depthwise/anisotropic conv refinement preserving fine vertical staff-line resolution) followed by channel projection **`Linear(368 -> 768)`** + `RMSNorm` + local within-system 2D sinusoidal positional encoding `(y_rel, x_rel) ∈ [0, 1]^2`.
   - Flattens `(H_z, W_z)` into high-res system memory `Z_k ∈ R^{(H_z · W_z) × 768}` (pooled/strided cleanly if needed to keep KV budget bounded).
3. **Shared-KV `CrossAttn_zoom` Residual on Decoder Layers `{3, 7, 10}` (`+1.8M` params):**
   - Inserts a lightweight cross-attention residual branch `CrossAttn_zoom` on **3 strategic decoder layers `{3, 7, 10}`** (early pitch/header grounding, mid rhythm/chord assembly, late expressive/text verification) that **share the same `K_zoom, V_zoom` projections** computed once per system `k`.
   - Output is gated by a **zero-initialized scalar/channel gate `g_zoom = 0.0`** (`h ← h + tanh(g_zoom) * CrossAttn_zoom(norm(h), Z_k)`), guaranteeing exact step-0 parity with the warm-start checkpoint (`EXP-A04` or `iter23_s2`) and smooth gradient ramp-up.

**Two-Mode Execution Plan:**
- **Phase 0 (Optional Parallel Isolation, GT boxes):** Warm-start from `iter23_s2 2k` EMA using GT system boxes (with `±2%` box jitter during training) to measure upper-bound zoom value independently of `EXP-A04`.
- **Phase 1 (End-to-End Integration, `EXP-A04` predicted boxes):** Warm-start from promoted `EXP-A04` checkpoint, feeding live `SystemLayoutDetector` boxes (with scheduled teacher-forcing → predicted-box mixing `p_pred: 0.2 -> 1.0` over steps `0 → 500`) for **`2,000` steps** on A100.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab (`H100 -> A100` ONLY — strictly ZERO L4 fallback)**, session `exp-a05-syszoom`.
- **Estimated Wall-Clock & Compute Budget:**
  - `2,000`-step A100 proxy (`eff_bs = 16`, `BF16`, `p2/p3` grid_sample + 3 shared-KV zoom layers): **`~1.0–1.2 h` on A100 (`~10–12 CU`)** or **`~35 min` on H100 (`~8 CU`)**.
- **Mandatory Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` before launching the `2,000`-step proxy.
  - Pass criteria: `steps/s >= 0.22` (A100) / `>= 0.40` (H100), `GPU util >= 85%`, `data-wait <= 15%`, peak VRAM `<= 36 GB` (A100) / `<= 72 GB` (H100), `0` NaNs, step-0 `g_zoom = 0` exact parity (`max_abs_diff < 1e-4`), and CPU/ONNX `torch.onnx.export` op-compatibility smoke test for `F.grid_sample`.
  - **Hard Guards:** **NO `--channels-last`**, **NO `--torch-compile`**, `--no-cudnn` on local Windows evals, and short-proxy EMA `--gpu-ema-decay 0.99 --gpu-ema-every 1`.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-a05-syszoom` (`H100 -> A100`, 30 retry rounds × 60s backoff on transient 503)
- **Local Eval / Pull Dir:** `D:\tmp\exp-a05-syszoom\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a05-syszoom-roi-align.json`
  - Checkpoints: `checkpoints/exp_a05_syszoom/` (`latest/` rolling every 5–10 min + `milestones/step_001000_ema.pt`, `step_002000_raw.pt`, `step_002000_ema.pt`)
  - Eval JSONs:
    - `evals/2026-12-04T09-15-exp-a05-syszoom_suite31_hw.json`
    - `evals/2026-12-04T09-15-exp-a05-syszoom_northstar_v03.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:**
  - **Phase 1 (Primary):** Promoted `EXP-A04` checkpoint (`checkpoints/exp_a04_syslayout/milestones/step_002000_ema.pt`).
  - **Phase 0 (Isolation fallback if `EXP-A04` still running):** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` with GT system boxes.
- **Training Manifest & Shards:**
  - `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (`18,408` Exit-0 pure `bekern-full` rows, `v9_iter23`) + `datasets/iter23/sysboxes_iter23.jsonl` (system bounding boxes + `S_k`) + `datasets/iter23/shards/iter23_shard_*.tar` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`.
  - **License & Leak Compliance:** 100% permissive commercial allowlist; **ZERO** `CC-BY-NC`, **ZERO** BnF Gallica in training, **ZERO** `suite31_hw` / `NorthStar v0.3` / `gate20/test-8` overlap.
- **Evaluation Packs (ONLY):**
  - `suite31_hw` (`90p` = 45 pieces × `clean`/`photo`): `data-gen/score-corpus/suite31/suite31_hw_manifest.json`
  - **NorthStar v0.3 (`261p`, `24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 1 (2k-step A100 proxy, ~1h): SysZoomROI on top of EXP-A04
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py `
  --preset iter16_pro200m `
  --init-from D:\tmp\exp-a04-syslayout\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --sysbox-sidecar D:\tmp\sysboxes_iter23.jsonl `
  --stratified-preset v9_iter23 `
  --use-sys-layout-detector --use-sys-slot-embedder --use-coordkey-vband-bias `
  --use-syszoom-roi --syszoom-hw 16,96 --syszoom-dense-h 24 --syszoom-dense-staves 6 `
  --syszoom-layers 3,7,10 --syszoom-shared-kv --syszoom-gate-init 0.0 `
  --syszoom-box-jitter 0.02 --syszoom-pred-box-warmup-steps 500 `
  --steps 2000 --eff-bs 16 --lr 1.5e-4 --trunk-lr-mult 0.25 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --tok-dropout 0.12 --text-aux-loss-weight 0.25 `
  --require-bekern-full-gt --bf16 --save-every-minutes 5.0 `
  --milestone-steps 1000,2000 `
  --out-dir D:\tmp\exp-a05-syszoom

# Post-Run Apples-to-Apples Eval + Latency Overhead Benchmark (suite31_hw 90p + NorthStar v0.3 261p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a05-syszoom\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --record-latency-ms --out D:\tmp\exp-a05-syszoom\eval_suite31_hw_ema.json

.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py `
  --ckpt D:\tmp\exp-a05-syszoom\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 6144 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\exp-a05-syszoom\eval_northstar_v03_ema
```

*(For Phase-0 GT-box isolation before `EXP-A04` lands, swap `--init-from` to `D:\tmp\iter23-milestones\step_002000_ema.pt` and pass `--syszoom-use-gt-boxes`.)*

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- `--save-every-minutes 5.0` writes `latest_raw.pt` and `latest_ema.pt` atomically via `*.tmp` → `os.replace`.
- **Colab Ephemeral-VM Sync:** Launcher checks HF `checkpoints/exp_a05_syszoom/latest/` on startup and auto-resumes (`--resume`); rolling checkpoints push to HF every `10–15 min`, milestone checkpoints (`1000`, `2000`) push immediately, and `SIGTERM`/`atexit` hooks flush final state on preemption.
- **Manual Resume Command:** Re-run the exact launch command above with `--resume`.

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

Compare **both** `step_002000_raw.pt` and `step_002000_ema.pt` apples-to-apples against the parent checkpoint (`EXP-A04` for Phase 1; `iter23_s2` for Phase 0) on `suite31_hw` (`90p`) and **NorthStar v0.3 (`261p`)**. Assert `rust_pages == n_pages`, `0` missing NC files, and measure wall-clock latency overhead (`median s/page` & `tok/s`) + `export_uni_v2_onnx.py` ONNX/WebGPU export parity (`max_abs_diff < 1e-3`).

- **PROMOTE (All Go-Gate Criteria Met):**
  1. `suite31_hw`: **`HW11_valid_photo >= +3.0 pp`** vs parent (with Printed clean/photo non-regressing).
  2. **NorthStar v0.3 (`261p`):** **`HWM >= +4.0` pts** vs parent AND **`24/24` NC PASS (`NMHR = 0.0%`)**.
  3. **Latency & Export:** End-to-end inference latency overhead **`< 6%`** (`MTP-4 + FSA`) AND clean `export_uni_v2_onnx.py` WebGPU/ONNX export with `F.grid_sample` (`GridSample` opset 16+).
  - **Action:** Promote `SysZoomROI` into the flagship `iter24` `UniOMRv2` architecture and schedule full-horizon `iter24` training + RLVR (`EXP-L4`).
- **ITERATE:**
  - `HW11_valid_photo` gains `+1.5..+2.9 pp` OR `HWM` gains `+2.0..+3.9` pts, OR latency overhead lands in `6–10%`:
  - **Action:** Spawn `EXP-A05b` to (a) trim zoom grid width `96 → 72` or restrict `CrossAttn_zoom` to layers `{5, 9}` if latency >6%, OR (b) add `300`-step zoom-branch-only warmup (`g_zoom` + `AnisoConv` unfrozen while decoder core is frozen) if `|g_zoom|` stays `< 0.05` at step 2k.
- **DISCARD:**
  - `HW11_valid_photo < +1.0 pp` AND NorthStar v0.3 `HWM < +1.5` pts even under Phase-0 GT boxes, OR latency overhead `> 12%` with no viable reduction, OR ONNX/WebGPU `GridSample` fails browser fp16 parity:
  - **Action:** Discard `SysZoomROI` cleanly, keep `EXP-A04` cursor/band bias alone, and invest compute in higher-resolution global encoding or multi-view RLVR (`EXP-U09`).
