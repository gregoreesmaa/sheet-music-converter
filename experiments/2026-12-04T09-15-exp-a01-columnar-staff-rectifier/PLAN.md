# PLAN — EXP-A01: `ColumnarStaffRectifier` Smooth `/8` Feature Unwarping (`2026-12-04T09-15-exp-a01-columnar-staff-rectifier`)

- **Experiment ID:** `EXP-A01` (`2026-12-04T09-15-exp-a01-columnar-staff-rectifier`)
- **Track:** Architecture Ablation — Geometric / Staff-Curvature Robustness (`+0.08M` params)
- **Status:** `PLANNED (QUEUED — depends on iter23_s2 best EMA)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best of `2k/4k/6k` EMA on HF `gregoreesmaa/sheet-music-converter-omr`)

---

## 1. Hypothesis & Architectural Mechanism

Handwritten archival manuscripts (`HWM`) and phone-captured scores (`RWP`, `suite31_hw` photo) exhibit smooth, column-varying vertical staff curvature (hand-drawn sagging staves, spine curl, and mild local skew) that breaks horizontal axial attention and pitch-to-staff-line alignment in the `/8` encoder grid. Pixel-space dewarping before the backbone introduces resampling blur and brittle line-detection failures on faint ink; conversely, full 2D unconstrained STN warps risk tearing noteheads or collapsing vertical staff spacing.

**EXP-A01** introduces **`ColumnarStaffRectifier`** (`+0.08M` params) directly at `/8` resolution inside `UniOMRV2Backbone` (`tmp-train/mvd/uni_omr_v2.py`), predicting a smooth, bounded, vertical-only displacement field $\Delta y(x, y)$:

1. **Coarse `/32` Displacement Predictor:** Take `p3` at `/8` (`(B, c3, H/8, W/8)`), downsample `4×` (`AvgPool2d(4, 4)` or strided DW conv) to `/32`, and apply a lightweight 2-layer depthwise-separable conv block (`DW 3×3 + GroupNorm + SiLU + PW 1×1`, hidden `c_rect = 64`) followed by a **zero-initialized final `1×1` conv** projecting to 1 channel (`Δy_coarse`).
2. **Smooth `/8` Bilinear Upsampling & Bounded Warp:** Bilinearly upsample `Δy_coarse` back to `(H/8, W/8)` and bound displacement via:
   $$\Delta y(x, y) = 0.06 \cdot \tanh(\text{Upsample}_{\text{bilinear}}(\Delta y_{\text{coarse}}))$$
   in normalized grid coordinates `[-1, 1]` (corresponding to `±3%` of page height — enough to straighten multi-staff sag/curl without crossing adjacent systems).
3. **Co-Aligned `F.grid_sample` on Both `p3` & `p2_unshuffled`:** Construct the identity sampling grid `(x, y + Δy(x, y))` with `align_corners=False, padding_mode="border"` and apply the **exact same `F.grid_sample`** to both `p3` and `p2_unshuffled` before `p2_to_p3` / `p2_to_p4` fusion and `stage4`. Keeping both branches co-registered preserves sub-`/8` high-frequency detail (`p2_unshuffled`) aligned with `/8` semantic features (`p3`).
4. **Exact Identity Warm-Start Guarantee:** Because the final `1×1` conv weight and bias are zero-initialized, $\Delta y(x, y) \equiv 0$ at step 0, so the warm-started `iter23_s2` model produces **bit-identical** outputs before the first gradient step (verified in unit test before launch).
5. **Anisotropic Smoothness Regularization:** Add a lightweight geometric smoothness penalty to the training loss:
   $$\mathcal{L}_{\text{rect}} = \lambda_{\text{rect}} \left( \left\| \frac{\partial^2 \Delta y}{\partial x^2} \right\|_1 + \left\| \frac{\partial \Delta y}{\partial y} \right\|_1 \right), \quad \lambda_{\text{rect}} = 0.05$$
   - Second-order horizontal penalty $\|\partial^2 \Delta y / \partial x^2\|_1$ permits smooth linear tilt and gentle parabolic arch across a staff while forbidding high-frequency horizontal jitter.
   - First-order vertical penalty $\|\partial \Delta y / \partial y\|_1$ enforces locally rigid vertical translation across the 5 lines of a staff so inter-line pitch intervals are never distorted.

**Parameter & Compute Overhead:** `+0.08M` params (`<0.05%` of UniOMR v2); target latency overhead `< 0.5 ms/step` on A100 BF16; ONNX-exportable (`GridSample` opset 16+, bilinear, border).

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100** (`H100 -> A100` ONLY — strictly **zero L4 fallback**, 30 retry rounds × 60s backoff on transient 503).
- **Rationale:** `2,000`-step BF16 proxy warm-started from `iter23_s2` best EMA runs in `~40 min` on A100 (`~0.85 steps/s` at `eff_bs=16`, `~8–10 CU`) or `~20 min` on H100. Keeps Local RTX 4080 SUPER free for NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) evaluations.
- **Pre-Launch Perf & Parity Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run a 20-step dry gate (`--steps 20 --log-every 1 --eval-every 999999`) before committing to 2k steps: verify `0` NaNs, finite `rect_smooth_loss`, step-0 identity parity (`max |Δlogit| < 1e-5` vs unrectified `iter23_s2`), latency overhead `< 0.5 ms/step` vs baseline, and peak VRAM `<= 36 GB` (A100).
  - **NO `--torch-compile`** (avoids Inductor recompilation stalls on dynamic shapes) and **NO `--channels-last`** (matches `iter23_s2` recipe).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-a01-rectifier`
- **Local Staging / Eval Output Dir:** `D:\tmp\exp-a01-columnar-staff-rectifier\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a01-columnar-staff-rectifier.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a01_columnar_staff_rectifier/` (`latest/`, `milestones/step_001000_ema.pt`, `step_002000_ema.pt`, `step_002000_raw.pt`)
  - `suite31_hw` (`90p`) eval JSON: `evals/2026-12-04T09-15-exp-a01_suite31_hw.json`
  - `NorthStar v0.3` (`261p`) eval JSON: `evals/2026-12-04T09-15-exp-a01_northstar_v03.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:** `iter23_s2` best EMA (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or best verified milestone on HF `gregoreesmaa/sheet-music-converter-omr`). Control arm = exact same checkpoint evaluated with identical decode flags.
- **Training Manifest & Shards (100% Commercial-Allowlist, ZERO `CC-BY-NC`, ZERO eval overlap):**
  - Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (`18,408` Exit-0 pure `bekern-full` rows, `0` OOV, `0` eval overlap)
  - Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`, PDM-1.0 / CC0)
  - Stratified preset: `v9_iter23` (matching `iter23_s2` 1:1 so the ONLY changed variable is `ColumnarStaffRectifier`).
- **Evaluation Benchmarks (ONLY NorthStar v0.3 `261p` + `suite31_hw` `90p`):**
  - **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (`31` printed + `14` real HW × `clean`/`photo` = `90` pages; report `PR`, `HW14`, `HW11_valid`, `All45`, `DecOK` domain-separated).
  - **`NorthStar v0.3` (`261p`):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261` pages incl. `24` Negative Controls; assert `rust_pages == n_pages` and `24/24` non-vacuous NC PASS `NMHR = 0.0%`).

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# 0. Unit tests (CPU, <10s): zero-init identity parity, grad flow, smoothness loss, ONNX export
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_columnar_staff_rectifier.py -q

# 1. Colab A100 Launch (2,000-step proxy, short-proxy EMA 0.99/1, 5-min atomic ckpt + HF sync)
.\.venv\Scripts\python.exe -u tmp-train/mvd/run_colab_iter.py `
  --session exp-a01-rectifier `
  --gpu-preference H100,A100 `
  --exp-id 2026-12-04T09-15-exp-a01-columnar-staff-rectifier `
  --init-from checkpoints/iter23_s2/milestones/step_002000_ema.pt `
  --manifest datasets/iter23/uni_fullpage_iter23_colab.jsonl `
  --stratified-preset v9_iter23 `
  --steps 2000 --milestones 1000,2000 `
  --eff-bs 16 --bf16 --no-torch-compile `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --use-columnar-staff-rectifier `
  --rectifier-max-disp 0.06 `
  --rectifier-smooth-weight 0.05 `
  --rectifier-lr-mult 2.0 `
  --text-aux-loss-weight 0.25 `
  --require-bekern-full-gt `
  --save-every-minutes 5.0 `
  --hf-sync-every-minutes 10.0 `
  --hf-out checkpoints/exp_a01_columnar_staff_rectifier

# 2. Post-Run Apples-to-Apples Eval on Local RTX 4080 SUPER (compare BOTH RAW and EMA!)
# 2a. suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a01-columnar-staff-rectifier\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out D:\tmp\exp-a01-columnar-staff-rectifier\step_002000_ema_suite31_hw.json

# 2b. NorthStar v0.3 (261p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a01-columnar-staff-rectifier\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 6144 --use-grammar --use-mtp-spec --oemer-dewarp `
  --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\exp-a01-columnar-staff-rectifier\step_002000_ema_ns_v03
```

*Short-proxy EMA note:* Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` (`0.99^2000 = 1.9e-9`, zero step-0 lag) and explicitly evaluates both `step_002000_ema.pt` and `step_002000_raw.pt` on `suite31_hw` in `OUTCOME.md`.

---

## 6. 5-Minute Checkpointing & Ephemeral-VM HF Resume Plan

- **Local Atomic Saves:** `--save-every-minutes 5.0` writes both raw and EMA checkpoints via `.tmp` → `fsync` → `os.replace`.
- **Ephemeral-VM HF Sync & Auto-Resume:** On startup, the Colab worker checks HF `checkpoints/exp_a01_columnar_staff_rectifier/latest/` and automatically resumes from the latest saved step if preempted. Rolling checkpoints push to HF every `10 min` plus on `SIGTERM` / final flush; milestones (`1000`, `2000`) are archived under `milestones/`.
- **Manual Resume Command:** Re-run the exact Step 1 launch command above with `--resume-from-hf checkpoints/exp_a01_columnar_staff_rectifier/latest/`.
- **3–5 Minute Early Health Check-In:** Inspect live logs within 3–5 min to verify `BF16` active, finite `ce_loss` + `rect_smooth_loss`, `|Δy|_max` starting near `0.000` and growing smoothly (`< 0.04` early), latency overhead `< 0.5 ms/step`, and 5-min checkpoint loop healthy.

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

All deltas are measured apples-to-apples against the exact `iter23_s2` best EMA warm-start checkpoint under identical decode flags. Mandatory honesty checks: `rust_pages == n_pages` (`0` Python fallback), `0` silent truncation regressions, and **`24/24` NorthStar v0.3 NC PASS (`NMHR = 0.0%`)**.

- **PROMOTE (Go-Gate — wire into `iter24` flagship):**
  - `suite31_hw` **`HW11_valid >= +1.5 pp`** (clean or photo, without regressing the other by `> 0.5 pp`), **AND**
  - `NorthStar v0.3` (`261p`) **`HWM >= +2.0` Q-pts** with `24/24` NC PASS (`NMHR = 0.0%`), **AND**
  - `suite31_hw` **`PR >= 0.975`** (clean & photo non-regressing), **AND**
  - Measured training/inference overhead **`< 0.5 ms/step`** on A100 BF16.
  - **Action:** Merge `ColumnarStaffRectifier` into `UniOMRV2Backbone` default config for `iter24`, verify ONNX export parity (`GridSample` opset 16+), and queue joint stacking test with any other passing `EXP-A*` winners.
- **ITERATE:**
  - `HW11_valid` lands in **`[+0.5, +1.5) pp`** OR `HWM` lands in **`[+0.8, +2.0)`** with `PR >= 0.975` and `24/24` NC PASS, OR `|Δy|` stays near-zero (`< 0.003`, over-regularized) / oscillates (`> 0.055`, under-regularized):
  - **Action:** Inspect predicted `Δy(x, y)` displacement heatmaps on worst `HWM` curved-staff pages; queue a focused follow-up tuning `λ_rect ∈ {0.01, 0.20}` or adding explicit `SysYHead` staff-slope auxiliary supervision on `Δy`.
- **DISCARD:**
  - `HW11_valid < +0.5 pp` AND `NorthStar v0.3 HWM < +0.8`, OR `PR < 0.975`, OR any `NorthStar v0.3` NC failure (`< 24/24`), OR latency overhead `>= 1.0 ms/step`.
  - **Action:** Keep `ColumnarStaffRectifier` behind `use_columnar_staff_rectifier=False` (or revert cleanly), document findings in `OUTCOME.md`, and reallocate A100 slot to `EXP-A02` / `EXP-A03`.
