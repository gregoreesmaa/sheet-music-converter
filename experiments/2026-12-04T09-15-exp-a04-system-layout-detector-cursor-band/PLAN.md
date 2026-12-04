# PLAN — EXP-A04: `SystemLayoutDetector` + `SysSlotEmbedder` + Active-System Vertical Band Bias (`2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band`)

- **Experiment ID:** `EXP-A04` (`2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band`)
- **Tier:** Tier 1 — Structural Page-Layout & Active-System Grounding (`+2.1M` params on `UniOMRv2` `pro200m`)
- **Status:** `PLANNED (READY — Warm-Start from iter23_s2)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` EMA checkpoint (`checkpoints/iter23_s2/milestones/step_002000_ema.pt` or latest completed `iter23_s2` milestone); upstream prerequisite for **`EXP-A05`** (`SysZoomROI`).
- **Benchmark Anchor (STRICT):** **NorthStar v0.3 (`261p`, `24/24` NC)** + **`suite31_hw` (`90p`, `clean` + `photo`) ONLY**.

---

## 1. Hypothesis & Architectural Mechanism

Forensic error analyses across `suite31_hw` (`mozart-k421`, `schubert-d810`) and NorthStar v0.3 (`HWM` and multi-staff orchestral strata) show that a dominant share of catastrophic failures (`CF`) and low note-count ratios (`n_rat < 0.85`) stem from **vertical system-cursor drift**: the autoregressive decoder loses track of which horizontal system band it is currently reading after emitting `<sys>`, causing skipped bottom systems, duplicated middle systems, or `4→3` / orchestral staff-count drops. Because `UniOMRv2` (`tmp-train/mvd/uni_omr_v2.py`) already computes `mem_final` (`d_model=768`) and `staff_seg` aux maps, we can give the decoder an explicit, differentiable **active-system cursor** with **`+2.1M` total parameters (`~1.0%` of `pro200m`)**:

1. **`SystemLayoutDetector` (`+1.6M` params, 2-layer DETR 1D-vertical proposal head):**
   - Row-pools `mem_final` (`d=768`) concatenated with row-pooled `staff_seg` logits/features and projects to `d_det = 256` along the vertical page axis `H'`.
   - `Q = 20` learned system-slot queries attend over the 1D vertical feature sequence via a 2-layer DETR decoder (`d=256`, `n_heads=8`, `FFN=1024`), sorted top-to-bottom by predicted vertical center `y_c = 0.5 * (y_top + y_bot)`.
   - Prediction heads emit per-query `(y_top, y_bot, x_l, x_r, p_valid, S_k[1..28])`: normalized bounding box `[0, 1]^4`, validity logit `p_valid`, and discrete staff-count distribution `S_k ∈ {1..28}` (covering single-staff through 28-staff full orchestral systems).
   - Supervised via Hungarian bipartite matching (`L1 + 1D GIoU` on `(y_top, y_bot, x_l, x_r)` + focal BCE on `p_valid` + CE on `S_k`), using exact GT system boxes from synthetic/rendered manifests and DP-Radon/staff-seg box targets where available.
2. **`SysSlotEmbedder` (`+0.5M` params, zero-init gated cursor residual):**
   - Tracks active system index `k` (`k = 0` at `<bos>`, incremented `k ← k + 1` upon every `<sys>` token).
   - Projects the active system's detected geometry & query state `(y_top, y_bot, x_l, x_r, S_k_probs, q_k)` into `d_model = 768` and injects it as a **zero-initialized gated residual** (`gate_cursor = 0.0` at step 0) into the decoder token embedding at `<bos>` and every `<sys>` transition.
   - Zero-init guarantees **exact numerical identity** with the `iter23_s2` warm-start at step `0`, preventing catastrophic forgetting on printed or handwritten strata.
3. **Active-System Soft Gaussian Vertical Band Bias (`+144` params in `CoordKey-CA`):**
   - In all `12` decoder layers × `12` cross-attention heads (`12 × 12 = 144` scalar parameters), add a soft Gaussian vertical band bias to the `CoordKey-CA` attention logits for memory token `j` at normalized vertical coordinate `y_j`:
     $$\Delta A_{h,\ell}(t, j) = -\exp(\alpha_{h,\ell}) \cdot \frac{\operatorname{ReLU}\!\big(\max(y_{\text{top}, k(t)} - y_j,\; y_j - y_{\text{bot}, k(t)})\big)^2}{\sigma_k^2 + \epsilon}$$
     where `k(t)` is the active system index at decode step `t`, `sigma_k = 0.25 * (y_bot - y_top)`, and every per-head log-strength parameter is initialized to **`alpha_h = -4.0`** (`exp(-4.0) ≈ 0.0183` — near-zero gentle prior at init so heads can freely learn sharp band focus vs. global page context for headers/key-signatures/text).
   - **ONNX/WebGPU safe:** pure elementwise `ReLU`, `square`, `exp`, and additive attention bias — zero dynamic control flow or non-standard ops.

**Progressive Unfreeze Schedule (`2,000` steps total):**
- **Phase A (`steps 0 → 500`, detector warmup):** Freeze backbone, `InkTokenRouter`, encoder, and decoder core; train `SystemLayoutDetector` (`+1.6M`) only so `(y_top, y_bot, x_l, x_r, p_valid, S_k)` proposals converge to clean top-to-bottom system boxes before feeding cursor embeddings and band biases into the decoder.
- **Phase B (`steps 500 → 2,000`, joint fine-tune):** Unfreeze full `UniOMRv2` model + `SysSlotEmbedder` + `alpha_h` vertical band bias (with `0.3×` trunk LR multiplier and `1.0×` LR on new layout/cursor/bias params) for `1,500` steps.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab (`H100 -> A100` ONLY — strictly ZERO L4 fallback)**, session `exp-a04-syslayout`.
- **Estimated Wall-Clock & Compute Budget:**
  - `500` detector-only warmup steps (frozen core, fast backward) ≈ `~15 min` on A100 (`~8 min` on H100).
  - `1,500` joint fine-tuning steps (`eff_bs = 16`, `BF16`) ≈ `~1.2 h` on A100 (`~35 min` on H100).
  - Total: **`~1.5 h` on A100 (`~15 CU`)** or **`~45 min` on H100 (`~10 CU`)**.
- **Mandatory Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` on fresh launch before committing to the `2,000`-step run.
  - Pass criteria: `steps/s >= 0.24` (A100) / `>= 0.42` (H100), `GPU util >= 85%`, `data-wait <= 15%`, peak VRAM `<= 36 GB` (A100) / `<= 72 GB` (H100), finite detector/CE/band losses, `0` NaNs, and step-0 parity check verifying zero-init `SysSlotEmbedder` + `alpha_h = -4.0` reproduces `iter23_s2` logits within `< 1e-3` max abs diff.
  - **Hard Guards:** `--no-cudnn` (when running locally on Windows), **NO `--channels-last`**, **NO `--torch-compile`** (avoids >13 min Inductor stall on variable-shape submodules), and short-proxy EMA `--gpu-ema-decay 0.99 --gpu-ema-every 1` (avoids the `0.997` short-proxy EMA lag trap).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-a04-syslayout` (`H100 -> A100`, 30 retry rounds × 60s backoff on transient 503)
- **Local Eval / Pull Dir:** `D:\tmp\exp-a04-syslayout\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band.json`
  - Checkpoints: `checkpoints/exp_a04_syslayout/` (`latest/` rolling every 5–10 min + `milestones/step_000500_det.pt`, `step_001000_ema.pt`, `step_002000_raw.pt`, `step_002000_ema.pt`)
  - Eval JSONs:
    - `evals/2026-12-04T09-15-exp-a04-syslayout_suite31_hw.json`
    - `evals/2026-12-04T09-15-exp-a04-syslayout_northstar_v03.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (strictly `bekern-full` `746`-vocab `pro200m`; verified `0` OOV, `0` eval overlap).
- **Training Manifest & Shards (`iter23` clean `bekern-full` + system-box annotations):**
  - Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (`18,408` Exit-0 pure `bekern-full` rows, `v9_iter23` stratification, `2.0%` `neg_control` incl. chord-over-lyric hard NCs) augmented with per-system `(y_top, y_bot, x_l, x_r, S_k)` GT box sidecars (`datasets/iter23/sysboxes_iter23.jsonl`).
  - Shards: `datasets/iter23/shards/iter23_shard_*.tar` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB` RISM style pool).
  - **License & Leak Compliance:** 100% permissive commercial allowlist (`PDM 1.0` / `CC0` / `CC-BY` / `MIT` / synthetic); **ZERO** `CC-BY-NC`, **ZERO** BnF Gallica in training, **ZERO** `suite31_hw` / `NorthStar v0.3` / `gate20/test-8` overlap.
- **Evaluation Packs (ONLY):**
  - `suite31_hw` (`90p` = 45 pieces × `clean`/`photo`): `data-gen/score-corpus/suite31/suite31_hw_manifest.json`
  - **NorthStar v0.3 (`261p`, `24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase A + B (Colab H100/A100): 500-step detector warmup + 1,500-step joint fine-tune from iter23_s2
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py `
  --preset iter16_pro200m `
  --init-from D:\tmp\iter23-milestones\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --sysbox-sidecar D:\tmp\sysboxes_iter23.jsonl `
  --stratified-preset v9_iter23 `
  --use-sys-layout-detector --sys-det-queries 20 --sys-det-dim 256 --sys-det-layers 2 --sys-det-max-staves 28 `
  --use-sys-slot-embedder --sys-slot-zero-init `
  --use-coordkey-vband-bias --vband-alpha-init -4.0 `
  --freeze-core-steps 500 `
  --steps 2000 --eff-bs 16 --lr 1.5e-4 --trunk-lr-mult 0.3 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --tok-dropout 0.12 --text-aux-loss-weight 0.25 `
  --require-bekern-full-gt --bf16 --save-every-minutes 5.0 `
  --milestone-steps 500,1000,2000 `
  --out-dir D:\tmp\exp-a04-syslayout

# Post-Run Apples-to-Apples Eval (suite31_hw 90p + NorthStar v0.3 261p — compare BOTH raw & ema!)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a04-syslayout\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --out D:\tmp\exp-a04-syslayout\eval_suite31_hw_ema.json

.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py `
  --ckpt D:\tmp\exp-a04-syslayout\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 6144 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\exp-a04-syslayout\eval_northstar_v03_ema
```

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- `--save-every-minutes 5.0` writes `latest_raw.pt` and `latest_ema.pt` atomically via `*.tmp` → `os.replace`, including optimizer/scheduler state, step counter, and progressive-unfreeze phase state.
- **Colab Ephemeral-VM Sync:** On startup, the Colab launcher queries `gregoreesmaa/sheet-music-converter-omr` (`checkpoints/exp_a04_syslayout/latest/`) and auto-resumes (`--resume`) if a checkpoint exists. A background sync thread pushes rolling checkpoints every `10–15 min` plus milestone checkpoints (`500`, `1000`, `2000`) and installs a `SIGTERM` / `atexit` final flush hook so VM preemption never loses >10 min of GPU work.
- **Manual Resume Command:** Re-run the exact launch command above with `--resume` (retaining identical config fingerprint).

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

Evaluate **both** `step_002000_raw.pt` and `step_002000_ema.pt` against the exact `iter23_s2` warm-start baseline on `suite31_hw` (`90p`) and **NorthStar v0.3 (`261p`)**. Assert `rust_pages == n_pages` (zero silent Python fallback), `0` missing prediction files on NC, and verify `SystemLayoutDetector` box mAP@0.5 / `S_k` accuracy on held-out `suite31_hw` pages.

- **PROMOTE (All Go-Gate Criteria Met):**
  1. `suite31_hw`: **`HW11_valid >= +2.5 pp`** vs `iter23_s2` baseline (clean & photo non-regressing on Printed `>= 0.975`), AND **`mozart-k421` & `schubert-d810` `n_rat >= 0.85`**.
  2. **NorthStar v0.3 (`261p`):** **`HWM >= +3.0` pts**, **orchestral stratum CFs reduced by `>= 30%`**, **`24/24` NC PASS (`NMHR = 0.0%`)**, and `< 3%` end-to-end inference latency overhead.
  - **Action:** Merge `SystemLayoutDetector` + `SysSlotEmbedder` + vertical band bias into `uni_omr_v2.py` default flagship config (`iter24`), export ONNX/WebGPU sanity test, and immediately unblock **`EXP-A05` (`SysZoomROI`)** using `EXP-A04`'s live predicted system boxes.
- **ITERATE:**
  - Detector box recall/IoU is strong (`>= 0.85` @0.5) and `mozart-k421`/`schubert-d810` `n_rat` improves, OR `HWM` lands in `[+1.0, +2.9]` pts, OR `alpha_h` stays near `-4.0` (under-utilized) / collapses too sharply (hurting cross-system headers):
  - **Action:** Spawn `EXP-A04b` ablating (a) `alpha_h` init (`-2.5` vs `-4.0`) + separate band bias only on layers `>= 4` (keeping early layers global for page headers/clefs), and/or (b) teacher-forced GT box jitter (`±2%` vertical noise) during Phase B so the decoder is robust to imperfect predicted boxes at test time.
- **DISCARD:**
  - `HW11_valid` gain `< +0.5 pp` AND NorthStar v0.3 `HWM < +1.0` AND orchestral CF reduction `< 10%` despite healthy detector box mAP (`>= 0.85`), OR `24/24` NC regresses (`> 0` FP) after negative-control calibration:
  - **Action:** Discard cursor/band-bias injection cleanly, keep `SystemLayoutDetector` strictly as a lightweight auxiliary head or Phase-0 box provider for `EXP-A05` if box quality is high, and pivot to `EXP-A05` Phase-0 GT-box isolation.
