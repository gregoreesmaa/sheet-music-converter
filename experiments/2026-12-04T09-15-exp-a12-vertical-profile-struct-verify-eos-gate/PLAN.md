# PLAN — EXP-A12: Vertical-Profile `StructureVerifyHead` + `EosProgressGate` (`2026-12-04T09-15-exp-a12-vertical-profile-struct-verify-eos-gate`)

- **Experiment ID:** `EXP-A12` (`2026-12-04T09-15-exp-a12-vertical-profile-struct-verify-eos-gate`)
- **Status:** `PLANNED (READY AFTER iter23_s2)`
- **Baseline Commit:** `e61eeb3`
- **Warm-Start Checkpoint:** `iter23_s2` (`checkpoints/iter23_s2/milestones/step_002000_ema.pt`, or best verified `iter23_s2` milestone)
- **Single Variable Tested:** Vertical-profile 1D-Conv `StructureVerifyHead` (`+0.35M`) predicting `(sys_count, staves_per_sys)` from horizontally pooled `p3 (/8, 240ch)` + `StaffSegHead` logits, coupled to a zero-init `EosProgressGate` (`+0.20M`, total **`+0.55M`** params) feeding `(sys_emitted - sys_hat)` into the `<eos>` logit at `lm_head`.

---

## 1. Hypothesis & Architectural Specification

### Problem
Forensic audits on `suite31_hw` and NorthStar v0.3 `HWM` show that early `<eos>` termination and `4→3` system/staff drops remain a primary driver of `CFR_HWM = 25.00%`: on 4-system handwritten string quartets (`hw-mozart-k421`, `hw-schubert-d810`), the existing global-pooled `sys_count` head under-predicts **`sys_hat = 2.8`** (`MAE = 1.2` vs GT `4.0`), causing the decoder to emit `<eos>` after system 2 or 3 and drop the bottom 1–2 systems completely. Root cause: 2D global average pooling destroys vertical periodicity along the page height `H/8`, and `sys_count` is currently a passive auxiliary head with **zero closed-loop feedback** into the `<eos>` logit.

### Mechanism (`tmp-train/mvd/uni_omr_v2.py`)
1. **Vertical-Profile `StructureVerifyHead` (`+0.35M` params):**
   - Horizontally pool `p3 (/8, 240ch)` (mean + max along `W/8` → `480ch`) concatenated with horizontally pooled `StaffSegHead` logits (mean + max + std along `W/8` → `3ch`, total `483ch` 1D vertical sequence of length `H/8`).
   - Compress via `Conv1d(483, 128, k=1)` + **3 dilated 1D-Conv residual blocks (`k=7`, `dilation = 1, 2, 4`, `128ch`, `~0.35M`)** capturing multi-scale vertical staff/system spacing across the entire page height.
   - Two prediction heads on the vertical profile:
     - `sys_count_hat`: softplus/ReLU scalar predicting total systems on the page (`L_sys = SmoothL1(sys_count_hat, sys_count_gt)`).
     - `staves_per_sys_hat`: per-system / page-level staff-count distribution (`1..12` staves, `L_staves = CE / SmoothL1(staves_per_sys_hat, staves_per_sys_gt)`).
   - Note: `StaffSegHead` stays active at inference (negligible `< 0.5 ms` cost on `/8` features) instead of being stripped, because its logits feed `StructureVerifyHead`.
2. **Closed-Loop `EosProgressGate` at `lm_head` (`+0.20M` params):**
   - During decoding (both teacher-forced training via cumulative `<sys>` token count and autoregressive KV-cached inference via running `sys_emitted` counter), form the progress vector at every step `t`:
     ```python
     prog_t = [sys_emitted_t - sys_hat, sys_emitted_t / (sys_hat + 1e-4), staves_emitted_t - staves_hat, h_t]
     ```
   - `EosProgressGate`: 2-layer MLP (`(d_model + 3) -> 256 -> 1`, `~0.20M`) with **zero-initialized output layer (`nn.init.zeros_(gate_out.weight)`, `nn.init.zeros_(gate_out.bias)`)** adds a scalar bias `Δ_eos(t)` directly onto `logits[..., eos_id]` at `lm_head`:
     ```python
     logits[..., eos_id] = logits[..., eos_id] + self.eos_progress_gate(h_t, prog_t)
     ```
   - **Exact Step-0 Identity Guarantee:** Because `gate_out = 0` at step 0, `Δ_eos(t) == 0` identically on warm-start from `iter23_s2`.
   - **Negative-Control Safety:** On empty/NC pages (`sys_hat ≈ 0`, `sys_emitted = 0`), `sys_emitted - sys_hat >= 0`, so `EosProgressGate` encourages immediate `<eos>` rather than suppressing it (strictly preserving `24/24` NC PASS).

---

## 2. Anchored Baseline (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

| Benchmark & Metric | `iter23_s2 2k` EMA (Baseline) | `EXP-A12` Go-Gate |
| :--- | :---: | :---: |
| **`sys_count` MAE on `k421` / `d810`** | **`1.20`** (`sys_hat = 2.8` vs GT `4.0`) | **`< 0.30`** |
| **NorthStar v0.3 (`261p`) `CFR_HWM`** | **`25.00%`** | **`drop >= 5.0 pp` (`<= 20.00%`)** |
| **NorthStar v0.3 `HWM` / `NS` / `NS_nc`** | `40.38` / `52.47` / `51.37` | `HWM >= 43.0`, `NS_nc >= 54.5` |
| **NorthStar v0.3 `S_struct`** | `0.8855` | `>= 0.9000` |
| **NorthStar v0.3 `NC` Gate (`24p`)** | `22/24` (`NMHR 8.33%`) | **`24/24` PASS (`NMHR 0.0%`)** |
| **`suite31_hw` (`90p`) `HW11_valid clean` / `photo`** | `0.5151` / `0.4510` | **`>= +2.0 pp` (`>= 0.5351` / `>= 0.4710`)** |
| **`suite31_hw` `PR clean` / `PR photo`** | `0.9529` / `0.9330` | `>= baseline` (zero printed regression) |

---

## 3. Platform Chosen & Rationale

- **Platform:** **Google Colab `A100` (40 GB, BF16 native)** — strictly `H100 -> A100` retry policy (**ZERO L4 fallback**).
- **Estimated Wall-Clock & Quota Cost:** `2,000` steps (`eff_bs=16`) at `~0.95 steps/s` on A100 ≈ **`~35 min`** (`~6–8 CU`; `+0.55M` params adds `< 1.5%` step-time overhead).
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` before committing to `2k`:
    - `GPU util >= 85%`, `data-wait <= 15%`, `steps/s >= 0.25` (A100), peak VRAM `<= 36 GB`, `0` NaNs, finite `struct_verify_sys_loss` + `struct_verify_staves_loss`, and exact step-0 `<eos>` logit parity (`max_abs_diff < 1e-5` when `gate_out = 0`).
  - **NO `--torch-compile`**, **NO `--channels-last`**.

---

## 4. Identifiers for Follow-Up Queries

- **Colab Session Name:** `exp-a12-slot2` *(update with live runtime/instance ID on launch)*
- **Local Staging / Eval Dir:** `D:\tmp\exp-a12-struct-verify-eos-gate\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a12-vertical-profile-struct-verify-eos-gate.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a12_struct_verify_eos_gate/` (`latest/`, `milestones/step_001000_ema.pt`, `milestones/step_002000_ema.pt`, `milestones/step_002000_raw.pt`)
  - Eval reports:
    - `evals/2026-12-04T09-15-exp-a12-vertical-profile-struct-verify-eos-gate_northstar_v03.json`
    - `evals/2026-12-04T09-15-exp-a12-vertical-profile-struct-verify-eos-gate_suite31_hw.json`

---

## 5. Required Training & Eval Data

- **Training Manifest (`18,408` Exit-0 pure `bekern-full` rows, `0` OOV, `0` eval overlap):**
  - HF Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl` (every row carries exact `<sys>` count and `<staff-def>` / `<staff>` counts from native `bekern --full`, plus `0` systems on `neg_control` rows).
  - HF Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
  - **License & `VARIANCE.md` Compliance:** 100% commercial-allowlist; **ZERO** `CC-BY-NC`, **ZERO** eval overlap.
- **Evaluation Benchmarks (STRICTLY v0.3 + `suite31_hw` ONLY):**
  - **NorthStar v0.3 (`261p`, `24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`
  - **`suite31_hw` (`90p`, incl. 4-system `hw-mozart-k421` & `hw-schubert-d810`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json`

---

## 6. Exact Launch Command & Hyperparameters

```bash
python3 -u tmp-train/mvd/uni_omr_v2.py train \
  --recipe iter20 \
  --preset pro200m \
  --bekern-full \
  --require-bekern-full-gt \
  --init-from /content/ckpts/iter23_s2_step_002000_ema.pt \
  --allow-missing-keys \
  --use-struct-verify-head \
  --use-eos-progress-gate \
  --struct-verify-loss-weight 0.20 \
  --keep-staff-seg-at-infer \
  --stratified-preset v9_iter23 \
  --manifest /content/data/uni_fullpage_iter23_colab.jsonl \
  --rism-style-dir /content/data/rism_style_pool \
  --steps 2000 \
  --eff-bs 16 \
  --lr 3e-5 \
  --new-module-lr-mult 5.0 \
  --warmup-steps 100 \
  --tok-dropout 0.12 \
  --text-aux-loss-weight 0.25 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --bf16 \
  --no-torch-compile \
  --save-every-minutes 5.0 \
  --milestone-steps 1000,2000 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_a12_struct_verify_eos_gate \
  --out-dir /content/out/exp_a12
```

> **Short-Proxy EMA Note (`.agents/skills/running-an-experiment/SKILL.md` §4):** Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` and compares **both** `step_002000_ema.pt` and `step_002000_raw.pt` on NorthStar v0.3 + `suite31_hw`.

### Post-Run Evaluation Commands

```powershell
# 1. NorthStar v0.3 (261p) — assert rust_pages == n_pages & check CFR_HWM + 24/24 NC
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a12-struct-verify-eos-gate\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a12_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn

# 2. suite31_hw (90p) — also logs per-page sys_hat vs GT on k421 & d810
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a12-struct-verify-eos-gate\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_a12_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn
```

---

## 7. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- **Local atomic writes:** `--save-every-minutes 5.0` writes `latest/raw.pt.tmp` + `latest/ema.pt.tmp` → `os.replace`.
- **Ephemeral-VM HF sync:** Remote wrapper checks HF `checkpoints/exp_a12_struct_verify_eos_gate/latest/` on startup and auto-resumes with `--resume`; syncs rolling checkpoints to HF every `10 min` + on `SIGTERM` / clean exit, plus `milestones/step_001000_ema.pt`, `step_002000_ema.pt`, and `step_002000_raw.pt`.
- **Mandatory 3–5 min Health Check-In:** Verify `struct_verify_sys_loss` drops rapidly below `0.40`, `Δ_eos` stays bounded (no runaway infinite generation / `no_eos` spikes), and VRAM `<= 36 GB`.

---

## 8. Evaluation Gate & Decision Tree

- **Scrutiny Checklist:** Compare RAW vs EMA, assert `rust_pages == n_pages` on NorthStar v0.3, verify `no_eos_count == 0` and `trunc_count == 0` (ensure `EosProgressGate` never suppresses `<eos>` into runaway loops), and verify `sys_hat < 0.25` on all `24` NC pages.
- **PROMOTE (merge into `iter24` flagship + ONNX export):**
  1. **`sys_count` MAE on `k421` / `d810` `< 0.30`** (down from `1.20`).
  2. **`suite31_hw` `HW11_valid >= +2.0 pp`** over `iter23_s2` baseline (`>= 0.5351` clean and/or `>= 0.4710` photo).
  3. **NorthStar v0.3 `CFR_HWM` drop `>= 5.0 pp`** (`<= 20.00%`, down from `25.00%`) with **`24/24` NC PASS (`NMHR = 0.0%`)** and `0` runaway `no_eos` regressions.
- **ITERATE (spawn follow-up DAG experiment):**
  - If `sys_count` MAE on `k421`/`d810` drops `< 0.30` (vertical profile works!) but `CFR_HWM` drops `< 5.0 pp` → queue **`EXP-A12b`** adding an explicit `EosProgressGate` margin loss during training (penalizing positive `<eos>` logit whenever `sys_emitted < sys_gt`) + wiring `staves_per_sys_hat` into `<staff-def>` logit bias.
  - If `CFR_HWM` drops `>= 5.0 pp` but `no_eos` rises on dense `ALS` pages → queue **`EXP-A12b`** clamping `Δ_eos ∈ [-6.0, +6.0]` and enabling `--max-sys-overrun` only when `sys_emitted > ceil(sys_hat) + 1`.
- **DISCARD (drop cleanly):**
  - `sys_count` MAE on `k421`/`d810` stays `>= 0.60` OR `HW11_valid` gain `< +0.5 pp` with `CFR_HWM` unchanged → log in `OUTCOME.md`, keep flags default `False`, and route vertical-structure supervision through `EXP-U12` DP-Radon auxiliary targets instead.
