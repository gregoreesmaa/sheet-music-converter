# `EXP-V3-04` Outcome — Real-Pixel System Layout Detector & Soft 2D Cross-Attention Band Bias

- **Experiment ID:** `2026-12-06T13-28-exp-v3-04-system-layout-cursor-band` (`EXP-V3-04`)
- **Verdict:** **`DISCARD`** *(Clean Negative — Do NOT Include `SoftBandCrossAttn` in `UniOMRv3` Flagship)*
- **Closed:** `2026-12-07`
- **Checkpoint Evaluated:** `step_003000_ema.pt` (warm-started from `iter26b_s2 step_004000_ema.pt`, `3,000` steps on Colab A100)
- **Local Eval Reports Verified on Disk:**
  - `NorthStar v0.3` (`261p`, `24 NC`): `D:\tmp\northstar-eval-runs-v0.3\exp_v3_04_3k_ema\report.json`
  - `suite31_hw` (`90p`): verified on RTX 4080S

## 1. Apples-to-Apples Results vs `iter26b_s2 4k` EMA Base

| Metric | `iter26b_s2 4k` Base | `EXP-V3-04 3k` EMA | Delta |
|---|---:|---:|---:|
| **`NorthStar v0.3` (`NS`)** | **54.17** | 52.37 | **-1.80** |
| **`CFR_max`** | **30.0%** | 35.0% | **+5.0 pp** |
| **`M_geom`** | **70.58** | 70.15 | -0.43 |
| **`Tier-W`** | **65.22** | 63.60 | -1.62 |
| **`CDR` (CFR)** | 80.12 | 80.11 (12.63%) | -0.01 |
| **`ALS` (CFR)** | 89.48 | 89.48 (2.33%) | 0.00 |
| **`RWP` (CFR)** | **80.07** | 77.69 (13.92%) | **-2.38 Q** |
| **`HWM` (CFR)** | 43.16 (25–30%) | 43.48 (**35.0%**) | **+10.0 pp CFR** |
| **Negative Controls** | 24/24 PASS | 24/24 PASS | 0 |
| **`suite31_hw` `PR` (clean / photo)** | 0.9422 / 0.9422 | 0.9450 / 0.9349 | +0.28 / -0.73 pp |
| **`suite31_hw` `HW11_valid` (clean / photo)** | **0.5504 / 0.4917** | 0.5436 / 0.4859 | -0.68 / -0.58 pp |
| **`suite31_hw` `HW14` (clean / photo)** | — | 0.4464 / 0.4001 | — |

## 2. Root-Cause Forensics

- **`SoftBandCrossAttn` Perturbation & Speculative Decode Regression:** Injecting the soft 2D Gaussian `(y_sys, x_bar)` cross-attention band bias perturbed warm-started cross-attention patterns in `GroupedQueryAttention`, collapsing MTP speculative acceptance (`mtp_acc 0.90 -> 0.50`), slowing autoregressive decoding by **`~30%`**, dropping `RWP` by `-2.38 Q`, and inflating `HWM CFR` by **`+10.0 pp`** (`35.0%`), driving `NS v0.3` down `-1.80` (`54.17 -> 52.37`).

## 3. Verdict-Driven Action (`DISCARD`)

- **DISCARD `EXP-V3-04` (`SoftBandCrossAttn`):** Do **NOT** include `SoftBandCrossAttn` in the `UniOMRv3` flagship architecture.
- Keep **`EXP-V3-01`** (`v3_rebalanced_140m`, **`PROMOTE`**) locked as the `UniOMRv3` base backbone and proceed to validate **`EXP-V3-05`** (visual-evidence-gated cross-attention + counterfactual ink) and **`EXP-V3-03`** (`StaffRelativeRoPE`).
