# OUTCOME — `EXP-L6b`: Unified `RLVR-Next` (`10k` Pure-HW) on `iter26b_s2 4k` EMA

- **Experiment ID:** `2026-12-06T06-50-exp-l6b-unified-iter26b-4k`
- **Base Checkpoint:** `iter26b_s2 step_004000_ema.pt` (`NS v0.3 = 54.17`)
- **Recipe:** `RLVR-Next` (`DAPO` + `DensePRM` + `MVSC` + `PolicyEMA` + `--expr-preserve-weight 0.25` + `c606d77` 3 era-invariant guards on `rlvr_megacorp_unlabeled_10k.tar`, `400`-step hard cap)
- **Verdict:** **`PROMOTE` (`#2` ALL-TIME `24/24`-NC; ALL-TIME `HWM`, `M_geom`, `Tier-W` vs `EXP-L5c 400`, `med_wFPP`, & `HW11_valid_photo` LEADER; live WebUI remains on `EXP-L5c step_000400.pt` at `NS 58.29`)**

## Verified On-Disk Benchmark Results

Sources:
- `D:\tmp\northstar-eval-runs-v0.3\exp_l6b_200_ema\report.json` & `exp_l6b_400_ema\report.json`
- `D:\tmp\uni-omr-suite31-ood\exp_l6b_200_ema\report.json` & `exp_l6b_400_ema\report.json`

| Metric | `iter26b_s2 4k` (Base) | `EXP-L6b 200 EMA` | `EXP-L6b 400 EMA` | `EXP-L5c 400` (WebUI Champ) |
|---|---:|---:|---:|---:|
| **NorthStar v0.3 (`NS_NC`)** | `54.17` | `56.76` | **`57.75` (`#2` ALL-TIME)** | **`58.29` (`#1`)** |
| **Negative Controls (`24p`)** | `24/24 PASS` | `24/24 PASS` | **`24/24 PASS (0.0% NMHR)`** | `24/24 PASS` |
| **`M_geom`** | `70.58` | **`71.46` (ALL-TIME)** | `70.81` | `70.27` |
| **`Tier-W`** | `64.86` | `65.58` | **`65.74`** | `64.93` |
| **`HWM` / `CFR_HWM`** | `43.16 / 30.0%` | **`45.10`** | **`44.23 / 20.0%`** | `43.26 / 15.0%` |
| **`CDR` / `CFR`** | `80.12` | **`80.60`** | `79.91 / 13.68%` | `79.72 / 14.74%` |
| **`RWP` / `CFR`** | `80.07` | `79.90` | `79.48 / 15.19%` | `79.39 / 16.46%` |
| **`ALS` / `CFR`** | `89.38` | `89.66` | `89.48 / 4.65%` | `89.07 / 2.33%` |
| **`S_expr` (`music / text`)** | `0.6103` | **`0.6129`** | `0.6063 (0.8118 / 0.3235)` | `0.6003 (0.7995 / 0.3166)` |
| **`med_wFPP`** | `15.5` | **`15.0`** | **`15.0` (ALL-TIME LOW)** | `15.5` |
| **`suite31_hw` `PR` (clean/photo)** | `0.9422 / 0.9422` | `0.9436 / 0.9422` | **`0.9436 / 0.9422`** | `0.9431 / 0.9422` |
| **`suite31_hw` `HW11_valid` (clean/photo)** | `0.5504 / 0.4917` | **`0.5581 / 0.5015`** | **`0.5451 / 0.4933`** | `0.5233 / 0.4699` |
| **`suite31_hw` `All42_valid` (clean/photo)** | `0.8396 / 0.8242` | `0.8426 / 0.8268` | **`0.8392 / 0.8246`** | `0.8331 / 0.8185` |

## Key Takeaways & Next Action
- **`RLVR-Next` beats `v23` Dr. GRPO on EVERY raw accuracy/HW axis:** `EXP-L6b 400 EMA` beats `EXP-L5c 400` on `M_geom (+0.54)`, `Tier-W (+0.81)`, `HWM (+0.97)`, `S_expr_music (+0.0123)`, `S_expr_text (+0.0069)`, `med_wFPP (-0.5)`, `HW11_valid_clean (+2.18 pp)`, and `HW11_valid_photo (+2.34 pp)`, while trailing `NS_NC` by only `0.54` (`57.75` vs `58.29`) solely due to `1` additional HWM CF (`20.0%` vs `15.0%`).
- **WebUI Decision:** Keep live WebUI default on **`EXP-L5c step_000400.pt`** (`NS 58.29`, `CFR_max 16.46%`) while archiving `EXP-L6b step_000400_ema.pt` & `step_000200_ema.pt` on HF (`checkpoints/exp_l6b_unified_10k_iter26b_4k/milestones/`).
- **Next:** Feed `RLVR-Next` (`EXP-L6b` recipe) into `iter27` (`iter27_s2` -> `EXP-L6c`) and `iter28+` unified Joint SFT+RLVR (`train_joint_sft_rlvr.py`).
