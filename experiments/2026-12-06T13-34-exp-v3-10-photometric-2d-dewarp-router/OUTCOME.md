# OUTCOME — `EXP-V3-10 Phase A / A2`: 0-CU Photometric, 2D Dewarp & Border-Aware Router Preproc

- **Experiment ID:** `2026-12-06T13-34-exp-v3-10-photometric-2d-dewarp-router`
- **Commits:** `6fe2db9` (Phase A), `7bd0429` (`24 px / 3%` 2D dewarp guard), `729ec66` (`auto_bg_flat_rgb` `OR -> AND` gate: `bgR > 0.26 AND dyn_range < 0.55`)
- **Evaluated On:** `EXP-L5c step_000400.pt` (`NorthStar v0.3` `261p` + `suite31_hw` `90p`)
- **Verdict:** **`KEEP OPT-IN` (do NOT enable as default inference preproc)**

## Measured On-Disk Results (`NorthStar v0.3`, `261p`)

Sources:
- Baseline: `D:\tmp\northstar-eval-runs-v0.3\exp_l5c_400\report.json`
- Phase A (`7bd0429`): `D:\tmp\northstar-eval-runs-v0.3\exp_v3_10_phaseA_7bd_on_l5c_400\report.json`
- Phase A2 (`729ec66`): `D:\tmp\northstar-eval-runs-v0.3\exp_v3_10_phaseA2_729_on_l5c_400\report.json`

| Metric | `EXP-L5c 400` (Base) | `Phase A` (`7bd0429`) | `Phase A2` (`729ec66`) | Delta (A2 vs Base) |
|---|---:|---:|---:|---:|
| **`NS v0.3` (`NS_NC`)** | **`58.29`** | `56.89` | `57.05` | **`-1.24`** |
| **`Tier-W`** | `64.93` | `65.49` | **`65.69`** | **`+0.76`** |
| **`CDR` / `CFR`** | `79.72 / 14.74%` | `79.56 / 14.74%` | **`79.85 / 13.68%`** | `+0.13 / -1.06 pp` |
| **`ALS` / `CFR`** | `89.07 / 2.33%` | `89.87 / 2.33%` | **`89.83 / 2.33%`** | **`+0.76 / 0.00 pp`** |
| **`RWP` / `CFR`** | `79.39 / 16.46%` | `79.10 / 13.92%` | `78.72 / 13.92%` | `-0.67 / -2.54 pp` |
| **`HWM` / `CFR`** | **`43.26 / 15.00%`** | `42.54 / 20.00%` | `42.99 / 20.00%` | `-0.27 / +5.00 pp` |
| **`20c_21c CFR`** | `35.0%` | `30.0%` | **`27.5%`** | **`-7.5 pp`** |
| **`delta_hwm_photo`** | `-2.32` | `-1.08` | **`-0.94`** | **`+1.38`** |
| **`NUPR`** | `9.3%` | `7.6%` | **`7.6%`** | **`-1.7 pp`** |
| **Negative Controls** | `24/24 PASS` | `24/24 PASS` | **`24/24 PASS`** | `0` trunc |

## Root Cause & Disposition
- **Why `NS` dipped `-1.24` despite broad wins:** `Tier-W (+0.76)`, `ALS (+0.76)`, `RWP CFR (-2.54 pp)`, `20c_21c CFR (-7.5 pp)`, `delta_hwm_photo (+1.38)`, and `NUPR (-1.7 pp)` all improved cleanly, **but** 1 HWM page (`hwm-photo-hw-mozart-k421`, `Q=15.56 [CF]`) flipped into CF (`HWM CFR 15% -> 20%`), dragging the `NS` min-stratum gate down by `-1.24`.
- **Action:** Keep `EXP-V3-10 Phase A2` flags (`--crop-dark-borders`, `--auto-bg-flat`, `--dewarp-2d-3band`, `--router-percentile-border-thr`) **opt-in** in CLI/inference (great for shadowed/warped `20c_21c` phone photos), NOT default on live WebUI.
