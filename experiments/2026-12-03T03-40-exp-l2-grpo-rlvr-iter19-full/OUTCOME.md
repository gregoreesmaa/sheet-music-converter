# OUTCOME — `2026-12-03T03-40-exp-l2-grpo-rlvr-iter19-full` (`EXP-L2`: `bekern-full` GRPO/RLVR on `iter19_s2 2k`)

## 1. Verdict

**`DISCARD -> MANDATORY ITERATE`** (Peak milestone `step_000400` improved `bekern-full` NorthStar v0.2 from `51.98 -> 53.36` and cut `CFR_HWM` `30.0% -> 25.0%`, but did not clear the promotion gate `NS_nc >= 58.0` / `HWM >= 39.0` or beat the active WebUI champion `EXP-L1 400` at `NS_nc 54.86` / `HWM 37.24`; `step_000800` mildly drifted on HWM under v1 GRPO to `CFR_HWM 45.0%` while setting new printed/ALS/NTSR records. Follow-up `EXP-L2b` with Verifier-v2 + Dr. GRPO + 70% HW/T4 + 30% unlabeled real-HW is already running on Colab Slot 2.)

---

## 2. Measured Evaluation Results (Apples-to-Apples)

### OMR-NorthStar v0.2 (`117` pages, 100% Rust `assembly-serialize`, `4/4` NC PASS)

| Checkpoint | `NS = NS_nc` | `Tier-W NS` | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR`) | `S_expr_text` | `med wFPP` | `mean NTSR` | NC Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-L1 400` (`v2a`, WebUI champ) | **54.86** | **66.28** | 87.98 (3.23%) | 87.08 (9.68%) | 90.04 (3.23%) | **37.24 (25.0%)** | 0.2655 | 42.0 | 0.585 | 4/4 PASS |
| `iter19_s2 2k` (`bekern-full` init) | 51.98 | 64.80 | 91.29 (3.23%) | 86.07 (9.68%) | **90.88 (3.23%)** | 34.01 (30.0%) | 0.2566 | 25.0 | 0.738 | 4/4 PASS |
| `EXP-L2 200` | 49.57 | 63.98 | 89.25 (6.45%) | 85.56 (9.68%) | 89.69 (12.90%) | 33.20 (35.0%) | 0.2389 | 30.0 | 0.717 | 4/4 PASS |
| **`EXP-L2 400` (peak)** | **53.36** | 59.59 | 89.89 (6.45%) | 84.33 (12.90%) | 88.96 (12.90%) | **34.92 (25.0%)** | 0.2301 | 35.5 | 0.700 | 4/4 PASS |
| `EXP-L2 800` (`max_sys_overrun=None`, true) | 47.30 | 65.55 | **91.37 (0.00%)** | **88.16 (3.23%)** | 90.79 (3.23%) | 33.34 (45.0%) | **0.2655** | **24.0** | **0.752** | 4/4 PASS |
| `EXP-L2 800` (`max_sys_overrun=1`, buggy `e5e8045` default) | *32.61* | *38.91* | *91.37 (0.00%)* | *71.29 (41.94%)* | *83.86 (22.58%)* | *28.66 (80.0%)* | *0.2655* | *57.0* | *0.662* | *4/4 PASS* |

### `suite31_hw` (`45` pieces × `clean`/`photo` = `90` pages)

| Checkpoint | `PR clean / photo` | `HW14 clean / photo` | `HW11_valid clean / photo` | `HW DecOK (cl/ph)` | `HW rest_ex (cl/ph)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `iter19_s2 2k` (init) | **0.9795** / 0.9526 | **0.3860** / 0.3331 | **0.4653** / 0.3999 | 1.00 / 0.93 | 3 / 30 |
| `EXP-L2 200` | 0.9696 / **0.9640** | 0.3563 / 0.3190 | 0.4275 / 0.3824 | 1.00 / 0.86 | 50 / 11 |
| `EXP-L2 400` | 0.9705 / 0.9612 | 0.3844 / **0.3391** | 0.4644 / **0.4073** | **1.00 / 1.00** | 27 / 13 |
| `EXP-L2 800` | 0.9762 / 0.9635 | 0.3810 / 0.3334 | 0.4605 / 0.4007 | **1.00 / 1.00** | **2 / 7** |

---

## 3. Forensic Findings & Critical Bug Caught

1. **Smoking-Gun P0 Eval Bug (`e5e8045` `--max-sys-overrun=1` default) Caught & Reverted (`5aa9f98`):**
   - The initial `EXP-L2 800` NorthStar v0.2 run appeared to collapse to `NS = 32.61` (`CFR_HWM 80.0%`, `ALS CFR 41.94%`, `RWP CFR 22.58%`), contradicting its strong `suite31_hw` result (`PR 0.9762/0.9635`, `HW11_valid 0.4605/0.4007`, `100% DecOK`).
   - Re-running `EXP-L2 800` on NorthStar v0.2 with `--max-sys-overrun -1` (disabled) recovered **`+14.69 NS pts` (`32.61 -> 47.30`)**, `ALS +16.87 pts` (`CFR 41.94% -> 3.23%`), `RWP +6.93 pts` (`CFR 22.58% -> 3.23%`), and `HWM +4.68 pts` (`CFR 80.0% -> 45.0%`).
   - Root cause: `max_sys_overrun=1` hard-capped emitted systems at `round(sys_count_pred) + 1`, prematurely terminating 27 pages whenever `sys_count_pred` under-predicted on degraded/handwritten pages. Fixed in `5aa9f98` (default reverted to `None`).
2. **True `EXP-L2` Learning Dynamics:**
   - `EXP-L2 400` is the strongest `bekern-full` (`746`-vocab) checkpoint to date on NorthStar v0.2 (`NS 53.36`, `HWM 34.92`, `CFR_HWM 25.0%`, `100%` photo `DecOK` on `suite31_hw`).
   - Between `step 400` and `step 800`, `EXP-L2` achieved all-time records on printed/ALS/human-utility (`CDR 0.00% CFR`, `ALS 88.16 / 3.23% CFR`, `median_wFPP 24.0`, `mean_NTSR 0.752`, `S_note 0.8545`, `S_struct 0.9052`, `HW rest_ex 2/7`), but HWM `CFR` drifted upward (`25.0% -> 45.0%`) due to v1 GRPO reward lacking explicit length-ratio / structural-completeness balance on dense `T4` HW manuscripts (`beethoven-op135`, `mozart-k421`, `debussy-lindaraja`).
3. **Mandatory Iteration Action (Already Active):**
   - `EXP-L2b` (Colab Slot 2) upgrades to Verifier-v2 + Dr. GRPO + 70% HW/T4 + 30% unlabeled real-HW structural GRPO (`f207365`), warm-started from `iter19_s2 2k`.
   - Zero-retrain inference probes (Probes A/B/C: router/res cap `9216/2048`, `--mode-gate-thresh 0.15` + `--struct-mbr`, and `system_strip_fallback.py` on HWM CFR pages) are running on the local RTX 4080S to attack `CFR_HWM` immediately.

---

## 4. Artifacts

- NorthStar v0.2 reports:
  - `D:\tmp\northstar-eval-runs-v0.2\exp-l2-200\report.json`
  - `D:\tmp\northstar-eval-runs-v0.2\exp-l2-400\report.json`
  - `D:\tmp\northstar-eval-runs-v0.2\exp_l2_800_no_overrun\report.json` (true un-truncated)
  - `D:\tmp\northstar-eval-runs-v0.2\exp_l2_800\report.json` (archived `max_sys_overrun=1` bug evidence)
- `suite31_hw` reports:
  - `D:\tmp\uni-omr-suite31-ood\exp_l2_200_suite31_hw.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_l2_400_suite31_hw.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_l2_800\report.json`
- HF checkpoints: `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_l2_grpo_iter19_full/step_{000200,000400,000800}.pt`
