# OUTCOME — `EXP-L4` (`v24_clean` 3-Term Smooth Multiplicative RLVR on `iter24_s2 6k`)

- **Experiment ID:** `2026-12-04T16-20-exp-l4-clean-rlvr-v24`
- **Verdict:** **`DISCARD`** (stopped immediately on Colab Slot 1 after `step_000050.pt` regressed sharply; pivoted Slot 1 to **`EXP-L5`** using proven `v23` verifier on `iter24_s2 6k`!)
- **Date Closed:** `2026-12-05`
- **Warm-Start:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt` (`NS v0.3 = 51.26`, `HWM = 38.96 / 30.00% CFR`, `ALS = 89.73 / 2.33% CFR`, `24/24 NC PASS`, `HW11_valid = 0.5116 / 0.4380`)
- **Verified Eval Artifacts on Disk:**
  - `D:\tmp\northstar-eval-runs-v0.3\exp_l4_50\report.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_l4_50\report.json`

## Measured Results (`NorthStar v0.3` 261p + `suite31_hw` 90p)

| Milestone | NS v0.3 | Tier-W | M_geom | CDR (CFR) | ALS (CFR) | RWP (CFR) | HWM (CFR) | NC (v0.3) | mean_NTSR | NUPR | S31 PR (C/P) | S31 HW14 (C/P) | S31 HW11_valid (C/P) |
|---|---:|---:|---:|---|---|---|---|---|---:|---:|---|---|---|
| `iter24_s2 6k` (warm-start) | `51.26` | `55.48` | `67.42` | `77.40 (18.95%)` | `89.73 (2.33%)` | `76.39 (15.19%)` | `38.96 (30.00%)` | `24/24` | `0.722` | `11.8%` | `0.9347 / 0.9296` | `0.4229 / 0.3628` | `0.5116 / 0.4380` |
| **`EXP-L4 step_000050.pt` (DISCARD)** | **`45.35` (`-5.91`)** | `55.71` | `65.54` | `77.02 (22.11%)` | **`85.34 (11.63%)`** | `74.91 (20.25%)` | **`37.47 (45.00%)`** | `24/24` | **`0.601`** | `14.4%` | `0.9346 / 0.9309` | `0.4006 / 0.3545` | **`0.4858 / 0.4270`** |

## Root Cause Analysis

- **Structural-collapse reward hacking under `v24_clean`:** Stripping `v23`'s explicit anti-collapse and syntax/structural guards in favor of the minimal 3-term multiplicative `v24_clean` reward allowed the policy to exploit partial content credit while collapsing system/staff structure:
  - `CFR_HWM` jumped **`30.00% -> 45.00%` (`+15.0 pp`)**
  - `ALS CFR` jumped **`2.33% -> 11.63%` (`+9.3 pp`)**
  - `structural_collapse` rate jumped **`12.2% -> 17.3%`**
  - `mean_NTSR` dropped **`0.722 -> 0.601`** (`-0.121`)
  - `suite31_hw` `HW11_valid` dropped **`0.5116/0.4380 -> 0.4858/0.4270`** (`-2.58 / -1.10 pp`)
- **Only positive:** `24/24` v0.3 NC PASS (`0.0% NMHR`) was preserved.

## Decision & Next Action

- **DISCARD `EXP-L4` / `v24_clean` minimal verifier**; stop Colab Slot 1 immediately (saving ~75% of run CU).
- **Pivot Slot 1 immediately to `EXP-L5`:** Run our **proven `v23` verifier** (which drove `EXP-L3 400` to all-time champion `NS v0.3 = 55.77`, `CFR_HWM = 15.0%`) on the stronger `iter24_s2 6k` SFT base (`24/24 NC`, `CDR 77.40`, `RWP 76.39`, `20c_21c 61.47`).
