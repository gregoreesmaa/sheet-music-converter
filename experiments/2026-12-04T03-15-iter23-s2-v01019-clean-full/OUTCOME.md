# OUTCOME — `iter23_s2` (Clean True-`bekern-full` 6k SFT on `datasets/iter23/`)

- **Experiment ID:** `2026-12-04T03-15-iter23-s2-v01019-clean-full`
- **Verdict:** **`PROMOTE` (`step_002000_ema.pt` -> WebUI & NorthStar v0.3 Champion) + `ITERATE` (`EXP-L3` RLVR + `EXP-A01+A12` arch proxy + `iter24` expanded data)**
- **Hardware:** Colab Slot 1 (`iter23-slot1`, `NVIDIA A100` 40 GB, `torch-compile=false` eager Rounds 1–4 speed stack, `~0.31 steps/s`, `6,000 / 6,000` steps `rc=0`, VM cleanly terminated at `0.00 CU/hr`)
- **Warm-Start:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt`
- **Dataset:** `datasets/iter23/` (`18,362` 100% genuine `<part><staff-def>` `bekern-full` rows, `0` fake `<schema:full>`, `0` pre-`v0.10.19` `synth_hw`, `v9_iter23`, `--require-bekern-full-gt`, `--text-aux-loss-weight 0.25`)

## Complete Milestone Curve (`suite31_hw` `90p` + NorthStar v0.3 `261p`)

| Milestone | Internal Val `composite_ser` | NorthStar v0.3 `NS` | `HWM` (`CFR_HWM`) | `ALS` | `RWP` | `20c_21c` | `NC` Pass | `suite31_hw` `HW11_valid` (clean / photo) | `suite31_hw` `HW14` (clean / photo) |
|---|---|---|---|---|---|---|---|---|---|
| **`step_002000_ema.pt` (PEAK)** | `0.3772` | **`52.47`** (ALL-TIME RECORD) | **`40.38`** (`25%`) | `89.22` | — | `53.76` | `22/24` | **`0.5151 / 0.4510`** | **`0.4248 / 0.3715`** |
| `step_004000_ema.pt` | — | `49.03` | `38.96` (`35%`) | `89.62` | — | `54.24` | `22/24` | `0.5023 / 0.4186` | — |
| `step_006000_ema.pt` (post-WSD) | **`0.3683`** | `48.89` | `38.63` (`35%`) | **`89.90`** (`2.33%` CFR) | **`74.18`** (`18.99%` CFR) | — | `22/24` | `0.4776 / 0.4121` | — |

*(Note: `step_002000_ema.pt` was also evaluated on legacy v0.2 before the user's standing directive switching exclusively to NorthStar v0.3 `261p`: `NS v0.2 = 57.71`, `Tier-W 72.99`, `4/4 NC PASS`. All milestones from `4k` onward and all future experiments report NorthStar v0.3 `261p` + `suite31_hw` `90p` exclusively.)*

## Key Takeaways

1. **Purging fake `<schema:full>` `real_hw` + pure `hw-score-sim v0.10.19` produced a massive jump at `2k`:**
   - Restored `CFR_HWM` from `55–65%` (poisoned `iter21`/`iter22`) back down to **`25%`** and shattered all-time records on NorthStar v0.3 (`NS = 52.47`, `HWM = 40.38`) and `suite31_hw` (`HW11_valid = 0.5151 / 0.4510`, `HW14 = 0.4248 / 0.3715`).
   - Promoted `step_002000_ema.pt` to WebUI champion.
2. **Clear `2k -> 6k` SFT-vs-HW trade-off:**
   - Printed/layout/text quality continued improving through WSD cooldown (`6k`: `ALS = 89.90`, `RWP = 74.18`, `mean_NTSR = 0.708`, `0` trunc/no_eos, internal val `composite_ser = 0.3683`).
   - Real handwritten OOD (`HWM`, `HW11_valid`) peaked at **`2k`** and slowly drifted (`40.38 -> 38.96 -> 38.63`, `CFR_HWM 25% -> 35%`, `HW11_valid 0.5151/0.4510 -> 0.4776/0.4121`) as SFT overfit the synthetic/printed majority (`86` genuine real-HW rows repeated across 6k steps).
3. **Validated Immediate Follow-Ups (Already Running):**
   - **`EXP-L3`** (Colab Slot 2 A100): Verifier-v23 Dr. GRPO + 30% unlabeled real-HW warm-started from the undisputed `2k` peak (`step_000200.pt` currently evaluating on RTX 4080S).
   - **`EXP-A01+A12`** (Colab Slot 1 A100): Exact `+2k` apples-to-apples architectural HW-boost proxy (`ColumnarStaffRectifier` + `StructureVerifyHead` + `EosProgressGate`) warm-started from `2k`.
   - **`iter24`**: Expand genuine strict multistaff `bekern-full` `real_hw` (Wave 9 `+132` pages + further waves) + orchestral/20c-21c boost + promoted Wave-A architecture.
