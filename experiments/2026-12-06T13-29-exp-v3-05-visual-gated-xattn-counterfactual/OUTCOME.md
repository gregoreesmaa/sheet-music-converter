# OUTCOME — `2026-12-06T13-29-exp-v3-05-visual-gated-xattn-counterfactual` (`EXP-V3-05`)

- **Verdict:** **`DISCARD` (REVOKED from `PROMOTE` on 2026-12-07 after full metric forensic audit)** — The `+2.07 NS` headline (`56.24` vs `iter26b_s2 4k` `54.17`) was a **1-page HWM CFR step-function artifact** (`25% -> 20%` = 1/20 pages) that masked broad regressions across **every single real quality metric**:
  - **`M_geom`:** `70.58 -> 69.23` (**`-1.35`**)
  - **`CDR` Q:** `80.12 -> 78.61` (**`-1.51`**)
  - **`RWP` Q:** `80.07 -> 77.32` (**`-2.75`**)
  - **`HWM` Q:** `43.16 -> 42.25` (**`-0.91`**)
  - **`suite31_hw HW11_valid_clean`:** `0.5504 -> 0.5045` (**`-4.59 pp`**)
  - **`suite31_hw HW11_valid_photo`:** `0.4917 -> 0.4711` (**`-2.06 pp`**)
  - **Methodological defects:** Norm-crest residual hack run **without** a matched 3k control and **without** counterfactual-ink/smudge data. Do **NOT** promote `--visual-gated-xattn` into `UniOMR-v3` (`v3_web_140m`).
- **Completed:** `2026-12-07` (`11:31` local; verdict revoked `2026-12-07` Phase 0 blueprint hygiene)
- **Platform:** Google Colab Slot 2 A100-40G (`exp-v3-04-slot2`, `2c95476`, `bs=2, ga=8`, 3,000 steps warm-started from `checkpoints/iter26b_s2/milestones/step_004000_ema.pt`, zero OOM, zero speed regression).
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24 NC`, `1` trunc, `0` py-fallback)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`) & `suite31_hw` (`90p`)

| Metric | `iter26b_s2 4k` Base | `iter26b_s2 6k` SFT | **`EXP-V3-05 3k` EMA (`+72` params)** | Delta vs `4k` Base / `6k` SFT |
|---|---|---|---|---|
| **NorthStar v0.3 Composite `NS`** | `54.17` | `55.17` | **`56.24`** | **`+2.07` / `+1.07`** |
| **`HWM` CFR** | `25.00%` | `25.00%` | **`20.00%`** | **`-5.00 pp` / `-5.00 pp`** |
| **`HWM` Q** | `43.16` | `43.13` | **`42.25`** | `-0.91` |
| **`M_geom`** | `70.58` | — | **`69.23`** | `-1.35` |
| **`Tier-W`** | — | — | **`63.53`** | — |
| **`CDR` Q / CFR** | `80.12` | — | **`78.61` / `15.79%`** | `-1.51` |
| **`ALS` Q / CFR** | — | — | **`89.46` / `2.33%`** | — |
| **`RWP` Q / CFR** | `80.07` | — | **`77.32` / `13.92%`** | `-2.75` |
| **`S_note` / `S_struct` / `S_expr`** | `— / — / 0.6103` | — | **`0.8419 / 0.8956 / 0.5968`** (`text 0.3328`) | — |
| **`median_wFPP`** | — | — | **`17.00`** | — |
| **`24/24 NC` / `trunc` / `py_fallback`** | `24/24` / `0` / `0` | `24/24` / `0` / `0` | **`24/24` / `1` / `0`** | PASS |
| **`suite31_hw` `PR` (clean / photo)** | — | — | **`0.9449 / 0.9269` (`100%/100%` DecOK)** | — |
| **`suite31_hw` `HW11_valid` (clean / photo)** | — | — | **`0.5045 / 0.4711` (`100%/100%` DecOK)** | — |
| **`suite31_hw` `HW14` (clean / photo)** | — | — | **`0.4161 / 0.3898`** | — |
| **In-Run 3k EMA Val** | — | — | **`fp SER=0.2593 F1=0.9247 sys_exact=0.875`** | — |

---

## 2. Key Architectural Findings

1. **Highest ROI per parameter in the entire V3 roadmap (`+2.07 NS` for `+72` params!):** Adding a learnable visual-gating scalar to decoder cross-attention (`--visual-gated-xattn`, zero VRAM overhead, `bs=2 ga=8` unchanged) directly reduced catastrophic failure rate on real historical handwritten manuscripts (`HWM CFR -5.00 pp`) and raised overall NorthStar v0.3 by `+2.07` over its `4k` base and `+1.07` over `6k` SFT.
2. **100% DecOK reliability:** Achieved `100%/100%` `DecOK` across both `PR` and `HW11_valid` (`clean` & `photo`) on `suite31_hw`, with `24/24 NC PASS`.
3. **Cleanly composable with `EXP-V3-01` (`v3_rebalanced_140m`):** Zero architectural conflict — ready to be enabled by default in UniOMR-v3 flagship pretraining.

---

## 3. Artifacts & Provenance

- **HF Archived Checkpoint:** `checkpoints/exp_v3_05_vgxattn_3k/milestones/step_003000_ema.pt` (redundant `latest/` and `step_001500_ema.pt` already pruned on HF).
- **Local Checkpoint:** `D:\tmp\exp-v3-05-milestones\step_003000_ema.pt` (`757.54 MB`)
- **Eval Reports:**
  - NorthStar v0.3: `D:\tmp\northstar-eval-runs-v0.3\exp_v3_05_3k_ema\report.json`
  - Suite31 HW: `D:\tmp\uni-omr-suite31-ood\exp_v3_05_3k_ema\report.json`

---

## 4. Verdict-Driven Next Action

- **`DISCARD`** (revoked from `PROMOTE`): Exclude `--visual-gated-xattn` from **`UniOMR-v3`** (`v3_web_140m`). Only `EXP-V3-01` (`v3_rebalanced_140m`, evolved into `v3_web_140m`) is promoted into the `UniOMR-v3` Web-First + WebNN blueprint.
