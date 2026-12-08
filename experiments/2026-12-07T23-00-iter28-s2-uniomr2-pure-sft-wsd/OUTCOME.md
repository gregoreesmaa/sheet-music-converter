# OUTCOME — `2026-12-07T23-00-iter28-s2-uniomr2-pure-sft-wsd` (`iter28_s2`)

- **Verdict:** **`DISCARD` (as NorthStar v0.3 champion — `iter27_s2 6k` `NS 59.88` remains `#1` live WebUI default!)** — **MANDATORY ITERATE** (shattered ALL 4 `suite31_hw` HW records + best-ever `delta_engraver = +28.75` and `s_expr_text = 0.3538`, but regressed NorthStar `NS` to `54.62` due to `20c_21c = 53.91 [-7.68]` and `HWM CFR = 25.0% [+10 pp]`).
- **Base Checkpoint:** `checkpoints/iter27_s2/milestones/step_006000_ema.pt` (`NS v0.3 = 59.88`, `24/24 NC PASS`, `HWM 46.46 / 15.0% CFR`, `ALS 90.09 / 0.00% CFR`, `HW11v_clean 0.5792 / photo 0.4937`)
- **Platform:** Google Colab Slot 1 A100-40G (`iter28-slot1`, `6000/6000`, `rc=0`, hot-swapped in-place at step `1064` to commit `6e1895d` enabling `non_musescore_engraved: 8,451` @ `13%` weight; auto-terminated cleanly to `0.00 CU/hr` upon completion).
- **Local Archives Retained:** `D:\tmp\iter28-milestones\step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt`.
- **HF Cleanup:** Pruned `checkpoints/iter28_s2/latest/`, `step_002000_ema.pt`, and `step_004000_ema.pt` (kept `step_006000_ema.pt` archived on HF for diagnostic/ablation reference).

---

## 1. Apples-to-Apples Results (NorthStar v0.3 `261p` + `suite31_hw` `90p`)

| Checkpoint | NS v0.3 | M_geom | Tier-W | CDR (CFR) | ALS (CFR) | RWP (CFR) | HWM (CFR) | `delta_engraver` | `s_expr_text` | `20c_21c` | NC | `HW11v` (C / P) | `HW14` (C / P) | `PR` (C / P) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`iter27_s2 6k` (#1 Champ)** | **59.88** | **71.19** | — | — | **90.09 (0.00%)** | — | **46.46 (15.0%)** | +33.06 | 0.3458 | **61.59** | 24/24 | 0.5792 / 0.4937 | — | — |
| `iter28_s2 2k_ema` (pre-WSD) | 53.76 (-6.12) | 69.31 | 61.72 | 75.51 | 89.56 | 75.73 | 45.07 (30.0%) | **+28.32** | — | — | 24/24 | **0.6324** / 0.5049 | **0.5152** / 0.4148 | 0.9346 / 0.9296 |
| `iter28_s2 6k_ema` (post-WSD) | 54.62 (-5.26) | 68.45 | 61.23 | 75.83 (17.89%) | 86.49 (2.33%) | 75.51 (13.92%) | 44.34 (25.0%) | **+28.75** | **0.3538** | 53.91 (-7.68) | 24/24 | 0.6063 / **0.5139** | 0.4897 / **0.4229** | 0.9319 / 0.9347 |

- **Reports:**
  - `D:\tmp\northstar-eval-runs-v0.3\iter28_s2_6k_ema\report.json` (`0` trunc, `24/24 NC PASS`)
  - `D:\tmp\uni-omr-suite31-ood\iter28_s2_6k_ema\report.json`
- **Colab Val @ 6k EMA:** `fullpage_val SER=0.3840 F1=0.8501 sys_exact=0.611`; `fullpage_hw_val SER=0.5941 F1=0.6816`.

---

## 2. Wins vs Regressions & Next-Iteration Actions (`iter29`)

### Verified Wins (KEEP for `iter29`)
1. **Real HW Breakthrough (`suite31_hw`):** Shattered ALL 4 HW all-time records — `HW11_valid_clean` broke `0.60` (`0.6324 @ 2k`, `0.6063 @ 6k`), **`HW11_valid_photo = 0.5139`** (all-time record), **`HW14_clean = 0.5152 @ 2k`**, **`HW14_photo = 0.4229 @ 6k`**!
2. **Non-MuseScore Engraving Gap Cut by `-4.31` to `-4.74`:** `non_musescore_engraved` (`8,451` rows @ `13%` weight) drove **`delta_engraver = +28.32` @ 2k / `+28.75` @ 6k** (best ever, down from `+33.06`!).
3. **Expressive Text Record:** **`s_expr_text = 0.3538`** (new all-time record).

### Regressions to Diagnose Before `iter29` (MANDATORY FORENSIC LEARN)
1. **`NS v0.3` dropped `59.88 -> 54.62` (`-5.26`):** Driven by **`20c_21c = 53.91` (`-7.68`)**, **`ALS = 86.49 (2.33% CFR)`** (vs `90.09 / 0.00%`), and **`HWM CFR = 25.0%`** (vs `15.0%`).
2. **Key Suspects for Forensic Scouts:**
   - **High LR (`lr=1.0e-4`, `muon-lr=1.5e-4`) on a WSD-cooled `59.88 NS` warm-start** + **hot-swap at step `1064` that re-anchored `EXP-U05 KL-Lock` from `iter27_s2 6k` to `iter28_s2 step 1064 EMA`** (`src=resume_ema` warning in log line 60 — `iter29` MUST pin `--pseudo-rkl-ref-ckpt` to the original `iter27_s2 6k` anchor!).
   - **`v12_iter28` strata shift** (cutting `legacy_printed` to `17%` + pushing `synth_hw` to `45%` + `real_hw` to `8%` lifted `suite31_hw` massively while hurting `ALS` / `20c_21c` printed/modern coverage).
   - **Follow-Up:** Run `learn-from-northstar` forensic comparison of `iter28_s2 6k` vs `iter27_s2 6k` before launching `iter29_s2` (with pinned `--pseudo-rkl-ref-ckpt`, lower warm-start LR, and rebalanced strata)!
