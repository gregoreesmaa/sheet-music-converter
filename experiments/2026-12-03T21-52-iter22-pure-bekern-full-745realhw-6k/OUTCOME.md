# OUTCOME — Iter 22 RLVR→SFT Pure `bekern-full` (`iter22_s2`)

**Final Status:** `STOPPED EARLY (~step 4,050 / 6,000, 0.00 CU/hr)`  
**Verdict:** **`ITERATE -> iter23`** (Stopped immediately after `step_004000_ema.pt` landed on HF once dual learning loop `LearnS31-06` + `LearnNS-03` uncovered P0 `real_hw` flat-header poisoning).

## Measured Results (`step_002000_ema.pt`, Agent 2 on RTX 4080S)

| Metric | `EXP-L2b 600` (Warm-Start) | `iter22_s2 2k EMA` | Delta |
|---|---:|---:|---:|
| **`suite31_hw` `HW11_valid` (clean / photo)** | 0.4830 / 0.3967 | 0.4726 / **0.4278 (ALL-TIME REC)** | -0.0104 / **+0.0311** |
| **`suite31_hw` `HW14` (clean / photo)** | 0.3988 / 0.3309 | 0.3904 / **0.3552 (ALL-TIME REC)** | -0.0084 / **+0.0243** |
| **NorthStar `CDR / ALS / RWP`** | 92.38 / 87.00 / 91.78 | 92.35 / 87.73 / **92.35 (ALL-TIME REC)** | -0.03 / +0.73 / **+0.57** |
| **NorthStar `S_expr_text` / `med_wFPP`** | 0.2655 / 24.0 | **0.2706 (NEW HIGH)** / **20.0** | **+0.0051** / **-4.0** |
| **NorthStar `HWM` (`CFR_HWM`)** | **34.63 (25.0%)** | 30.29 (55.0%) | -4.34 (+30.0 pp) |
| **NorthStar NC (`4/4`)** | **4/4 PASS** | 2/4 PASS (`neg-program-notes-02`) | FAIL |

## Key Forensic Takeaways

1. **Massive Signal on Real-HW Photo & Printed:** Even with poisoned `real_hw` headers, `iter22_s2 2k` shattered all-time records on `HW11_valid_photo (0.4278, +3.11 pp)`, `HW14_photo (0.3552)`, `RWP (92.35, delta_photo=+0.00)`, `med_wFPP (20.0)`, and `S_expr_text (0.2706)`.
2. **P0 Root Cause of `CFR_HWM 55%` (`LearnS31-06` + `LearnNS-03`):** **`91.8%` (`684/745`)** of `iter22`'s `real_hw` rows were legacy flat-header, deduplicated-clef, voice-packed `v1`/`v2a` files with `<schema:full>` blindly prepended (`part=0, sd=0`) that bypassed `--require-bekern-full-gt`.
3. **Speed Benchmark Promoted:** Verified **`0.315 steps/s` (`3.15×` speedup)** on Colab A100 with Rounds 1–4 speed stack (`torch-compile=false`, zero OOMs).
4. **Archived Milestones (HF):** `checkpoints/iter22_s2/milestones/step_002000_ema.pt` and `step_004000_ema.pt` (landed before stop).
5. **Next Action:** Hold Colab Slot 2 idle (`0.00 CU/hr`) until `iter23` ships with hard `<part>` + `<staff-def>` + `header_staff_def_count == modal_body_staves` gating, clean `real_hw`, `v9_iter23`, and `5,000` pure `hw-score-sim v0.10.19`.
