# OUTCOME — Iter 21 RLVR→SFT Pure `bekern-full` (`iter21_s2`)

**Final Status:** `STOPPED EARLY (~step 3,950 / 6,000, 0.00 CU/hr)`  
**Verdict:** **`ITERATE -> iter23`** (Stopped immediately after dual learning loop `LearnS31-06` + `LearnNS-03` discovered P0 `real_hw` flat-header poisoning).

## Summary & Root Cause

- **Speed Breakthrough Verified:** Hot-restarted onto Rounds 1–4 speed stack (`39c3cb4`, `torch-compile=false`), achieving **`0.315 steps/s` (`3.15×` faster than pre-Rounds 1–4 `0.100 steps/s`)** on Colab A100 with zero OOMs.
- **P0 Forensic Discovery (`LearnS31-06` + `LearnNS-03`):** **`93.3%` (`347/372`)** of `iter21`'s `real_hw` rows were legacy flat-header, deduplicated-clef, voice-packed `v1`/`v2a` files with `<schema:full>` blindly prepended (`part=0, sd=0`) that slipped past `--require-bekern-full-gt`. This directly taught the model to deduplicate `[G2,G2] -> [G2]` and `[F4,F4] -> [F4]` on real-HW quartets/lieder, spiking `CFR_HWM` from `25% -> 55–65%`.
- **Archived Milestones (HF):** `checkpoints/iter21_s2/milestones/step_002000_ema.pt` (also local `D:\tmp\iter21-milestones\step_002000_ema.pt`).
- **Next Action:** Hold Colab Slot 1 idle (`0.00 CU/hr`) until `iter23` ships with hard `<part>` + `<staff-def>` + `header_staff_def_count == modal_body_staves` gating, purged/re-decoded clean `real_hw`, `v9_iter23`, and `5,000` pure `hw-score-sim v0.10.19`.
