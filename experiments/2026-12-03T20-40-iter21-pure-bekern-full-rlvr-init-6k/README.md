# Iter 21 — RLVR→SFT Iterative Distillation (`EXP-L2b 600` Warm-Start, `16,814` Pure `bekern-full` Rows, `6k` SFT on H100/A100)

**Experiment ID:** `2026-12-03T20-40-iter21-pure-bekern-full-rlvr-init-6k`  
**Status:** `PLANNED` → `RUNNING` (Colab Slot 1 `iter21-slot1`, **`H100 -> A100` ONLY**)  
**Warm-Start Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (`NS = 54.23`, `Tier-W 67.11`, `CDR 92.38`, `RWP 91.78`, `PR 0.9799/0.9740`, `HW11_valid 0.4830/0.3967`, `4/4 NC PASS`; optimizer/step reset to 0 via `--init-from`, auto-expanded `746 -> 747` vocab).

## Summary & Hypothesis

Combines **RLVR→SFT iterative distillation** (`EXP-L2b step_000600.pt` warm-start) with Agent 3's strictly upgraded **`iter21`** manifest (`16,814` 100% pure `bekern-full` rows, `VARIANCE.md` v3 Exit-0, `5.11 GB` on HF `datasets/iter21/`):
- **`real_hw`:** `16 -> 372` (`23×` more real-HW: `312` `real_hw_pseudo` from Agent 2's `732` Rust-verified pure `bekern-full` re-decodes + `60` `real_hw_gold`, passing ALL `[P0]` real-HW era floors!)
- **`hw_sim`:** `1,535 -> 2,633` (`+EXP-D9` `v0.10.17+` T4-heavy + Non-Latin + `EXP-D8` + `hwsim_20c21c_local_1200`)
- **`printed`:** `11,850 -> 13,338` (`+intl_pd_1500` + `nonlatin_unicode_v2` + `pd_landscape_600` + `t4_bach_fb_240`)
- **`neg_control`:** `471` (`2.80%`, `50/50` clean/photo)
- **Active flags:** `--stratified-preset v8_iter20_pure`, `text_mode_gate_pos_weight=32.0`, `--aug-curriculum-ramp`, `--max-image-repeats 4`, `--require-bekern-full-gt`, `--curriculum fullpage`, `6,000` steps (`milestones: 2k, 4k, 6k`).

## Quick Links

- **Plan & Perf Gate:** [PLAN.md](PLAN.md)
- **Colab Remote Runner:** [colab_remote_iter21.py](colab_remote_iter21.py)
- **Windows Launcher (`H100 -> A100` ONLY):** [launch_iter21_slot1.ps1](launch_iter21_slot1.ps1)
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/iter21_s2/`
