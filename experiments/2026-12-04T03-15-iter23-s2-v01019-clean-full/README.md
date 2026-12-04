# Iter 23 — Clean True-`bekern-full` Flagship (`v0.10.19` + `v9_iter23` + Un-Detached L3 Text + `0` Poisoned `real_hw`, `6k` on H100/A100)

**Experiment ID:** `2026-12-04T03-15-iter23-s2-v01019-clean-full`  
**Status:** `PLANNED` → `LAUNCHING` (Colab Slot 1 `iter23-slot1`, **`H100 -> A100` ONLY**)  
**Codebase SHA:** `d1b7cc0`+ (all 12/12 dual learning scouts + 4 `ACT-NOW` Fix Waves, `57/57` Python + `251/251` `mscz-rs@bafac95` green)  
**Warm-Start Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (clean true-`bekern-full` champion, `NS 54.23`, `Tier-W 67.11`, `CDR 92.38`, `RWP 91.78`, `HWM 34.63`, `HW11_valid 0.4830/0.3967`, `4/4 NC PASS`, **ZERO `real_hw` flat-header poisoning**).

## Summary & Hypothesis

Incorporates every P0/P1 finding from the completed 12-scout dual learning loop (`learn-from-suite31` + `learn-from-northstar`) on `iter21_s2` & `iter22_s2`:
1. **Zero `real_hw` Flat-Header Poisoning:** Hardened `--require-bekern-full-gt` fail-fast gate requires genuine `<part>` + `<staff-def>` + `header_staff_def_count == modal_body_staves` (`0` fake `<schema:full>` files; `86` 100% genuine `real_hw` + `3,784` pure `hw-score-sim v0.10.19` + `bcd03ad` sims; `0` pre-`v0.10.19` `synth_hw`).
2. **Layer-3 Text Unlock (`S_expr_text 0.27 -> 0.50+`):** Un-detached `cross_banks` L3 text gradient + `3×` payload weighting + `--text-aux-loss-weight 0.25` + `tok_emb_text std=0.02` + `text_mode_gate_pos_weight=32.0`.
3. **Bulletproof Negative Controls (`24/24` v0.3 NC PASS):** `4×` NC `sys_count` loss + `626` category-stratified NCs (incl. prose & hard chord-over-lyric NCs).
4. **Staff-Tiered Stratification (`--stratified-preset v9_iter23`):** Explicit staff-tiered balance across `18,408` Exit-0 pure `bekern-full` rows.
5. **3.15× Verified Eager A100 Speed Stack (`0.315 steps/s`, `torch-compile=false`, NO `--channels-last`):** Full `6,000` steps in `~4.9h` on A100 (`~2.5h` on H100); `step_002000_ema.pt` lands in `~1.5h` and immediately feeds **`EXP-L3`** on Colab Slot 2!

## Quick Links

- **Plan & Perf Gate:** [PLAN.md](PLAN.md)
- **Colab Remote Runner:** [colab_remote_iter23.py](colab_remote_iter23.py)
- **Windows Launcher (`H100 -> A100` ONLY):** [launch_iter23_slot1.ps1](launch_iter23_slot1.ps1)
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/iter23_s2/`
