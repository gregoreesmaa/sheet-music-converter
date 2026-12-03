# Iter 22 — RLVR→SFT Flagship (`17,855` Pure `bekern-full`, `745` Real-HW, `3,272` `hw_sim`, `200` Hard Chord-Lyric NCs, `6k` on H100/A100)

**Experiment ID:** `2026-12-03T21-52-iter22-pure-bekern-full-745realhw-6k`  
**Status:** `PLANNED` → `RUNNING` (Colab Slot 2 `iter22-slot2`, **`H100 -> A100` ONLY**)  
**Warm-Start Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (verified peak `NS = 54.23`, `Tier-W 67.11`, `CDR 92.38`, `RWP 91.78`, `HWM 34.63`, `HW11_valid 0.4830/0.3967`, `4/4 NC PASS`; optimizer/step reset to 0 via `--init-from`, `746 -> 747` vocab).

## Summary & Hypothesis

Directly addresses all remaining bottlenecks on `suite31_hw` HW (`>= 0.85`), NorthStar v0.2 (`>= 80`), and NorthStar v0.3 (`24/24` NC PASS) using Agent 3's **`iter22`** dataset (`17,855` 100% pure `bekern-full` rows, Exit-0 strict `VARIANCE.md` v3 CI audit, `5.43 GB` on HF `datasets/iter22/`):
- **`real_hw`:** **`745`** (`606` `real_hw_pseudo` + `139` `real_hw_gold` — **46.6× `iter20`**, **2× `iter21`**, incl. ALL `138` eyeball-verified `Wave 6` `20c_21c` real-HW + Agent 2's `732` re-decoded real-HW + `Wave 5` GOLD)
- **`hw_sim`:** **`3,272`** (ALL `4,500` `EXP-D9` `v0.10.17+` + `EXP-D8` + `2,223` local `20c_21c` modern HW)
- **`neg_control`:** **`500`** (`2.80%`, incl. **`200` hard chord-over-lyric NCs** targeting NorthStar v0.3 `nc03-hard-chord-lyric-01` -> `24/24` NC PASS!)
- **`printed`:** **`13,338`** (`instruments_5k`, `jazz_slash_600`, `multilingual_l3_500`, `intl_pd_1500`, `nonlatin_unicode_v2`, `pd_landscape_600`, `t4_bach_fb_240`, `phase1_printed_10k`)
- **Active flags:** `--stratified-preset v8_iter20_pure`, `text_mode_gate_pos_weight=32.0`, `--aug-curriculum-ramp`, `--max-image-repeats 4`, `--require-bekern-full-gt`, `--curriculum fullpage`, `6,000` steps (`milestones: 2k, 4k, 6k`).

## Quick Links

- **Plan:** [PLAN.md](PLAN.md)
- **Colab Remote Runner:** [colab_remote_iter22.py](colab_remote_iter22.py)
- **Windows Launcher (`H100 -> A100` ONLY):** [launch_iter22_slot2.ps1](launch_iter22_slot2.ps1)
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/iter22_s2/`
