# EXP-L2b_ext — Monotonic Dr. GRPO + Verifier v2 Continuation (`step 800 -> 1400`, `lr=2e-6`)

**Experiment ID:** `2026-12-03T20-30-exp-l2b-ext-grpo-800-to-1400`  
**Status:** `PLANNED` → `RUNNING` (Colab Slot 2 `exp-l2b-ext-slot2`)  
**Warm-Start Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000800.pt` (continuation from monotonic `EXP-L2b` climb: `step 200: 51.88` → `step 400: 53.45` → `step 600: 54.23`, `Tier-W 67.11`, `CDR 92.38`, `RWP 91.78`, `PR 0.9799`, `HW11_valid 0.4830/0.3967`, `4/4 NC PASS`).

## Summary & Hypothesis

`EXP-L2b` (Verifier v2 + Dr. GRPO + 70% HW/`T4` + 30% unlabeled real-HW) climbed strictly monotonically through `step 600` with zero collapse (`0` trunc, `0` no_eos, `4/4 NC PASS`). Extending for `+600` additional steps (`step 800 -> 1,400`, milestones at `+200/+400/+600` = `1000/1200/1400`) at halved learning rate (`--lr 2e-6`, `--kl-beta 0.05`) captures the remainder of the monotonic RLVR climb on Colab Slot 2 while `iter20_s2` / `iter21` SFT runs on Slot 1.

## Quick Links

- **Plan:** [PLAN.md](PLAN.md)
- **Windows Launcher:** [launch_exp_l2b_ext_slot2.ps1](launch_exp_l2b_ext_slot2.ps1)
- **Colab Remote Runner (reused):** `../2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled/colab_remote_grpo_l2b.py`
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_l2b_ext_grpo_800_1400/`
