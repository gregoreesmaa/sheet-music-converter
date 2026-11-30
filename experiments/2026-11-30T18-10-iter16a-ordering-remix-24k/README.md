# Iter 16a — Ordering & Clean HW Remix 24k (`iter16a_s2` + `iter16a_kdhw`)

**Date:** 2026-11-30  
**Experiment ID:** `2026-11-30T18-10-iter16a-ordering-remix-24k`  
**Recipe:** `recipe_iter16a` (`tmp-train/mvd/iter_recipe.py`, preset `iter15_pro200m`, legacy 265-vocab; `bekern-full` deferred to Iter 17)  
**Commits:** `1227152` (post-purge `v5_iter16_24k` weights) / `b548677` (`gpu_guard` idle VRAM threshold)  
**Active Goal:** Handwriting Strict Note F1 `>= 0.85` (14 real historical HW pieces on `suite31_hw`, clean & photo) **AND** OMR-NorthStar v0.2 `NS >= 80`.

## Arms

| Arm | Run Tag | Hardware | HF Checkpoint Prefix | Local Dir | Key Delta vs Baseline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Primary (`s2_full`)** | `iter16a_s2` | Colab A100 (`iter16a-s2-a100`) | `checkpoints/iter16a_s2/` | `D:\tmp\iter16a_s2` | Warm-start from Iter 15 64k EMA (`step_064000_ema.pt`), clean post-purge `uni_fullpage_iter16.jsonl` (`55,261` rows), `v5_iter16_24k` stratified remix, `--struct-token-loss-weight 2.0`, `--cass-start-frac 0.20`, `--kd-hw-scale 0.0`, `24,000` steps |
| **A/B Arm (`kd-hw`)** | `iter16a_kdhw` | Local RTX 4080 SUPER | `checkpoints/iter16a_kdhw/` (local-staged) | `D:\tmp\iter16a_kdhw` | Same recipe with `--kd-hw-scale 0.5` (Iter 14 teacher is ahead on HW: `0.265 / 0.245` vs Iter 15 `0.209 / 0.224`) |

## Baselines to Beat

- **Iter 15 64k EMA (`step_064000_ema.pt`):** `suite31_hw` printed `0.9398 / 0.9369`, HW `0.209 / 0.224` (TokF1 `0.758`, LCS `0.290`, gap `0.468`), all45 `0.7125 / 0.7150`; NorthStar v0.2 `31.35` (HWM `21.46`).
- **Iter 14 `v2a` 16k (same-pack reference):** `suite31_hw` printed `0.9345 / 0.9291`, HW `0.265 / 0.245`; NorthStar v0.2 `35.75` (HWM `24.46`).

## Files

- `PLAN.md` — full hypothesis, data mix, hyperparameters, and `8k / 16k / 24k` `iter_gates.py` STOP/WARN gates.
- `OUTCOME.md` — to be written upon completion or STOP-gate trip (mandatory per `.agents/skills/experiment-finished/SKILL.md` + `.agents/skills/learn-from-suite31/SKILL.md`).
