# EXP-L6b: RLVR-Next (`DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve`) on `iter26b_s2 4k` EMA

- **Created:** `2026-12-06 06:20` local
- **Owner:** Agent 1 (Colab Slot 2 — warm A100 hot-swap from `iter26b-slot2`, zero 503 wait)
- **Launcher:** `experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/launch_exp_l6_unified.ps1`
  - `-SessionName iter26b-slot2 -ReuseExistingSession -BaseCkptHfPath checkpoints/iter26b_s2/milestones/step_004000_ema.pt -Tag exp_l6b_unified_10k_iter26b_4k`
- **HF Checkpoint Prefix:** `checkpoints/exp_l6b_unified_10k_iter26b_4k/`
- **Local Milestone Dir:** `D:\tmp\exp-l6b-unified-milestones\`

## Hypothesis
Stacking our unified RLVR-Next recipe (`DAPO` `ppo_epochs=2`, `clip=[0.20, 0.28]`, token-norm + `DensePRM` `alpha=0.35` + `MVSC` multi-view self-consistency + `PolicyEMA 0.995` + `--expr-preserve-weight 0.25` on `rlvr_megacorp_unlabeled_10k.tar`) directly on top of **`iter26b_s2 step_004000_ema.pt`** (our new `-PureCEKeepSysStruct` SFT checkpoint with restored `SysYHead`, `struct=3.0`, all-time-low `fullpage_hw_val SER = 0.4983`, and `+8.64 NS` causal breakthrough already confirmed at `2k`) will combine `iter26b_s2`'s superior SFT HW/expression/structure foundation with `EXP-L6-Unified`'s record `Tier-W` (`66.94`), `RWP CFR` (`7.59%`), `CDR CFR` (`12.63%`), and `NUPR` (`8.4%`) gains to break past `NS >= 56–58+` and `HW11v_clean >= 0.58+` while maintaining `24/24 NC PASS`.

## Key Configuration
- **Base Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (`-PureCEKeepSysStruct`, `fullpage_hw_val SER=0.4983`, `fullpage_val SER=0.2631`).
- **Training Data (3 HF shards):**
  - `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar`
  - `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar`
  - `datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar` (`10,000` music-only pure-HW pages)
- **Hard Cap:** `400` steps (`--save-every 200`, `--save-every-minutes 10`), `H100 -> A100` ONLY (`0` L4 fallback).
- **Eval Protocol (STRICT):** **OMR-NorthStar v0.3 (`261p`, `24/24` NC) + `suite31_hw` (`90p`) ONLY** (at `step 200` EMA and `step 400` EMA).

## Success / Kill Criteria
- **PROMOTE:** `NS v0.3 > 55.77` (beats `EXP-L3`) AND `24/24 NC PASS` (beats `EXP-L5b`'s `55.06`), OR new all-time `HW11v` / `Tier-W` / `HWM` record without NC regression.
- **ITERATE:** Improves `Tier-W` / `HWM` / `HW11v` over `iter26b_s2 4k` but misses `NS` peak due to isolated CFR/EOS edge cases.
- **DISCARD:** Regresses both `NS v0.3` and `HW11v` relative to `iter26b_s2 4k`, or fails `24/24` NC.
