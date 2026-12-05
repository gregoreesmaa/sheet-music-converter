# PLAN — `EXP-L5b`: Proven Verifier-`v23` Dr. GRPO/RLVR on `iter25_s2 step_006000_ema.pt` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k`)

- **Experiment ID:** `EXP-L5b` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k`)
- **Status:** `STAGED — HOT-SWAP ON LIVE COLAB SLOT 2 A100 (iter25-slot2) IMMEDIATELY AFTER iter25_s2 step_006000_ema.pt UPLOADS`
- **Warm-Start:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (post-WSD final EMA of `iter25_s2`, whose `2k` milestone already shattered all-time highs: `Tier-W 62.88 (+7.40)`, `M_geom 68.72`, `24/24 NC PASS`, `RWP 78.70 (12.66% CFR)`, `CDR 77.93`, `ALS 89.94`, `S_struct 0.9011`, `19c 83.92`, `20c_21c 62.70`, `HWM Q 40.43` — bottlenecked solely by `CFR_HWM = 40.0%`!).

## Hypothesis & Recipe

- **Exact Proven `EXP-L3` Verifier-`v23` Dr. GRPO Recipe** (the recipe that drove `EXP-L3 step_000400.pt` to our all-time `NS v0.3 = 55.77` and first-ever `CFR_HWM = 15.00%`, upgraded with `BugFix-B3` DP/KL fixes on `origin/master`):
  - `--verifier-version v23 --enable-v23-struct-rewards` (NEVER `v24_clean`, which regressed `-5.91 NS` in `EXP-L4` due to structural-collapse reward hacking)
  - `--grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --unlabeled-frac 0.30`
  - `--group-size 4 --temperature 0.85 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.05 --lr 4e-6`
  - `--max-steps 600 --save-every 200` (`step_000200.pt` ~2h, `step_000400.pt` ~4h, `step_000600.pt` ~6h)
- **Hypothesis:** Applying proven `v23` Dr. GRPO (`CFR_HWM` `30–40% -> 15%`) on top of `iter25_s2 6k` (`Tier-W 63+`, `24/24 NC PASS`, `HWM Q 40.4+`) should shatter **`NS v0.3 >= 60+`** while preserving `24/24 NC PASS` and pushing `HW11_valid` past `0.55 / 0.48`.

## Compute & Hot-Swap Strategy

- **Platform:** Reuse live Colab Slot 2 A100 VM (`iter25-slot2`) via `colab restart-kernel -s iter25-slot2` (**ZERO 503 provisioning wait!**), with fallback to `H100 -> A100` ONLY if provisioning fresh.
- **Checkpoints & HF Prefix:** `checkpoints/exp_l5b_grpo_v23_iter25_6k/` (`step_000200.pt`, `step_000400.pt`, `step_000600.pt`).
- **Eval Protocol (ONLY):** OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) on Agent 2's RTX 4080 SUPER.
