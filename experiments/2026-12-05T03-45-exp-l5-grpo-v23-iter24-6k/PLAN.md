# PLAN — `EXP-L5` (Proven `EXP-L3` Verifier-`v23` Dr. GRPO on `iter24_s2 6k` EMA)

## Hypothesis

Applying our proven `EXP-L3` Verifier-`v23` Dr. GRPO recipe (which lifted `iter23_s2 2k` from `NS v0.3 52.47 -> 55.77` and cut `CFR_HWM 25% -> 15%`) directly on top of our strictly stronger `iter24_s2 step_006000_ema.pt` SFT base (`24/24` NC PASS, `CDR 77.40`, `RWP 76.39`, `20c_21c 61.47`, `S_expr_text 0.3186`) with `--grad-accum 2 --save-every 200 --max-steps 600` (and `BugFix-B3` DP/KL fixes) will cut `CFR_HWM` from `30% -> <= 15%` while preserving `24/24` NC PASS and pushing `NS v0.3` toward `60+`.

## Exact Configuration

- **Hardware:** Colab Slot 1 (`exp-l5-grpo-v23-iter24-6k`), strictly **`H100 -> A100` ONLY** (zero L4 fallback).
- **Warm-Start:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt`.
- **Flags:** `--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --unlabeled-frac 0.30 --group-size 4 --temperature 0.85 --top-p 0.95 --kl-beta 0.05 --lr 4e-6 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --max-steps 600 --save-every 200 --log-every 5 --bf16 --grad-checkpoint`.
- **Milestones:** Pull `step_000200.pt` (~2h), `step_000400.pt` (~4h), `step_000600.pt` (~6h) to `D:\tmp\exp-l5-milestones\` and hand off to Agent 2 for **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY**.
