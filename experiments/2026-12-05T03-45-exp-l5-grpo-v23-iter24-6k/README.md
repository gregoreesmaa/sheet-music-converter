# `EXP-L5` — Proven Verifier-`v23` Dr. GRPO from `iter24_s2 6k` EMA (Colab Slot 1)

- **Experiment ID:** `2026-12-05T03-45-exp-l5-grpo-v23-iter24-6k`
- **Status:** `LAUNCHING` (Colab Slot 1 `exp-l5-grpo-v23-iter24-6k`, strictly `H100 -> A100` ONLY)
- **Warm-Start Checkpoint:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt` (`24/24` NC PASS, `CDR 77.40`, `RWP 76.39`, `ALS 89.73`, `20c_21c 61.47`, `S_expr_text 0.3186`, `HW11v 0.5116/0.4380`, `HWM 38.96 / 30.0% CFR`)
- **Verifier & Recipe:** Exact proven `EXP-L3` recipe (`--verifier-version v23 --enable-v23-struct-rewards`, `--grad-accum 2`, `--unlabeled-frac 0.30`, `--kl-beta 0.05`, `--lr 4e-6`, `--dr-grpo`, `--zero-var-skip`, `--save-every 200`, `--max-steps 600`) on latest `origin/master` (with `BugFix-B3` DP/KL fixes).
- **HF Checkpoint Target:** `checkpoints/exp_l5_grpo_v23_iter24_6k/` (`step_{000200,000400,000600}.pt` + `latest.pt`)
- **Eval Protocol (User Standing Directive):** **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY** (no v0.2).
