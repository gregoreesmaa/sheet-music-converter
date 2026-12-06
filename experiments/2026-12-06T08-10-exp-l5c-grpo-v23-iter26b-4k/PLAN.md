# EXP-L5c: Proven Verifier-v23 Dr. GRPO (`400`-Step Hard Cap) on `iter26b_s2 4k` EMA

- **Created:** `2026-12-06 08:06` local
- **Owner:** Agent 1 (Colab Slot 1 — `H100 -> A100` ONLY, zero L4 fallback)
- **Launcher:** `experiments/2026-12-06T08-10-exp-l5c-grpo-v23-iter26b-4k/launch_exp_l5c_slot1.ps1`
- **HF Checkpoint Prefix:** `checkpoints/exp_l5c_grpo_v23_iter26b_4k/`
- **Local Milestone Dir:** `D:\tmp\exp-l5c-milestones\`

## Hypothesis
`iter26b_s2 step_004000_ema.pt` (`-PureCEKeepSysStruct`) just shattered five project-history barriers purely from SFT (`M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `S_expr = 0.6103`, `HW11v_photo = 0.4917`, `24/24 NC PASS`, `NS = 54.17`) — ONLY `CFR_HWM = 30%` keeps it from `NS 60+`.
Running our proven **`v23` Dr. GRPO** recipe (`EXP-L5b`, which delivered `+4.24 NS` & `24/24 NC PASS` at `step 200`, and `EXP-L3` which slashed `CFR_HWM` to `15.0%`) on `iter26b_s2 4k` EMA gives an exact apples-to-apples race against **Slot 2 (`EXP-L6b`: RLVR-Next `DAPO + DensePRM + MVSC` on 10k pure-HW)** on the exact same `iter26b_s2 4k` base. Whichever slashes `CFR_HWM` to `15–20%` while preserving `24/24 NC PASS` will break `NS 58–60+` and promote straight to live WebUI!

## Key Configuration
- **Base Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt`
- **Recipe:** Exact `EXP-L5b` `v23` Dr. GRPO (`--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --unlabeled-frac 0.30 --group-size 4 --temperature 0.85 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.05 --lr 4e-6 --bf16 --grad-checkpoint`)
- **Hard Cap:** `--max-steps 400`, `--save-every 200` (saves `step_000200.pt` & `step_000400.pt`).
- **Eval Protocol (STRICT):** **OMR-NorthStar v0.3 (`261p`, `24/24` NC) + `suite31_hw` (`90p`) ONLY**.

## Success / Kill Criteria
- **PROMOTE:** `NS v0.3 > 55.77` AND `24/24 NC PASS` (target: `NS >= 58–60+`, `CFR_HWM <= 20%`).
- **ITERATE:** Improves `NS` / `CFR_HWM` over `iter26b_s2 4k` (`54.17`) but loses head-to-head to `EXP-L6b`.
- **DISCARD:** Regresses `NS v0.3` or breaks `24/24` NC.
