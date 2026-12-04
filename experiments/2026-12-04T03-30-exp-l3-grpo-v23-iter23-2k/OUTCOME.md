# OUTCOME — `EXP-L3` (Verifier-v23 Dr. GRPO + 30% Unlabeled Real-HW from `iter23_s2 2k`)

- **Experiment ID:** `2026-12-04T03-30-exp-l3-grpo-v23-iter23-2k`
- **Verdict:** **`PROMOTE` (`step_000400.pt` -> WebUI & NorthStar v0.3 Champion: `NS v0.3 = 55.77`, `HWM = 42.27`, `15.00% CFR_HWM`, `0` trunc/no_eos across 261p!) + `ITERATE` (`EXP-L4` `v24_clean` from `iter24_s2 6k` EMA)**
- **Hardware:** Colab Slot 2 (`exp-l3-slot2`, `NVIDIA A100` 40 GB, `800 / 800` steps `rc=0`, VM cleanly terminated at `0.00 CU/hr`)
- **Warm-Start:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (`NS v0.3 = 52.47`, `HWM = 40.38`, `25.00% CFR_HWM`)
- **Verified Eval Artifacts on Disk:** `D:\tmp\northstar-eval-runs-v0.3\exp_l3_{200,400,800}\report.json` & `D:\tmp\uni-omr-suite31-ood\exp_l3_{200,400,800}\report.json`

## Complete Milestone Curve (`suite31_hw` `90p` + NorthStar v0.3 `261p` ONLY)

| Milestone | NorthStar v0.3 `NS` | `Tier-W` | `HWM` (`CFR_HWM`) | `CDR` | `RWP` | `ALS` | `S_play` | `20c_21c` / `19c` | `NC` Pass | `suite31_hw` `PR` (c/p) | `suite31_hw` `HW11_valid` (c/p) | `suite31_hw` `HW14` (c/p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `iter23_s2 2k` (warm-start) | `52.47` | — | `40.38` (`25.00%`) | — | — | `89.22` | — | `53.76` / — | `22/24` | — | `0.5151 / 0.4510` | `0.4248 / 0.3715` |
| `step_000200.pt` | `54.80` (`+2.33`) | `57.10` | `41.58` (`20.00%`) | `74.35` | `74.43` | `89.33` | `0.7674` | `54.88` / — | `22/24` | **`0.9759 / 0.9508`** (`100% DecOK`) | **`0.5228`** / `0.4381` | **`0.4302`** / `0.3630` |
| **`step_000400.pt` (PEAK & WEBUI CHAMP)** | **`55.77`** (`+3.30` ALL-TIME!) | `57.71` | **`42.27`** (**`15.00%` FIRST-EVER!**) | `74.24` | `74.45` | `89.28` | `0.7698` | `55.06` / — | `22/24` | `0.9739 / 0.9477` (`100% DecOK`) | `0.5212 / 0.4368` | `0.4288 / 0.3620` |
| `step_000800.pt` (final) | `53.02` | **`59.35`** (`+1.64` ALL-TIME!) | `40.64` (`25.00%`) | `75.33` | `74.97` | `89.07` | **`0.7868`** (ALL-TIME!) | — / **`81.22`** (ALL-TIME!) | `22/24` | `0.9716 / 0.9375` | `0.5050` / **`0.4723`** (`+3.55 pp` ALL-TIME PHOTO!) | `0.4141` / **`0.3903`** |

## Key Takeaways

1. **Massive monotonic RLVR climb `0 -> 200 -> 400`:** Cut `CFR_HWM` from `25.00% -> 20.00% -> 15.00%` (`3/20` CFs), drove `NS v0.3` from `52.47 -> 54.80 -> 55.77` (`+3.30`), achieved `0` trunc/no_eos across all 261 NorthStar v0.3 pages, and `100.0% DecOK` across all 90 `suite31_hw` pages!
2. **Classic RLVR saturation between `400` and `800`:** `step_000800.pt` pushed `Tier-W` (`59.35`), `S_play` (`0.7868`), `19c` (`81.22`), and `suite31_hw` `HW11_valid_photo` (`0.4723`, `+3.55 pp`!) to all-time highs, while `CFR_HWM` drifted back `15% -> 25%` (`NS 55.77 -> 53.02`).
3. **Follow-Up Launched (`EXP-L4`):** Warm-started clean 3-term smooth multiplicative RLVR (`--verifier-version v24_clean --unlabeled-frac 0.0 --grad-accum 8 --save-every 50 --max-steps 250`) directly from `iter24_s2 step_006000_ema.pt` (`24/24 NC PASS`, `CDR 77.40`, `RWP 76.39`, `20c_21c 61.47`) on Colab Slot 1 A100!
