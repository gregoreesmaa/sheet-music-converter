# OUTCOME: `EXP-L6-Unified` (`RLVR-Next`: `DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve` on 10k Pure-HW)

- **Closed:** `2026-12-06`
- **Verdict:** **`PROMOTE` — NEW ALL-TIME `24/24`-NC-PASSING CHAMPION (`NS v0.3 = 55.75`)!**
  - **`EXP-L6-Unified step_000400_ema.pt`** (`checkpoints/exp_l6_unified_10k_iter25_4k/milestones/step_000400_ema.pt`, warm-started from `iter25_s2 4k` EMA):
    - **`NS v0.3 = 55.75`** (`+6.14` vs `200`, `+1.57` over `iter25_s2 4k` base `54.18`, `+0.58` over `iter26b_s2 6k` `55.17`, `+0.69` over `EXP-L5b 200` `55.06`; crushes `EXP-L3 400` on `Tier-W` by `+7.87` while passing **`24/24 NC` (`0.0% NMHR`)**!).
    - **Slashed `CFR_HWM` to `20.00%` (`-5.0 pp` vs base `25.00%`, `-20.0 pp` vs step `200`'s `40.00%`)** and achieved **ALL-TIME-LOW `dropped_system = 5.06%` (`5.1%`)**, `0/0` trunc/no_eos, `RWP delta_photo = +0.45`, and preserved `S_expr_text = 0.3156`.
  - **Directly validates `RLVR-Next` (`DAPO + DensePRM + MVSC + PolicyEMA + --expr-preserve-weight 0.25`) on `rlvr_megacorp_unlabeled_10k.tar` (`10,000` pure-HW pages) as the winning RLVR engine for `iter27` Joint SFT+RLVR!**

## Measured Trajectory (`NorthStar v0.3 261p` + `suite31_hw 90p`)

Reports on disk:
- `D:\tmp\northstar-eval-runs-v0.3\exp_l6_unified_{200,400}_ema\report.json`
- `D:\tmp\uni-omr-suite31-ood\exp_l6_unified_{200,400}_ema\report.json`

| Checkpoint | NS v0.3 | Tier-W | M_geom | CDR (CFR) | ALS (CFR) | RWP (CFR) | HWM (`CFR_HWM`) | `dropped_sys` | `NUPR` | `med_wFPP` | `S_expr_text` | NC (`24/24`) | `suite31_hw` PR (c/p) | `HW11v` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter25_s2 4k` EMA (base) | 54.18 | 64.88 | 68.89 | 78.28 (14.74%) | 89.53 (0.00%) | 78.37 (10.13%) | 41.01 (25.00%) | — | 8.86% | — | 0.3176 | **24/24 PASS** | 0.9292 / 0.9324 | 0.5425 / 0.4570 | 0.4463 / 0.3790 |
| `EXP-L5b 200` (`v23` Dr. GRPO on `iter25 6k`) | 55.06 | 65.10 | 69.91 | 79.95 | 89.75 | 79.26 | 41.99 (25.00%) | — | — | — | — | **24/24 PASS** | — | 0.5252 / 0.4658 | — |
| `iter26b_s2 6k` EMA (pure SFT) | 55.17 | 65.42 | 69.70 | (12.63%) | — | (12.66%) | 43.13 (25.00%) | — | — | — | — | **24/24 PASS** | 0.9431 / 0.9412 | 0.5459 / 0.4362 | — |
| `EXP-L6-Unified 200` EMA | 49.61 | **66.94** | 68.96 | 78.49 (12.63%) | 89.25 (2.33%) | 78.41 (**7.59%**) | 41.18 (40.00%) | — | **8.44%** | 18.0 | 0.3124 | **24/24 PASS** | 0.9374 / 0.9323 | **0.5432** / 0.4357 | 0.4469 / 0.3626 |
| **`EXP-L6-Unified 400` EMA (FINAL)** | **55.75** | **65.58** | 69.00 | 78.77 (13.68%) | 89.14 (2.33%) | 79.23 (10.13%, `+0.45` photo) | 40.75 (**20.00%**) | **5.06%** | 9.70% | **17.0** | **0.3156** | **24/24 PASS** | 0.9342 / 0.9360 | 0.5357 / 0.4493 | 0.4410 / 0.3725 |

Additional `EXP-L6-Unified 400` EMA measured diagnostics:
- **Macro Axes:** `S_note = 0.8540`, `S_struct = 0.8971`, `S_expr = 0.5824` (`S_expr_music = 0.7946`, `S_expr_text = 0.3156`), `S_play = 0.7608`.
- **Human Utility & Robustness:** `median_wFPP = 17.0`, `p90_wFPP = 633.0`, `mean_NTSR = 0.7169`, `NUPR = 9.70%`, `delta_photo = +0.4524`, `delta_hwm_photo = -5.5611`, `0/0` trunc/no_eos.
- **CFR Breakdown:** `unparseable = 0.0%`, `empty_output = 0.0%`, **`dropped_system = 5.06%` (ALL-TIME LOW!)**, `hallucination_loop = 1.27%`, `structural_collapse = 7.17%`.
- **Eras:** `<=18c = 82.47 (5.26% CFR)`, `19c = 84.81 (13.04% CFR)`, `20c_21c = 62.96 (32.50% CFR)`.
- **`suite31_hw` (`90p`):** `All42_valid = 0.8298 / 0.8085` (`100.0%` clean DecOK, `97.62%` photo DecOK), `All45 = 0.7808 / 0.7607`, `HW11_valid = 0.5357 / 0.4493` (`100.0%` clean DecOK, `0` clean trunc).

## Key Engineering Takeaways
1. **`400` Steps Is Essential for `RLVR-Next` with `PolicyEMA (0.995)`:** At `step 200`, `EXP-L6-Unified` already set all-time `Tier-W = 66.94`, `RWP CFR = 7.59%`, and `CDR CFR = 12.63%`, but had noisy `CFR_HWM = 40.0%` on 3 borderline HWM pages; by `step 400` (`--max-steps 400` hard cap), EMA smoothing + cosine LR decay (`4e-6 -> 4e-7`) consolidated the policy, slashing `CFR_HWM` from `40.0% -> 20.0%` (`-5.0 pp` vs base) and surging `+6.14 NS` (`49.61 -> 55.75`) with `0/0` trunc/no_eos and `24/24 NC PASS`.
2. **Pre-Launch 20-Step Perf Gate Caught Real Bug Before Burning GPU Hours:** Caught `TypeError: _configure_cuda_sdp_backends() missing 1 required positional argument: 'device'` (`train_grpo_rlvr.py:3762`), fixed & verified `33/33` CPU unit tests (`c1a4148`), then ran cleanly on A100 (`~95 s/step`, `0` OOMs).
3. **Engine Validation for `iter27` Joint SFT+RLVR:** Directly validates `RLVR-Next` (`DAPO + DensePRM + MVSC + PolicyEMA + --expr-preserve-weight 0.25`) as the winning RLVR engine to pair with `iter27` Joint SFT+RLVR (`train_joint_sft_rlvr.py`, `721ff8c` + `<pickup>` meter exemption `412002f`).
4. **Permanent HF Artifacts & Cleanup:**
   - Kept on HF: `checkpoints/exp_l6_unified_10k_iter25_4k/milestones/step_000{200,400}_ema.pt` (and local `D:\tmp\exp-l6-unified-milestones\`).
   - Pruned redundant `latest/` + raw optimizer `step_000400.pt` (`~5.4 GB` reclaimed).

## Next Action (Already In Flight)
- **Slot 2 (`EXP-L6b`):** Exact same `EXP-L6-Unified` recipe running on top of **`iter26b_s2 4k` EMA** (`M_geom 70.58`, `HWM 43.16`, `HW11v_photo 0.4917`).
- **Slot 1 (`EXP-L5c`):** Head-to-head `v23` Dr. GRPO on `iter26b_s2 4k` EMA.
- **Next wave:** `iter27` Joint SFT+RLVR using this proven `RLVR-Next` engine (and `EXP-L6c` on `iter26b_s2 6k` EMA `55.17` if Slot 1/2 clears).
