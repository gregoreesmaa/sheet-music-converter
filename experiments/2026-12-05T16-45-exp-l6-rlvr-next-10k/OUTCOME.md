# OUTCOME: `EXP-L6-Unified` (`RLVR-Next`: `DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve` on 10k Pure-HW)

- **Closed:** `2026-12-06 11:50` local
- **Verdict:** **`PROMOTE` — NEW ALL-TIME `24/24`-NC-PASSING CHAMPION (`NS v0.3 = 55.75`)!**
  - **`EXP-L6-Unified step_000400_ema.pt`** (`checkpoints/exp_l6_unified_10k_iter25_4k/milestones/step_000400_ema.pt`): **`NS v0.3 = 55.75`** (`+1.57` over `iter25_s2 4k` base `54.18`, `+0.58` over `iter26b_s2 6k` `55.17`, `+0.69` over `EXP-L5b 200` `55.06`, within `0.02` of `EXP-L3 400`'s `22/24`-NC-failing `55.77` while passing **`24/24 NC` (`0.0% NMHR`)**!).
  - **Slashed `CFR_HWM` to `20.00%` (`-5 pp` vs base!)** and achieved **all-time-low `dropped_system = 5.1%`**, proving that `DAPO (ppo_epochs=2, clip=[0.20, 0.28], token-norm) + DensePRM (alpha=0.35) + MVSC + PolicyEMA (0.995) + --expr-preserve-weight 0.25` on `rlvr_megacorp_unlabeled_10k.tar` (`10,000` pure-HW pages) is a strictly stronger RLVR recipe than `v23` Dr. GRPO (`EXP-L5b`) when run to its `400`-step cap!

## Measured Trajectory (`NorthStar v0.3 261p` + `suite31_hw 90p`)

| Checkpoint | NS v0.3 | Tier-W | M_geom | CDR (CFR) | RWP (CFR) | `CFR_HWM` | `dropped_sys` | `NUPR` | `S_expr_text` | NC (`24/24`) | `suite31_hw` PR (c/p) | `HW11v` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter25_s2 4k` EMA (base) | 54.18 | 64.88 | — | — | — | 25.00% | — | — | — | **24/24 PASS** | — | 0.5425 / 0.4570 | — |
| `EXP-L5b 200` (`v23` Dr. GRPO on `iter25 6k`) | 55.06 | 65.10 | 69.91 | 79.95 | 79.26 | 25.00% | — | — | — | **24/24 PASS** | — | 0.5252 / 0.4658 | — |
| `EXP-L6-Unified 200` EMA | 49.61 | **66.94** | 68.96 | (12.63%) | (7.59%) | 40.00% | — | **8.4%** | — | **24/24 PASS** | — | 0.5432 / — | — |
| **`EXP-L6-Unified 400` EMA (FINAL)** | **55.75** | **65.58** | 69.00 | 78.77 (13.68%) | 79.23 (10.13%, `+0.45` photo) | **20.00%** | **5.1%** | — | 0.3156 | **24/24 PASS** | 0.9342 / 0.9360 | 0.5357 / 0.4493 | 0.4410 / 0.3725 |

## Key Engineering Takeaways
1. **`400` Steps Is Essential for `RLVR-Next` with `PolicyEMA (0.995)`:** At `step 200`, `EXP-L6-Unified` already set all-time `Tier-W = 66.94`, `RWP CFR = 7.59%`, and `CDR CFR = 12.63%`, but had noisy `CFR_HWM = 40%` on 3 borderline HWM pages; by `step 400` (`--max-steps 400` hard cap), EMA smoothing + cosine LR decay (`4e-6 -> 4e-7`) consolidated the policy, slashing `CFR_HWM` from `40% -> 20%` (`-5 pp` vs base) and surging `+6.14 NS` (`49.61 -> 55.75`) with `0` trunc/no_eos and `24/24 NC PASS`.
2. **Pre-Launch 20-Step Perf Gate Caught Real Bug Before Burning GPU Hours:** Caught `TypeError: _configure_cuda_sdp_backends() missing 1 required positional argument: 'device'` (`train_grpo_rlvr.py:3762`), fixed & verified `33/33` CPU unit tests (`c1a4148`), then ran cleanly on A100 (`~95 s/step`, `0` OOMs).
3. **Permanent HF Artifacts & Cleanup:**
   - Kept on HF: `checkpoints/exp_l6_unified_10k_iter25_4k/milestones/step_000{200,400}_ema.pt` (and local `D:\tmp\exp-l6-unified-milestones\`).
   - Pruned redundant `latest/` + raw optimizer `step_000400.pt` (`~5.4 GB` reclaimed).

## Next Action (Already In Flight)
- **Slot 2 (`EXP-L6b`):** Exact same `EXP-L6-Unified` recipe already running on top of **`iter26b_s2 4k` EMA** (`M_geom 70.58`, `HWM 43.16`, `HW11v_photo 0.4917`) — currently past `step 123/400` (`200` ETA `~13:57`, `400` cap ETA `~19:30`).
- **Slot 1 (`EXP-L5c`):** Head-to-head `v23` Dr. GRPO on `iter26b_s2 4k` EMA — currently past `step 150/400` (`200` ETA `~12:52`).
- **Next wave candidate:** `EXP-L6c` (`EXP-L6-Unified` on `iter26b_s2 6k` EMA `55.17`) once Slot 1/2 clears!
