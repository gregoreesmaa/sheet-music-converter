# OUTCOME: `EXP-L5c` (`v23` Dr. GRPO on `iter26b_s2 4k` EMA, `400`-Step Hard Cap)

- **Closed:** `2026-12-06 19:04` local
- **Verdict:** **`PROMOTE` — NEW ALL-TIME CHAMPION (`NS v0.3 = 58.29`, `24/24` NC PASS, `0` TRUNC, `CFR_max = 16.46%` ALL-TIME LOW)!**
  - **`EXP-L5c step_000400.pt`** (`checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000400.pt`, local `D:\tmp\exp-l5c-milestones\step_000400.pt`): **`NS v0.3 = 58.29`** (`+4.12` over `iter26b_s2 4k` base `54.17`, `+1.18` over `step 200` `57.11`, `+2.52` over previous `EXP-L3 400` `55.77`!).
  - **Slashed `CFR_HWM` by `-15 pp` (`30.00% -> 20.00% -> 15.00%`)** and achieved **all-time-low `CFR_max = 16.46%`** with `24/24 NC PASS (0.0% NMHR)`, `0` NorthStar truncations (`100%` `suite31_hw` photo DecOK, `All42_valid = 0.8331 / 0.8185`, `mean_NTSR = 0.7526`, `NUPR = 9.28%`), and `0` Python fallbacks — auto-promoted to live WebUI default (`add0d2e`)!

## Measured Trajectory (`NorthStar v0.3 261p` + `suite31_hw 90p`)

| Checkpoint | NS v0.3 | Tier-W | M_geom | CDR (CFR) | RWP (CFR) | ALS (CFR) | HWM (CFR) | `CFR_max` | `S_expr` | `med_wFPP` | NC (`24/24`) | `suite31_hw` PR (c/p) | `HW11v` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter26b_s2 4k` EMA (base) | 54.17 | 65.22 | 70.58 | 80.12 | 80.07 | — | 43.16 (30.00%) | 30.00% | 0.6103 | 15.50 | **24/24 PASS** | 0.9422 / 0.9422 | 0.5504 / **0.4917** | 0.4513 / **0.4053** |
| `EXP-L5c step_000200.pt` | **57.11** | **65.44** | **70.41** | **80.34** | 79.87 (15.19%) | **89.94** (2.33%) | 42.58 (20.00%) | 20.00% | 0.6093 | 15.50 | **24/24 PASS** | **0.9453 / 0.9422** | 0.5429 / 0.4780 | 0.4457 / 0.3954 |
| **`EXP-L5c step_000400.pt` (FINAL)** | **58.29** | 64.93 | 70.27 | 79.72 (14.74%) | 79.39 (16.46%) | 89.07 (2.33%) | **43.26 (15.00%)** | **16.46%** | 0.6003 (`music 0.7995`, `text 0.3166`) | 15.50 | **24/24 PASS** | 0.9431 / 0.9422 | 0.5233 / 0.4699 | 0.4298 / 0.3880 |

## Key Engineering Takeaways
1. **Strictly Monotonic `CFR_HWM` Collapse Without NC Regression (`30% -> 20% -> 15%`):** Running `v23` Dr. GRPO (`400`-step hard cap) on top of our `-PureCEKeepSysStruct` `iter26b_s2 4k` base proved that once `SysYHead` + `struct=3.0` are intact, RLVR slashes `HWM CFR` in half (`30.00% -> 15.00%`) while preserving `24/24 NC PASS` (`0.0% NMHR`) and `0` truncations (`NS 54.17 -> 57.11 -> 58.29`, `+4.12 NS`!).
2. **Complementary Strengths vs `EXP-L6b` (`RLVR-Next`):** `EXP-L5c` (`v23` Dr. GRPO) excels at driving `CFR_HWM` to `15.00%` (`NS 58.29`), while `EXP-L6b 200 EMA` (`RLVR-Next` 10k pure-HW) set all-time `M_geom = 71.46`, `HWM Q = 45.10`, and `HW11v = 0.5581 / 0.5015`. `EXP-L6b 400 EMA` (currently at `step 320+/400`, ETA `~21:03` local) is projected to combine both and challenge `NS 60+`.
3. **Permanent HF Artifacts & Cleanup:**
   - Kept permanently on HF: `checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000200.pt` (`NS 57.11`) and `checkpoints/exp_l5c_grpo_v23_iter26b_4k/step_000400.pt` (`NS 58.29`) + local `D:\tmp\exp-l5c-milestones\`.
   - Pruned redundant `latest.pt` (`2.32 GB` reclaimed).
   - Reports: `D:\tmp\northstar-eval-runs-v0.3\exp_l5c_400\report.json`, `D:\tmp\uni-omr-suite31-ood\exp_l5c_400\report.json`.

## Next Action (Already In Flight)
- **Slot 1:** `EXP-V3-01` (`v3_rebalanced_140m` 4k from-scratch) queued & provisioning `H100 -> A100`.
- **Slot 2:** `EXP-L6b` (`RLVR-Next` 10k pure-HW on `iter26b_s2 4k`) finishing `step 320 -> 400` (`step_000400_ema.pt` ETA `~21:03` local).
