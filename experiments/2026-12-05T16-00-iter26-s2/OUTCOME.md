# OUTCOME: `iter26_s2` (`-PureCE`) & `iter26b_s2` (`-PureCEKeepSysStruct`)

- **Closed:** `2026-12-06 09:57` local
- **Verdict:** **`PROMOTE` (`iter26b_s2` — NEW ALL-TIME `24/24`-NC-PASSING CHAMPION PURELY FROM SFT!)**
  - **`iter26b_s2 step_006000_ema.pt`** (`checkpoints/iter26b_s2/milestones/step_006000_ema.pt`): **`NS v0.3 = 55.17`** (beats `EXP-L5b 200` RLVR's `55.06` purely from SFT!), `HWM = 43.13 (25.00% CFR)`, **`delta_hwm_photo = +1.14` (first positive HWM photo delta ever!)**, `24/24 NC PASS`.
  - **`iter26b_s2 step_004000_ema.pt`** (`checkpoints/iter26b_s2/milestones/step_004000_ema.pt`): Broke **FIVE project-history barriers** before RLVR (`M_geom = 70.58`, `CDR = 80.12`, `RWP = 80.07`, `HWM = 43.16`, `S_expr = 0.6103`, `HW11v_photo = 0.4917`, `PR = 0.9422/0.9422`, `24/24 NC PASS`) — actively serving as the RLVR base for both `EXP-L5c` (Slot 1) and `EXP-L6b` (Slot 2).
  - **`iter26_s2` (`-PureCE`):** Stopped early after `4k` (saving `~15 CU`) after Agent 5's causal root-cause diagnosis proved `-PureCE` disabled `SysYHead` (`sys_count_pred = None` on `261/261` pages -> blinded `--suppress-early-eos`) and lowered `struct_token_loss_weight 3.0 -> 1.0`.

## Causal A/B Proof (`iter26_s2` vs `iter26b_s2`, NorthStar v0.3 `261p` + `suite31_hw` `90p`)

| Checkpoint | NS v0.3 | Tier-W | M_geom | CDR | RWP | ALS | HWM (CFR) | `delta_hwm_photo` | `S_expr` | Trunc/NoEOS | NC (`24/24`) | `suite31_hw` PR (c/p) | `HW11v` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter25_s2 4k` EMA (prior SFT peak) | 54.18 | 64.88 | — | — | — | 89.53 (0.00%) | 41.01 (25.0%) | — | — | 0 | **24/24 PASS** | — | 0.5425 / 0.4570 | — |
| `EXP-L5b 200` (prior `24/24` RLVR champ) | 55.06 | 65.10 | 69.91 | 79.95 | 79.26 | — | 41.99 (25.0%) | — | — | 0 | **24/24 PASS** | — | 0.5252 / 0.4658 | — |
| `iter26_s2 2k` (`-PureCE`, blinded `SysYHead`) | 44.68 | — | — | — | — | — | 37.90 (50.0%) | -1.47 | — (`text 0.3277`) | 5 | **24/24 PASS** | — | 0.5404 / 0.4604 | — |
| `iter26_s2 4k` (`-PureCE`, blinded `SysYHead`) | 51.04 | — | — | — | — | (9.30% CFR) | 42.23 | -0.89 | — | 4 | **24/24 PASS** | — | **0.5707** / 0.4693 | **0.4675** / 0.3886 |
| **`iter26b_s2 2k`** (`-PureCEKeepSysStruct`) | **53.32** (`+8.64`) | 63.79 | 69.57 | — | — | **90.37** (2.33%) | 42.19 (30.0%) | — | 0.5958 (`music 0.8125`) | **0** | **24/24 PASS** | 0.9420 / 0.9342 | 0.5414 / 0.4491 | 0.4448 / 0.3731 |
| **`iter26b_s2 4k`** (`-PureCEKeepSysStruct`) | **54.17** | 65.22 | **70.58** | **80.12** | **80.07** | — | **43.16** (30.0%) | — | **0.6103** | **0** | **24/24 PASS** | **0.9422 / 0.9422** | 0.5504 / **0.4917** | 0.4513 / **0.4053** |
| **`iter26b_s2 6k`** (`-PureCEKeepSysStruct`, WSD final) | **55.17** | **65.42** | 69.70 | 78.68 | 78.61 | 88.46 (2.33%) | **43.13 (25.0%)** | **+1.14** | — | **0** | **24/24 PASS** | **0.9431 / 0.9412** | 0.5459 / 0.4362 | 0.4475 / 0.3611 |

## Key Engineering Takeaways
1. **Causal Root-Cause Proof (`+8.64 NS` at `2k`, `0` trunc/no_eos across all `783` pages of `2k/4k/6k`):** Restoring `SysYHead` (`--use-sys-y-aux --use-sys-count-aux --sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25`) + `--struct-token-loss-weight 3.0` on top of `EXP-Z1` Pure-CE + `InkTokenRouterV2` + `EXP-U05` KL-Lock (`0.25`) eliminated 100% of early-EOS truncations (`5 -> 0` at `2k`, `4 -> 0` at `4k`), slashed `CFR_HWM` by `-20 pp` at `2k`, and produced a strictly monotonic SFT curve (`53.32 -> 54.17 -> 55.17`).
2. **43,722-Row `iter26` Strict `VARIANCE.md v4` Corpus Works:** Combining `iter25` (`25,453`) + repaired `v0.10.19+` `EXP-D14..D16` `synth_hw` + `FontWave-Overnight-7k` + verified `Near-GOLD` + `Wave 12` broke five project-history barriers (`M_geom > 70`, `CDR > 80`, `RWP > 80`, `HWM > 43`, `S_expr > 0.60`) and delivered `HW11v_photo = 0.4917` (`+1.94 pp`) and `delta_hwm_photo = +1.14`.
3. **Permanent HF Artifacts & Cleanup:**
   - Kept on HF: `checkpoints/iter26b_s2/milestones/step_00{2000,4000,6000}_ema.pt` (and local `D:\tmp\iter26b-milestones\`).
   - Pruned redundant `checkpoints/iter26b_s2/latest/` (`~2.4 GB` reclaimed).

## Next Action (Already In Flight)
- **Slot 1 (`EXP-L5c`):** `v23` Dr. GRPO (`400`-step hard cap) on `iter26b_s2 4k` EMA (`checkpoints/exp_l5c_grpo_v23_iter26b_4k/`).
- **Slot 2 (`EXP-L6b`):** `RLVR-Next` (`DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve` on 10k pure-HW, `400`-step hard cap) on `iter26b_s2 4k` EMA (`checkpoints/exp_l6b_unified_10k_iter26b_4k/`).
- **Follow-up candidate:** `EXP-L7` (`v23` Dr. GRPO on `iter26b_s2 6k` EMA, starting from `NS 55.17` / `25% CFR_HWM`) once `EXP-L5c` / `EXP-L6b` finish.
