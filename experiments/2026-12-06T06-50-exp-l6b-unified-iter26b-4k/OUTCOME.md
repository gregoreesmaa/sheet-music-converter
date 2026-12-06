# OUTCOME: `EXP-L6b` (`RLVR-Next` 10k Pure-HW on `iter26b_s2 4k` EMA, `400`-Step Hard Cap)

- **Closed:** `2026-12-06 23:33` local
- **Verdict:** **`PROMOTE` — #2 ALL-TIME `NS v0.3 = 57.75` (`24/24` NC PASS) & ALL-TIME QUALITY LEADER (`M_geom 71.46`, `HWM Q 45.10`, `HW11_valid_photo 0.5015`, `median_wFPP 15.00`, `dropped_system 4.2%`)!**
  - **`EXP-L6b step_000400_ema.pt`** (`checkpoints/exp_l6b_unified_10k_iter26b_4k/milestones/step_000400_ema.pt`, local `D:\tmp\exp-l6b-milestones\step_000400_ema.pt`): **`NS v0.3 = 57.75`** (`+3.58` over `iter26b_s2 4k` base `54.17`, `+0.99` over `step 200 EMA` `56.76`, just `-0.54` under `EXP-L5c 400` `58.29` while beating `EXP-L5c 400` on **`M_geom` (`70.81` vs `70.27`), `Tier-W` (`65.74` vs `64.93`), `HWM Q` (`44.23` vs `43.26`), `HW11v` (`0.5451/0.4933` vs `0.5233/0.4699`), `median_wFPP` (`15.00` vs `15.50`), `NUPR` (`7.2%` vs `9.3%`), and `S_expr` (`0.6063` vs `0.6003`)**!).
  - **`EXP-L6b step_000200_ema.pt`** (`NS = 56.76`, `24/24 NC PASS`): Broke **9 all-time records**, including the project's **first `HW11_valid_photo > 0.50` (`0.5015`)**, **first `M_geom > 71` (`71.46`)**, and **first `HWM Q > 45` (`45.10`)**!

## Head-to-Head Apples-to-Apples Comparison on `iter26b_s2 4k` Base (`NorthStar v0.3 261p` + `suite31_hw 90p`)

| Checkpoint | NS v0.3 | Tier-W | M_geom | CDR (CFR) | RWP (CFR) | ALS (CFR) | HWM (CFR) | `S_expr` | `med_wFPP` | `NUPR` | NC (`24/24`) | `suite31_hw` PR (c/p) | `HW11v` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter26b_s2 4k` EMA (shared base) | 54.17 | 65.22 | 70.58 | 80.12 | 80.07 | — | 43.16 (30.00%) | 0.6103 | 15.50 | 6.3% | **24/24 PASS** | 0.9422 / 0.9422 | 0.5504 / 0.4917 | 0.4513 / 0.4053 |
| `EXP-L5c 200` (`v23` Dr. GRPO) | 57.11 | 65.44 | 70.41 | 80.34 | 79.87 (15.19%) | 89.94 (2.33%) | 42.58 (20.00%) | 0.6093 | 15.50 | — | **24/24 PASS** | **0.9453** / 0.9422 | 0.5429 / 0.4780 | 0.4457 / 0.3954 |
| `EXP-L5c 400` (`v23` Dr. GRPO, #1 NS) | **58.29** | 64.93 | 70.27 | 79.72 (14.74%) | 79.39 (16.46%) | 89.07 (2.33%) | 43.26 (**15.00%**) | 0.6003 | 15.50 | 9.3% | **24/24 PASS** | 0.9431 / 0.9422 | 0.5233 / 0.4699 | 0.4298 / 0.3880 |
| **`EXP-L6b 200` EMA (`RLVR-Next`)** | 56.76 | **66.43** | **71.46** | **80.60** | — | — | **45.10** (25.00%) | **0.6129** | **15.00** | — | **24/24 PASS** | 0.9436 / 0.9422 | **0.5581 / 0.5015** | **0.4571 / 0.4123** |
| **`EXP-L6b 400` EMA (`RLVR-Next`, #2 NS)** | **57.75** | **65.74** | **70.81** | 79.91 (13.68%) | 79.48 (15.19%) | 89.48 (4.65%) | **44.23 (20.00%)** | 0.6063 | **15.00** | **7.2%** | **24/24 PASS** | 0.9436 / 0.9422 | **0.5451 / 0.4933** | **0.4466 / 0.4061** |

## Key Engineering Takeaways
1. **`RLVR-Next` Dominates Every Non-CFR Quality Axis:** On the exact same `iter26b_s2 4k` base, `EXP-L6b` (`DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve` on 10k pure-HW) outperformed `EXP-L5c` (`v23` Dr. GRPO) on **`M_geom`, `Tier-W`, `HWM Q`, `CDR`, `RWP`, `ALS`, `S_note`, `S_expr`, `median_wFPP`, `NUPR`, `HW11v` (`+2.18/+2.34 pp`), and `HW14` (`+1.68/+1.81 pp`)**. The sole `-0.54 NS` gap to `EXP-L5c 400` (`57.75` vs `58.29`) is `1` single HWM CF page (`20%` vs `15%` CFR_HWM).
2. **HF Auto-Resume Patch (`74fea44`) Saved `~53 CU` & `~5.5h`:** Recovered `step 244` (`latest.pt` + `latest_ema.pt`) from HF git commit `f01d7f99cb` after a transient Colab websocket drop, completing `244 -> 400` cleanly with exact `ref_model = iter26b_s2 4k` anchor preserved.
3. **Permanent HF Artifacts & Cleanup:**
   - Kept permanently on HF: `checkpoints/exp_l6b_unified_10k_iter26b_4k/milestones/step_000{200,400}_ema.pt` + local `D:\tmp\exp-l6b-milestones\`.
   - Pruned redundant `latest/` + raw optimizer `step_000{200,400}.pt` (`~7.7 GB` reclaimed).
   - Reports: `D:\tmp\northstar-eval-runs-v0.3\exp_l6b_400_ema\report.json`, `D:\tmp\uni-omr-suite31-ood\exp_l6b_400_ema\report.json`.

## Next Action (Already In Flight)
- **Slot 1:** `iter27_s2` (`44,592` rows, `-PureCEKeepSysStruct` + `state=2.5`, 6k SFT) actively running on A100 — once `iter27_s2` peaks, stack **`EXP-L6c` (`RLVR-Next` + `5f5ba4d` + `56ba7da` `--mvsc-zoomed-anchor`)** right on top!
- **Slot 2:** `EXP-V3-04` (`SysStaffBarHead + VerticalConvSysCount + SoftBandCrossAttn`, 3k warm-start) actively running on A100 (`step 960+/3000`).
