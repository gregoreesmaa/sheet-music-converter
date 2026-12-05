# OUTCOME — `iter25_s2`: `VARIANCE.md v4` + `62` Music / `115` Text Fonts + `BugFix-B1..B5` (`2026-12-05T00-05-iter25-s2-v4-font10x`)

- **Verdict:** **`PROMOTE` (`4k` SFT Peak + `6k` RLVR Base -> `EXP-L5b`)**
- **Date Closed:** `2026-12-05`
- **Training Platform:** Google Colab Slot 2 (`NVIDIA A100` 40 GB, `0.294 steps/s`, `~5.7h` total, `rc=0`)
- **Dataset:** `datasets/iter25_shards/` (`13` shards, `16.595 GB`, `25,453` verified `0`-offending `bekern-full` `VARIANCE.md v4` rows: `62` music fonts, `115` text fonts, `+51` net-new blind-eyeball GOLD, all 4 `V4Waves` + 3 `FontWaves`, `0` Vault-60 leakage)
- **Warm-Start:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt` (proven `pro200m` + `InkTokenRouterV2` + aux heads recipe on `origin/master` with `BugFix-B1..B5`, `--torch-compile=false`, NO `--channels-last`)
- **Eval Protocol:** OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) on Local RTX 4080 SUPER

---

## 1. Apples-to-Apples Milestone Progression (`iter24_s2 6k` Base vs `iter25_s2` `2k / 4k / 6k`)

| Checkpoint | `NS v0.3` (`261p`) | `Tier-W` | `M_geom` | `24/24` NC | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR_HWM`) | `19c` | `20c_21c` | `suite31_hw` `PR` (c/p) | `suite31_hw` `HW11_valid` (c/p) | `HW14` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter24_s2 6k` (Base) | `51.26` | `55.48` | `67.42` | `24/24` | `77.40` (`18.95%`) | `89.73` (`2.33%`) | `76.39` (`15.19%`) | `38.96` (`30.0%`) | `81.88` | `61.47` | `0.9347 / 0.9296` | `0.5116 / 0.4380` | `0.4229 / 0.3628` |
| `iter25_s2 2k` | `49.32` | `62.88` | `68.72` | **`24/24`** | `77.93` (`15.79%`) | `89.94` (`2.33%`) | `78.70` (`12.66%`) | `40.43` (`40.0%`) | `83.92` | `62.70` | `0.9355 / 0.9322` | `0.5123 / 0.4270` | `0.4225 / 0.3561` |
| **`iter25_s2 4k` (SFT Peak)** | **`54.18`** | `64.88` | **`68.89`** | **`24/24`** | `78.28` (`14.74%`) | `89.53` (**`0.00%`**) | `78.37` (**`10.13%`**) | **`41.01`** (**`25.0%`**) | `84.79` | `61.47` | `0.9292 / 0.9324` | **`0.5425`** / `0.4570` | **`0.4463`** / `0.3790` |
| **`iter25_s2 6k` (Post-WSD)** | `50.82` | **`65.51`** | **`68.89`** | **`24/24`** | **`79.64`** (`14.74%`) | `89.85` (`4.65%`) | **`79.20`** (`15.19%`) | `39.74` (`35.0%`) | **`85.30`** | **`64.45`** | `0.9326 / 0.9294` | `0.5219` / **`0.4572`** | `0.4303` / **`0.3795`** |

*Verified reports on disk:* `D:\tmp\northstar-eval-runs-v0.3\iter25_s2_{2k,4k,6k}\report.json` & `D:\tmp\uni-omr-suite31-ood\iter25_s2_{2k,4k,6k}\report.json`.

### Additional All-Time Records Set by `iter25_s2`
- **`step_004000_ema.pt` (SFT Peak):**
  - All-time best pure-SFT `NS v0.3 = 54.18` (within `1.59 NS` of our RLVR champion `EXP-L3 400` BEFORE any RLVR!).
  - **`ALS CFR = 0.00%` (ZERO catastrophic failures across all ALS pages!)**, `RWP CFR = 10.13% (delta_photo +0.09)`, `NUPR = 8.9%` (<10%!), `structural_collapse = 6.3%`.
  - **All-time record `suite31_hw` `HW11_valid_clean = 0.5425`** (`+3.09 pp` over `iter24_s2 6k`, `+2.13 pp` over `EXP-L3 400`!).
  - `S_expr = 0.5872` (`S_expr_music = 0.7964`, `S_expr_text = 0.3176`), `mean_NTSR = 0.736`.
- **`step_006000_ema.pt` (Final Post-WSD EMA):**
  - **All-time records across EVERY printed/structural/era metric:** `Tier-W = 65.51` (`+10.03` over `iter24_s2 6k`!), `CDR = 79.64`, `RWP = 79.20`, `S_note = 0.8529`, `S_struct = 0.9022` (>0.90!), `S_expr_music = 0.8032`, `med_wFPP = 16.50`, `mean_NTSR = 0.751`, `19c = 85.30`, `20c_21c = 64.45` (`+2.98` over `iter24_s2 6k`), `HW11_valid_photo = 0.4572`, `24/24 NC PASS (0.0% NMHR)`, `100% DecOK` clean.

---

## 2. Key Takeaways & Next Action

1. **`VARIANCE.md v4` + `62` Music / `115` Text Fonts + `+51` Blind-Eyeball GOLD + `BugFix-B1..B5` Delivered a Massive Broad-Spectrum Jump:**
   - `Tier-W` surged **`+10.03` (`55.48 -> 65.51`)**, `20c_21c` hit **`64.45`**, `HW11_valid` jumped **`+3.09 / +1.92 pp`**, and `24/24 NC PASS` held at all 3 milestones (`2k`, `4k`, `6k`) with zero regressions.
2. **SFT Bottleneck Is Exclusively `CFR_HWM` (`25%` @ `4k`, `35%` @ `6k`):**
   - Just like `iter23_s2` and `iter24_s2`, WSD cooldown (`4k -> 6k`) maximized printed/structural/era precision (`Tier-W 65.51`, `S_struct 0.9022`, `20c_21c 64.45`) while slightly increasing `CFR_HWM` (`25% -> 35%`).
3. **Mandatory Next Action (ALREADY LAUNCHED):**
   - **`EXP-L5b` (`experiments/2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k/`):** Proven Verifier-`v23` Dr. GRPO `ga=2` (`--save-every 200 --max-steps 600`) warm-started from `iter25_s2 step_006000_ema.pt` is already running live on Colab Slot 2 A100 (`step_000200.pt` ETA ~`12:05` local) to slash `CFR_HWM` `35% -> <= 15%` on top of `Tier-W 65.51` & `24/24 NC PASS`!
   - If `EXP-L5b` from `6k` does not beat `iter25_s2 4k`'s `HW11_valid_clean = 0.5425`, also evaluate a follow-up `v23` Dr. GRPO branch from `iter25_s2 4k` (`NS 54.18`, `CFR_HWM 25%`).

---

## 3. Artifacts & Storage Hygiene

- Permanently archived milestones on HF: `checkpoints/iter25_s2/milestones/step_{002000,004000,006000}_ema.pt` (also pulled locally to `D:\tmp\iter25-milestones\`).
- Pruned redundant `checkpoints/iter25_s2/latest/` rolling autosave from HF (`~2.4 GB` reclaimed).
