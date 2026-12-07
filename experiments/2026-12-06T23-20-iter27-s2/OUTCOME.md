# `iter27_s2` Outcome — NEW ALL-TIME CHAMPION (`NS v0.3 = 59.88` PURE SFT!)

- **Experiment ID:** `2026-12-06T23-20-iter27-s2`
- **Verdict:** **`PROMOTE`** *(NEW ALL-TIME `24/24`-NC CHAMPION, NEW LIVE WEBUI DEFAULT, & `EXP-L6c` RLVR-Next BASE)*
- **Closed:** `2026-12-07`
- **Checkpoint Evaluated:** `step_006000_ema.pt` (trained on strict `VARIANCE.md v5` `iter27` corpus: `44,592` rows, `0` eval/Vault-60 leaks, `real_hw_photo=62.13%` via `doc-photo-degrade@345de60`, `synth_hw 20c_21c=63.80%`, `+V5Wave-Choir-Unicode`, `+Wave13/14a`)
- **Local Eval Reports Verified on Disk:**
  - `NorthStar v0.3` (`261p`, `24 NC`): `D:\tmp\northstar-eval-runs-v0.3\iter27_s2_6k_ema\report.json`
  - `suite31_hw` (`90p`): `D:\tmp\uni-omr-suite31-ood\iter27_s2_6k_ema\report.json`

## 1. Apples-to-Apples Headline Results (`step_006000_ema.pt`)

| Metric | `iter26b_s2 6k` (Prev SFT Champ) | `EXP-L5c 400` (Prev All-Time Champ) | **`iter27_s2 6k` EMA (NEW CHAMP)** | Delta vs `EXP-L5c 400` | Delta vs `iter26b 6k` |
|---|---:|---:|---:|---:|---:|
| **`NorthStar v0.3` (`NS`)** | 55.17 | 58.29 | **59.88** | **+1.59** | **+4.71** |
| **`CFR_max`** | 25.00% | 16.46% | **15.79% (ATH LOW)** | **-0.67 pp** | **-9.21 pp** |
| **`HWM` (CFR)** | 43.13 (25.0%) | 43.26 (15.0%) | **46.46 (15.00% — ATH Q)** | **+3.20** | **+3.33 / -10.0 pp** |
| **`ALS` (CFR)** | — | 89.07 (2.33%) | **90.09 (0.00% CFR)** | **+1.02 / -2.33 pp** | — |
| **`RWP` (CFR)** | — (12.66%) | 79.39 (16.46%) | **78.56 (13.92%)** | -0.83 / **-2.54 pp CFR** | — |
| **`CDR` (CFR)** | — (12.63%) | 79.72 (14.74%) | **78.13 (15.79%)** | -1.59 / +1.05 pp | — |
| **`M_geom`** | 69.70 | 70.27 | **71.19** | **+0.92** | **+1.49** |
| **`Tier-W`** | 65.42 | 64.93 | **65.26** | **+0.33** | -0.16 |
| **`S_expr` (`text`)** | — | 0.6003 (0.3166) | **0.6091 (`0.3458` ATH!)** | **+0.0088 (+0.0292)** | — |
| **`P90` / `P99`** | — | — | **573.70 / 1796.74 (ATH LOWS)** | — | — |
| **`delta_photo`** | — | — | **+0.43 (FIRST POSITIVE!)** | — | — |
| **`delta_engraver`** | — | — | **+33.06** | — | — |
| **Negative Controls** | 24/24 PASS | 24/24 PASS | **24/24 PASS (0.0% NMHR)** | 0 | 0 |
| **`suite31_hw` `PR` (clean / photo)** | 0.9431 / 0.9412 | 0.9431 / 0.9422 | **0.9428 / 0.9410** | -0.03 / -0.12 pp | -0.03 / -0.02 pp |
| **`suite31_hw` `HW11_valid` (clean / photo)** | 0.5459 / 0.4362 | 0.5233 / 0.4699 | **0.5792 (ATH!) / 0.4937 (SFT ATH!)** | **+5.59 / +2.38 pp** | **+3.33 / +5.75 pp** |
| **`suite31_hw` `HW14` (clean / photo)** | — | — | **0.4743 (ATH!) / 0.4062** | — | — |
| **`suite31_hw` `All42_valid` (clean / photo)** | — | 0.8331 / 0.8185 | **0.8476 (ATH!) / 0.8239** | **+1.45 / +0.54 pp** | — |
| **`suite31_hw` `DecOK`** | 100% PR | 100% HW photo | **90/90 = 100.0% DecOK** | **100%** | **100%** |

## 2. Key Takeaways

1. **Pure SFT Smashes Past Previous RLVR Champion (`59.88` vs `58.29`, `+4.71` vs `iter26b 6k`):** `iter27` data upgrades (`doc-photo-degrade@345de60` `62.13%` real-HW photo parity, `V5Wave-Choir-Unicode`, `Wave 13/14a`, `63.80%` `20c_21c` synth HW) delivered **first-ever positive `delta_photo = +0.43`**, **all-time-high `HWM = 46.46` (`15.00%` CFR)**, **all-time-high `S_expr_text = 0.3458`**, **all-time-high `HW11_valid_clean = 0.5792`**, and **`90/90 = 100.0%` DecOK**.
2. **Remaining Primary Bottleneck (`delta_engraver = +33.06`):** Non-MuseScore engraving generalization remains the single largest printed gap — directly targeted by `iter28`'s `+3,788` non-MuseScore exact-GT engraved pages (`Wave-Verovio-Engraved-1` `1,800p` + `Wave-LilyPond-PDMX-1` `1,100p` + `Wave-Mutopia-1` + `Wave-NIFC-Engraved-1` `331p`).

## 3. Verdict-Driven Actions (`PROMOTE`)

1. **Live WebUI Promotion:** Agent 2 exporting `web/models/iter27_s2_6k/` for immediate live WebUI default auto-promotion (replacing `EXP-L5c 400`).
2. **RLVR-Next Climb (`> 60 NS`):** Launched **`EXP-L6c`** (`experiments/2026-12-07T04-45-exp-l6c-rlvr-next-iter27-6k/`) directly on `iter27_s2 step_006000_ema.pt` to push past **`NS v0.3 >= 60+`**!
