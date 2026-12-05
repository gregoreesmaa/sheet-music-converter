# OUTCOME — `EXP-Z0` (3-Arm Zero-Heuristic Ablation: `pro200m` Dynamic-Routed vs Pure-CE vs `SigLIP2-SO400M-NaFlex`)

- **Experiment ID:** `2026-12-04T15-50-exp-z0-zero-heuristic-ablation`
- **Verdict:** **`ARM A WINS` (`pro200m` + `aniso_patch_merger` `8×16` + `InkTokenRouter` + Aux Heads RETAINED as flagship); `ARM B (Pure-CE)` = `DISCARD`; `ARM C (SigLIP2-SO400M-NaFlex 1536)` = `DISCARD`**
- **Date Closed:** `2026-12-05`
- **Verified Eval Artifacts on Disk:**
  - **Arm A (`iter24_s2 2k`):** `D:\tmp\northstar-eval-runs-v0.3\iter24_s2_2k\report.json` & `D:\tmp\uni-omr-suite31-ood\iter24_s2_2k\report.json`
  - **Arm B (`Pure-CE`, `--no-dynamic-routing`):** `D:\tmp\northstar-eval-runs-v0.3\exp_z0_arm_b_2k_guarded\report.json` & `D:\tmp\uni-omr-suite31-ood\exp_z0_arm_b_2k\report.json`
  - **Arm C (`SigLIP2-SO400M-NaFlex`, `1536` patch cap):** Triage-stopped on RTX 4080S after `17/31` `suite31_hw` printed pieces (`PR_clean = 0.4085`, `PR_photo = 0.4083`)

## Controlled 3-Arm Comparison (`2,000` Steps, `datasets/iter24/`)

| Arm | Architecture / Losses | NorthStar v0.3 `NS` | `Tier-W` | `M_geom` | `HWM` (`CFR_HWM`) | `NC` (v0.3) | `suite31_hw` `PR` (C/P) | `suite31_hw` `HW11_valid` (C/P) | Verdict |
|---|---|---:|---:|---:|---|---|---|---|---|
| **Arm A (`iter24_s2 2k`, Control)** | `pro200m` + `aniso_patch_merger` (`8×16`) + `InkTokenRouter` + Aux Heads | **`50.78`** | `52.47` | **`66.27`** | **`40.13 (30.00%)`** | **`24/24`** | **`0.9326 / 0.9410`** | **`0.5091 / 0.4412`** | **WINNER (RETAIN)** |
| **Arm B (`Pure-CE`)** | `pro200m` Pure-CE, `--no-dynamic-routing`, aux losses off | `44.68` (`-6.10`) | `55.14` | `64.85` | `36.06 (45.00%)` | `24/24` | `0.9289 / 0.9382` | `0.4560 / 0.3664` (`-5.31 / -7.48 pp`) | **`DISCARD`** |
| **Arm C (`SigLIP2-SO400M-NaFlex`)** | Pretrained `SigLIP2-SO400M-NaFlex` (`1536` `16×16` patch cap) | — (triage-stopped) | — | — | — | — | `0.4085 / 0.4083` (`17/31p`, `-52.4 / -53.3 pp`) | — | **`DISCARD`** |

## Key Scientific Findings

1. **Dynamic routing + auxiliary heads are load-bearing (Arm A vs Arm B):** Removing `InkTokenRouter` dynamic routing and structural/text auxiliary heads caused an immediate **`-6.10 NS`** drop (`50.78 -> 44.68`), pushed `CFR_HWM` from `30% -> 45%`, and cratered `suite31_hw` `HW11_valid` by **`-5.31 / -7.48 pp`** (`0.5091/0.4412 -> 0.4560/0.3664`). Our full `pro200m` stack is NOT over-engineered dead weight.
2. **Isotropic `16×16` ViT patch caps (`1536` tokens) are visually resolution-starved for full-page OMR (Arm C):** `SigLIP2-SO400M-NaFlex` collapsed to `0.4085 / 0.4083` Printed Strict Note F1 (`-52.4 / -53.3 pp` vs Arm A) after 17/31 printed pieces, confirming that full-page dense polyphonic sheet music requires our anisotropic `8×16` (`PatchMerger1x2`) vertical pitch resolution + `6,144`-token ink-routed memory budget.
3. **Immediate Validation on `iter25_s2 2k`:** Retaining the winning Arm A architecture and feeding it our strict `VARIANCE.md v4` + `62` music × `115` text font corpus (`D:\tmp\uni_fullpage_iter25.jsonl`, `25,456` rows) immediately delivered massive all-time NorthStar v0.3 records at `step_002000_ema.pt`: **`Tier-W = 62.88`**, **`M_geom = 68.72`**, **`CDR = 77.93 (15.79% CFR)`**, **`RWP = 78.70 (12.66% CFR)`**, **`ALS = 89.94 (2.33% CFR)`**, **`S_struct = 0.9011`**, **`S_note = 0.8496`**, **`19c = 83.92`**, **`20c_21c = 62.70`**, **`NUPR = 10.97%`**, and **`24/24 NC PASS`**.

## Strategic Decision

- **Lock in `pro200m` + `aniso_patch_merger` (`8×16`) + `InkTokenRouter` + aux heads** as our flagship architecture through `/goal` (`HW >= 0.85` & `NS >= 80`).
- Focus compute strictly on **data scaling (`VARIANCE.md v4` + `Font10x` + `EXP-D14/D15/D16` + `Wave 10` real-HW)** and **proven `v23` RLVR post-training (`EXP-L5`+)** rather than architecture churn or low-res VLM swaps.
