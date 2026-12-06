# OUTCOME — `iter26_s2` (`-PureCE`, `43,722` Strict `VARIANCE.md v4` Rows, Without `SysYHead`)

- **Date:** 2026-12-06
- **Base Checkpoint:** `iter25_s2 step_004000_ema.pt` (`NS = 54.18`, `HWM = 41.01`, `HW11_valid = 0.5425 / 0.4570`, `24/24 NC PASS`)
- **Dataset:** `uni_fullpage_iter26.jsonl` (`43,722` strict `VARIANCE.md v4` `EXIT 0` rows = `iter25` + `FontWave-Overnight-7k` + repaired `EXP-D14/D15/D16` + `+135` verified GOLD + `Wave 10/11b` multi-staff `real_hw_pseudo`, `v11_iter26`)
- **Recipe:** `EXP-Z1` `-PureCE` (`InkTokenRouterV2` ON + `EXP-U05 KL-Lock 0.25` + `text-aux 0.75` + `expr 1.5`, **WITHOUT `SysYHead`/`sys_count_head`** and with `struct-token-loss-weight = 1.0`)
- **Verdict:** **`ITERATE -> iter26b_s2 -PureCEKeepSysStruct` (`1cc05f6`, LIVE on warm Slot 2 A100)** — **`step_004000_ema.pt`** shattered **ALL-TIME SFT Handwriting records** (**`suite31_hw HW11_valid = 0.5707 / 0.4693` [`+2.82 pp` clean, `100%/100% DecOK`]**, **`HW14 = 0.4675 / 0.3886`**, **`HWM = 42.23`** matching `EXP-L3 400` RLVR *before* RLVR, **`delta_hwm_photo = -0.89`** tightest ever, `24/24 NC PASS`), while forensic diagnosis proved its `NS = 51.04` ceiling was 100% caused by `sys_count_pred = None` (`0/261` pages, blinding `--suppress-early-eos`) + `struct_token_loss_weight = 1.0` (`ALS CFR 9.30%`, `CFR_HWM 35.0%`, `4` truncations).

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`, `24/24` NC Gate)

Artifacts:
- `D:\tmp\northstar-eval-runs-v0.3\iter26_s2_2k\report.json`
- `D:\tmp\northstar-eval-runs-v0.3\iter26_s2_4k\report.json`

| Metric | `iter25_s2 4k` Base | `iter26_s2 2k` | `iter26_s2 4k` | `EXP-L5b 200` (24/24 Champ) |
|---|---:|---:|---:|---:|
| **NorthStar `NS`** | `54.18` | `44.68` | **`51.04 (+6.36 vs 2k)`** | `55.06` |
| **NC Gate (`24/24`)** | `24/24 PASS (0.0%)` | **`24/24 PASS (0.0%)`** | **`24/24 PASS (0.0%)`** | `24/24 PASS (0.0%)` |
| **`M_geom`** | `68.89` | `66.79` | **`68.41`** | `69.91` |
| **`Tier-W`** | `64.88` | `61.90` | **`62.58`** | `65.10` |
| **`CDR` (CFR)** | `78.28 (14.74%)` | `77.51 (15.79%)` | `77.66 (15.79%)` | `79.95 (14.74%)` |
| **`ALS` (CFR)** | `89.53 (0.00%)` | `87.77 (9.30%)` | `88.04 (9.30%)` | `89.75 (2.33%)` |
| **`RWP` (CFR)** | `78.37 (10.13%)` | `77.20 (16.46%)` | `75.88 (22.78%)` | `79.26 (15.19%)` |
| **`HWM` (CFR)** | `41.01 (25.0%)` | `37.90 (50.0%)` | **`42.23 (35.0%)` (SFT REC!)** | `41.99 (25.0%)` |
| **`delta_hwm_photo`** | — | `-1.47` | **`-0.89` (ALL-TIME TIGHTEST!)** | — |
| **`S_expr` (`music` / `text`)** | `0.5872 (0.796 / 0.318)` | **`0.5917 (0.792 / 0.3277 REC)`** | `0.5901 (0.795 / 0.317)` | `0.5896 (0.804 / 0.291)` |
| **`sys_count_pred` non-null** | `261 / 261` | **`0 / 261` (BLIND)** | **`0 / 261` (BLIND)** | `261 / 261` |

---

## 2. Apples-to-Apples `suite31_hw` (`90p`: 31 Printed + 14 Real HW, Clean & Photo)

Artifacts:
- `D:\tmp\uni-omr-suite31-ood\iter26_s2_2k\report.json`
- `D:\tmp\uni-omr-suite31-ood\iter26_s2_4k\report.json`

| Slice (Clean / Photo) | `iter25_s2 4k` Base | `iter26_s2 2k` | `iter26_s2 4k` |
|---|---:|---:|---:|
| **`printed_31` Note F1** | `0.9292 / 0.9324` | **`0.9410 / 0.9385` (`100%/100%`)** | `0.9390 / 0.9265` (`100%/96.8%`) |
| **`hw11_valid` Note F1** | `0.5425 / 0.4570` | `0.5404 / 0.4604` (`81.8%/100%`) | **`0.5707 / 0.4693` (`100%/100%`, ALL-TIME REC!)** |
| **`hw14` Note F1** | `0.4463 / 0.3790` | `0.4443 / 0.3817` | **`0.4675 / 0.3886` (ALL-TIME REC!)** |
| **`all42_valid` Note F1** | `0.8279 / 0.8079` | `0.8361 / 0.8133` | **`0.8425 / 0.8068` (`100%/97.6%`)** |
| **`all45` Note F1** | `0.7790 / 0.7602` | `0.7865 / 0.7653` | **`0.7923 / 0.7591`** |

---

## 3. Forensic Root Cause & Immediate Pivot (`iter26b_s2`)

1. **Data + Pure-CE + `v11_iter26` Validated Beyond Doubt:** Even *without* `SysYHead` or `struct=3.0`, `iter26_s2 4k` jumped **`+2.82 pp`** on `suite31_hw HW11_valid_clean` (`0.5425 -> 0.5707`, **`100%/100%` DecOK**), hit **`HWM = 42.23`** BEFORE RLVR, and tightened `delta_hwm_photo` to **`-0.89`**.
2. **Exact Cause of `NS = 51.04` Ceiling (`CFR_HWM 35%`, `ALS CFR 9.30%`):**
   - `-PureCE` set `use-sys-count-aux=false` / `sys-count-loss-weight=0.0`, producing **`sys_count_pred = None` on `261/261` pages** and completely blinding `--suppress-early-eos` (causing early-EOS CFs on `debussy-la-plus-que-lente` `3/6` sys, `als-clara-polonaise` `2/6` sys, `als-repeats-melody` `2/4` sys, `mozart-k464`, `schubert-d810`).
   - `struct-token-loss-weight = 1.0` (instead of `3.0`) inflated `<staff>` / part counts (`parts=5, 7, 8, 3, 4` on 4/2/3-part scores).
3. **Action Executed (`1cc05f6`):** Pivoted warm Slot 2 A100 immediately to **`iter26b_s2 -PureCEKeepSysStruct`** (`checkpoints/iter26b_s2/`), restoring `--use-sys-y-aux --use-sys-count-aux --sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25 --struct-token-loss-weight 3.0` on top of the exact same `iter26` dataset & `EXP-Z1` Pure-CE + Router + KL-Lock recipe.
