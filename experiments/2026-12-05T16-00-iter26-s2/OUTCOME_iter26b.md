# OUTCOME — `iter26b_s2` (`-PureCEKeepSysStruct`, `43,722` Strict `VARIANCE.md v4` Rows)

- **Date:** 2026-12-06
- **Commit:** `1cc05f6` (`-PureCEKeepSysStruct`: restores `--use-sys-y-aux --use-sys-count-aux --sys-y-loss-weight 0.25 --sys-count-loss-weight 0.25 --struct-token-loss-weight 3.0` on top of `EXP-Z1` Pure-CE + `InkTokenRouterV2` + `EXP-U05 KL-Lock 0.25` + `text-aux 0.75` + `expr 1.5` + `v11_iter26`)
- **Base Checkpoint:** `iter25_s2 step_004000_ema.pt` (`NS = 54.18`, `HWM = 41.01`, `HW11_valid = 0.5425 / 0.4570`, `24/24 NC PASS`)
- **Verdict:** **`PROMOTE` (`6k` EMA = NEW ALL-TIME `24/24`-NC-PASSING CHAMPION PURELY FROM SFT; `4k` EMA = RLVR BASE FOR `EXP-L5c` & `EXP-L6b`)**
  - Monotonic NorthStar v0.3 `NS` climb across every milestone (**`53.32 -> 54.17 -> 55.17`**), **`0` truncations / `0` `no_eos`**, **`sys_count_pred = 261/261`**, and **`24/24 NC PASS (0.0% NMHR)`** at `2k`, `4k`, AND `6k`!
  - **`step_006000_ema.pt`** (`NS v0.3 = 55.17`) surpassed `EXP-L5b step_000200` RLVR (`55.06`) purely from SFT, with **`delta_hwm_photo = +1.14` (FIRST POSITIVE HWM PHOTO DELTA EVER)**, **`CDR CFR = 12.63%`**, **`RWP CFR = 12.66%`**, **`HWM = 43.13 / 25.0% CFR`**!
  - **`step_004000_ema.pt`** shattered **8 ALL-TIME RECORDS**: **`M_geom = 70.58` (first `> 70`)**, **`CDR = 80.12` (first `> 80`)**, **`RWP = 80.07` (first `> 80`, `delta_photo = -0.05`)**, **`HWM = 43.16` (first `> 43`)**, **`S_expr = 0.6103` (first `> 0.60`)**, **`NUPR = 6.33%`**, **`med_wFPP = 15.5`**, **`suite31_hw HW11_valid_photo = 0.4917 (+1.94 pp)`** (`HW14_photo = 0.4053`, `PR = 0.9422 / 0.9422` = `0.00 pp` photo gap!).

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`, `24/24` NC Gate)

Artifacts:
- `D:\tmp\northstar-eval-runs-v0.3\iter26b_s2_{2k,4k,6k}\report.json`

| Metric | `iter25_s2 4k` Base | `iter26_s2 4k` (no SysY) | `iter26b_s2 2k` | `iter26b_s2 4k` (RLVR Base) | `iter26b_s2 6k` (**`24/24` CHAMP**) |
|---|---:|---:|---:|---:|---:|
| **NorthStar `NS`** | `54.18` | `51.04` | `53.32` | `54.17` | **`55.17` (ALL-TIME `24/24` REC!)** |
| **NC Gate (`24/24`)** | `24/24 PASS` | `24/24 PASS` | **`24/24 PASS`** | **`24/24 PASS`** | **`24/24 PASS (0.0%)`** |
| **`M_geom`** | `68.89` | `68.41` | `69.57` | **`70.58` (FIRST `>70`!)** | `69.70` |
| **`Tier-W`** | `64.88` | `62.58` | `63.79` | `65.22` | **`65.42`** |
| **`CDR` (CFR)** | `78.28 (14.74%)` | `77.66 (15.79%)` | `78.42 (14.74%)` | **`80.12 (14.74%)` (FIRST `>80`!)** | `78.68 (**12.63%**)` |
| **`ALS` (CFR)** | `89.53 (0.00%)` | `88.04 (9.30%)` | **`90.37 (2.33%)`** | `89.65 (2.33%)` | `88.46 (2.33%)` |
| **`RWP` (CFR)** | `78.37 (10.13%)` | `75.88 (22.78%)` | `78.35 (13.92%)` | **`80.07 (13.92%)` (FIRST `>80`!)** | `78.61 (**12.66%**)` |
| **`HWM` (CFR)** | `41.01 (25.0%)` | `42.23 (35.0%)` | `42.19 (30.0%)` | **`43.16 (30.0%)` (FIRST `>43`!)** | **`43.13 (25.0%)`** |
| **`delta_hwm_photo`** | — | `-0.89` | — | — | **`+1.14` (FIRST POSITIVE!)** |
| **`S_note` / `S_struct`** | `0.85 / 0.90` | `0.835 / 0.890` | `0.845 / 0.899` | **`0.8555 / 0.9040`** | `0.829 / 0.896` |
| **`S_expr` (`music` / `text`)** | `0.587 (0.796/0.318)` | `0.590 (0.795/0.317)` | `0.596 (0.813/0.321)` | **`0.6103 (0.8125/0.3245)` (REC!)** | `0.592 (0.787/0.323)` |
| **`med_wFPP` / `mean_NTSR` / `NUPR`** | `— / 0.736 / 8.86%` | `20.0 / 0.650 / 9.7%` | `18.0 / 0.729 / 11.8%` | **`15.5 / 0.7557 / 6.33%` (REC!)** | `19.5 / 0.717 / 8.86%` |
| **`sys_count_pred` / `trunc`** | `261/261` / `0` | `0/261` / `5` | **`261/261` / `0`** | **`261/261` / `0`** | **`261/261` / `0`** |

---

## 2. Apples-to-Apples `suite31_hw` (`90p`: 31 Printed + 14 Real HW, Clean & Photo)

Artifacts:
- `D:\tmp\uni-omr-suite31-ood\iter26b_s2_{2k,4k,6k}\report.json`

| Slice (Clean / Photo) | `iter25_s2 4k` Base | `iter26b_s2 2k` | `iter26b_s2 4k` (RLVR Base) | `iter26b_s2 6k` |
|---|---:|---:|---:|---:|
| **`printed_31` Note F1** | `0.9292 / 0.9324` | `0.9420 / 0.9342` (`100%/100%`) | **`0.9422 / 0.9422` (`0.00 pp` gap, `100%/100%`)** | **`0.9431 / 0.9412` (`100%/100%`)** |
| **`hw11_valid` Note F1** | `0.5425 / 0.4570` | `0.5414 / 0.4491` | **`0.5504 / 0.4917` (ALL-TIME PHOTO REC!)** | `0.5459 / 0.4362` (`90.9%/100%`) |
| **`hw14` Note F1** | `0.4463 / 0.3790` | `0.4448 / 0.3731` | **`0.4513 / 0.4053` (ALL-TIME PHOTO REC!)** | `0.4475 / 0.3611` |
| **`all42_valid` Note F1** | `0.8279 / 0.8079` | `0.8371 / 0.8071` | **`0.8396 / 0.8242` (`100%/97.6%`)** | `0.8391 / 0.8090` |
| **`all45` Note F1** | `0.7790 / 0.7602` | `0.7873 / 0.7596` | **`0.7895 / 0.7752` (`100%/97.8%`)** | `0.7889 / 0.7607` |

*(Note: `iter26b_s2 4k` printed median F1 is `0.9990`, with 28/31 printed pieces `>= 0.917–1.000`; the `-3.9 pp` printed mean gap vs `iter19` was 100% localized to 1-token `<pickup>` omission on `fiddle-strathspey m[7]` — fixed for `iter27+` via `721ff8c` `3.0×` `<pickup>` struct weight + `412002f` RLVR/DensePRM `<pickup>` meter exemption!)*

---

## 3. Immediate Next Actions (Already Live)

1. **`EXP-L5c` & `EXP-L6b` RLVR on `iter26b_s2 4k` EMA:** Pushing our first-ever `M_geom > 70` / `HWM > 43` SFT base past `EXP-L3 400`'s `55.77` WebUI record with `24/24 NC PASS`.
2. **`iter27` Unified Joint SFT + RLVR (`721ff8c`, `412002f`):** Combining `iter26b_s2 -PureCEKeepSysStruct` + `<pickup>` `3.0×` weight + interleaved `RLVR-Next` (`1/10` steps, `<pickup>` meter fix, `c606d77` 3 structural guards) + `Wave 13/14a` consensus + `EXP-D17/D18` + `Learn26` `20c_21c` conductor/percussion/tab batch.
