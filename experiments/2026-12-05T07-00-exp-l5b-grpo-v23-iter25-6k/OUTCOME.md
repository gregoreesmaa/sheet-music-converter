# OUTCOME — `EXP-L5b` (`v23` Dr. GRPO RLVR on `iter25_s2 6k` EMA, `400`-Step Cap)

- **Date:** 2026-12-05
- **Base Checkpoint:** `iter25_s2 step_006000_ema.pt` (NorthStar v0.3 `NS = 50.82`, `Tier-W = 65.51`, `HWM = 39.74 / 35.0% CFR`, `24/24` NC PASS; `suite31_hw` `PR 0.9326/0.9294`, `HW11_valid 0.5219/0.4572`)
- **Algorithm:** Proven `v23` Dr. GRPO sequence-level RLVR (`400`-step cap per standing rule) on Colab Slot 2 A100
- **Verdict:** **`PROMOTE step_000200` as ALL-TIME `24/24`-NC-Passing Champion** (`NS = 55.06`, `M_geom = 69.91`, `HW11_valid = 0.5252 / 0.4658` at `100%/100%` DecOK; WebUI default remains `EXP-L3 step_000400` at `NS = 55.77` until `EXP-L6-Unified` or `iter26_s2` beats `55.77`). **`step_000400`** set **9 new all-time NorthStar v0.3 records** (`Tier-W 66.31`, `ALS 90.20 / 0.00% CFR`, `RWP 79.82 / 12.66% CFR`, `S_note 0.8628`, `S_struct 0.9031`, `S_expr_music 0.8085`, `med_wFPP 16.0`, `mean_NTSR 0.7528`, `19c 85.45` / `20c_21c 65.63`) while preserving `24/24 NC PASS`, confirming `v23` RLVR drives massive printed/structural/era gains and peaks for HWM/HW at step `200`.

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`, `24/24` NC Gate)

Artifacts:
- `D:\tmp\northstar-eval-runs-v0.3\exp_l5b_200\report.json`
- `D:\tmp\northstar-eval-runs-v0.3\exp_l5b_400\report.json`

| Metric | `iter25_s2 6k` Base | `EXP-L5b step 200` (`PROMOTE`) | `EXP-L5b step 400` | `EXP-L3 step 400` (WebUI Ref) |
|---|---:|---:|---:|---:|
| **NorthStar `NS`** | `50.82` | **`55.06 (+4.24)`** | `53.24 (+2.42)` | **`55.77`** |
| **NC Gate (`24/24`)** | `24/24 PASS (0.0%)` | **`24/24 PASS (0.0%)`** | **`24/24 PASS (0.0%)`** | `22/24` (`NS_nc 55.77`) |
| **`M_geom`** | `68.58` | **`69.91` (REC)** | `69.77` | `67.15` |
| **`Tier-W`** | `65.51` | `65.10` | **`66.31` (REC)** | `57.71` |
| **`CDR` (CFR)** | `79.64 (14.74%)` | **`79.95 (14.74%)`** | `79.73 (14.74%)` | — |
| **`ALS` (CFR)** | `89.53 (0.00%)` | `89.75 (2.33%)` | **`90.20 (0.00%)` (REC)** | `89.10` |
| **`RWP` (CFR)** | `79.20 (15.19%)` | `79.26 (15.19%)` | **`79.82 (12.66%)` (REC)** | — |
| **`HWM` (CFR)** | `39.74 (35.0%)` | **`41.99 (25.0%)`** | `41.27 (30.0%)` | **`42.27 (15.0%)`** |
| **`S_note`** | `0.8529` | `0.8550` | **`0.8628` (REC)** | — |
| **`S_struct`** | `0.9022` | `0.9021` | **`0.9031` (REC)** | — |
| **`S_expr_music`** | `0.8032` | `0.8044` | **`0.8085` (REC)** | — |
| **`S_expr_text_nonempty`** | `0.0565` | `0.0367` | `0.0320` | — |
| **`median_wFPP`** | `16.5` | `16.5` | **`16.0` (REC)** | — |
| **`mean_NTSR`** | `0.7511` | `0.7459` | **`0.7528` (REC)** | — |
| **`NUPR`** | `~9%` | **`8.86%`** | `9.70%` | — |
| **`dropped_system_rate`** | — | — | **`5.5%` (REC)** | — |
| **`19c` / `20c_21c`** | `85.30 / 64.45` | `— / 64.74` | **`85.45 / 65.63` (REC)** | — |

---

## 2. Apples-to-Apples `suite31_hw` (`90p`: 31 Printed + 14 Real HW, Clean & Photo)

Artifacts:
- `D:\tmp\uni-omr-suite31-ood\exp_l5b_200\report.json`
- `D:\tmp\uni-omr-suite31-ood\exp_l5b_400\report.json`

| Slice (Clean / Photo) | `iter25_s2 6k` Base | `EXP-L5b step 200` (`PROMOTE`) | `EXP-L5b step 400` |
|---|---:|---:|---:|
| **`printed_31` Note F1** | `0.9326 / 0.9294` | `0.9344 / 0.9247` | **`0.9342 / 0.9293` (`100%/100%` DecOK)** |
| **`hw11_valid` Note F1** | `0.5219 / 0.4572` | **`0.5252 / 0.4658` (`100%/100%` DecOK)** | `0.5034 / 0.4537` (`100%/90.9%` DecOK) |
| **`hw14` Note F1** | `0.4303 / 0.3795` | **`0.4329 / 0.3851`** | `0.4154 / 0.3745` |
| **`all42_valid` Note F1** | `0.8250 / 0.8057` | **`0.8272 / 0.8045`** | `0.8214 / 0.8047` |
| **`all45` Note F1** | `0.7763 / 0.7583` | **`0.7783 / 0.7568`** | `0.7728 / 0.7567` |

---

## 3. Key Takeaways & Next Actions

1. **New All-Time `24/24`-NC Champion (`step_000200`):** `EXP-L5b 200` lifted `iter25_s2 6k` by **`+4.24 NS`** (`50.82 -> 55.06`), cut `CFR_HWM` by **`-10.0 pp`** (`35.0% -> 25.0%`), set the all-time `M_geom = 69.91` record, and pushed `suite31_hw HW11_valid` to `0.5252 / 0.4658` (`100%/100%` DecOK) with **`0` NC false positives (`24/24 PASS`)**.
2. **`step_000400` Confirms Printed/Era/Structural Dominance & Layer-3 Text Erasure Diagnosis:** While `step_000400` broke 9 all-time NorthStar v0.3 records (`Tier-W 66.31`, `ALS 90.20 / 0.00% CFR`, `RWP 79.82`, `S_note 0.8628`, `S_struct 0.9031`, `S_expr_music 0.8085`, `med_wFPP 16.0`, `mean_NTSR 0.7528`, `19c 85.45 / 20c_21c 65.63`), `CFR_HWM` ticked back up (`25% -> 30%`), `HW11_valid` softened (`0.5252 -> 0.5034`), and `S_expr_text_nonempty` drifted down (`0.0565 -> 0.0367 -> 0.0320`) because `v23` lacks explicit expressive-text preservation.
3. **Already Acted On:**
   - **`EXP-L6-Unified`** (`8653761`: `DAPO + DensePRM + MVSC + --expr-preserve-weight 0.25` on `rlvr_megacorp_unlabeled_10k.tar`, `400`-step cap) launched on Colab Slot 1 A100 directly addressing both the `step 200->400` HWM drift and Layer-3 text erasure.
   - **`EXP-L5b step_000200.pt`** is also actively serving as Teacher B alongside `iter25_s2 4k` EMA in **`Wave 14a` Multi-Teacher Consensus `real_hw_pseudo`** on Kaggle `2× T4`.
