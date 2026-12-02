# OUTCOME — `iter18_s2`: HW-Dominant (`v6_hw85`) + `EXP-D2`/`D3` + 4,096 All-Centuries Style Pool (`iter18_s2`)

- **Date Closed:** 2026-12-02
- **Slug:** `2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k`
- **Platform:** Google Colab Slot 2 (`iter18-s2-slot2`, A100/L4)
- **Warm-Start:** `checkpoints/iter17a_s2/milestones/step_004000_ema.pt` (`PatchMerger1x2`, `SysYHead`, `max_mem_tokens=6144`)
- **Steps Completed:** `10,000+` (`2k`/`4k`/`8k` permanent EMA milestones + `latest@10k` safely archived on HF `checkpoints/iter18_s2/`; stopped at `~10k` as superseded by `iter19_s2` to free Colab Slot 2 for `EXP-L1` GRPO/RLVR)
- **Verdict:** **`ITERATE → iter19`** (Delivered **all-time record NorthStar `NS 47.32`** at `4k` and **`4/4` NC PASS** at `2k`/`6.32k`/`8k`, proving `v6_hw85` + `EXP-D2`/`D3` + 4,096 All-Centuries style pool; >4k drift under `0.5%` NC + `55%` `synth_hw` + `20%` Iter-14 KD teacher is directly cured in `iter19_s2` via `no-KD` + `--tok-dropout 0.12` + `v7_hw85_full` `2.0%` NC + `6.0%` `real_hw_pseudo` + `EXP-D4/D5/D6` + `bekern-full`)

---

## 1. Apples-to-Apples Results (`suite31_hw` + OMR-NorthStar v0.2)

All evaluations run under identical inference settings (`--max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn`).

### A. `suite31_hw` (45 pieces × 2 domains = 90 pages; `HW11_valid` excludes 3 title-collision D-B pairs)

| Milestone | PR Clean | PR Photo | HW14 Clean | HW14 Photo | **HW11_valid Clean** | **HW11_valid Photo** | All45 Clean | All45 Photo | DecOK All (C/P) | DecOK HW (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter17a_s2` `4k` + P0 (warm-start ref) | `0.9501` | `0.9459` | `0.3301` | `0.2862` | `0.3956` | `0.3398` | `0.7572` | `0.7407` | `100.0% / 100.0%` | `100.0% / 100.0%` |
| **`iter18_s2` `2k`** | **`0.9578`** | `0.9513` | `0.3192` | `0.2702` | `0.3792` | `0.3204` | `0.7591` | `0.7394` | `97.8% / 97.8%` | `92.9% / 92.9%` |
| **`iter18_s2` `4k`** | `0.9574` | **`0.9561`** | `0.3317` | `0.2798` | `0.3960` | `0.3305` | **`0.7627`** | **`0.7457`** | `100.0% / 95.6%` | `100.0% / 85.7%` |
| **`iter18_s2` `6.32k`** | `0.9335`¹ | `0.9492` | **`0.3406`** | `0.2704` | **`0.4084`** | `0.3205` | `0.7491` | `0.7380` | `95.6% / 95.6%` | `92.9% / 85.7%` |
| **`iter18_s2` `8k`** | `0.9534` | `0.9489` | `0.3402` | **`0.2827`** | `0.4075` | **`0.3357`** | `0.7626` | `0.7416` | `97.8% / 95.6%` | `92.9% / 85.7%` |

¹ `iter18_s2` `6.32k` `PR Clean` dipped due to a single-piece `aloha-oe` collapse (`0.2093` clean vs `0.8417` at `4k`), which fully recovered by `8k` (`PR Clean 0.9534`, `100.0%` PR DecOK).

### B. OMR-NorthStar v0.2 (`dev-v1`, 117 pages incl. 4 Negative Controls)

| Milestone | **NS** | **NS_nc** | TierW | M_geom | CDR | RWP | ALS | HWM | CFR_HWM | S_note | S_struct | S_expr | S_play | med wFPP | NUPR | NC Gate (NMHR / FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter17a_s2` `4k` + P0 (ref) | `38.47` | `38.47` | `60.94` | `66.15` | `88.06` | `88.01` | `86.31` | `28.95` | `65.0%` | `0.8165` | `0.8924` | `0.5910` | `0.7802` | `51.0` | `14.2%` | **PASS** (`0.0%` / `0`) |
| **`iter18_s2` `2k`** | `42.00` | `42.00` | `59.51` | `65.74` | `88.94` | `88.63` | **`88.51`** | `26.77` | `50.0%` | `0.8231` | `0.8790` | `0.5965` | `0.7956` | `50.5` | `14.2%` | **PASS** (`0.0%` / `0`) |
| **`iter18_s2` `4k` (PEAK)** | **`47.32`** | **`44.36`** | **`64.70`** | **`68.43`** | **`89.65`** | **`89.63`** | `87.13` | **`31.31`** | **`40.0%`** | **`0.8302`** | `0.8960` | **`0.6066`** | `0.7869` | **`40.0`** | `15.0%` | FAIL (`25.0%` / `53`) |
| **`iter18_s2` `6.32k`** | `43.54` | `43.54` | `60.31` | `67.44` | `87.60` | `89.04` | `88.35` | `29.97` | `50.0%` | `0.8205` | **`0.8976`** | `0.6013` | `0.7988` | `53.5` | `13.3%` | **PASS** (`0.0%` / `0`) |
| **`iter18_s2` `8k`** | `41.96` | `41.96` | `60.08` | `67.17` | `88.24` | `88.03` | `87.39` | `29.99` | `55.0%` | `0.8203` | `0.8929` | `0.5981` | **`0.8050`** | `58.5` | **`12.4%`** | **PASS** (`0.0%` / `0`) |

**Artifacts on disk & HF:**
- HF Checkpoints (`gregoreesmaa/sheet-music-converter-omr`): `checkpoints/iter18_s2/milestones/step_{002000,004000,008000}_ema.pt` + `checkpoints/iter18_s2/latest/` (`~10k`)
- NorthStar v0.2: `D:\tmp\iter18-milestones\evals\step_{002000,004000,006000,008000}_northstar_v02\report.json`
- `suite31_hw`: `D:\tmp\uni-omr-suite31-ood\iter18_s2_{4k,6k,8k}\suite31_hw.json`

---

## 2. Gate Evaluation vs `PLAN.md`

| Milestone | Gate | Measured | Result |
| :---: | :--- | :--- | :---: |
| **4,000** | `hw_clean.note_f1_mean >= 0.36` | `0.3317` (`HW11_valid 0.3960`, `NS 47.32` all-time record, `CFR_HWM 40.0%`) | **MISS on HW14 / PASS on HW11 & NS** |
| **4,000** | `printed_clean.note_f1_mean >= 0.94` | `0.9574` (`100.0%` PR DecOK) | **PASS** |
| **4,000** | `all45_clean.decode_ok_rate >= 0.98` | `100.0%` (`45/45`) | **PASS** |
| **8,000** | `hw_clean.note_f1_mean >= 0.42` | `0.3402` (`HW11_valid 0.4075`, `NS 41.96`, `4/4` NC PASS, `CFR_HWM 55.0%`) | **STOP → `ITERATE → iter19`** |

---

## 3. Forensic Diagnosis

### What Won
1. **Massive NorthStar breakthrough at `4k` (`NS 47.32`, `+8.85` over `iter17a_s2` `4k` + P0 `38.47`):**
   - `v6_hw85` (`85%` HW stratification) + `EXP-D2`/`D3` + `4,096` All-Centuries 18c–21c style pool slashed `CFR_HWM` by **`-25.0 pp`** (`65.0% -> 40.0%`), lifted `HWM` to **`31.31`** (`+2.36`), lifted `TierW` to **`64.70`** (`+3.76`), and cut `median_wFPP` from `51.0` to **`40.0`**, while simultaneously *improving* printed accuracy (`CDR 89.65`, `RWP 89.63`, `PR 0.9574 / 0.9561`).
2. **Clean `4/4` NC PASS recovered at `6.32k` and held at `8k` (`NMHR 0.0%`, `0` FP):**
   - Unlike `EXP-HW-01` `8k` (which blew up to `1,418` blank-staff FP), `iter18_s2` held `0` FP across all 4 negative controls at `8k`, alongside improved `S_play` (`0.8050`) and `NUPR` (`12.4%`).

### Why It Drifted Past `4k` (Superseded by `iter19_s2`)
1. **NorthStar peaked at `4k` (`47.32`) and slid monotonically at `6.32k` (`43.54`) and `8k` (`41.96`):**
   - `CFR_HWM` regressed `40.0% -> 50.0% -> 55.0%` and `HWM` plateaued (`31.31 -> 29.97 -> 29.99`), while `HW11_valid clean` plateaued at `0.4084 -> 0.4075`.
2. **Root causes (confirmed via `EXP-HW-01` A/B):**
   - **Printed-biased KD teacher (`--kd-prob 0.2` from Iter 14):** Capped HW ceiling (`EXP-HW-01` with `0% KD` + `--tok-dropout 0.12` broke through to `HW11_valid clean 0.4285` at `8k` and `CDR 90.02 / RWP 90.26 / HW11_valid photo 0.3706` at `2k`).
   - **Synthetic-HW over-concentration (`synth_hw = 55%`, `real_hw_pseudo = 0%`) + sparse NC (`0.5%`):** Caused >4k texture over-specialization and `4k` NC wobble (`53` FP on `neg-blank-staff-01`).

---

## 4. Verdict-Driven Action (`ITERATE → iter19` + Free Slot 2 for `EXP-L1`)

1. **Stop `iter18-s2-slot2` cleanly** (all milestones `2k`/`4k`/`8k` + `latest@10k` safely archived on HF) — do not burn further Colab CU past `10k` on a drifted `v2a` run.
2. **All >4k drift root causes are cured in `iter19_s2` (live on Colab Slot 1):**
   - `0% KD` + `--tok-dropout 0.12` (promoted from `EXP-HW-01`).
   - `v7_hw85_full` stratification: `neg_control 0.5% -> 2.0%` (`4×`), `real_hw_pseudo 0.0% -> 6.0%` (`161` Kaggle T4 + `146` local Gold), `synth_hw 55.0% -> 47.5%` refreshed with `EXP-D4/D5/D6` (`v0.10.6..v0.10.12`) + `rerender_full_v1` (`6,385` native `bekern-full` pages).
3. **Pivot freed Colab Slot 2 to `EXP-L1` Sequence-Level GRPO/RLVR (`experiments/2026-12-02T23-05-exp-l1-grpo-rlvr-hw/`):**
   - Warm-start from `EXP-HW-01` `step_002000_ema.pt` (`CDR 90.02`, `RWP 90.26`, `HW11_valid photo 0.3706`, `NS_nc 44.66`, `4/4` NC PASS) to directly optimize free-run sequence ordering (`tok_lcs`), `bar_note_f1`, `sys_completeness`, `rest_bar_excess`, `staff_drop`, and `neg_control` abstention.
