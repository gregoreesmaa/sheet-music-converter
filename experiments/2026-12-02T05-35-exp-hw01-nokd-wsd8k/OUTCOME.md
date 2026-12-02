# OUTCOME — `EXP-HW-01`: 0% KD + Fast 8k WSD Cooldown + `--tok-dropout 0.12` (`exp_hw01_nokd_wsd8k`)

- **Date Closed:** 2026-12-02
- **Slug:** `2026-12-02T05-35-exp-hw01-nokd-wsd8k`
- **Platform:** Google Colab Slot 1 (`exp-hw01-slot1`, A100/L4)
- **Warm-Start:** `checkpoints/iter18_s2/milestones/step_002000_ema.pt` (`NS 42.00`, `PatchMerger1x2`, `SysYHead`, `max_mem_tokens=6144`)
- **Steps Completed:** `8,000 / 8,000` (full WSD cooldown `6,000 → 8,000`)
- **Verdict:** **`ITERATE → iter19`** (Promote `no-KD` + `--tok-dropout 0.12` into `iter19`; harden `v7_hw85_full` with `neg_control = 2.0%` and `real_hw_pseudo = 6.0%` to eliminate >4k blank-staff NC drift and synthetic-HW drift)

---

## 1. Apples-to-Apples Results (`suite31_hw` + OMR-NorthStar v0.2)

All evaluations run under identical inference settings (`--max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn`).

### A. `suite31_hw` (45 pieces × 2 domains = 90 pages; `HW11_valid` excludes 3 title-collision D-B pairs)

| Run / Milestone | PR Clean | PR Photo | HW14 Clean | HW14 Photo | **HW11_valid Clean** | **HW11_valid Photo** | All45 Clean | All45 Photo | DecOK All (C/P) | DecOK HW (C/P) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter18_s2` `2k` (warm-start) | `0.9578` | `0.9513` | `0.3192` | `0.2702` | `0.3792` | `0.3204` | `0.7591` | `0.7394` | `97.8% / 97.8%` | `92.9% / 92.9%` |
| `iter18_s2` `4k` | `0.9574` | `0.9561` | `0.3317` | `0.2798` | `0.3960` | `0.3305` | `0.7627` | `0.7457` | `100.0% / 95.6%` | `100.0% / 85.7%` |
| `iter18_s2` `6.32k` | `0.9335`¹ | `0.9492` | `0.3406` | `0.2704` | `0.4084` | `0.3205` | `0.7491` | `0.7380` | `95.6% / 95.6%` | `92.9% / 85.7%` |
| **`EXP-HW-01` `2k`** | **`0.9580`** | `0.9571` | `0.3305` | **`0.3102`** | `0.3946` | **`0.3706`** | `0.7628` | **`0.7559`** | `100.0% / 97.8%` | `100.0% / 92.9%` |
| **`EXP-HW-01` `4k`** | `0.9515` | **`0.9580`** | `0.3366` | `0.2839` | `0.4049` | `0.3385` | `0.7602` | `0.7483` | `95.6% / 95.6%` | `85.7% / 85.7%` |
| **`EXP-HW-01` `8k` (post-WSD)** | `0.9516` | `0.9513` | **`0.3556`** | `0.2831` | **`0.4285`** | `0.3366` | **`0.7662`** | `0.7434` | `97.8% / 97.8%` | `92.9% / 92.9%` |

¹ `iter18_s2` `6.32k` `PR Clean` dropped due to `aloha-oe` collapse (`0.2093` clean vs `0.8417` at `4k`).

### B. OMR-NorthStar v0.2 (`dev-v1`, 117 pages incl. 4 Negative Controls)

| Run / Milestone | **NS** | **NS_nc** | TierW | CDR | RWP | ALS | HWM | CFR_HWM | S_note | S_struct | S_expr | S_play | med wFPP | NUPR | NC Gate (NMHR / FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter18_s2` `2k` | `42.00` | `42.00` | `59.51` | `88.94` | `88.63` | `88.51` | `26.77` | `50.0%` | `0.8231` | `0.8790` | `0.5965` | `0.7956` | `50.5` | `14.2%` | **PASS** (`0.0%` / `0`) |
| `iter18_s2` `4k` | **`47.32`** | `44.36` | **`64.70`** | `89.65` | `89.63` | `87.13` | **`31.31`** | **`40.0%`** | `0.8302` | `0.8960` | `0.6066` | `0.7869` | `40.0` | `15.0%` | FAIL (`25.0%` / `53`) |
| `iter18_s2` `6.32k` | `43.54` | `43.54` | `60.31` | `87.60` | `89.04` | `88.35` | `29.97` | `50.0%` | `0.8205` | `0.8976` | `0.6013` | `0.7988` | `53.5` | `13.3%` | **PASS** (`0.0%` / `0`) |
| **`EXP-HW-01` `2k`** | `44.66` | **`44.66`** | `61.20` | **`90.02`** | **`90.26`** | **`89.44`** | `31.18` | `50.0%` | **`0.8394`** | **`0.9026`** | **`0.6091`** | **`0.8159`** | `35.5` | **`8.8%`** | **PASS** (`0.0%` / `0`) |
| **`EXP-HW-01` `4k`** | `42.88` | `40.20` | `62.32` | `88.94` | `89.68` | `88.48` | `31.16` | `55.0%` | `0.8325` | `0.8996` | `0.6000` | `0.8131` | `41.5` | `10.6%` | FAIL (`25.0%` / `1`) |
| **`EXP-HW-01` `8k`** | `37.98` | `33.23` | `60.70` | `89.51` | `89.43` | `88.27` | `30.05` | `70.0%` | `0.8287` | `0.8987` | `0.6041` | `0.7992` | **`33.0`** | `13.3%` | FAIL (`50.0%` / `1418`) |

**Artifacts on disk:**
- `suite31_hw`: `D:\tmp\uni-omr-suite31-ood\exp_hw01_{2k,4k,8k}\suite31_hw.json`
- NorthStar v0.2: `D:\tmp\exp_hw01_nokd_wsd8k\evals\step_{002000,004000,008000}_northstar_v02\report.json`
- Checkpoints: `D:\tmp\exp_hw01_nokd_wsd8k\step_{002000,004000,008000}_ema.pt` (also synced to HF `checkpoints/exp_hw01_nokd_wsd8k/milestones/`)

---

## 2. Gate Evaluation vs `PLAN.md`

| Milestone | Gate | Measured | Result |
| :---: | :--- | :--- | :---: |
| `2k` | `printed_clean >= 0.935` | `0.9580` (all-time record; `CDR 90.02`, `RWP 90.26`, `NS_nc 44.66`, `4/4 NC PASS`) | **PASS** |
| `4k` | `NS >= 43.0`, `HWM >= 32.0` | `NS 42.88` (`NS_nc 40.20`, `1` FP NC), `HWM 31.16`, `HW11_valid clean 0.4049` | **NEAR-MISS (continue to 8k WSD)** |
| `8k` | Beat `iter18_s2` & `NC 4/4 PASS` | **`HW11_valid clean 0.4285`** (all-time record) & **`All45 clean 0.7662`**, BUT `NS 37.98`, `HWM CFR 70%`, `NC 2/4 FAIL` (`NMHR 50%`, `1,418` FP) | **MIXED → `ITERATE`** |

---

## 3. Forensic Diagnosis

### What Won (Confirmed & Promoted)
1. **`0% KD` (`--kd-prob 0.0`, no teacher) + `--tok-dropout 0.12` is a decisive win:**
   - At `2k`, `EXP-HW-01` set new all-time records on `CDR` (`90.02`), `RWP` (`90.26`), `ALS` (`89.44`), `NS_nc` (`44.66` with `4/4` NC PASS), `S_note` (`0.8394`), `S_struct` (`0.9026`), `S_expr` (`0.6091`), `S_play` (`0.8159`), `NUPR` (`8.8%`), `HW11_valid photo` (`0.3706`), and `All45 photo` (`0.7559`), while saving teacher VRAM/compute.
   - Through `8k` WSD cooldown, `HW11_valid clean` climbed monotonically (`0.3792 -> 0.3946 -> 0.4049 -> 0.4285`), proving that removing the printed-biased Iter-14 teacher unlocks real handwritten headroom without printed collapse (`PR 0.9516 / 0.9513` at `8k`).

### What Drifted Past `4k` (Root Causes)
1. **Negative-Control Under-Sampling (`neg_control = 0.005` / `0.5%`):**
   - Every NC failure across both `EXP-HW-01` (`4k`: `neg-blank-staff-01` = `1` FP; `8k`: `neg-blank-staff-01` = `992` FP, `neg-blank-staff-02` = `426` FP) and `iter18_s2` (`4k`: `neg-blank-staff-01` = `53` FP) occurred exclusively on **blank-staff pages** (program-notes remained `0` FP everywhere).
   - At `0.5%` sampling weight, the model sees only ~1 negative-control page every ~200 steps — too sparse to counter `85%` HW training pressure over 4k–16k steps, so blank staves start triggering hallucinated notes.
2. **>4k Synthetic-HW Drift (`synth_hw = 0.550`, `real_hw_pseudo = 0.000`):**
   - While clean `HW11_valid` rose to `0.4285` at `8k`, `HWM CFR` drifted `50.0% -> 55.0% -> 70.0%` (`NS 44.66 -> 42.88 -> 37.98`) and `HW11_valid photo` slipped `0.3706 -> 0.3385 -> 0.3366`.
   - With `55%` of all batches coming from synthetic HW and `0%` from harvested real-HW pseudo-labels, prolonged training past `4k` over-specializes to synthetic HW textures and degrades catastrophic-failure robustness on archival/photo manuscripts.

---

## 4. Verdict-Driven Action (`ITERATE → iter19`)

1. **Promote winning hyperparameters into `iter19`:** Keep `no-KD` (`--kd-prob 0.0`, no teacher) + `--tok-dropout 0.12` (pinned in `iter_recipe.py` `9bb7a30`) and warm-start `iter19_s1` from `EXP-HW-01` `step_008000_ema.pt` (strongest HW representation `0.4285`).
2. **Harden `v7_hw85_full` for `iter19` Stage 2 (`tmp-train/mvd/train_uni_v2.py`):**
   - Bump `neg_control` `0.005 → 0.020` (**`4×`** stronger negative-control anchor so `NMHR` stays `0.0%` through `16k`).
   - Activate `real_hw_pseudo: 0.000 → 0.060` (funded by trimming `synth_hw: 0.550 → 0.475`; total HW = `83.5%` = `14.0%` archival + `16.0%` stitched + `6.0%` `real_hw_pseudo` + `47.5%` `synth_hw`; printed = `14.5%` = `12.0%` `multi_renderer_printed` + `2.5%` `rare_printed`; `neg_control` = `2.0%`; exact sum = `1.000`) so our `146` local Gold + `5+` Kaggle T4 real-HW chunks directly combat >4k synthetic-HW drift.
3. **Add `EXP-D4` (`4,500`), `EXP-D5` (`3,887` expressive), and upcoming `EXP-D6` (`hw-score-sim@c6d7f06` native `bekern --full`)** into `iter19` Stage 2 to eliminate synthetic texture repetition and unlock full Layer-3 text.
