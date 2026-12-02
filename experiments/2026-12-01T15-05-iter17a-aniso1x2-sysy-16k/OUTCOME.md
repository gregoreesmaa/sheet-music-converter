# OUTCOME — Iter 17a Anisotropic `PatchMerger1x2` + `SysYHead` + `struct=3.0` 16k (`iter17a_s2`)

- **Experiment ID:** `2026-12-01T15-05-iter17a-aniso1x2-sysy-16k`
- **Status:** `STOPPED EARLY (~8,500 / 16,000 STEPS; 8K HW GATE STOP -> SAVED ~7.5K STEPS COLAB CU)`
- **Completed UTC:** `2026-12-02T03:30:00Z`
- **Platform:** Colab Slot 1 (`A100` 40 GB, `iter17a-s2-slot1`)
- **HF Artifact Paths:** `gregoreesmaa/sheet-music-converter-omr` — `checkpoints/iter17a_s2/milestones/step_{002000,004000,008000}_ema.pt`
- **Local Eval Artifacts:**
  - `D:\tmp\iter17a-milestones\milestones.json`
  - `D:\tmp\iter17a-milestones\evals\step_{002000,004000,008000}_suite31_hw.json`
  - `D:\tmp\iter17a-milestones\evals\step_004000_suite31_hw_p0fixes.json`
  - `D:\tmp\iter17a-milestones\evals\step_{002000,004000,008000}_northstar_v02\report.json`
  - `D:\tmp\iter17a-milestones\evals\step_004000_northstar_v02_p0fixes\report.json`
- **Verdict:** **`ITERATE → iter18_s2`** — Stacking `PatchMerger1x2` (`/8×/16`) + `SysYHead` (`0.25`) + `struct=3.0` on top of `EXP-ARCH-02` delivered immediate all-time records at `2k` (`NS=38.56`) and `4k` (`4k + P0`: **`NS=38.47`**, **`HWM=28.95`**, **`HW=0.3301 / 0.2862`**, **`All-45=0.7572 / 0.7407`**, `100% / 100%` DecOK; `4k` raw became the warm-start for `iter18_s2`). However, by `8k`, printed scores climbed to new records (`PR 0.9573 / 0.9552`, `CDR 89.46`, `RWP 88.99`) while **handwritten regressed sharply** (`HW 0.2904 / 0.2640`, `HWM 26.93`, `NS 37.81`, HW photo DecOK `85.71%`), tripping the `8k` `hw_clean >= 0.38` STOP gate. Stopped early at `~8.5k` steps to save `~7.5k` steps of Colab CU; successor **`iter18_s2`** (`v6_hw85` `85%` HW + `EXP-D2/D3` `66,940` rows + `4,096` Pure-HW style pool + `max_mem_tokens=6144`) already broke `NS=42.00` at step `2,000`.

---

## Measured Results

### 1. `suite31_hw` Progression (45 Pieces: 31 Printed + 14 Real Historical HW, Clean / Photo Strict Note F1)

| Model / Step | PR Clean | PR Photo | HW Clean | HW Photo | HW Clean TokLCS | All-45 Clean | All-45 Photo | All-45 DecOK (C/P) | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EXP-ARCH-02` 7.25k EMA (warm-start) | `0.9269` | `0.9492` | `0.3406` | `0.2798` | `0.4575` | `0.7445` | `0.7409` | `100%` HW clean | ref |
| **`iter17a_s2` `step_002000`** | `0.9557` | `0.9547` | `0.2959` | `0.2664` | — | `0.7504` | `0.7406` | `1.0000 / 0.9778` | pre-gate |
| **`iter17a_s2` `step_004000` (raw)** | `0.9512` | `0.9494` | `0.3166` | `0.2712` | — | `0.7538` | `0.7384` | `0.9778 / 0.9778` | `PASS` (warm-start for `iter18_s2`) |
| **`iter17a_s2` `step_004000` (+P0 fixes)** | `0.9501` | `0.9459` | **`0.3301`** | **`0.2862`** | **`0.4451`** | **`0.7572`** | **`0.7407`** | **`1.0000 / 1.0000`** | **Peak** |
| **`iter17a_s2` `step_008000`** | **`0.9573`** | **`0.9552`** | `0.2904` | `0.2640` | `0.3710` | `0.7498` | `0.7402` | `1.0000 / 0.9556` (`85.7%` HW P) | **`STOP`** (`hw_clean < 0.38`) |

### 2. `OMR-NorthStar v0.2` Progression (117 Pages, 100% Rust `assembly-serialize.exe`, `py_fallback=0`)

| Step | NS | TierW | CDR | ALS | RWP | HWM | S_note | S_struct | S_expr | S_play | med wFPP | mean NTSR | NMHR (NC) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `iter16b_s2` 8k (prev NS peak) | `38.09` | `21.05` | `84.14` | `85.83` | `83.85` | `26.95` | `0.7835` | `0.8705` | `0.5868` | `0.7677` | `51.0` | `0.6430` | `0.0%` (`4/4`) |
| **`step_002000`** | **`38.56`** | `60.35` | `87.65` | `85.02` | `87.42` | `26.66` | `0.8028` | `0.8794` | `0.5854` | `0.7664` | `56.0` | `0.6672` | `0.0%` (`4/4` PASS) |
| **`step_004000` (raw)** | `35.40` | **`61.17`** | `86.83` | **`87.45`** | `86.67` | `28.73` | `0.8103` | `0.8878` | **`0.5960`** | **`0.7847`** | `50.5` | `0.6707` | `0.0%` (`4/4` PASS) |
| **`step_004000` (+P0 fixes)** | `38.47` | `60.94` | `88.06` | `86.31` | `88.01` | **`28.95`** | `0.8165` | **`0.8924`** | `0.5910` | `0.7802` | `51.0` | **`0.6876`** | `0.0%` (`4/4` PASS) |
| **`step_008000`** | `37.81` | `59.69` | **`89.46`** | `87.03` | **`88.99`** | `26.93` | **`0.8217`** | `0.8888` | `0.5920` | `0.7820` | **`50.0`** | `0.6869` | `0.0%` (`4/4` PASS) |

---

## Scrutiny & Root-Cause Diagnosis

1. **Printed-Overfitting / HW-Forgetting After Step `4,000`:** Between `4k` and `8k`, printed quality jumped to all-time highs (`PR 0.9573 / 0.9552`, `CDR 89.46`, `RWP 88.99`, `S_note 0.8217`, `med wFPP 50.0`), while handwritten quality dropped `-3.97 pp` clean / `-2.22 pp` photo (`0.3301 -> 0.2904`, `0.2862 -> 0.2640`) and `HWM` fell `-2.02` (`28.95 -> 26.93`).
2. **Two Structural Causes Confirmed:**
   - **`v5_iter16b_24k` Mix (`65% HW / 34.5% PR`) + `kd-prob 0.5`:** With `34.5%` printed sampling plus `50%` printed KD pressure from the Iter 14 teacher, the model over-optimized printed engraving beyond `4k` at the direct expense of handwritten generalization.
   - **`--max-mem-tokens 3072` Visual Token Cap:** Under `/8×/16` `PatchMerger1x2`, dense 1536px handwritten pages exceeded `3,072` visual tokens and were silently downsampled during training, starving the decoder of fine vertical staff/ledger detail. Raising `--max-mem-tokens` to `6144` in `iter18_s2` unlocked an immediate jump to **`NS=42.00`** by step `2,000`.
3. **Compute Hygiene (Early Stop):** Halting `iter17a_s2` at `~8.5k` steps saved `~7.5k` steps of Colab A100 CU and freed Colab Slot 1 for `EXP-HW-01` (`exp_hw01_nokd_wsd8k`).

---

## Follow-Up Action / Successor Experiments

- **Verdict:** **`ITERATE → iter18_s2`** (and Slot 1 follow-up **`EXP-HW-01`**)
- **Primary Successor (ACTIVE on Colab Slot 2):** [`experiments/2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k/PLAN.md`](../2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k/PLAN.md) (`iter18_s2`, warm-started from `iter17a_s2` `4k` EMA; upgrades to `v6_hw85` `85%` HW, `EXP-D2/D3` `66,940` rows, `4,096`-page Pure-HW style pool, and `--max-mem-tokens 6144` — already hit **`NS=42.00`** at step `2,000`).
- **Colab Slot 1 Follow-Up (STAGED):** [`experiments/2026-12-02T05-35-exp-hw01-nokd-wsd8k/PLAN.md`](../2026-12-02T05-35-exp-hw01-nokd-wsd8k/PLAN.md) (`exp_hw01_nokd_wsd8k`, warm-started from `iter18_s2` `step_002000_ema.pt` testing `0% KD` + fast `8k` WSD cooldown `6k -> 8k` + `--tok-dropout 0.12`).
