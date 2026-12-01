# OUTCOME — Iter 16b v0.9/v0.91 HW Expansion + Struct-Token Fix 24k (`iter16b_s2`)

- **Experiment ID:** `2026-12-01T00-20-iter16b-v091-structfix-24k`
- **Status:** `COMPLETED (24,000 / 24,000 STEPS; 24K HW GATE STOP)`
- **Completed UTC:** `2026-12-01T13:42:29Z`
- **Platform:** Colab A100/H100 (`iter16b_s2`, primary 24k run)
- **HF Artifact Paths:** `gregoreesmaa/sheet-music-converter-omr` — `checkpoints/iter16b_s2/milestones/step_{004000,008000,012000,016000,024000}_ema.pt`
- **Local Eval Artifacts:**
  - `D:\tmp\iter16b-milestones\milestones.json`
  - `D:\tmp\iter16b-milestones\evals\step_{004000,008000,012000,016000,024000}_suite31_hw.json`
  - `D:\tmp\iter16b-milestones\evals\step_{004000,008000,012000,016000,024000}_northstar_v02\report.json`
- **Verdict:** **`ITERATE → iter17a_s2`** — Isotropic `/16` `PatchMerger2x2` reached new printed records (`0.9537 / 0.9519`, `100%/100%` DecOK) and new NorthStar peaks (`38.09 / HWM 26.95` at 8k; `median_wFPP 48.5` & `S_expr 0.5909` at 24k), but **plateaued at `0.26–0.29` HW through 24k** (tripping the 24k `hw_clean >= 0.32` STOP gate at `0.2615`). Meanwhile, Wave-21 `EXP-ARCH-02` (`PatchMerger1x2`, `/8×/16` vertical resolution) shattered that ceiling at just step `7,253` (**`0.3406 / 0.2798`** HW, `100%` HW clean DecOK, `HWM CFR -10.7 pp`). Successor **`iter17a_s2`** is already live on Colab Slot 1/2 stacking `PatchMerger1x2` + `SysYHead` + `struct=3.0`.

---

## Measured Results

### 1. `suite31_hw` Progression (45 Pieces: 31 Printed + 14 Real Historical HW, Clean / Photo Strict Note F1)

| Model / Step | PR Clean | PR Photo | HW Clean | HW Photo | HW Clean TokLCS | All-45 Clean | All-45 Photo | All-45 DecOK (C/P) | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iter 14 `v2a` 16k (ref) | `0.9345` | `0.9291` | `0.2650` | `0.2450` | — | — | — | — | ref |
| Iter 15 `pro200m` 64k EMA | `0.9398` | `0.9369` | `0.2090` | `0.2240` | `0.2900` | `0.7125` | `0.7150` | — | ref |
| Iter 16a `s2` 8k EMA (warm-start) | `0.9349` | `0.9536` | `0.2410` | `0.2212` | `0.3260` | `0.7190` | `0.7257` | `0.9333 / 0.9556` | STOP @ 8k |
| **`iter16b_s2` `step_004000`** | `0.9329` | `0.9270` | `0.2765` | `0.2538` | — | `0.7287` | `0.7176` | `0.9556 / 0.9111` | `PASS` (pre-gate) |
| **`iter16b_s2` `step_008000`** | `0.9211` | `0.9183` | **`0.2918`** (`+0.0508`) | `0.2582` (`+0.0370`) | `0.3803` | `0.7253` | `0.7130` | `0.9556 / 0.9556` | **`PASS`** (8k gate) |
| **`iter16b_s2` `step_012000`** | `0.9497` | `0.9447` | `0.2839` | **`0.2729`** (`+0.0517`) | **`0.4166`** | **`0.7426`** (`+0.0236`) | **`0.7357`** (`+0.0100`) | `0.9778 / 0.9778` | **`PASS`** |
| **`iter16b_s2` `step_016000`** | `0.9434` | `0.9472` | `0.2756` | `0.2474` | `0.3980` | `0.7357` | `0.7295` | **`1.0000`** `/ 0.9556` | `WARN` (16k gate) |
| **`iter16b_s2` `step_024000` (final)** | **`0.9537`** (`+0.0188`) | **`0.9519`** (`-0.0017`) | `0.2615` (`+0.0205`) | `0.2435` (`+0.0223`) | `0.3731` | `0.7384` (`+0.0194`) | `0.7315` (`+0.0058`) | `0.9778 / 0.9778` (`100%/100%` PR) | **`STOP`** (`hw_clean < 0.32`) |
| *Wave-21 `EXP-ARCH-02` 7.25k (`PatchMerger1x2`)* | *`0.9269`* | *`0.9492`* | ***`0.3406`*** | ***`0.2798`*** | ***`0.4575`*** | ***`0.7445`*** | ***`0.7409`*** | *`100%` HW clean* | *`PROMOTE`* |

*(Deltas in parentheses are vs warm-start `iter16a_s2` 8k EMA. `step_002000` was skipped because `step_004000` was already ready. At `step_024000`, printed clean & photo both achieved `100.0%` DecOK (`31/31`, `0` truncated, `0` `no_eos`, `fixes_median=4.0`), while HW clean/photo each had `92.86%` DecOK (`13/14`).)*

### 2. `OMR-NorthStar v0.2` Progression (117 Pages, 100% Rust `assembly-serialize.exe`, `py_fallback=0`)

| Step | NS | TierW | CDR | ALS | RWP | HWM | S_note | S_struct | S_expr | S_play | med wFPP | mean NTSR | NMHR (NC) | Trunc / `rest_bar_excess` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Iter 14 `v2a` 16k (ref) | `35.75` | — | — | — | — | `24.46` | — | — | — | — | — | — | `0.0%` | — |
| Iter 16a `s2` 8k (warm-start) | `32.23` | `56.69` | `85.08` | `84.98` | `87.69` | `22.30` | `0.7849` | `0.8730` | `0.5891` | `0.7697` | `50.5` | `0.5579` | `0.0%` (`4/4`) | `1` / `516` |
| **`step_004000`** | `34.42` | `56.77` | `84.80` | `84.25` | `84.19` | `25.01` | `0.7823` | `0.8724` | `0.5788` | `0.7683` | `59.5` | `0.3749` | `0.0%` (`4/4` PASS) | `2` / `513` |
| **`step_008000`** | **`38.09`** | `21.05` | `84.14` | `85.83` | `83.85` | **`26.95`** | `0.7835` | `0.8705` | `0.5868` | `0.7677` | `51.0` | `0.6430` | `0.0%` (`4/4` PASS) | **`0`** / `502` |
| **`step_012000`** | `35.55` | **`57.82`** | **`87.48`** | **`87.59`** | `85.88` | `25.94` | **`0.8071`** | **`0.8847`** | `0.5898` | **`0.7719`** | `50.0` | **`0.6764`** | `0.0%` (`4/4` PASS) | **`0`** / `443` |
| **`step_016000`** | `35.84` | `32.62` | `85.21` | `82.15` | `86.27` | `25.13` | `0.7817` | `0.8749` | `0.5863` | `0.7487` | `64.0` | `0.5334` | `0.0%` (`4/4` PASS) | `1` / `414` |
| **`step_024000` (final)** | `36.05` | `44.98` | `86.68` | `86.78` | **`86.77`** | `24.30` | `0.7992` | `0.8804` | **`0.5909`** | `0.7696` | **`48.5`** | `0.6709` | `0.0%` (`4/4` PASS) | `1` / **`364`** |

*(Every milestone evaluated all `n_pages=117` (`rust=113`, `neg_gate=4` PASS, `py_fallback=0`, `errors=0`). Note monotonic reduction in `rest_bar_excess` from `516 -> 364` (`-29.5%`) validating the `76f5023` `bar-rest` structural-weight fix.)*

---

## Scrutiny & Anomaly Check

1. **Coverage & Harness Integrity (PASS):** All `45/45` `suite31_hw` pieces (90 clean+photo pages) and `117/117` NorthStar v0.2 pages scored cleanly at every milestone (`4k, 8k, 12k, 16k, 24k`) with `rust=113`, `neg_gate=4` PASS (`NMHR=0.0%`), `py_fallback=0`, and `errors=0`. Zero NaNs or silent fallbacks.
2. **Structural Ceiling Diagnosed (24k STOP Gate):** Despite holding `100%/100%` printed DecOK and hitting new printed records (`0.9537 / 0.9519`), `median_wFPP 48.5` (new low), and `S_expr 0.5909` (new record), **HW peaked early at 8k–12k** (`0.2918` HW clean / `NS 38.09 / HWM 26.95` at 8k; `0.2729` HW photo / `0.7426` All-45 at 12k) and gently drifted down to `0.2615 / 0.2435` (`HWM 24.30`) by 24k (`STOP: hw_clean 0.2615 < 0.32`). This confirms the bottleneck was **not training steps** — it was the isotropic `/16` `PatchMerger2x2` vertical resolution losing tight handwritten staff/ledger geometry. Wave-21 `EXP-ARCH-02` (`PatchMerger1x2`, `/8×/16`) proved this directly by jumping to **`0.3406 / 0.2798`** HW (`tok_lcs=0.4575`, `HWM CFR -10.7 pp`) in just `7.25k` steps.
3. **Domain Asymmetry (Printed vs HW under WSD Cooldown):** During the final 20% WSD cooldown (`16k -> 24k`), printed clean/photo rose `+1.03 / +0.47 pp` (`0.9434 -> 0.9537`, `0.9472 -> 0.9519`) while HW clean drifted `-1.41 pp` (`0.2756 -> 0.2615`), indicating that `v5_iter16b_24k` + isotropic `/16` features over-sharpened printed engraving once HW capacity saturated.
4. **Key Forensic Discoveries from Today's Audits:**
   - **3/14 D-B `suite31_hw` Eval Mismatches (Title Collisions):** Forensic audit confirmed `3/14` Staatsbibliothek zu Berlin (`D-B`) `suite31_hw` pairs (`morgengruss`, `herbstlied`, `im-herbste`) are title-collision eval mismatches (wrong digital reference vs manuscript page). On the `11` valid real-HW manuscripts (`HW11_valid`), `EXP-ARCH-02` is already at **`~0.41`** Strict Note F1.
   - **5/5 Valid String Quartet Autographs Omit Clefs/Keys on Systems 2–N:** Eyeball inspection of all `5/5` valid historical string quartet autographs revealed that composers systematically omit courtesy clefs and key signatures on systems `2..N` (writing them only on system 1). This realism gap is being added directly to `hw-score-sim` Round 12.

---

## Follow-Up Action / Successor Experiment

- **Verdict:** **`ITERATE → iter17a_s2`**
- **Successor Experiment (LIVE on Colab Slot 1/2):** [`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/PLAN.md`](../2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/PLAN.md) (`iter17a_s2`)
  - Warm-starts from promoted Wave-21 `EXP-ARCH-02` (`step 7,253` EMA, `PatchMerger1x2` `/8×/16`, `0.3406 / 0.2798` HW, [`OUTCOME.md`](../2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k/OUTCOME.md)).
  - Stacks `PatchMerger1x2` (`--aniso-patch-merger`) + `SysYHead` (`--use-sys-y-aux --sys-y-loss-weight 0.25`) + `--struct-token-loss-weight 3.0` + `--kd-hw-scale 0.0` for `16,000` steps with automatic VRAM-safe batch halving (`iter_recipe.py`).
  - Downstream data/eval hygiene queued in parallel: `hw-score-sim` Round 12 (systems `2..N` omitted clefs/keys for SQ autographs) and `suite31_hw` title-collision cleanup (`HW11_valid` tracking).
