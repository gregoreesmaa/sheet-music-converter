# Experiment Outcome: `iter33` — `UniOMR-144M` 6k SFT + Infinite Async JIT Render + Hardcoded Post-SFT RLVR (Local RTX 4080 SUPER)

- **Experiment ID:** `2026-12-15T15-00-iter33-uniomr-144m-6k-jitrender-rlvr-4080s`
- **Date:** `2026-12-15`
- **Platform / GPU:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` Dec Colab CU)** — Dec 2026 Colab budget preserved at `301.79 CU`
- **Warm-Start Source:** `D:\tmp\uniomr-144m-iter32\rlvr_v2\uni_omr_v2_ema_latest.pt` (`iter32_rlvr_120_ema`, `NS = 58.16`)
- **Evaluation Artifact:** `experiments/2026-12-15T15-00-iter33-uniomr-144m-6k-jitrender-rlvr-4080s/northstar_iter33_rlvr_120_ema.json` (`system_name: iter33_rlvr_120_ema_thr003`, `261p` `OMR-NorthStar v0.3` dev-v1)
- **Verdict:** **`DISCARD FOR PROMOTION / MANDATORY ITERATE -> iter34 (32k WSD, 4k milestones, VARIANCE.md v6.4)`**

---

## 1. Step 1 `OMR-NorthStar v0.3` (`261p`, `24/24` NC) Apples-to-Apples Ledger

| Checkpoint | `NS` (95% CI) | `M_geom` | `Tier-W` | `Worst Q` | `CFR_max` | `CDR` (`Q / CFR`) | `ALS` (`Q / CFR`) | `RWP` (`Q / CFR`) | `HWM` (`Q / CFR`) | `Δ_photo` | `Δ_engraver` | `S_note / S_struct / S_expr [music, text] / S_play` | `wFPP` / `NTSR` / `NUPR` | `NC` (`NMHR`) |
|---|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---|---|---|
| **`iter29_v2`** (`198M` ATH) | **`62.46`** `[55.84, 67.39]` | **`73.23`** | `66.34` | **`51.60`** `[HWM]` | **`15.79%`** | `78.75 / 15.79%` | `89.17 /` **`0.00%`** | `79.35 /` **`10.13%`** | **`51.60 / 10.00%`** | `+0.60` | `+26.18` | `0.8498 / 0.8968 / 0.6177 [0.8024, 0.3445] / 0.7666` | `18.50 / 0.717 / 8.0%` | `24/24 PASS (0.0%)` |
| **`iter32_rlvr120`** (`144M` Base) | `58.16` | `72.49` | `66.26` | `48.40` `[HWM]` | `25.00%` | **`79.23`** `/ 16.84%` | **`90.38`** `/ 2.33%` | **`79.66`** `/ 15.19%` | `48.40 / 25.00%` | **`+0.42`** | **`+21.01`** | `—` | `— / 0.756 / 7.6%` | `24/24 PASS (0.0%)` |
| **`iter33_rlvr_120_ema`** (`144M`) | `55.27` `[42.54, 65.99]` | `71.40` | **`66.83`** | `45.89` `[HWM]` | `30.00%` | `79.18 / 16.84%` | `90.14 / 2.33%` | `79.36 / 12.66%` | `45.89 / 30.00%` | `+0.18` | `+35.49` | **`0.8615`** `/` **`0.9048`** `/` **`0.6200`** `[0.8028, 0.3573] /` **`0.7720`** | `19.00 / 0.729 / 9.3%` | **`24/24 PASS (0.0%)`** |
| **Δ (`iter33` vs `iter32_rlvr120`)** | `-2.89` | `-1.09` | **`+0.57`** | `-2.51` | `+5.00 pp` | `-0.05 / 0.00 pp` | `-0.24 / 0.00 pp` | `-0.30 /` **`-2.53 pp`** | `-2.51 / +5.00 pp` | `-0.24` | `+14.48` | `—` | `— / -0.027 / +1.7 pp` | `PASS` |
| **Δ (`iter33` vs `iter29_v2`)** | `-7.19` | `-1.83` | **`+0.49`** | `-5.71` | `+14.21 pp` | **`+0.43`** `/ +1.05 pp` | **`+0.97`** `/ +2.33 pp` | **`+0.01`** `/ +2.53 pp` | `-5.71 / +20.00 pp` | `-0.42` | `+9.31` | **`+0.0117 / +0.0080 / +0.0023 [+0.0004, +0.0128] / +0.0054`** | `+0.50 / +0.012 / +1.3 pp` | `PASS` |

### Scrutiny & Anomaly Check
1. **Coverage & Negative Controls (PASS):** `261/261` pages scored cleanly; `24/24` NC PASS (`0` FP, `0.0%` NMHR); `RWP CFR` improved `-2.53 pp` (`15.19% -> 12.66%`); `Tier-W` climbed `+0.57` (`66.26 -> 66.83`); macro axes `S_note=0.8615`, `S_struct=0.9048`, `S_expr=0.6200` (`music 0.8028, text 0.3573`), `S_play=0.7720` all beat `iter29_v2`.
2. **Primary Regression Mechanisms (`NS 58.16 -> 55.27`, `-2.89`; `HWM 48.40/25% -> 45.89/30%`; `Δ_engraver +21.01 -> +35.49`):**
   - Warm-starting SFT directly from an already-RLVR'd checkpoint (`iter32_rlvr_120_ema`) + high `--online-jit-render-prob 0.35` (Verovio-skewed synthetic share) inflated `Δ_engraver` (`+14.48`) and destabilized `HWM` (`-2.51 Q`, `+5.00 pp CFR`, `delta_hwm_photo = -6.17`).
   - Concrete, non-model bugs accounted for `12+` catastrophic failures (`5` from `mscz-rs` multirest trailing-rest swallowing, `7` from within-system tail-bar loops, plus `--eos-retry` / early `<eos>` failures on `lindaraja` & `percussion-03` and landscape short-edge downsampling on `mozart-k421/k387/k464`).
   - Error taxonomy (`layer3_error_taxonomy`): `engraving_expressive 49.07%`, `pitch_accidental 17.92%`, `layout_segmentation 10.70%`, `rhythm_meter 7.88%`, `global_context_drift 7.68%`, `hallucination_truncation 6.38%`, `polyphony_routing 0.37%`, `annotation_contamination 0.00%`.

---

## 2. 6-Scout `learn-from-northstar` Root-Cause Table & Explicit Dispositions

| Bucket | Finding / Root Cause | Impact / Evidence | Disposition | Concrete Action / Target |
| :--- | :--- | :--- | :---: | :--- |
| **Bucket B (Export / `mscz-rs`)** | `mscz-rs/src/decode.rs:2325` dead-code `<schema:full>` multirest trailing-rest swallower | `5` catastrophic failures (`CF`s) where trailing rests after `<multirest>` were swallowed | **`ACT-NOW`** | Remove/fix dead-code swallower in `mscz-rs/src/decode.rs:2325`, unit-test, rebuild `assembly-serialize` + WASM. |
| **Bucket C (Inference / Decode)** | Within-system tail-bar repetition loops | `7` `CF`s and `+12.6` of `Δ_engraver` inflation (`+35.49`) | **`ACT-NOW`** | Add within-system tail-bar loop trimmer in inference post-decode/guard path + CPU unit tests. |
| **Bucket C (Inference / Decode)** | `--eos-retry` bug + premature `<eos>` termination | Catastrophic truncations on `debussy-lindaraja` & `percussion-03` | **`ACT-NOW`** | Fix `--eos-retry` wiring + add early `<eos>` suppression guard + CPU unit tests. |
| **Bucket C (Inference / Preproc)** | Landscape short-edge downsampling below readable staff-space floor | Severe pitch/layout loss on landscape HW quartets (`mozart-k421`, `mozart-k387`, `mozart-k464`) | **`ACT-NOW`** | Enforce landscape short-edge `>= 1152` floor during inference preprocessing + unit tests. |
| **Bucket A (Model / Recipe — `iter34`)** | Warm-starting SFT from RLVR weights + over-high `0.35` Verovio-heavy JIT render prob + short `6k` schedule | `HWM 48.40 -> 45.89` (`30% CFR`), `Δ_engraver +21.01 -> +35.49` | **`ACT-NOW`** | Launch **`iter34`**: warm-start from clean pre-RLVR **`iter32_10k_ema`**, gentler LR (`2e-4`/`1e-4`, `warmup=1000`), cap `--online-jit-render-prob 0.20` (4-engine `48/26/26` + `hw-score-sim` + `iter33_northstar_deficits.json`), `32k` WSD with `4k` milestones, full **`VARIANCE.md v6.4`** (`master @ 701f3eb`, `doc-photo-degrade @ bc817a2`, `hw-score-sim @ a1f62f9`), and calibrated halved `G11`. |
| **Bucket D (`omr-northstar v0.4`)** | Benchmark asset & scorer defects (`aloha-oe` MS4/LP mismatch, `fiddle-strathspey` sticky note & `1/32` `S_play`, `manifest.json` HWM `sp=11.0`) | Causes artificial `CF`/score noise on fixed pages; cannot change v0.3 frozen dev-v1 mid-comparison | **`DEFER-BLOCKED`** | Logged in `todo.md` for `omr-northstar v0.4` release (keep v0.3 frozen for apples-to-apples continuity). |
| **Bucket A (`vocab-v2`)** | Missing `bekern` tokens for sustain pedal (`ped`/`*ped`) and `detached-legato` | Expressive recall ceiling on piano/romantic repertoire | **`DEFER-BLOCKED`** | Logged in `todo.md` for next schema/vocab bump (`vocab-v2`), avoiding mid-cycle token-ID churn during `iter34`. |
| **Bucket B (`mscz-rs`)** | Variable-staff French-score spine binding | Affects variable-staff orchestral/French scores (`beethoven-op135`/cutaway edge cases) | **`DEFER-BLOCKED`** | Logged in `todo.md` as scoped `mscz-rs` compiler enhancement after `decode.rs:2325` fix. |
| **Bucket C (Inference)** | `gated_no_dewarp_retry` heuristic | `0/7` adoption across all `261` NorthStar pages (`0.00` score impact, low ROI) | **`DROP`** | Rejected; do not invest further tuning or carry dead retry complexity. |

---

## 3. Verdict & Next Experiment

- **Verdict:** **`DISCARD FOR PROMOTION / MANDATORY ITERATE -> iter34`** (`iter29_v2` at `NS = 62.46` remains the active overall headline champion; `iter32_10k_ema` is the clean pre-RLVR `144M` warm-start parent for `iter34`).
- **Pre-`iter34` Readiness:**
  - `VARIANCE.md v6.4` implementation verified & pushed across all three repos (`sheet-music-converter master @ 701f3eb`, `doc-photo-degrade @ bc817a2`, `hw-score-sim @ a1f62f9`).
  - Bucket B (`mscz-rs/src/decode.rs:2325`) & Bucket C (tail-bar loop trimmer, `--eos-retry` + `<eos>` suppression, landscape `>= 1152` floor) fixes are queued in parallel (`ACT-NOW`) before/alongside `iter34` (`32k` WSD, `4k` milestones, `0.00` Dec Colab CU on Local RTX 4080 SUPER).
