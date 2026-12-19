# Experiment Outcome: `iter38` — `UniOMR-144M` 32k SFT + RLVR176 + ProseV5 (Local RTX 4080 SUPER)

- **Experiment ID:** `2026-12-17T22-25-iter38-clean-guarded-s2`
- **Date:** `2026-12-19`
- **Platform / GPU:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, NCHW, `--no-cudnn`, `$0.00 / 0.00` Dec Colab CU)**
- **Warm-Start Source:** `D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt` (`v3_rebalanced_140m`, clean pre-RLVR)
- **Evaluated Checkpoints:**
  - `iter38 @ 4k EMA` (`uni_omr_v2_ema_step004000.pt`)
  - `iter38 @ 16k EMA` (`uni_omr_v2_ema_step016000.pt`)
  - `iter38 @ 32k + RLVR176 + ProseV5` (`uni_omr_v2_ema_step032000.pt` + 176-step post-SFT RLVR + detached `ProseLayoutHead` v5 refresh)
- **Benchmark:** `OMR-NorthStar v0.3.1` (`256p`, `24/24` NC, `--no-strict-validate` on `dev-v1`, `ocrv6`)
- **Verdict:** **`PROMOTE_CHAMPION_AND_ITERATE_TO_ITER39`** — **NEW ALL-TIME HIGH `NS = 67.76` (`Tier-W = 68.90`, `HWM = 54.37 / 5.0% CFR`, `RWP = 84.67 / 6.49% CFR`, `S_play = 0.8129`, `<=18c = 94.56 / 0.0% CFR`, `NC = 24/24 PASS`)!**
- **Critical `iter39` Warm-Start Rule:** **Warm-start `iter39` from clean pre-RLVR `D:\tmp\uniomr-144m-iter38\uni_omr_v2_ema_step032000.pt`** (NOT the post-RLVR checkpoint — per the `iter33` lesson that warm-starting SFT from RLVR-shifted weights causes early LR-shock / policy collapse).

---

## 1. `OMR-NorthStar v0.3.1` (`256p`, `24/24` NC, `ocrv6`) Apples-to-Apples Ledger

| Checkpoint | `NS` (95% CI) | `Tier-W` | `M_geom` | `CFR_max` | `CDR` (`Q / CFR`) | `ALS` (`Q / CFR`) | `RWP` (`Q / CFR`) | `HWM` (`Q / CFR`) | `S_note / S_struct / S_expr / S_play` | `Δ_photo` / `Δ_eng` / `Δ_hwm_ph` | `med_wFPP` | `NC` (`NMHR`) |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---:|---|
| **`iter35 @ 16k`** (`ocrv6`) | `64.03` | `68.54` | `73.86` | `10.53%` | `82.79 / 10.53%` | `90.25 /` **`0.00%`** | `81.66 /` **`6.33%`** | `48.77 / 10.00%` | `0.8794 / 0.9035 / 0.6342 / 0.7830` | `-1.13` / `+24.36` / `—` | `21.50` | `24/24 PASS (0.0%)` |
| **`iter38 @ 4k EMA`** (`ocrv6`) | `58.76` `[46.62, 65.22]` | `56.54` | `73.12` | `25.00%` | `80.49 / 20.00%` | `89.25 / 4.65%` | `80.76 / 17.72%` | `49.26 / 25.00%` | `0.8714 / 0.9121 / 0.6203 / 0.7748` | `+0.28` / `+24.27` / `-4.84` | `35.50` | `24/24 PASS (0.0%)` |
| **`iter38 @ 16k EMA`** (`ocrv6`) | `67.39` `[58.97, 72.14]` | `68.41` | **`76.93`** | `10.00%` | **`85.42 / 9.78%`** | **`91.70 / 0.00%`** | `84.41 / 9.09%` | `52.96 / 10.00%` | **`0.9112`** `/ 0.9289 /` **`0.6376`** `/ 0.7941` | `-1.01` / **`+11.10`** / `-7.68` | **`10.00`** | `24/24 PASS (0.0%)` |
| **`iter38 @ 32k + RLVR176 + ProseV5`** (**NEW ATH**) | **`67.76`** `[62.41, 71.53]` | **`68.90`** | `76.87` | **`9.78%`** | `83.30 /` **`9.78%`** | `91.08 / 2.33%` | **`84.67 / 6.49%`** | **`54.37 / 5.00%`** | `0.8993 /` **`0.9298`** `/ 0.6283 /` **`0.8129`** | **`+1.37`** `/ +15.89 /` **`-2.53`** | `11.50` | **`24/24 PASS (0.0%)`** |
| **Δ (`32k+RLVR176` vs `16k`)** | **`+0.37`** | **`+0.50`** | `-0.05` | **`-0.22 pp`** | `-2.12 / 0.00 pp` | `-0.62 / +2.33 pp` | **`+0.26 / -2.60 pp`** | **`+1.41 / -5.00 pp`** | `-0.0119 / +0.0009 / -0.0093 /` **`+1.88 pp`** | **`+2.38`** `/ +4.79 /` **`+5.15`** | `+1.50` | `PASS` |
| **Δ (`32k+RLVR176` vs `iter35 @ 16k`)** | **`+3.73`** | **`+0.36`** | **`+3.01`** | **`-0.75 pp`** | **`+0.51 / -0.75 pp`** | **`+0.83`** `/ +2.33 pp` | **`+3.01`** `/ +0.16 pp` | **`+5.60 / -5.00 pp`** | **`+0.0199 / +0.0263`** `/ -0.0059 /` **`+2.99 pp`** | **`+2.50`** `/` **`-8.47`** `/ —` | **`-10.00`** | `PASS` |

### Key Measured Breakdowns (`iter38 @ 32k + RLVR176 + ProseV5`, [`northstar_iter38_32k_rlvr176_prose_v5_ocrv6.json`](northstar_iter38_32k_rlvr176_prose_v5_ocrv6.json))
- **Era Breakdown:** **`<=18c = 94.56 (0.00% CFR, NEW ATH!)`** (vs `93.78 / 5.88%` at `16k`), `19c = 84.47 (13.33% CFR)`, `20c_21c = 71.71 (15.00% CFR`, `-5.00 pp` CFR vs `20.00%` at `16k`).
- **Capture-Artifact Robustness:** `xerox = 95.45 (0% CFR)`, `edge_occluder = 88.17 (0% CFR)`, `jpeg_low_q = 86.92 (4.35% CFR)`, `low_dpi = 84.80 (+3.53 vs 16k, 4.55% CFR)`, `blur = 82.95 (+1.26)`, `glare = 83.42 (+1.03, CFR 15.0% -> 7.5%)`, `shadows = 84.33 (+1.75, CFR 13.6% -> 6.8%)`.
- **Expressive & Structural Sub-Axes:** `S_expr_music = 0.8283` (NEW ATH), `S_expr_text = 0.3650`, `S_expr_text_nonempty = 0.0735`, `S_struct = 0.9298` (NEW ATH), **`S_play = 0.8129`** (`+1.88 pp` NEW ATH).
- **CFR by Reason:** `unparseable = 0.00%`, `empty_output = 0.00%`, `hallucination_loop = 0.86%` (`2` pages), `structural_collapse = 5.60%` (`-2.16 pp` vs `16k` `7.76%`), `dropped_system = 3.88%` (`+2.59 pp` vs `16k` `1.29%`).
- **Human Utility:** `median_wFPP = 11.50`, `p90_wFPP = 546.0`, `mean_NTSR = 0.8085`, `NUPR = 4.31%`.

---

## 2. Scrutiny & Anomaly Check

1. **Coverage & Negative Controls (PASS):** `256/256` pages scored cleanly, **`24/24` NC PASS (`0.0%` NMHR, `0` FP)**, zero unparseable/empty outputs, tightening `NS` 95% CI (`[62.41, 71.53]` vs `[58.97, 72.14]` at `16k`).
2. **HWM & Photo Breakthrough:** `HWM` jumped **`+1.41 Q`** (`52.96 -> 54.37`, **NEW ATH**) and halved `HWM CFR` (`10.00% -> 5.00%`, only **1/20** catastrophic failure!). `RWP` hit **`84.67 / 6.49% CFR`** (NEW ATH) with **`Δ_photo = +1.37`** (photo actually outscoring clean!) and `Δ_hwm_photo` tightening from `-7.68` to **`-2.53`**.
3. **Why `CDR` dipped `-2.12` (`85.42 -> 83.30`) & `dropped_system` rose (`1.29% -> 3.88%`):**
   - 8-scout forensic audit isolated a sharp split: post-SFT RLVR (`+176` steps) dramatically improved `HWM`, `RWP`, `S_play` (`+1.88 pp`), and `structural_collapse` (`-2.16 pp`), while a small set of `CDR`/`ALS` clean pages suffered early `<eos>` / dropped final systems (`dropped_system 1.29% -> 3.88%`) and `max_in_sys_measure_repeat` / `eos_retry` band-aid interactions.
   - Closed-loop deficit JSON regenerated cleanly from `iter38 @ 32k + RLVR176 + ProseV5` at `D:\tmp\iter38_northstar_deficits.json` (replacing stale `iter35_16k_northstar_deficits.json` in `recipe_iter39`).
4. **HWM Eyeballer Discovery (`hwm-clean-hw-schubert-d810`, `Q = 45.73`):**
   - Eyeballer B & Scouts 3/6 proved Schubert D.810 achieved ~78–86% raw pitch accuracy and `120/120` measures, losing `s_note` primarily because Schubert writes `"3"` only on bars 1–3 and omits the `"3"` numeral on subsequent 3-eighth triplet groups (*simile*). Cured upstream in `hw-score-sim@6e23346` (`simile_unmarked_tuplet_prob`).

---

## 3. 8-Scout `learn-from-northstar` Bucket A/B/C/D Table & Zero-Drop Dispositions

| Bucket | Finding / Root Cause (8 Forensic Scouts + Eyeballers) | Disposition | Action / Owner / Evidence |
|---|---|---|---|
| **Bucket A (Model / Data / Training)** | `recipe_iter39` pointed `--online-jit-deficit-json` at stale `iter35_16k_northstar_deficits.json` | **`ACT-NOW`** | Updated `recipe_iter39()` in `tmp-train/mvd/iter_recipe.py` to `D:\tmp\iter38_northstar_deficits.json` (`test_iter_recipe.py` `3/3` PASS). |
| **Bucket A (Model / Data / Training)** | *Simile* unmarked tuplets in 19c/20c manuscripts (`hwm-clean-hw-schubert-d810` `Q=45.73` omits `"3"` after bars 1–3) | **`ACT-NOW`** | Landed `simile_unmarked_tuplet_prob` in `hw-score-sim@6e23346` (`styles.py` / `renderer.py`, `8/8` Wave C pytest PASS): draws `"3"`/`"6"` on first 1–2 tuplets, omits numeral & bracket on subsequent same-ratio beamed tuplets while keeping exact `3:2` GT. |
| **Bucket A (Model / Data / Training)** | `iter39` warm-start source must avoid RLVR policy shock (`iter33` lesson) | **`ACT-NOW`** | Locked warm-start rule: warm-start `iter39` from clean pre-RLVR **`D:\tmp\uniomr-144m-iter38\uni_omr_v2_ema_step032000.pt`** (not post-RLVR176). |
| **Bucket A (Model / Data / Training)** | `lindaraja` `%` measure-repeat 2-piano, `beethoven-op135` sparse empty-staff HW, 1-line snare `F4/D4`, faint landscape `sys_count_head` calibration (`mozart-k387`), `20–52`-staff Wave 1–2 + `VerticalSpatialLayoutHead` | **`ACT-NOW` (`iter39`)** | Already queued in `recipe_iter39()` (`52`-part `hw_sim` Wave A+B+C + `simile_unmarked_tuplet_prob`, `symbol-soup 0.04`, `ce-inv-freq-gamma 0.25`, `gear2-cotrain-prob 0.25`, `VerticalSpatialLayoutHead`, `iter38_northstar_deficits.json`). |
| **Bucket A (Sim2Real)** | Stage 3 GPU `EpeInkRefiner` (`8.12M`) Sim2Real training on `D:\tmp\invbin_pairs_1k\manifest.jsonl` | **`DEFER-BLOCKED`** | Queued right after `iter38` forensic commit & before/alongside `iter39` HW wave. |
| **Bucket B (Compiler / Export)** | `mscz-rs` variable-staff French-score spine binding & `vocab-v2` expressive additions (`ped`/`*ped`, `detached-legato`) | **`DEFER-BLOCKED`** | Deferred to next schema/compiler milestone (zero regression in `iter38`). |
| **Bucket C (Inference / Decode / OCR Bridge)** | **5 Band-Aid Sunsets (`SUNSET-ON-ITER38`):** `max_in_sys_measure_repeat` + 4 `eos_retry` helpers in `decode_flags.py` / `eval_uni_northstar_infer.py` + `bar_kv_rewind.py` / `ocr_bridge.py` forensic fixes | **`ACT-NOW`** | Dispatched in parallel to sibling subagents owning `bar_kv_rewind.py`, `decode_flags.py`, `ocr_bridge.py`, and `eval_uni_northstar_infer.py` (CPU unit-tested before commit). |
| **Bucket D (Harness / Benchmark)** | Frozen `omr-northstar v0.3.1` asset/scorer items (`aloha-oe` MS4/LP mismatch, `fiddle-strathspey` sticky note & `1/32` `S_play`, HWM `sp=11.0` metadata) | **`DEFER-BLOCKED`** | Deferred until `omr-northstar v0.4` cut to preserve strict apples-to-apples continuity on `v0.3.1`. |
| **Rejected / Low-ROI** | Warm-starting `iter39` from post-RLVR176 checkpoint; adding deterministic OMR/OCR route-back wordlists; reviving deprecated `suite31_hw` | **`DROP`** | Evidence-backed rejections: RLVR warm-start caused `iter33` LR-shock; route-back wordlists violate one-way OMR→OCR boundary; `suite31_hw` deprecated 2026-12-13. |

---

## 4. Next Steps & Promotion

1. **Champion Promotion:** `iter38 @ 32k + RLVR176 + ProseV5` (`NS = 67.76`, `HWM = 54.37 / 5.0% CFR`, `S_play = 0.8129`, `NC = 24/24 PASS`) supersedes `iter38 @ 16k` (`67.39`) as the new undisputed **`OMR-NorthStar v0.3.1` ALL-TIME HIGH CHAMPION**.
2. **Immediate `iter39` Launch Prep:** Commit all Bucket A/C fixes (including `iter_recipe.py` `iter38_northstar_deficits.json` + 5 Band-Aid sunsets + `bar_kv_rewind.py` / `ocr_bridge.py` fixes), pass the mandatory 20-step perf gate, and warm-start **`iter39`** from clean pre-RLVR **`D:\tmp\uniomr-144m-iter38\uni_omr_v2_ema_step032000.pt`** on Local RTX 4080 SUPER (`0.00` Dec Colab CU).
