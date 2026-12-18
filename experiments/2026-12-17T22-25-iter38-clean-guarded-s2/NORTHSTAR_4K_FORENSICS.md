# OMR-NorthStar v0.3 Forensics — `iter38 @ 4k EMA` (`ocrv6`) & `8k EMA` Checkpoint Status

- **Experiment:** `experiments/2026-12-17T22-25-iter38-clean-guarded-s2` (`D:\tmp\uniomr-144m-iter38\`)
- **Evaluated Checkpoint:** `uni_omr_v2_ema_step004000.pt` (`system_name: uniomr-144m-iter38-4k-ema-ocrv6-l4`, report: [`northstar_iter38_4k_ema_ocrv6.json`](northstar_iter38_4k_ema_ocrv6.json))
- **Benchmark:** `OMR-NorthStar v0.3` (`261p` = `237` scored + `24` Negative Control, `split: dev-v1`, `--no-strict-validate`, `ocrv6` pipeline)
- **Live Training Milestone (Local RTX 4080 SUPER, `$0 / 0.00` Dec CU):** `uni_omr_v2_ema_step008000.pt` verified on disk (`586.5 MB`), Colab balance `286.91 CU` (`0` active sessions).
- **Verdict:** **ROOT-CAUSE INFERENCE REGRESSION (`bar_kv_rewind.py:929` `_in_part_name_span` deadlock) — `ACT-NOW` inference/compiler fixes while `iter38` training continues toward `12k/16k+`; Bucket A data/model upgrades queued as `DEFER-BLOCKED -> iter39`.**

---

## 1. Apples-to-Apples `OMR-NorthStar v0.3` (`ocrv6`) Ledger (`iter38 @ 4k EMA` vs `iter35 @ 16k` & `iter37 @ 2k/4k`)

| Metric / Slice | `iter35 @ 16k EMA` (`ocrv6_cpu`) | `iter37 @ 2k EMA` (`ocrv6`) | `iter37 @ 4k EMA` (`ocrv6`) | `iter38 @ 4k EMA` (`ocrv6`) | Δ (`iter38 4k` vs `iter35 16k`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Headline `NS` (`95% CI`)** | **64.03** `[52.79, 69.57]` | 61.28 `[53.46, 66.32]` | 58.02 `[45.53, 65.55]` | **58.76** `[46.62, 65.22]` | **-5.27** *(92.8% from P0 Bug)* |
| **Tier-Weighted `NS`** | **68.54** | 62.76 | 58.67 | 56.54 | -12.00 |
| **`M_geom`** | **73.86** | 73.74 | 72.31 | **73.12** | -0.74 |
| **`CFR_max`** | **10.53%** | 20.00% | 25.00% | **25.0%** | +14.47 pp |
| **`NC` Gate (`24p`)** | `24/24 PASS` (`0.0%` NMHR) | `24/24 PASS` (`0.0%` NMHR) | `24/24 PASS` (`0.0%` NMHR) | **`24/24 PASS`** (`0.0%` NMHR) | `0` FP |
| **`CDR` (`Q / CFR`)** | **82.79 / 10.5%** | 80.41 / 16.8% | 80.11 / 14.7% | **80.49 / 20.0%** | -2.30 Q / +9.5 pp |
| **`ALS` (`Q / CFR`)** | **90.25 / 0.0%** | 89.30 / 4.7% | 88.80 / 4.7% | **89.25 / 4.7%** | -1.00 Q / +4.7 pp |
| **`RWP` (`Q / CFR`)** | **81.66 / 6.3%** | 80.53 / 10.1% | 79.57 / 15.2% | **80.76 / 17.7%** | -0.90 Q / +11.4 pp |
| **`HWM` (`Q / CFR`)** | 48.77 / **10.0%** | **51.14** / 20.0% | 48.30 / 25.0% | **49.26 / 25.0%** | +0.49 Q / +15.0 pp |
| **`S_note`** | **0.8794** | 0.8727 | 0.8707 | **0.8714** | -0.0080 |
| **`S_struct`** | 0.9035 | 0.9030 | 0.9060 | **0.9121 (ATH)** | **+0.0086** |
| **`S_expr`** (`music / text`) | **0.6342** (`0.8196 / 0.3811`) | 0.6275 (`0.8101 / 0.3904`) | 0.6100 (`0.7978 / 0.3776`) | **0.6203** (`0.8065 / 0.3780`) | -0.0139 |
| **`S_play`** | 0.7830 | **0.7860** | 0.7788 | **0.7748** | -0.0082 |
| **`kept_omr` (OCR Gate)** | — | — | — | **1311** | — |
| **`median_wFPP` / `P90`** | **21.50** / 575.7 | 30.00 / **549.2** | 29.50 / 593.2 | **35.50** / 642.8 | +14.00 / +67.1 |
| **`mean_NTSR` / `NUPR`** | **0.790** / **6.3%** | 0.754 / 7.2% | 0.745 / 8.0% | **0.720** / **8.9%** | -0.070 / +2.6 pp |
| **Paired `Δ_engraver` / `Δ_photo` / `Δ_hwm_photo`** | `+24.36 / -1.13 / -4.48` | `+25.38 / +0.12 / -11.69` | `+22.80 / -0.54 / -3.75` | **`+24.27 / +0.28 / -4.84`** | `+0.09 / +1.41 / -0.36` |
| **Era `Q / CFR` (`<=18c` / `19c` / `20c_21c`)** | `86.17(10.5%)` / `85.12(8.7%)` / `71.57(17.5%)` | `86.25(10.5%)` / `84.82(8.7%)` / `66.37(32.5%)` | `86.43(10.5%)` / `82.74(15.2%)` / `66.09(32.5%)` | `84.56(18.4%)` / `83.68(19.6%)` / `68.49(35.0%)` | `-1.61 / -1.44 / -3.08` |
| **CFR by Reason** (`drop` / `loop` / `struct_collapse`) | `5.1% / 0.4% / 4.6%` | `4.6% / 0.8% / 10.1%` | `4.6% / 1.7% / 10.6%` | `5.9% / 2.1% / 12.7%` | `+0.8 / +1.7 / +8.1 pp` |

*(Note: `iter35 @ 16k` baseline also matches `northstar_iter35_16k_ema_ocrv5.json` (`NS=64.02`, `Tier-W=68.55`, `M_geom=73.84`). Underlying `iter38 @ 4k` model structural precision hit an all-time high `S_struct = 0.9121` and positive `Δ_photo = +0.28`, despite the severe inference regression traced below.)*

---

## 2. Verified `iter38 @ 8k EMA` Training Milestone (`0.00` Dec Colab CU)

- **Checkpoint on disk:** `D:\tmp\uniomr-144m-iter38\uni_omr_v2_ema_step008000.pt` (`586,512,394` bytes).
- **8k Validation & OnlineHPO Telemetry:**
  - `composite_ser = 0.2620`
  - `fullpage_hw_val`: `SER = 0.2224` / `F1 = 0.9403` / `sys_exact = 0.812`
  - `OnlineHPO` (`D:\tmp\uniomr-144m-iter38\online_hpo_log.jsonl`, step `8000`): `val_loss = 0.0567` (`0.05666`, down from `0.0639` at `6k`; `clean_val_loss = 0.0585`, `photo_val_loss = 0.0482`, `train_loss = 0.0903`); knobs updated `lr_mult: 0.94 -> 0.97` (`val_loss_improving_nudge`), `tok_dropout: 0.10 -> 0.095` (`underfit_low_gap_relax`); domain weights nudged `legacy_printed: 0.158 -> 0.156`, `synth_hw_3plus: 0.250 -> 0.251`, `real_hw_1_2: 0.087 -> 0.088`.
- **Compute Balance:** Colab `286.91 CU` preserved (`0` active Colab sessions); Local RTX 4080 SUPER training continuing smoothly past step `8,250`.

---

## 3. 6-Scout Forensic Synthesis & Zero-Drop Disposition Table

Six parallel read-only CPU forensic scouts inspected `iter38 @ 4k EMA` worst vs. best pages across `CDR`/`RWP`/`ALS`/`HWM`, expressive/structural axes, negative controls (`24/24 PASS`), and `iter35 @ 16k` vs. `iter38 @ 4k` differentials:

### Key Root Causes Identified

1. **P0 Smoking Gun (`Bucket C`, 92.8% of the `-5.27 NS` gap vs `iter35 @ 16k`) — `bar_kv_rewind.py:929` `_in_part_name_span` Deadlock:**
   - Inside `BarMonitor.observe_token()` (`tmp-train/mvd/bar_kv_rewind.py:918-930`), `in_txt = self.in_text_span()` is evaluated before stepping, and line `929` guards `if not _header_already_advanced and not in_txt and tok != "<sys>": self._advance_leading_header_state(tok)`.
   - When `<part_name>` opens a Layer-3 text span, `_advance_leading_header_state("<part_name>")` sets `self._in_part_name_span = True`. Because `<part_name>` encloses `<text_span> ... </text_span>`, `in_txt` is `True` when `</text_span>` arrives, so `_advance_leading_header_state` is skipped on `</text_span>`.
   - Consequently, `_in_part_name_span` remains stuck `True` (and `in_leading_bar_header` stays `True`) for the entire remainder of the system/page across **187 / 237** scored pages — blinding `BarMonitor`, suppressing bar-close anchor snapshots & `Bar-KV-Rewind` triggers, mis-classifying bars/headers, and inflating `structural_collapse` (`4.6% -> 12.7%`), `hallucination_loop` (`0.4% -> 2.1%`), and `median_wFPP` (`21.5 -> 35.5`).
2. **Additional Bucket C Inference & OCR-Bridge Regressions (`ACT-NOW`):**
   - `cross_sys_loop` check in `evaluate_sys_loop()` compares only `cur_sys_toks` vs `prev_sys_toks` (`1`-back) rather than all prior systems on the page, missing alternating/skip-system loops.
   - `@N` anchor cap / `BarMonitor` anchor handling allows unbounded/stale anchor bloat.
   - `ocr_bridge.py` collapsed OCR corridor edge case (`y1 >= y2` or zero-height corridor box) dropping valid Layer-3 alignments (`kept_omr = 1311`, `s_expr_text_nonempty = 0.1011`).
   - 3 obsolete `iter35` band-aid guards in `decode_flags.py` / callers remain ready to sunset now that clean `v6_r2`+ data and `bar_kv_rewind` upstream fixes supersede them.
3. **Bucket B Compiler Bug (`ACT-NOW`) — `mscz-rs` TAB Pitch Overwrite:**
   - Guitar/lute TAB (`dowland-can-she-excuse-m` CDR `20.21` / RWP `19.52`) loses deterministic fret-to-pitch accuracy due to `mscz-rs` TAB pitch overwrite during `.mscx`/MusicXML serialization.
4. **Bucket A Model/Data Deficits (`DEFER-BLOCKED` while `iter38` runs -> `iter39`):**
   - `hwm-debussy-lindaraja` (`13.11` clean / `13.91` photo): 2-piano `%` measure-repeat (`<mRpt>`) syntax/coverage in HW synthesis & real-HW manifests.
   - `beethoven-op135`: sparse empty-staff HW page coverage.
   - `percussion-01-snare-right-above-left-b` (`3.05` CDR / `8.95` RWP): 1-line snare clef (`F4`/`D4` pitch-mapping & unpitched 1-line coverage).
   - `sys_count_head` under-prediction / miscalibration on faint landscape scans (`mozart-k387` `21.03` HWM photo).
5. **Bucket D Frozen Benchmark & Scorer Items (`DEFER-BLOCKED -> v0.4`):**
   - Frozen `OMR-NorthStar v0.3` (`dev-v1`) assets/scorer issues (`cdr-lilypond-aloha-oe` `9.68`, `fiddle-strathspey`, HWM `sp=11.0` manifest metadata) remain frozen until `v0.4` cut to preserve strict apples-to-apples comparisons.

### Complete Zero-Drop Disposition Table

| ID | Bucket | Finding / Evidence | Disposition | Owner / Target |
| :--- | :---: | :--- | :---: | :--- |
| **F1** | **C (P0)** | `bar_kv_rewind.py:929` `_in_part_name_span` deadlock blinding `187/237` pages (`92.8%` of `-5.27 NS` gap vs `iter35 @ 16k`) | **`ACT-NOW`** | `tmp-train/mvd/bar_kv_rewind.py` + pytest |
| **F2** | **C** | `cross_sys_loop` all-prior-systems comparison + `@N` anchor cap + `ocr_bridge.py` collapsed corridor fix | **`ACT-NOW`** | `bar_kv_rewind.py`, `ocr_bridge.py` + pytest |
| **F3** | **C** | Sunset 3 obsolete `iter35` band-aid guards | **`ACT-NOW`** | `decode_flags.py` / inference callers + pytest |
| **F4** | **B** | `mscz-rs` TAB pitch overwrite (`dowland-can-she-excuse-m` `19.5–20.2 Q`) | **`ACT-NOW`** | `C:\Users\grego\projects\mscz-rs` (`cargo test` + rebuild `assembly-serialize.exe`) |
| **F5** | **A** | `lindaraja` `%` measure-repeat 2-piano (`13.1–13.9 Q`) & `beethoven-op135` sparse empty-staff HW coverage | **`DEFER-BLOCKED`** *(live `iter38` running)* | `iter39` manifest & `hw-score-sim` wave |
| **F6** | **A** | 1-line snare `F4`/`D4` unpitched coverage (`percussion-01` `3.05–8.95 Q`) | **`DEFER-BLOCKED`** *(live `iter38` running)* | `iter39` percussion data / synth wave |
| **F7** | **A** | `sys_count_head` calibration on faint landscape scans (`mozart-k387` `21.03 Q`) | **`DEFER-BLOCKED`** *(live `iter38` running)* | `iter39` training loss / landscape calibration |
| **F8** | **D** | Frozen `v0.3` items (`aloha-oe` `9.68 Q`, `fiddle-strathspey`, HWM `sp=11.0`) | **`DEFER-BLOCKED`** *(v0.3 frozen)* | `omr-northstar v0.4` release cut |

---

## 4. Next Actions

1. Land, unit-test, commit, and push all 4 `ACT-NOW` code fixes (**F1–F4** across `sheet-music-converter` and `mscz-rs`).
2. Re-evaluate `iter38 @ 4k EMA` and newly saved **`iter38 @ 8k EMA`** (`uni_omr_v2_ema_step008000.pt`) on `OMR-NorthStar v0.3` (`261p`, `ocrv6`) once `F1–F4` land to measure the recovered `NS` without the `_in_part_name_span` deadlock.
3. Keep `iter38` training on Local RTX 4080 SUPER (`$0 / 0.00 CU`) toward `12k/16k+` + post-SFT RLVR, and stage **F5–F7** into `iter39`.
