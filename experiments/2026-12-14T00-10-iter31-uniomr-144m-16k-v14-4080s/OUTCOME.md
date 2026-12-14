# OUTCOME — `2026-12-14T00-10-iter31-uniomr-144m-16k-v14-4080s` (`iter31`)

- **Date:** `2026-12-14` (training completed `15:12` local time, `~11h` wall-clock for `16,000` optimizer steps; `OMR-NorthStar v0.3` eval completed `16:12`)
- **Status:** **COMPLETE — `ITERATE — OVERFITTING CONFIRMED`** (`5` parallel anti-overfitting scouts dispatched)
- **Code Commit:** `sheet-music-converter@07103bd` (`mscz-rs@9e5b5f5`)
- **Platform / GPU:** Local **RTX 4080 SUPER (`16 GB` WDDM, `--no-cudnn`, `$0.00 / 0.00` Dec Colab CU)**
- **Architecture & Init:** `UniOMR-144M` (`v3_rebalanced_140m`) branched from pre-cooldown `D:\tmp\uniomr-144m-v3-run1\uni_omr_v2_ema_step8000.pt` + Rel-Adv gated frozen BF16 `iter29_s2 4k` KD teacher (`--kd-alpha 0.20 --kd-prob 0.25 --kd-rel-adv-margin 0.0 --teacher-drop-step 12000`) on `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, strict `v5-10d` `EXIT 0`, `v14_iter30` 11-bucket cyclic micro-epoch deck).
- **Eval Command Flags:** `--gated-no-dewarp`, `--emit-ocr-regions`, `max_len=4096`, `header_staff_cap_margin=1`, `max_mem_tokens=8192`.
- **Artifacts on Disk:**
  - Checkpoints & log: `D:\tmp\uniomr-144m-iter31\{uni_omr_v2_ema_step{4000,6240_bf16,8000,12000,16000}.pt, pre_cooldown_step13600.pt, uni_omr_v2_ema_best.pt, train_log.jsonl}` (final step `16,000`: `loss = 0.0191`, **`ce_loss = 0.0028`**, `mtp_loss = 0.0072`, `sys_y_loss = 0.0206`, `text_aux_loss = 0.0786`, `kd_alpha = 0.0`, `lr = 1.5e-5`)
  - `OMR-NorthStar v0.3` (`261p`, `24/24` NC) report & telemetry: `D:\tmp\northstar-eval-runs-v0.3\iter31_16k_ema\report.json`, `D:\tmp\northstar-eval-runs-v0.3\iter31_16k_ema\preds\ns_infer_flags.json`

---

## 1. Measured `OMR-NorthStar v0.3` Results (`iter31_16k_ema` vs `iter31_6k_ema`, `iter30_s2_12k_ema`, and `iter29_s2_4k_reval_v2`)

| Checkpoint | `NS` (95% CI) | `M_geom` | `Tier-W` | `CFR_max` | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR`) | `S_note` | `S_struct` | `S_expr` (`music / text`) | `S_play` | `med_wFPP` / `P90` | `NC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`iter29_s2_4k_reval_v2` (CHAMP)** | **`62.46`** `[55.84, 67.39]` | **`73.23`** | `66.34` | **`15.79%`** | `78.75` (`15.79%`) | `89.17` (**`0.00%`**) | **`79.35`** (**`10.13%`**) | **`51.60`** (**`10.00%`**) | **`0.8498`** | **`0.8968`** | `0.6177` (`0.8024 / 0.3445`) | `0.7666` | **`18.5`** / **`519.2`** | `24/24` |
| `iter30_s2_12k_ema` (`144M` Final) | `56.92` `[46.87, 62.98]` | `70.05` | **`67.18`** | `20.00%` | `79.33` (`14.74%`) | **`89.36`** (`4.65%`) | `79.30` (`13.92%`) | `42.84` (`20.00%`) | `0.8463` | `0.8966` | **`0.6413`** (`0.8000 / 0.4243`) | **`0.7727`** | `20.0` / `569.9` | `24/24` |
| `iter31_6k_ema` (`step=6240`, Kaggle T4) | `53.00` | `69.29` | `61.68` | `30.00%` | `79.26` (`20.00%`) | `89.15` (`7.00%`) | `78.57` (`17.70%`) | `41.52` (`30.00%`) | `0.8454` | `0.8902` | `0.6370` (**`0.8066`** `/ —`) | `0.7668` | — | `24/24` |
| **`iter31_16k_ema` (`step=16000`, Final)** | `54.73` `[42.72, 62.96]` | `69.34` | `65.32` | `25.00%` | **`80.12` (NEW ATH!)** (`15.79%`) | `88.12` (`6.98%`) | `77.61` (`13.92%`) | `42.19` (`25.00%`) | `0.8391` | `0.8923` | `0.6309` (`0.7787 /` **`0.4414`**) | `0.7577` | `20.0` / `578.4` | `24/24` |
| **Delta (`iter31_16k` vs `iter30_12k`)** | **`-2.19`** | `-0.71` | `-1.86` | `+5.00 pp` | **`+0.79`** (`+1.05 pp`) | **`-1.24`** (`+2.33 pp`) | **`-1.69`** (`0.00 pp`) | `-0.65` (`+5.00 pp`) | **`-0.0072`** | `-0.0043` | **`-0.0104`** (`-0.0213 / +0.0171`) | **`-0.0150`** | `0.0` / `+8.5` | `PASS` |
| **Delta (`iter31_16k` vs `iter29_v2`)** | **`-7.73`** | `-3.89` | `-1.02` | `+9.21 pp` | **`+1.37`** (`0.00 pp`) | `-1.05` (`+6.98 pp`) | `-1.74` (`+3.79 pp`) | **`-9.41`** (`+15.00 pp`) | `-0.0107` | `-0.0045` | `+0.0132` (`-0.0237 / +0.0969`) | `-0.0089` | `+1.5` / `+59.2` | `PASS` |

### Paired Deltas, Human Utility & CFR Breakdown (`iter31_16k_ema` vs `iter30_s2_12k_ema` & `iter29_s2_4k_reval_v2`)

| Metric | `iter29_s2_4k_reval_v2` | `iter30_s2_12k_ema` | **`iter31_16k_ema`** | Delta (`iter31_16k` vs `iter30_12k`) |
|---|---:|---:|---:|---:|
| `delta_photo` / `delta_hwm_photo` | `+0.60` / `-4.17` | `-0.03` / `-4.45` | **`-2.51` / `-3.64`** | **`-2.48`** / `+0.81` |
| `delta_engraver` | `+26.18` | **`+22.57`** | **`+34.38`** | **`+11.81` (severe regression)** |
| `CFR: dropped_system` / `structural_collapse` | `6.33%` / `7.59%` | `6.75%` / `7.59%` | `7.17%` / `8.86%` | `+0.42 pp` / `+1.27 pp` |
| `CFR: hallucination_loop` / `empty_output` | `0.42%` / `0.00%` | `2.11%` / `0.00%` | **`3.38%`** / `0.00%` | **`+1.27 pp`** / `0.00 pp` |
| `NUPR` / `mean_NTSR` | `8.02%` / `0.7172` | `10.97%` / `0.7096` | `8.86%` / `0.7008` | `-2.11 pp` / `-0.0088` |
| `P99 wFPP` | — | — | `2002.28` | — |
| `ocr_regions` (`--emit-ocr-regions`) | — | — | `17,821` (`261/261` pages, `68.28/p`, `1,314` rot, `2,685` anch) | Zero crashes |

---

## 2. Scrutiny & Anomaly Check

1. **Coverage & Sanity Check (PASS):** Scored all `261/261` pages (`rust=237`, `empty_abstain=24`, `py_fallback=0`, `fail=0`, `truncated=0`, `no_eos=0`, `short_output=0`, `malformed_headers=0`). `nc_gate`: **`nc_pass = true`**, `status = "PASS"`, `24/24` NC (`nc_fp = 0`, `nc_total_fp = 0`, `nc_minor_fp_pages = 0`, `nc_runaway_fp_pages = 0`, `nmhr = 0.0%`). `--emit-ocr-regions` ran cleanly across all `261/261` pages (`17,821` regions total).
2. **Apples-to-Apples Parity (PASS):** Evaluated with `--gated-no-dewarp`, `max_len=4096`, `header_staff_cap_margin=1`, `max_mem_tokens=8192`, matching `iter29_s2_4k_reval_v2` and `iter30_s2_12k_ema`.
3. **Classic Overfitting / Memorization Signature Confirmed:**
   - **Train `ce_loss` collapse:** `train_log.jsonl` shows training `ce_loss` collapsed to **`0.0028`** at step `16,000` (vs `0.5322` with `ls=0.05` in `iter30_s2_12k`) after `2.20` fresh epochs on top of `step8000` with `label_smoothing=0.0`, `SwiGLU(dropout=0.0)`, and `kd_alpha -> 0.0` at step `12,000`.
   - **In-distribution clean engraving memorized while OOD generalization regressed:** `CDR` hit a **new all-time high (`80.12`, `+0.79` vs `iter30_12k`, `+1.37` vs `iter29_v2`)**, and `S_expr_text` rose to `0.4414`, yet **every OOD generalization metric degraded simultaneously**:
     - `ALS`: `89.36 -> 88.12` (`-1.24`, `CFR 4.65% -> 6.98%`)
     - `RWP`: `79.30 -> 77.61` (`-1.69`)
     - `delta_photo`: `-0.03 -> -2.51` (`-2.48` drop)
     - `delta_engraver`: `+22.57 -> +34.38` (`+11.81` worse — sharp overfitting to training engraver styles)
     - `HWM`: `42.84 / 20.00% CFR -> 42.19 / 25.00% CFR` (failed `HWM Q >= 52.0` and `CFR <= 10%` promotion gates)
     - Global axes: `S_note` (`0.8463 -> 0.8391`), `S_expr` (`0.6413 -> 0.6309`, `music 0.8000 -> 0.7787`), `S_play` (`0.7727 -> 0.7577`), `hallucination_loop` (`2.11% -> 3.38%`), and `structural_collapse` (`7.59% -> 8.86%`).
4. **Hardware / Platform Health (PASS):** Zero NaNs, zero OOMs, `0.00` Dec Colab CU burned on Local RTX 4080 SUPER (`--no-cudnn`).

---

## 3. Verdict & Follow-Up Action / Successor Experiment

- **Verdict:** **`ITERATE — OVERFITTING CONFIRMED`** (`iter29_s2_4k_reval_v2` at `NS = 62.46` remains the active headline `OMR-NorthStar v0.3` champion; `iter31_16k_ema` is NOT promoted).
- **Immediate Forensic Action In-Flight:** **5 parallel anti-overfitting scouts** have been dispatched across the `iter31` training trajectory (`step4k/8k/12k/13.6k/16k`), regularization/dropout/label-smoothing ablation surface, engraver/photo augmentation diversity, and `learn-from-northstar` per-page regressions (`iter31_16k` vs `iter30_12k` & `iter29_v2`).
- **Successor Experiment:** Findings from the 5 anti-overfitting scouts + `EXP-D31` (`experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md`) + `EXP-U05` (`experiments/2026-12-13T23-50-exp-u05-hard-example-curriculum/PLAN.md`) + `EXP-U06b` (`experiments/2026-12-13T23-50-exp-u06-progres-gear2-band-cotrain/PLAN.md`) will directly parameterize **`iter32`** (anti-overfitting regularization + post-SFT RLVR) before committing the next 4080S run.
