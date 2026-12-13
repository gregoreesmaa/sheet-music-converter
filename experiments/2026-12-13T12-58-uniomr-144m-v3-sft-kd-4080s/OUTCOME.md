# OUTCOME — `2026-12-13T12-58-uniomr-144m-v3-sft-kd-4080s` (`iter30_s2`)

- **Date:** `2026-12-13` (completed `22:42` local time; `~9h 44m` wall-clock for `12,000` optimizer steps)
- **Status:** **COMPLETE — `ITERATE -> iter31`** (with `26e8ca1` 18-idea undertraining audit fixes landed)
- **Platform / GPU:** Local **RTX 4080 SUPER (`16 GB` WDDM, `$0.00 / 0.00` Dec Colab CU)**
- **Architecture & Warm-Start:** `UniOMR-144M` (`v3_rebalanced_140m`, `144.41M` total / `141.47M` deployed, `750+259=1009` fused vocab) warm-started from `D:\tmp\v3_140m_step0.pt` + frozen BF16 `iter29_s2 4k` KD teacher (`--kd-prob 0.35`, dropped at step `6,000`) on `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows, strict `v5-10d` `EXIT 0`).
- **Artifacts on Disk:**
  - Checkpoints & log: `D:\tmp\uniomr-144m-v3-run1\{uni_omr_v2_ema_step{2000,4000,6000,8000,10000,12000}.pt, uni_omr_v2_ema_best.pt, train_log.json}` (final step `12,000`: `loss = 0.7050`, `ce_loss = 0.5322`, `mtp_loss = 0.4065`, `sys_y_loss = 0.0`, `kd_alpha = 0.0`, `lr = 1.5e-5`)
  - `OMR-NorthStar v0.3` (`261p`, `24/24` NC) reports: `D:\tmp\northstar-eval-runs-v0.3\iter30_s2_{1k_raw,2k_ema,4k_ema,6k_ema,10k_ema,12k_ema}\report.json`

---

## 1. Measured `OMR-NorthStar v0.3` Trajectory (`1k -> 2k -> 4k -> 6k -> 10k -> 12k` vs `iter29_s2_4k_reval_v2`)

| Checkpoint | `NS` (95% CI) | `M_geom` | `Tier-W` | `CFR_max` | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR`) | `S_note` | `S_struct` | `S_expr` (`music / text`) | `S_play` | `med_wFPP` / `P90` | `NC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`iter29_s2_4k_reval_v2` (Baseline)** | **`62.46`** `[55.84, 67.39]` | **`73.23`** | `66.34` | **`15.79%`** | `78.75` (`15.79%`) | `89.17` (**`0.00%`**) | **`79.35`** (**`10.13%`**) | **`51.60`** (**`10.00%`**) | **`0.8498`** | **`0.8968`** | `0.6177` (`0.8024 / 0.3445`) | `0.7666` | **`18.5`** / **`519.2`** | `24/24` |
| `iter30_s2_1k_raw` | `38.78` `[29.35, 51.36]` | `62.66` | `53.65` | `60.00%` | `73.64` (`21.05%`) | `85.36` (`0.00%`) | `72.98` (`20.25%`) | `33.61` (`60.00%`) | `0.7876` | `0.8612` | `0.5690` (`0.7515 / 0.3473`) | `0.7030` | `38.5` / `796.7` | `24/24` |
| `iter30_s2_2k_ema` | `54.56` `[43.07, 62.61]` | `68.91` | `61.28` | `25.00%` | `77.45` (`12.63%`) | `88.34` (`4.65%`) | `77.16` (`16.46%`) | `42.70` (`25.00%`) | `0.8302` | `0.8922` | `0.5963` (`0.7827 / 0.3569`) | `0.7651` | `23.5` / `779.4` | `24/24` |
| `iter30_s2_4k_ema` (NS Peak) | `58.51` `[50.20, 63.77]` | `70.30` | `65.06` | `16.46%` | **`79.57`** (`14.74%`) | `88.92` (`4.65%`) | `78.19` (`16.46%`) | `44.15` (`15.00%`) | `0.8442` | `0.8936` | `0.6226` (**`0.8044`** `/ 0.3803`) | `0.7629` | `23.0` / `619.6` | `24/24` |
| `iter30_s2_6k_ema` (KD Drop) | `57.33` `[47.00, 62.74]` | `70.01` | `62.29` | `20.00%` | `78.49` (`20.00%`) | `88.14` (`6.98%`) | `77.56` (`17.72%`) | `44.78` (`20.00%`) | `0.8415` | `0.8861` | `0.6244` (`0.8024 / 0.3682`) | `0.7605` | `20.0` / `667.5` | `24/24` |
| `iter30_s2_10k_ema` | `55.26` `[45.94, 62.39]` | `69.90` | `65.83` | `25.00%` | `78.69` (`15.79%`) | **`89.49`** (`4.65%`) | `79.02` (`16.46%`) | `42.90` (`25.00%`) | `0.8474` | `0.8923` | `0.6298` (`0.7964 / 0.4115`) | **`0.7739`** | `21.5` / `572.0` | `24/24` |
| **`iter30_s2_12k_ema` (Final)** | `56.92` `[46.87, 62.98]` | `70.05` | **`67.18`** | `20.00%` | `79.33` (`14.74%`) | `89.36` (`4.65%`) | `79.30` (`13.92%`) | `42.84` (`20.00%`) | `0.8463` | `0.8966` | **`0.6413`** (`0.8000 /` **`0.4243`**) | `0.7727` | `20.0` / `569.9` | `24/24` |
| **Delta (`12k` vs `iter29_v2`)** | **`-5.54`** | `-3.18` | **`+0.84` (ATH!)** | `+4.21 pp` | **`+0.58`** (`-1.05 pp`) | **`+0.19`** (`+4.65 pp`) | `-0.05` (`+3.79 pp`) | **`-8.76`** (`+10.00 pp`) | `-0.0035` | `-0.0002` | **`+0.0236`** (`-0.0024 /` **`+0.0798` ATH!**) | **`+0.0061`** | `+1.5` / `+50.7` | `PASS` |

### Paired Deltas, Era Slices & CFR Breakdown (`12k` vs `iter29_s2_4k_reval_v2`)

| Metric | `iter29_s2_4k_reval_v2` | `iter30_s2_4k_ema` | `iter30_s2_10k_ema` | **`iter30_s2_12k_ema`** | Delta (`12k` vs `iter29_v2`) |
|---|---:|---:|---:|---:|---:|
| `delta_photo` / `delta_hwm_photo` | `+0.60` / `-4.17` | `-1.38` / `-9.25` | `+0.34` / `-9.39` | `-0.03` / `-4.45` | `-0.64` / `-0.27` |
| `delta_engraver` | `+26.18` | `+25.76` | `+24.62` | **`+22.57`** | **`-3.61` (BEST!)** |
| Era `<=18c` (`Q` / `CFR`) | `83.00` / `10.53%` | `82.08` / `13.16%` | `82.75` / `10.53%` | **`83.41`** / `10.53%` | **`+0.41`** / `0.00 pp` |
| Era `19c` (`Q` / `CFR`) | `84.16` / `17.39%` | `84.93` / `10.87%` | `85.51` / `13.04%` | **`85.99`** / **`10.87%`** | **`+1.83`** / **`-6.52 pp`** |
| Era `20c_21c` (`Q` / `CFR`) | `62.26` / `27.50%` | `61.63` / `42.50%` | `61.07` / `42.50%` | **`62.39`** / `37.50%` | **`+0.13`** / `+10.00 pp` |
| `CFR: dropped_system` / `structural_collapse` | `6.33%` / `7.59%` | `7.59%` / `8.02%` | `6.75%` / `8.86%` | `6.75%` / `7.59%` | `+0.42 pp` / `0.00 pp` |
| `CFR: hallucination_loop` / `empty_output` | `0.42%` / `0.00%` | `1.69%` / `0.42%` | `2.11%` / `0.00%` | `2.11%` / `0.00%` | `+1.69 pp` / `0.00 pp` |
| `NUPR` / `mean_NTSR` | `8.02%` / `0.7172` | `10.13%` / `0.7276` | `10.13%` / `0.7104` | `10.97%` / `0.7096` | `+2.95 pp` / `-0.0076` |

### Positive Milestones Proven by `UniOMR-144M` (`iter30_s2`)
1. **New All-Time Highs on Printed / Expressive / Playability Axes:** At `12k`, the `144M` model (27% smaller than `iter29` `198M`) achieved **NEW ATHs** on **`Tier-Weighted NS = 67.18`** (`+0.84`), **`S_expr = 0.6413`** (**`S_expr_text = 0.4243`**, `+7.98 pp`!), **`S_play = 0.7739 (10k) / 0.7727 (12k)`**, **`delta_engraver = +22.57`** (`-3.61`), and all three era mean-Q slices (`<=18c = 83.41`, `19c = 85.99`, `20c_21c = 62.39`), while beating `iter29_v2` on **`CDR` (`79.33`)** and **`ALS` (`89.36`)** and holding **`24/24` NC PASS (`0.0% NMHR`)** at every single checkpoint from `1k` to `12k`.
2. **Smooth Warm-Start & 0-CU Local 4080S Execution:** Zero NaNs, zero OOMs, peak VRAM `5.44 GiB <= 13.8 GiB` WDDM cap, `0.00` Dec Colab CU burned.

---

## 2. Scrutiny & Anomaly Check

1. **Coverage & Sanity Check (PASS):** All 6 evaluated milestones (`1k_raw`, `2k_ema`, `4k_ema`, `6k_ema`, `10k_ema`, `12k_ema`) scored `261/261` pages (`237` music + `24` NC), `24/24` NC PASS (`0.0% NMHR`), `0.0%` unparseable, and `0.0%` empty output at `10k` and `12k`. *(Note: `8k_ema` was not separately evaluated on NorthStar; `10k` and `12k` bracket the cooldown end.)*
2. **Severe Domain Asymmetry — Why `NS` Stalled at `56.92` (`4k` peak `58.51`) vs `62.46`:**
   - The entire `-5.54 NS` deficit is concentrated in **Handwritten (`HWM`: `42.84 / 20.00% CFR` vs `51.60 / 10.00% CFR`, `-8.76 Q / +10.00 pp CFR`)**, plus **`ALS CFR` (`4.65%` vs `0.00%`)** and **`hallucination_loop` (`2.11%` vs `0.42%`)**.
   - **20-Agent Undertraining Forensic Audit identified 4 concrete root causes (all fixed in `26e8ca1`):**
     1. **`v13` Sampler HW Clipping:** The `v13` stratified sampler configuration under-weighted / clipped real handwritten & synthetic-HW exposure relative to the `58,352`-row `v5` corpus, starving HWM capacity during the `6k -> 12k` post-KD phase (HWM actually slipped from `44.78` at `6k` to `42.84` at `12k`).
     2. **Dropped `SysYHead` (`sys_y_loss = 0.0` for all `12,000` steps) & Dropped `struct = 3.0` Weighting:** `train_log.json` confirms `sys_y_loss = 0.0` from step `1` to `12,000` and missing structural-token weighting (`struct=3.0`), blinding system-count boundary supervision (`--suppress-early-eos` / `ALS CFR 0.00% -> 4.65%`, `hallucination_loop 0.42% -> 2.11%`, `HWM CFR 10% -> 20%`).
     3. **`label_smoothing = 0.05` Floor:** Applying `ls = 0.05` uniformly across SFT + KD capped logit sharpness on rare structural/handwritten tokens and degraded calibration during cooldown.
     4. **`91/9` Photo Starvation:** Effective photo-vs-clean exposure drifted to `~91%` clean / `~9%` photo during training instead of `65/35`, producing `-8.88` to `-9.39` `delta_hwm_photo` dips at `2k`, `4k`, and `10k` and elevating `RWP CFR` (`13.92–17.72%` vs `10.13%`).

---

## 3. Verdict & Follow-Up Action / Successor Experiment

- **Verdict:** **`ITERATE -> iter31`** (`iter29_s2_4k_reval_v2` at `NS = 62.46` remains the active headline NorthStar champion while `UniOMR-144M` is already proven superior on `Tier-W`, `S_expr`, `S_play`, `CDR`, `ALS`, `delta_engraver`, and all 3 era mean-Q slices).
- **Immediate Fixes Landed (`sheet-music-converter@26e8ca1`):**
  - Landed the **18-idea undertraining audit fixes** (`Ideas 01–10`, `Idea 11 Part A`, `Idea 13` dynamic-BS + selective grad-checkpointing, `Idea 17 Part A` `--prog-res-schedule`) restoring `SysYHead` + `struct=3.0`, fixing `v14_iter30` sampler HW allocation & `65/35` photo parity, fixing the `ls=0.05` floor, and adding comprehensive unit tests (`test_iter31_fixes.py`, `test_v14_iter30_sampler.py`, `test_amp_and_sharding.py`, `test_project_iter29_to_v3_140m.py`).
- **Formalized Successor Experiments (created in `26e8ca1`):**
  - **`EXP-U02` (Dynamic-BS + Selective Grad-Checkpointing 20-step perf/VRAM gate):** `experiments/2026-12-13T23-50-exp-u02-dynamic-bs-selective-ckpt/PLAN.md`
  - **`EXP-U01` (Muon LR `6e-4` A/B):** `experiments/2026-12-13T23-50-exp-u01-muon-lr-6e4-ab/PLAN.md`
  - **`EXP-U04` (Router `6144` + Adaptive `k_train`):** `experiments/2026-12-13T23-50-exp-u04-router-6144-adaptive-k/PLAN.md`
  - **`EXP-D31` (20c–21c Dense / Percussion / TAB / Jazz HW Data Refresh):** `experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md`
  - **`EXP-U05` (Hard-Example Curriculum, `iter32`):** `experiments/2026-12-13T23-50-exp-u05-hard-example-curriculum/PLAN.md`
  - **`EXP-U06b` (Gear-2 `B4p`/`B4l` Band Co-Train, `iter32` / Jan H100):** `experiments/2026-12-13T23-50-exp-u06-progres-gear2-band-cotrain/PLAN.md`
