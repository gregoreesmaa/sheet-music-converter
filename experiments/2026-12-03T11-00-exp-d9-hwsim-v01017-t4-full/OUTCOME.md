# Experiment Outcome — `EXP-D9` (`hw-score-sim@f9e90e3` `v0.10.17+` Non-Latin + T4-Heavy Native `bekern --full`, Kaggle CPU)

- **Experiment ID:** `2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full`
- **Status:** `COMPLETED` (`2026-12-03T18:07:39Z`, `6.23 h` wall clock, `0` GPU quota burn)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d9-hwsim-v01017-t4-full`, `enable_gpu: false`)
- **Pinned Commits:** `hw-score-sim@f9e90e3` (Non-Latin Unicode handwriting + `v0.10.17` Layer-3 `<harm>`/`<reh>`/`<fb>`), `mscz-rs@8b0a143`, `doc-photo-degrade@5f88bb4`
- **HF Prefix:** `datasets/iter20/exp_d9_hwsim_v01017_t4_full/` (all 6 shards `shard_00..05.tar` = `1,486.63 MB` intact!)
- **Local Unpacked Path:** **`D:\tmp\exp_d9_unpacked\manifest_exp_d9_local.jsonl`** (`4,500 / 4,500` pages, `missing_img=0`, `3,258` strict `layer_mask=15` rows)
- **Verdict:** **`PROMOTE` -> `iter21` (`D:\tmp\uni_fullpage_iter21.jsonl`); successor `EXP-D10` already `RUNNING` on Kaggle CPU**

## Measured Generation Summary (`4,500 / 4,500` Pages)

| Metric | Target | Measured (`summary_exp_d9.json`) |
|---|---|---|
| Total generated pages | `4,500` (`6 × 750` shards) | **`4,500 / 4,500` (`100%`, `missing_img=0`)** |
| Unique works / top work | `<= 5%` | **`2,253` works / `0.2%` top work PASS** |
| `modern_presets_20c21c` | `55.0%` (`2,475`) | **`2,475` (`55.0%`)** (`495` × 5 modern presets) |
| `archival_cont_clef` (`T4`) | `30.0%` (`1,350`) | **`1,350` (`30.0%`)** (`750` SQ + `600` chamber/vocal) |
| `archival_dense_polyphony` | `15.0%` (`675`) | **`675` (`15.0%`)** (`375` piano + `300` choir/orch) |
| Capture parity (`photo / clean`) | `65% / 35%` | **`2,917 / 1,583` (`64.8% / 35.2%`) PASS** |
| Landscape share | `30–38%` | **`38.5%`** |
| **Layer-3 coverage (HUGE UPGRADE)** | `>= 60%` | **`4,500 / 4,500` (`100.0%`)**: `5,001` `<sys_lyr>`, **`1,249` `<harm>`**, `1,683` `<tempo>`, `10,932` `<dir>`, **`128` `<reh>`**, **`6,679` `<fb>`**, **`39,365` `<part_name>`** |
| `layer_mask` (`15` vs `14`) | strict `_STROKE_FONT` parity | **`3,258` (`72.4%`) `layer_mask=15`** / `1,242` `layer_mask=14` |
| Expressive coverage | `>= 85%` | **`4,071` (`90.47%`, `277,571` tokens)** |
| License & Quarantine | `0` violations | **PASS (`4,500` ok, `0` violations)** |
| Composer cap (`bach_chorales`) | `<= 15%` | **`439` (`9.8%`) PASS** |

## Scrutiny & Anomaly Check
1. **Version 1 `404` Recovered Cleanly:** `EXP-D9` v1 failed on `404` for `datasets/iter17a/exp_d2_source_scores_pool.tar.gz` (pruned in earlier HF cleanup). Restored `123.6 MB` pool from `D:\tmp\exp_d2_source_scores_pool.tar.gz` and launched v2, which ran cleanly to `4,500 / 4,500` in `6.23 h` with all 6 shards backed up locally as they uploaded.
2. **Visual Eyeball QA (`D:\tmp\exp_d9_unpacked\exp_d9_contact_sheet.jpg`):** Verified 6 stratified pages across clean modern vocal+piano with multi-verse lyrics, pencil HB on aged hole-punched paper with desk framing, blue ballpoint landscape, 4-staff SATB with center fold & sticky note, dense vocal+piano, and 19c archival `T4` string quartet with omitted continuation clefs + full-leaf blank ruling. Zero decorative-text violations, zero tofu boxes.
3. **`audit_hw_variance.py` Merge Notes for `iter21`:** Filter `layer_mask == 15` (`3,258` rows) + `<= 3950` tokens (`1` row `> 3950`), normalize photo filenames to `*_photo.jpg` (`2,917` rows), and map pool-level `composer` (`pdmx` bucket) during `iter21` merge.

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`RUNNING` on Kaggle CPU):** `2026-12-03T18-00-exp-d10-hwsim-v01018-nonlatin-t4-full` (`gregoreesmaa/omr-exp-d10-hwsim-v01018-nonlatin-t4-full`, `hw-score-sim@f9e90e3+`, fresh disjoint `base_seed=110000`, `0` GPU burn).
