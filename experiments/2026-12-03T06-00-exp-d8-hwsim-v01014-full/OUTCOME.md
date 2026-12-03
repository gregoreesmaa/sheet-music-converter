# Experiment Outcome — `EXP-D8` (`hw-score-sim@af8aa87` `v0.10.14` Native `bekern --full`, Kaggle CPU)

- **Experiment ID:** `2026-12-03T06-00-exp-d8-hwsim-v01014-full`
- **Status:** `COMPLETED` (`2026-12-03T11:04:01Z`, `7.01 h` wall clock, `0` GPU quota burn)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d8-hwsim-v01014-full`, `enable_gpu: false`)
- **Pinned Commits:** `hw-score-sim@af8aa87`, `mscz-rs@8d9dae1`, `doc-photo-degrade@2305fd8`
- **HF Prefix:** `datasets/iter20/exp_d8_hwsim_v01014_full/`
- **Local Unpacked Path:** `D:\tmp\exp_d8_unpacked\manifest_exp_d8_local.jsonl` (`1,500` pages from intact `shard_04.tar` + `shard_05.tar`)
- **Verdict:** **`PROMOTE` (intact `shard_04`+`shard_05` = `1,500` pages -> `iter20`, filtered to `layer_mask=15` `1,054` pure `bekern-full` rows; superseded by `EXP-D9` `v0.10.17+` already `RUNNING` on Kaggle CPU)**

## Measured Generation Summary (Full 4,500-Page Run)

| Metric | Target | Measured (`summary_exp_d8.json`) |
|---|---|---|
| Total generated pages | `4,500` (`6 × 750` shards) | **`4,500 / 4,500` (`100%`)** |
| `modern_presets_20c21c` | `50.0%` (`2,250`) | **`2,250` (`50.0%`)** (`450` × 5 modern presets) |
| `archival_cont_clef` (`T4`) | `30.0%` (`1,350`) | **`1,350` (`30.0%`)** (`750` SQ + `600` chamber/vocal) |
| `archival_dense_polyphony` | `20.0%` (`900`) | **`900` (`20.0%`)** (`500` piano + `400` choir/orch) |
| Capture parity (`photo / clean`) | `65% / 35%` | **`2,960 / 1,540` (`65.8% / 34.2%`)** |
| Layer-3 coverage | `>= 60%` | **`3,306` (`73.47%`)**: `4,841` `<sys_lyr>`, `1,736` `<tempo>`, `11,790` `<dir>` |
| `layer_mask` (`15` vs `14`) | strict `_STROKE_FONT` parity | **`3,276` (`72.8%`) `layer_mask=15`** / `1,224` `layer_mask=14` |
| Expressive coverage | `>= 85%` | **`4,052` (`90.04%`, `293,403` tokens)** |
| Composer cap (`bach_chorales`) | `<= 15%` | **`415` (`9.2%`) PASS** |
| Pool restarts | resilient | `1` (`BrokenProcessPool` recovered cleanly) |

## Scrutiny & Anomaly Check
1. **HF Storage Pruning of `shard_00..03.tar` (CRITICAL CATCH):** All 6 shards (`shard_00..05.tar`, `1,452.08 MB`) uploaded cleanly to HF (`uploaded_to_hf: true`), but an unrelated HF storage cleanup + `super-squash` at `2026-12-03T06:55:36Z` removed `shard_00..03.tar` from HF before local pull. **`shard_04.tar` (`247.8 MB`) + `shard_05.tar` (`237.8 MB`) = `1,500` pages (`missing_img=0`)** remain intact on HF and are unpacked locally at `D:\tmp\exp_d8_unpacked\manifest_exp_d8_local.jsonl`.
2. **Visual Eyeball QA (`D:\tmp\exp_d8_unpacked\exp_d8_contact_sheet.jpg`):** Spot-checked 6 stratified pages across blue ballpoint `T4` string quartet (`cont_clef_sq`), vocal+piano with lyrics, 3-hole punched pencil notebook, dense 19c iron-gall, and landscape `T4` phone-photo captures with sticky notes and desk framing. Zero decorative-text violations, zero tofu boxes, realistic optics and omitted continuation clefs.
3. **`audit_hw_variance.py --require-v3-schema --require-bekern-full` on `shard_04+05` (`1,500` rows):**
   - License & quarantine: **PASS (`1,500` ok, `0` violations)**; photo parity `p_eff = 65.5%` **PASS**; top work `0.7% <= 5%` **PASS**.
   - Standalone tail-shard flags expected before `iter20` merge: `446` rows are `layer_mask=14` (filter to the `1,054` `layer_mask=15` rows for strict `--require-bekern-full`), `4` rows `> 3950` tokens, `15/500` `bekern_canon` non-idempotent, photo filenames lack `*_photo.jpg` suffix (normalize on merge), and tail shards are `83.1%` archival `T4`/`T3` (since `modern_presets_20c21c` finished faster in `shard_00..03`).

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`RUNNING` on Kaggle CPU):** `2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full` (`gregoreesmaa/omr-exp-d9-hwsim-v01017-t4-full`, `hw-score-sim@f9e90e3` `v0.10.17+` with Non-Latin Unicode handwriting, native Layer-3 `<harm>`/`<reh>`/`<fb>`, `55%` 20c–21c modern presets, `30%` T4, 14-field canonical v3 schema, `0` GPU burn).
- **Standing HF hygiene rule:** Never prune `datasets/iter20/exp_d*_*.tar` from HF before Agent 4 confirms local download & unpack to `D:\tmp\`.
