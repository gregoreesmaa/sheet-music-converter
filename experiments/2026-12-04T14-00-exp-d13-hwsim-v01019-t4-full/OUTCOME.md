# Experiment Outcome — `EXP-D13` (`hw-score-sim@1874f2c` `v0.10.19+` + `doc-photo-degrade@bcd03ad` Native `bekern --full`, Kaggle CPU)

- **Experiment ID:** `2026-12-04T14-00-exp-d13-hwsim-v01019-t4-full`
- **Status:** `COMPLETED` (`2026-12-04T17:52:36Z`, `6.33 h` wall clock, `0` GPU quota burn, `0` pool restarts)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d13-hwsim-v01019-t4-full`, `enable_gpu: false`)
- **Pinned Commits:** `hw-score-sim@1874f2c` (`v0.10.19+`), `mscz-rs@758a3a6`, `doc-photo-degrade@bcd03ad`
- **HF Prefix:** `datasets/iter20/exp_d13_hwsim_v01019_t4_full/` (all 6 shards `shard_00..05.tar` = `1,052.11 MB` intact!)
- **Local Unpacked Path:** **`D:\tmp\exp_d13_unpacked\manifest_exp_d13_local.jsonl`** (`4,500 / 4,500` pages, `missing_img=0`, `3,263` strict `layer_mask=15` rows)
- **Verdict:** **`PROMOTE` -> `iter25` (`13,500` total pure `v0.10.19+` synth-HW pages across `EXP-D11`+`EXP-D12`+`EXP-D13`!); successor `EXP-D14` (`base_seed=154000`) already `RUNNING` on Kaggle CPU**

## Measured Generation Summary (`4,500 / 4,500` Pages)

| Metric | Target | Measured (`summary_exp_d13.json`) |
|---|---|---|
| Total generated pages | `4,500` (`6 × 750` shards) | **`4,500 / 4,500` (`100%`, `missing_img=0`, `0` pool restarts)** |
| `modern_presets_20c21c` | `55.0%` (`2,475`) | **`2,475` (`55.0%`)** (`495` × 5 modern presets) |
| `archival_cont_clef` (`T4`) | `30.0%` (`1,350`) | **`1,350` (`30.0%`)** (`750` SQ + `600` chamber/vocal) |
| `archival_dense_polyphony` | `15.0%` (`675`) | **`675` (`15.0%`)** (`375` piano + `300` choir/orch) |
| Capture parity (`photo / clean`) | `65% / 35%` | **`2,939 / 1,561` (`65.3% / 34.7%`) PASS** |
| Layer-3 coverage | `>= 60%` | **`4,500 / 4,500` (`100.0%`)**: `5,299` `<sys_lyr>`, `1,123` `<harm>`, `1,762` `<tempo>`, `11,429` `<dir>`, `126` `<reh>`, `6,721` `<fb>`, `40,180` `<part_name>` |
| `layer_mask` (`15` vs `14`) | strict `_STROKE_FONT` parity | **`3,263` (`72.5%`) `layer_mask=15`** / `1,237` `layer_mask=14` |
| Expressive coverage | `>= 85%` | **`4,077` (`90.60%`, `289,685` tokens)** |
| Composer cap (`bach_chorales`) | `<= 15%` | **`412` (`9.2%`) PASS** |

## Scrutiny & Anomaly Check
1. **Zero-Error Full Run (`0` Pool Restarts, `0` Missing Images):** All 6 shards (`1,052.11 MB`) synced cleanly to HF and unpacked locally.
2. **Visual Eyeball QA (`D:\tmp\exp_d13_unpacked\exp_d13_contact_sheet.jpg`):** Spot-checked 6 stratified pages; zero decorative-text violations, zero tofu boxes, realistic `v0.10.19+` stroke mass, paper tone, and phone-photo optics.

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`RUNNING` on Kaggle CPU):** `2026-12-04T20-00-exp-d14-hwsim-v01019-t4-full` (`gregoreesmaa/omr-exp-d14-hwsim-v01019-t4-full`, `v0.10.19+`, fresh disjoint `base_seed=154000`, `0` GPU burn).
