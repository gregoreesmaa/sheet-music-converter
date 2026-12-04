# Experiment Outcome — `EXP-D12` (`hw-score-sim@1874f2c` `v0.10.19+` + `doc-photo-degrade@bcd03ad` Native `bekern --full`, Kaggle CPU)

- **Experiment ID:** `2026-12-04T08-00-exp-d12-hwsim-v01019-t4-full`
- **Status:** `COMPLETED` (`2026-12-04T11:25:19Z`, **`4.14 h`** wall clock, `0` GPU quota burn, `0` pool restarts)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d12-hwsim-v01019-t4-full`, `enable_gpu: false`)
- **Pinned Commits:** `hw-score-sim@1874f2c` (`v0.10.19+`), `mscz-rs@758a3a6`, `doc-photo-degrade@bcd03ad`
- **HF Prefix:** `datasets/iter20/exp_d12_hwsim_v01019_t4_full/` (all 6 shards `shard_00..05.tar` = `1,055.68 MB` intact!)
- **Local Unpacked Path:** **`D:\tmp\exp_d12_unpacked\manifest_exp_d12_local.jsonl`** (`4,500 / 4,500` pages, `missing_img=0`, `3,249` strict `layer_mask=15` rows)
- **Verdict:** **`PROMOTE` -> `iter24` (`9,000` total `v0.10.19+` synth-HW pages with `EXP-D11` + `EXP-D12`!); successor `EXP-D13` (`base_seed=143000`) already `RUNNING` on Kaggle CPU**

## Measured Generation Summary (`4,500 / 4,500` Pages)

| Metric | Target | Measured (`summary_exp_d12.json`) |
|---|---|---|
| Total generated pages | `4,500` (`6 × 750` shards) | **`4,500 / 4,500` (`100%`, `missing_img=0`, `0` pool restarts, `4.14 h`)** |
| `modern_presets_20c21c` | `55.0%` (`2,475`) | **`2,475` (`55.0%`)** (`495` × 5 modern presets) |
| `archival_cont_clef` (`T4`) | `30.0%` (`1,350`) | **`1,350` (`30.0%`)** (`750` SQ + `600` chamber/vocal) |
| `archival_dense_polyphony` | `15.0%` (`675`) | **`675` (`15.0%`)** (`375` piano + `300` choir/orch) |
| Capture parity (`photo / clean`) | `65% / 35%` | **`2,926 / 1,574` (`65.0% / 35.0%`) EXACT PASS** |
| Layer-3 coverage | `>= 60%` | **`4,500 / 4,500` (`100.0%`)**: `4,951` `<sys_lyr>`, `1,283` `<harm>`, `1,735` `<tempo>`, `11,923` `<dir>`, `149` `<reh>`, `6,443` `<fb>`, `40,145` `<part_name>` |
| `layer_mask` (`15` vs `14`) | strict `_STROKE_FONT` parity | **`3,249` (`72.2%`) `layer_mask=15`** / `1,251` `layer_mask=14` |
| Expressive coverage | `>= 85%` | **`4,090` (`90.89%`, `295,352` tokens)** |
| Composer cap (`bach_chorales`) | `<= 15%` | **`405` (`9.0%`) PASS** |

## Scrutiny & Anomaly Check
1. **Fastest Clean 4,500-Page Run (`4.14 h`, `0` Pool Restarts):** Picked up latest `hw-score-sim@1874f2c` and `mscz-rs@758a3a6` cleanly; all 6 shards intact on HF and unpacked locally (`missing_img=0`).
2. **Visual Eyeball QA (`D:\tmp\exp_d12_unpacked\exp_d12_contact_sheet.jpg`):** Spot-checked 6 stratified pages across modern vocal+piano, archival omitted-clef `T4`, and phone-photo captures; zero decorative-text violations, zero tofu boxes.

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`RUNNING` on Kaggle CPU):** `2026-12-04T14-00-exp-d13-hwsim-v01019-t4-full` (`gregoreesmaa/omr-exp-d13-hwsim-v01019-t4-full`, `v0.10.19+`, fresh disjoint `base_seed=143000`, `0` GPU burn).
