# Experiment Outcome — `EXP-D11` (`hw-score-sim@dc3d9d3` `v0.10.19` + `doc-photo-degrade@bcd03ad` Native `bekern --full`, Kaggle CPU)

- **Experiment ID:** `2026-12-04T01-00-exp-d11-hwsim-v01019-t4-full`
- **Status:** `COMPLETED` (`2026-12-04T07:04:48Z`, `6.23 h` wall clock, `0` GPU quota burn, `0` pool restarts)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d11-hwsim-v01019-t4-full`, `enable_gpu: false`)
- **Pinned Commits:** `hw-score-sim@dc3d9d3` (`v0.10.19` near-human physical parity), `doc-photo-degrade@bcd03ad`, `mscz-rs@8b0a143`
- **HF Prefix:** `datasets/iter20/exp_d11_hwsim_v01019_t4_full/` (all 6 shards `shard_00..05.tar` = `1,056.15 MB` intact!)
- **Local Unpacked Path:** **`D:\tmp\exp_d11_unpacked\manifest_exp_d11_local.jsonl`** (`4,500 / 4,500` pages, `missing_img=0`, `3,254` strict `layer_mask=15` rows)
- **Verdict:** **`PROMOTE` -> `iter24` (`v0.10.19`-only `synth_hw` wave); successor `EXP-D12` (`v0.10.19`, fresh `base_seed=132000`) already `RUNNING` on Kaggle CPU**

## Measured Generation Summary (`4,500 / 4,500` Pages)

| Metric | Target | Measured (`summary_exp_d11.json`) |
|---|---|---|
| Total generated pages | `4,500` (`6 × 750` shards) | **`4,500 / 4,500` (`100%`, `missing_img=0`, `0` pool restarts)** |
| `modern_presets_20c21c` | `55.0%` (`2,475`) | **`2,475` (`55.0%`)** (`495` × 5 modern presets) |
| `archival_cont_clef` (`T4`) | `30.0%` (`1,350`) | **`1,350` (`30.0%`)** (`750` SQ + `600` chamber/vocal) |
| `archival_dense_polyphony` | `15.0%` (`675`) | **`675` (`15.0%`)** (`375` piano + `300` choir/orch) |
| Capture parity (`photo / clean`) | `65% / 35%` | **`2,917 / 1,583` (`64.8% / 35.2%`) PASS** |
| Layer-3 coverage | `>= 60%` | **`4,500 / 4,500` (`100.0%`)**: `5,091` `<sys_lyr>`, `1,063` `<harm>`, `1,762` `<tempo>`, `11,706` `<dir>`, `159` `<reh>`, `6,553` `<fb>`, `40,227` `<part_name>` |
| `layer_mask` (`15` vs `14`) | strict `_STROKE_FONT` parity | **`3,254` (`72.3%`) `layer_mask=15`** / `1,246` `layer_mask=14` |
| Expressive coverage | `>= 85%` | **`4,084` (`90.76%`, `292,728` tokens)** |
| Composer cap (`bach_chorales`) | `<= 15%` | **`404` (`9.0%`) PASS** |

## Scrutiny & Anomaly Check
1. **Cleanest Run Yet (`0` Pool Restarts, `0` Missing Images):** All 6 shards (`1,056.15 MB`) uploaded cleanly to HF and were proactively backed up locally as they arrived.
2. **Exact Pinned Commits Verified:** `hw_sim_commit = dc3d9d39...` (`v0.10.19`), `photo_degrade_commit = bcd03ada...`, `mscz_rs_commit = 8b0a1435...`.
3. **Visual Eyeball QA (`D:\tmp\exp_d11_unpacked\exp_d11_contact_sheet.jpg`):** Spot-checked 6 stratified pages across modern vocal+piano, archival omitted-clef `T4`, and phone-photo captures; zero decorative-text violations, zero tofu boxes, near-human stroke width & paper tone parity.

## Follow-Up Action / Successor Experiment
- **Successor launched immediately (`RUNNING` on Kaggle CPU):** `2026-12-04T08-00-exp-d12-hwsim-v01019-t4-full` (`gregoreesmaa/omr-exp-d12-hwsim-v01019-t4-full`, `hw-score-sim@dc3d9d3+` `v0.10.19+`, fresh disjoint `base_seed=132000`, `0` GPU burn).
