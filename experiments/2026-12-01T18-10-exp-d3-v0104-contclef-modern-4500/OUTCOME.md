# OUTCOME — `2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500` (`EXP-D3`)

- **Verdict:** **`PROMOTE`** (`shard_00..04` = `3,750` pages already live in `iter18_s2`; full `4,500` pages ready for `iter19`)
- **Completed:** `2026-12-01T21:29:02Z` (`v1`: `shard_00..02`, `2,250` pages; `v2`: `shard_03..05`, `2,250` pages in `8,189.6 s` = `2.27 h`)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d3-hwsim-v0104`, `KernelWorkerStatus.COMPLETE`, **`0` GPU quota burn**)
- **Generator:** `hw-score-sim` `v0.10.4` (`9b8da40`, `v1`) / `v0.10.5` (`8070f1e`, `v2`) + `assembly-serialize` `bekern` + `bekern_canon` (`0` OOV vs `web/models/iter15/vocab.json`, `0` eval overlap, exact barline==measure check per system, RGB JPEG Q=88)

## 1. Exact Generated Dataset Counts (`manifest_exp_d3.jsonl` + `manifest_exp_d3_v2.jsonl`)

| Cluster | Generated Pages | Target | Completion |
|---|---:|---:|---:|
| `cont_clef_omit_archival` (`cont_clef_sq`: 1,384; `cont_clef_dense`: 794) | **2,178** | 2,250 | 96.8% |
| `modern_presets_20c21c` (pencil/ballpoint/fineliner/rehearsal) | **2,322** | 2,250 | 103.2% |
| **Total (unique stems)** | **4,500** | **4,500** | **100.0%** |

- **Eval overlap hits:** `0` (verified across all `4,500` rows against all forbidden eval/benchmark substrings).
- **OOV tokens:** `0` (enforced per system against `web/models/iter15/vocab.json` before packing).
- **Barline/measure parity:** `100%` exact (every misaligned system rejected before packing).

## 2. Uploaded HF Artifacts (`gregoreesmaa/sheet-music-converter-omr`)

Prefix: `datasets/iter17a/exp_d3_hwsim_v0104/`

| Artifact | Run | Pages | Size (MB) |
|---|---|---:|---:|
| `exp_d3_hwsim_v0104_shard_00.tar` | `v1` (`v0.10.4`) | 750 | 343.34 |
| `exp_d3_hwsim_v0104_shard_01.tar` | `v1` (`v0.10.4`) | 750 | 344.31 |
| `exp_d3_hwsim_v0104_shard_02.tar` | `v1` (`v0.10.4`) | 750 | 348.74 |
| `exp_d3_hwsim_v0104_shard_03.tar` | `v2` (`v0.10.5`) | 750 | 379.78 |
| `exp_d3_hwsim_v0104_shard_04.tar` | `v2` (`v0.10.5`) | 750 | 379.33 |
| `exp_d3_hwsim_v0104_shard_05.tar` | `v2` (`v0.10.5`) | 750 | 388.72 |
| `manifest_exp_d3.jsonl` | `v1` | 2,250 | 1.21 |
| `manifest_exp_d3_v2.jsonl` | `v2` | 2,250 | 1.84 |
| `manifest_shard_03..05.jsonl` | `v2` | 2,250 | 1.85 |
| `summary_exp_d3.json` / `summary_exp_d3_v2.json` | `v1`/`v2` | — | — |
| **Total Tar Volume** | **v1 + v2** | **4,500** | **2,184.22 MB** |

## 3. Forensic Notes & Operational Lessons

1. **Zero Data Loss Across HF Storage Limit + `v2` Continuation:** `v1` hit the HF 100 GB private storage limit while uploading `shard_03.tar`; after HF cleanup (`59.48 GB` current total), `v2` completed `shard_03..05.tar` (`2,250` pages) in `2.27 h` with `pool_restarts=34` (`max_pool_restarts=100`, `max_tasks_per_child=15`) and uploaded all 3 remaining shards + manifests directly to HF with zero loss.
2. **Quality Gate Enforcement (`v2`):** Rejected `729` barline-mismatched systems, `77` `too_many_parts`, `8` missing-bekern, `6` `too_few_systems`, `5` OOV pages, and `1` empty score before packing.
3. **Carried Forward to `EXP-D4`:** Upgrade to `hw-score-sim` `v0.10.6` (`526cce5` — Round 14 record: 200p Patch CNN `binary = 0.5324`, `highfreq_gray = 0.5652`, `C2 = 0.8120`) with a balanced 3-way all-centuries mix (`35%` archival continuation-clef + `35%` 20c–21c modern presets + `30%` 18c–19c dense multi-staff polyphony).

## 4. Next Action
- **PROMOTE:** `shard_00..04` (`3,750` pages) are already live in `iter18_s2`; full `4,500`-page `EXP-D3` is ready for `iter19`.
- Immediately launch **`EXP-D4`** (`experiments/2026-12-01T22-10-exp-d4-v0106-allcenturies-4500/`) on Kaggle CPU (`0` GPU burn) using `hw-score-sim` `v0.10.6` (`526cce5`).
