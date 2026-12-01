# OUTCOME — `2026-12-01T08-10-exp-d2-hwsim-failure-clusters` (`EXP-D2`)

- **Verdict:** **`PROMOTE`** (ready for `iter17b` training manifest merge)
- **Completed:** `2026-12-01T15:04:58Z` (`17,728.1 s` = `4.92 h`)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d2-hwsim-v098`, `KernelWorkerStatus.COMPLETE`, **`0` GPU quota burn**)
- **Generator:** `hw-score-sim` `v0.9.8` + `assembly-serialize` `bekern` + `bekern_canon` (`0` OOV vs `web/models/iter15/vocab.json`, `0` eval overlap, exact barline==measure check per system, RGB JPEG Q=88)

## 1. Exact Generated Dataset Counts (`summary_exp_d2.json`)

| Cluster | Generated Pages | Target | Completion |
|---|---:|---:|---:|
| `faint_sepia_bleed` | **832** | 1,125 | 74.0% |
| `dense_archival_8_12st` | **743** | 1,125 | 66.0% |
| `sq_4st_landscape` | **1,125** | 1,125 | **100.0%** |
| `high_bleed_sepia_irongall` | **775** | 1,125 | 68.9% |
| **Total** | **3,475** | **4,500** | **77.2%** |

## 2. Uploaded HF Artifacts (`gregoreesmaa/sheet-music-converter-omr`)

Prefix: `datasets/iter17a/exp_d2_hwsim_v098/`

| Artifact | Pages | Size (MB) |
|---|---:|---:|
| `exp_d2_hwsim_v098_shard_00.tar` | 750 | 291.42 |
| `exp_d2_hwsim_v098_shard_01.tar` | 750 | 290.37 |
| `exp_d2_hwsim_v098_shard_02.tar` | 750 | 291.32 |
| `exp_d2_hwsim_v098_shard_03.tar` | 750 | 293.99 |
| `exp_d2_hwsim_v098_shard_04.tar` | 475 | 184.43 |
| `manifest_exp_d2.jsonl` | 3,475 | — |
| `summary_exp_d2.json` | — | — |
| **Total Tar Volume** | **3,475** | **1,351.53 MB** |

Source pool also cached at `datasets/iter17a/exp_d2_source_scores_pool.tar.gz` (`5,500` pre-filtered permissive scores, reused directly by `EXP-D3`).

## 3. Forensic Notes & Operational Lessons

1. **Zero Data Loss Under Worker Restarts:** The kernel stopped with status `PARTIAL_TIMEOUT` at `4.92 h` (well under the `11 h` soft budget) because `pool_restarts` reached the hardcoded `max_pool_restarts = 25` cap (`broken_pool: 25` from transient Kaggle CPU worker memory spikes on large scores). The `finally:` shard flush cleanly packed and uploaded `shard_04` (`475` pages), `manifest_exp_d2.jsonl`, and `summary_exp_d2.json` with zero corruption or data loss.
2. **Quality Gate Enforcement:** Strict per-system barline-vs-measure validation filtered out `2,262` misaligned systems (`barline_mismatch_sys*`), `17` OOV pages, `129` `too_many_parts` scores, and `11` missing-bekern exports — guaranteeing every promoted page in the `3,475`-page manifest is `0` OOV, `0` eval overlap, and barline-exact.
3. **Carried Forward to `EXP-D3`:** Raise `max_pool_restarts` from `25 → 100` and tighten `max_tasks_per_child` from `25 → 15` so Kaggle CPU runs complete the full `4,500`-page target comfortably within the `11 h` budget.

## 4. Next Action
- **PROMOTE** all `3,475` verified `EXP-D2` pages into the `iter17b` full-page training manifest.
- Immediately launch **`EXP-D3`** (`experiments/2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500/`) on Kaggle CPU (`0` GPU burn) using `hw-score-sim` `v0.10.4` (`9b8da40`+) for continuation-clef omission (`2,250` pages) + 20c–21c modern presets (`2,250` pages).
