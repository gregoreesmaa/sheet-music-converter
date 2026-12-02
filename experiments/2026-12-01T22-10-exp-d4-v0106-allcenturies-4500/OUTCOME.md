# OUTCOME — `2026-12-01T22-10-exp-d4-v0106-allcenturies-4500` (`EXP-D4`)

- **Verdict:** **`PROMOTE`** (all `4,500` pages across `shard_00..05.tar` verified on HF, ready for `iter19`)
- **Completed:** `2026-12-02T04:30:31Z` (`elapsed_sec = 22,655.0 s` = `6.29 h`)
- **Platform:** Kaggle CPU (`gregoreesmaa/omr-exp-d4-hwsim-v0106`, `KernelWorkerStatus.COMPLETE`, **`0` GPU quota burn**)
- **Generator:** `hw-score-sim` `v0.10.6`+ (`b6a1e50`) + `assembly-serialize` `bekern` + `bekern_canon` (`0` OOV vs `web/models/iter15/vocab.json`, `0` eval overlap, exact barline==measure check per system, RGB JPEG Q=88, seed `202612019`)

## 1. Exact Generated Dataset Counts (`manifest_exp_d4.jsonl`)

| Cluster | Subclusters | Generated Pages | Target | Completion |
|---|---|---:|---:|---:|
| `archival_cont_clef` (`35%`) | `cont_clef_sq`: 788; `cont_clef_chamber_vocal`: 787 | **1,575** | 1,575 | 100.0% |
| `modern_presets_20c21c` (`35%`) | 5 presets × 315 (`pencil_hb`, `ballpoint_blue`, `ballpoint_black`, `fineliner_jazz`, `rehearsal_annotated`) | **1,575** | 1,575 | 100.0% |
| `archival_dense_polyphony` (`30%`) | `dense_piano_lieder`: 675; `dense_choir_polyphony`: 675 | **1,350** | 1,350 | 100.0% |
| **Total (unique stems)** | **9 subclusters** | **4,500** | **4,500** | **100.0%** |

- **Eval overlap hits:** `0` (verified across all `4,500` rows against all forbidden eval/benchmark substrings).
- **OOV tokens:** `0` (enforced per system against `web/models/iter15/vocab.json` before packing).
- **Barline/measure parity:** `100%` exact (every misaligned system rejected before packing).
- **Token count per page:** min `84`, median `1,138`, max `10,501`.
- **Continuation-clef omission (`omit_continuation_clefs_keys=True`):** `1,575` pages (`35.0%`); `False`: `2,925` pages (`65.0%`).

## 2. Uploaded HF Artifacts (`gregoreesmaa/sheet-music-converter-omr`)

Prefix: `datasets/iter19/exp_d4_hwsim_v0106/`

| Artifact | Pages | Size (MB) | HF Upload |
|---|---:|---:|:---:|
| `exp_d4_hwsim_v0106_shard_00.tar` + `manifest_shard_00.jsonl` | 750 | 418.04 | Verified |
| `exp_d4_hwsim_v0106_shard_01.tar` + `manifest_shard_01.jsonl` | 750 | 417.19 | Verified |
| `exp_d4_hwsim_v0106_shard_02.tar` + `manifest_shard_02.jsonl` | 750 | 424.42 | Verified |
| `exp_d4_hwsim_v0106_shard_03.tar` + `manifest_shard_03.jsonl` | 750 | 419.11 | Verified |
| `exp_d4_hwsim_v0106_shard_04.tar` + `manifest_shard_04.jsonl` | 750 | 420.49 | Verified |
| `exp_d4_hwsim_v0106_shard_05.tar` + `manifest_shard_05.jsonl` | 750 | 447.85 | Verified |
| `manifest_exp_d4.jsonl` | 4,500 | 3.77 | Verified |
| `summary_exp_d4.json` + `runs/2026-12-01T22-10-exp-d4-v0106-allcenturies-4500.json` | — | — | Verified |
| **Total Tar Volume** | **4,500** | **2,547.10 MB** | **6/6 Shards** |

## 3. Scrutiny & Anomaly Check

1. **Zero Data Loss & Complete Single-Pass Run:** All `6/6` shards (`4,500 / 4,500` pages) completed in a single `6.29 h` Kaggle CPU pass (`pool_restarts=50` cleanly recovered by `BrokenProcessPool` auto-restart, `0` fallback shards needed, `0` GPU burn).
2. **Staves/System Distribution Gap Diagnosed (Carried to `EXP-D5`):**
   - `1` staff/sys: `278` (`6.2%` — good, `< 10%`)
   - `2` staves/sys (piano): **`148` (`3.3%`)** — under-represented (need `>= 20%`)
   - `3` staves/sys (lieder): **`2,464` (`54.8%`)** — over-represented
   - `4` staves/sys (SQ/chamber): `1,307` (`29.0%` — boost to `>= 30%`)
   - `5–6` staves/sys: `303` (`6.7%`)
   - `7–10` staves/sys: **`0` (`0.0%`)** (`226` scores rejected by `too_many_parts` because `max_parts=6`)
3. **Expressive MusicXML & `bekern --v2` Upgrade (Carried to `EXP-D5`):** `hw-score-sim` `v0.10.10` (`75baf97`) now exports full expressive MusicXML (`27` expressive tokens + `C-1`/`C-2`/`F-3` clefs + de-collapsed variance + `MAX_POLYLINE_PTS = 8192` OOM guard), and `EXP-D5` will explicitly run `assembly-serialize bekern --v2` so every expressive token and `<staff>` separator is preserved.

## 4. Follow-Up Action / Successor Experiment
- **PROMOTE:** All `4,500` pages (`datasets/iter19/exp_d4_hwsim_v0106/`) are ready for `iter19` full-page manifest ingestion.
- **Successor Launched Immediately:** **`EXP-D5`** (`experiments/2026-12-02T07-26-exp-d5-v01010-expressive-4500/`, Kaggle CPU `gregoreesmaa/omr-exp-d5-hwsim-v01010`, `0` GPU burn) pinned to `hw-score-sim` `v0.10.10` (`75baf97`) with `bekern --v2` expressive token verification, `max_parts=10`, and rebalanced staves/system (`1-staff < 10%`, `2-staff piano >= 20%`, `4-staff SQ/chamber >= 30%`, plus `7–10` staff choir/orchestral).
