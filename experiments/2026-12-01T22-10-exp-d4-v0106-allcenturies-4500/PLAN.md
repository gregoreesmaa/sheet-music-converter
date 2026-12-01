# PLAN — `2026-12-01T22-10-exp-d4-v0106-allcenturies-4500` (`EXP-D4`)

## 1. Target Composition (`4,500` pages, 6 shards × 750 pages)

| Top-Level Cluster | Share | Target Pages | Subclusters | Key Settings |
|---|---:|---:|---|---|
| `archival_cont_clef` | 35% | **1,575** | `cont_clef_sq` (788), `cont_clef_chamber_vocal` (787) | 18c–19c archival, `omit_continuation_clefs_keys=True`, `min_systems=2`, SQ/chamber/vocal/orchestral shorthand |
| `modern_presets_20c21c` | 35% | **1,575** | 5 × `modern_presets.py` (`315` each: `modern_pencil_hb`, `modern_ballpoint_blue`, `modern_ballpoint_black`, `modern_fineliner_jazz`, `modern_rehearsal_annotated`) | `jitter=True`, 20c–21c stationery & pens/pencil |
| `archival_dense_polyphony` | 30% | **1,350** | `dense_piano_lieder` (675), `dense_choir_polyphony` (675) | 18c–19c dense 6–10 staff polyphony / piano / choir, standard continuation clefs (`omit_continuation_clefs_keys=False`) |
| **Total** | **100%** | **4,500** | 9 subclusters | Interleaved 20-slot schedule so every 750-page shard is balanced (`35/35/30`) |

## 2. Invariants & Hardening
- **Generator:** `hw-score-sim` `v0.10.6` (`526cce5`+).
- **Disjoint Seeds:** `seed = 202612019`, hash domain `exp_d4|...`, stem prefix `expd4_` (disjoint from `EXP-D2` and `EXP-D3`).
- **Quality Gates:** `0` OOV vs `web/models/iter15/vocab.json`, `bekern_canon` canonicalized, exact `bar == measures` per system, `0` eval overlap against `EVAL_FORBIDDEN_SUBSTRINGS`.
- **Kaggle CPU Reliability:** `enable_gpu: false`, `enable_internet: true`, `OMP=1`, `spawn` `ProcessPoolExecutor` with `max_tasks_per_child=15`, `max_pool_restarts=100`, incremental shard upload to HF + local cleanup (`< 3 GB` disk), `finally:` partial-shard flush + `/kaggle/working/exp_d4_fallback` zero-loss fallback.
- **HF Output:** `gregoreesmaa/sheet-music-converter-omr` under `datasets/iter19/exp_d4_hwsim_v0106/`.
