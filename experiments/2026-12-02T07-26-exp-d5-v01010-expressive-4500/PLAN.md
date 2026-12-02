# PLAN — `2026-12-02T07-26-exp-d5-v01010-expressive-4500` (`EXP-D5`)

## 1. Target Composition (`4,500` pages, 6 shards × 750 pages)

| Top-Level Cluster | Share | Target Pages | Subclusters | Key Settings |
|---|---:|---:|---|---|
| `archival_cont_clef` | 35% | **1,575** | `cont_clef_sq` (900, `4` staves), `cont_clef_chamber_vocal` (675, `2–10` staves) | 18c–19c archival, `omit_continuation_clefs_keys=True`, `min_systems=2`, SQ/chamber/vocal/piano/orchestral shorthand |
| `modern_presets_20c21c` | 35% | **1,575** | 5 × `modern_presets.py` (`315` each: `modern_pencil_hb`, `modern_ballpoint_blue`, `modern_ballpoint_black`, `modern_fineliner_jazz`, `modern_rehearsal_annotated`) | `jitter=True`, de-collapsed `v0.10.10` 4-mode stationery + archetypes, `1–10` staves |
| `archival_dense_polyphony` | 30% | **1,350** | `dense_piano_2staff` (750, `2` staves), `dense_choir_orch` (600, `4–10` staves) | 18c–19c dense piano & 4–10 staff choir/orchestral polyphony (`max_parts=10`, standard continuation clefs) |
| **Total** | **100%** | **4,500** | 9 subclusters | Interleaved 60-slot schedule so every 750-page shard is balanced (`35/35/30`) |

## 2. Staves-Per-System Rebalancing Targets
- **1-staff:** `< 10%` (hard global cap `<= 8%` = `360` pages)
- **2-staff (piano):** `>= 20%` (`750` guaranteed in `dense_piano_2staff` + prioritized in `cont_clef_chamber_vocal` & `modern_presets_20c21c`)
- **3-staff (lieder):** `<= 25%` (global cap `<= 25%` = `1,125` pages, down from `54.8%` in `EXP-D4`)
- **4-staff (SQ/chamber):** `>= 30%` (`900` guaranteed in `cont_clef_sq` + `dense_choir_orch` & `modern_presets_20c21c`)
- **5–10 staves (dense choir/orchestral):** `max_parts = 10` (capturing `7–10` staff scores rejected in `EXP-D4`)

## 3. Invariants & Hardening
- **Generator:** `hw-score-sim` pinned to `origin/main` **`75baf97` (`v0.10.10`)**.
- **Expressive `bekern --v2` Verification:** Explicitly invokes `assembly-serialize bekern --v2` on every `v0.10.10` exported per-system MusicXML, with a startup hard-assert verifying preservation of `dyn-f`, `slur-start`, `stacc`, and `hairpin-cresc-start`.
- **Disjoint Seeds:** `seed = 202612025`, hash domain `exp_d5|...`, stem prefix `expd5_` (disjoint from `EXP-D2`, `EXP-D3`, `EXP-D4`).
- **Quality Gates:** `0` OOV vs `web/models/iter15/vocab.json`, `bekern_canon` canonicalized, exact `bar == measures` per system, `0` eval overlap against `EVAL_FORBIDDEN_SUBSTRINGS`.
- **Kaggle CPU Reliability:** `enable_gpu: false`, `enable_internet: true`, `OMP=1`, `spawn` `ProcessPoolExecutor` with `max_tasks_per_child=15`, `max_pool_restarts=100`, incremental shard upload to HF + local cleanup (`< 3 GB` disk), `finally:` partial-shard flush + `/kaggle/working/exp_d5_fallback` zero-loss fallback.
- **HF Output:** `gregoreesmaa/sheet-music-converter-omr` under `datasets/iter19/exp_d5_hwsim_v01010/`.
