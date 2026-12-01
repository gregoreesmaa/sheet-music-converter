# PLAN — `2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500` (`EXP-D3`)

## 1. Platform Chosen & Rationale
- **Kaggle CPU** (`enable_gpu: false`, `0` GPU quota burn, `<= 11 h` soft deadline via `--max-minutes 650`).
- Reuses the already-uploaded pre-filtered permissive score pool on HF (`datasets/iter17a/exp_d2_source_scores_pool.tar.gz`, `5,500` scores) and builds `assembly-serialize` on-kernel from `sheet-music-converter` + `mscz-rs` while cloning latest `hw-score-sim` `main` (`v0.10.4` `9b8da40`+).
- Incorporates `EXP-D2` resilience lessons: `spawn` multiprocessing, `OMP=1` single-threaded BLAS per worker, `max_tasks_per_child=15`, `max_pool_restarts=100` (raised from `25` after `EXP-D2` stopped at `3,475` pages), incremental `750`-page `.tar` shard upload + local cleanup (`disk < 3 GB`), and `finally:` partial-shard flush.

## 2. Identifiers for Follow-Up Queries
- **Kaggle Kernel:** `gregoreesmaa/omr-exp-d3-hwsim-v0104` (`title == slug`, `is_private: true`, `enable_gpu: false`)
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`, `repo_type="dataset"`):**
  - Source pool (reused): `datasets/iter17a/exp_d2_source_scores_pool.tar.gz`
  - Shards: `datasets/iter17a/exp_d3_hwsim_v0104/exp_d3_hwsim_v0104_shard_00.tar` .. `_05.tar` (`750` pages each)
  - Manifest: `datasets/iter17a/exp_d3_hwsim_v0104/manifest_exp_d3.jsonl`
  - Summary: `datasets/iter17a/exp_d3_hwsim_v0104/summary_exp_d3.json`
  - Run ledger: `runs/2026-12-01T18-10-exp-d3-v0104-contclef-modern-4500.json`

## 3. Target Composition (`4,500` Pages Total)
- **Cluster A (`cont_clef_omit_archival` — `2,250` pages):**
  - Every page rendered with `omit_continuation_clefs_keys=True` (`hw-score-sim` `v0.10.4`+) and gated on `len(nonblank_systems) >= 2` so continuation-system omission is genuinely active on every page while GT `bekern` preserves active clef & key context.
  - **`cont_clef_sq` (`1,125` pages):** 4-staff string quartets & chamber oblong scores (`openscore_sq`, `pdm_openscore_sq`, plus chorales/chamber fallback) with `dense_quartet` / `compact_oblong_12` / `oblong_12` archival layouts.
  - **`cont_clef_dense` (`1,125` pages):** Dense 6–10 staff portrait & oblong piano/lieder/choral archival scores (`dense_archival_16`, `dense_archival_18`, `compact_14/16/18`, `compact_oblong_12`).
- **Cluster B (`modern_presets_20c21c` — `2,250` pages):**
  - Balanced evenly (`450` pages each) across all 5 `hw_score_sim.modern_presets` styles with `jitter=True`:
    1. `modern_pencil_hb` (`450`)
    2. `modern_ballpoint_blue` (`450`)
    3. `modern_ballpoint_black` (`450`)
    4. `modern_fineliner_jazz` (`450`)
    5. `modern_rehearsal_annotated` (`450`)
  - Diverse portrait (80%) and landscape (20%) modern manuscript pages across all permissive pools.

## 4. Invariants & Verification Gates
- **0 Eval Overlap:** Runtime `EVAL_FORBIDDEN_SUBSTRINGS` blocklist (`suite31`, `suite31_hw`, `gate20`, `northstar`, `hw-mozart-k458`, all `suite31_hw` autograph stems).
- **0 OOV & Exact Barlines:** Canonicalized via `bekern_canon`, verified `0` OOV against `web/models/iter15/vocab.json`, exact `bar` count == measure count per system.
- **Local CPU Smoke Test:** 2 pages (`1` Cluster A with `omit_continuation_clefs_keys=True` + `1` Cluster B modern preset) verified locally on CPU (`CUDA_VISIBLE_DEVICES=""`) before Kaggle push.
- **PROMOTE Gate:** `>= 3,500` verified pages (target `4,500`) uploaded with valid `manifest_exp_d3.jsonl` and `summary_exp_d3.json`, `0` OOV, `0` eval overlap -> ready for `iter17b`.
