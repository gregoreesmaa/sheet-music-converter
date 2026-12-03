# `2026-12-03T06-00-exp-d8-hwsim-v01014-full` — `hw-score-sim@af8aa87` Round-21 `v0.10.14` Native `bekern --full` Full-Page Synthesis (`EXP-D8`)

- **Experiment ID:** `2026-12-03T06-00-exp-d8-hwsim-v01014-full` (`EXP-D8`)
- **Status:** `QUEUED / RUNNING` (Kaggle CPU `gregoreesmaa/omr-exp-d8-hwsim-v01014-full`, `0` GPU burn)
- **Priority:** `P0` (`PLAN_48H.md` `Plan-07` + `VARIANCE.md` `iter20` feed)
- **Primary Platform:** **Kaggle CPU** (`enable_gpu: false`, `enable_internet: true`, `0` GPU quota burn, `<= 10.8 h` soft time budget, `< 15 GB` disk in `/tmp`)
- **Predecessor:** `EXP-D7` (`4,500 / 4,500` `hw-score-sim@08f5148` native `bekern --full` pages, `layer_mask=15` `71.91%`, `8.97 h`, `PROMOTE -> iter19 Stage 2 / iter20`)

## Hypothesis & Upgrades over `EXP-D7`
1. **Pinned `hw-score-sim` `v0.10.14` (`origin/main` @ `af8aa87+`):** RISM `patch_gray 0.6942`, `stdFD 7.93`, ALLC `rgb 0.8014`, `bin 0.7644` — 2-tap CCD scanline HF tooth, trimmed mid-freq mottle, fuller stroke mass, organic scanner-bed framing, 20c/21c border parity, anisotropic post-PSF tooth, barline slant, and full-leaf blank ruling.
2. **Latest `sheet-music-converter` (`master`) + `mscz-rs` (`main` @ `>= 8d9dae1`):** Native `assembly-serialize bekern --full` (`<schema:full>`, `746`-vocab, Layer 0+1+2+3) validated per-page through Gate 5.3 (`<= 3,950` tokens on both heads, `0` OOV, `0` eval overlap, `BekernFullGrammarState(strict=False)`, UTF-8 round-trip).
3. **`VARIANCE.md` `>= 50%` 19c–21c Modern Era + Strong `T4` Multi-Staff Coverage (`4,500` pages = `6 × 750` shards):**
   - `modern_presets_20c21c`: **`50.0%` (`2,250` pages = `450` × 5 modern presets)** — meets `VARIANCE.md` `>= 50%` 19c–21c synth HW floor.
   - `archival_cont_clef` (`T4`, `omit_continuation_clefs_keys=True`): **`30.0%` (`1,350` pages = `750` `cont_clef_sq` + `600` `cont_clef_chamber_vocal`)** — `2.5×` above the `VARIANCE.md` `T4 >= 12%` floor.
   - `archival_dense_polyphony`: **`20.0%` (`900` pages = `500` `dense_piano_2staff` + `400` `dense_choir_orch`)** with `120x` `dense_piano_2staff` oversampling.
   - Composer cap: `bach_chorales <= 14.5%` enforced live (`VARIANCE.md` `<= 15%` cap).
4. **Inline `65%` Photo / `35%` Clean Capture Parity (`--photo-prob 0.65`):**
   - Builds `photo-degrade` (`doc-photo-degrade`) alongside `assembly-serialize` and applies realistic phone-camera optics (`--profile phone-photo --strength 0.25..0.48 --scale-min 0.80 --max-width 1536 --coarsen-ink --coarsen-aging --fast-banks --cpu --format jpeg`) to `65%` of pages while keeping `35%` clean (`capture_mode: "photo" | "clean"`, `is_photo: bool` recorded per row).
5. **Fresh Disjoint Seed & Fast HF Sync:**
   - `base_seed = 88000` (`exp_d8` hash namespace, completely disjoint from `EXP-D5/D6/D7`).
   - `HF_XET_HIGH_PERFORMANCE=1` streaming `6 × 750`-page `.tar` shards directly to HF `datasets/iter20/exp_d8_hwsim_v01014_full/`.
6. **Hard-Pinned Decorative Text Suppression & `_STROKE_FONT` / `<metronome>` Parity Gate:**
   - Same strict `0` decorative-text assert (`chord_symbols`, `overlay_persona`, `caret_callout`, `margin_annotations`) and `layer_mask = 15` vs `14` audit as `EXP-D7`.

## Quick Links
- Kaggle Kernel: `gregoreesmaa/omr-exp-d8-hwsim-v01014-full` ([kaggle_kernel/run_exp_d8.py](kaggle_kernel/run_exp_d8.py))
- HF Dataset Target: `datasets/iter20/exp_d8_hwsim_v01014_full/` (`exp_d8_hwsim_v01014_full_shard_00..05.tar` + `manifest_shard_00..05.jsonl` + `manifest_exp_d8.jsonl` + `summary_exp_d8.json`)
- HF Run Ledger: `runs/2026-12-03T06-00-exp-d8-hwsim-v01014-full.json`
