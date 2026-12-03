# `2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full` — `hw-score-sim@49dd5c0` `v0.10.17` `VARIANCE.md` v3 + `T4` Full-Page Synthesis (`EXP-D9`)

- **Experiment ID:** `2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full` (`EXP-D9`)
- **Status:** `READY_TO_PUSH` (Kaggle CPU `gregoreesmaa/omr-exp-d9-hwsim-v01017-t4-full`, `0` GPU burn — push the moment `EXP-D8` finishes)
- **Priority:** `P0` (`Strategist-1 #3` + `VARIANCE.md` v3 `iter20` feed)
- **Primary Platform:** **Kaggle CPU** (`enable_gpu: false`, `enable_internet: true`, `0` GPU quota burn, `<= 10.8 h` soft time budget, `< 15 GB` disk in `/tmp`)
- **Predecessor:** `EXP-D8` (`hw-score-sim@af8aa87` `v0.10.14`, `50%` modern / `30%` T4 / `20%` dense polyphony)

## Hypothesis & Upgrades over `EXP-D8`

1. **Pinned `hw-score-sim` `v0.10.17` (`origin/main` @ `49dd5c0+`):**
   - `0.0` decorative overlays (`chord_symbols`, `overlay_persona`, `caret_callout`, `margin_annotations` hard-pinned off and asserted `== 0` per page).
   - Native handwritten Layer-3 `<harm>` (with harmony degrees & `N.C.`), `<reh>` (boxed/circled/letter rehearsal marks), and `<fb>` (figured bass) rendering with matching MusicXML export.
   - `v0.10.15`–`v0.10.17` realism: full-leaf preruling, archival binding guard, vertically-HP CCD tooth, warm iron-gall chroma, dense omitted-clef realism, and canonical row export.
2. **Latest `sheet-music-converter` (`master`) + `mscz-rs` (`main` @ `>= c404d1f`):**
   - Native `assembly-serialize bekern --full` (`<schema:full>`, **`747`-vocab** via `bekern_full.is_bekern_full_vocab_size`, Layer 0+1+2+3, including `N.C.` harmony support).
   - Validated per-page through Gate 5.3 (`<= 3,950` tokens on both heads, `0` OOV, `0` eval overlap, `BekernFullGrammarState(strict=False)`, UTF-8 round-trip).
3. **`VARIANCE.md` v3 `55%` Modern 20c–21c Era + Heavy `T4` Omitted-Clef (`4,500` pages = `6 × 750` shards):**
   - `modern_presets_20c21c`: **`55.0%` (`2,475` pages = `495` × 5 modern presets)** — squarely inside the `VARIANCE.md` v3 `50–65%` modern 20c–21c synth HW target.
   - `archival_cont_clef` (`T4`, `omit_continuation_clefs_keys=True`): **`30.0%` (`1,350` pages = `750` `cont_clef_sq` + `600` `cont_clef_chamber_vocal`)** — `2.5×` above the `VARIANCE.md` `T4 >= 12%` floor.
   - `archival_dense_polyphony`: **`15.0%` (`675` pages = `375` `dense_piano_2staff` + `300` `dense_choir_orch`)** with `120×` `dense_piano_2staff` oversampling.
   - Composer cap: `bach_chorales <= 14.5%` enforced live (`VARIANCE.md` `<= 15%` cap).
4. **Inline `65%` Photo / `35%` Clean Capture Parity (`--photo-prob 0.65`):**
   - Builds `photo-degrade` (`doc-photo-degrade`) alongside `assembly-serialize` and applies realistic phone-camera optics (`--profile phone-photo --strength 0.25..0.48 --scale-min 0.80 --max-width 1536 --coarsen-ink --coarsen-aging --fast-banks --cpu --format jpeg`) to `65%` of pages while keeping `35%` clean.
5. **100% 14-Field Canonical Row Schema (`VARIANCE.md §6.2`):**
   - Every manifest row includes all 14 canonical fields (`image`, `bekerns`, `layer_mask`, `domain`, `license`, `source_id`, `xml_ref`, `generator`, `capture`, `era`, `style`, `purpose`, `tier`, `orientation`) populated via `hw_score_sim.ml_export.to_canonical_row` plus surgical lineage metadata (`hw_sim_commit`, `mscz_rs_commit`, `photo_degrade_commit`, `layer3_counts`, `sp_1024`).
6. **Fresh Disjoint Seed & Fast HF Sync:**
   - `base_seed = 99000` (`exp_d9` hash namespace, completely disjoint from `EXP-D5/D6/D7/D8`).
   - `HF_XET_HIGH_PERFORMANCE=1` streaming `6 × 750`-page `.tar` shards directly to HF `datasets/iter20/exp_d9_hwsim_v01017_t4_full/`.

## Launch Command (once `EXP-D8` completes on Kaggle CPU)

```powershell
.\.venv\Scripts\kaggle.exe kernels push -p experiments/2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full/kaggle_kernel
```

## Quick Links
- Kaggle Kernel: `gregoreesmaa/omr-exp-d9-hwsim-v01017-t4-full` ([kaggle_kernel/run_exp_d9.py](kaggle_kernel/run_exp_d9.py))
- Kernel Metadata: [kaggle_kernel/kernel-metadata.json](kaggle_kernel/kernel-metadata.json)
- HF Dataset Target: `datasets/iter20/exp_d9_hwsim_v01017_t4_full/` (`exp_d9_hwsim_v01017_t4_full_shard_00..05.tar` + `manifest_shard_00..05.jsonl` + `manifest_exp_d9.jsonl` + `summary_exp_d9.json`)
- HF Run Ledger: `runs/2026-12-03T11-00-exp-d9-hwsim-v01017-t4-full.json`
