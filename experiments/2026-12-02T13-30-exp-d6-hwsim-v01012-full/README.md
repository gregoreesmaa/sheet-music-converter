# `2026-12-02T13-30-exp-d6-hwsim-v01012-full` — `hw-score-sim@c6d7f06` Native `bekern --full` Full-Page Synthesis (`EXP-D6`)

- **Experiment ID:** `2026-12-02T13-30-exp-d6-hwsim-v01012-full` (`EXP-D6`)
- **Status:** `COMPLETED — PROMOTE -> iter19 Stage 2` (`4,106 / 4,500` native `bekern --full` HW pages, `layer_mask=15` `73.48%`, Kaggle CPU `gregoreesmaa/omr-exp-d6-hwsim-v01012-full`, `0` GPU burn; see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P0`
- **Primary Platform:** **Kaggle CPU** (`enable_gpu: false`, `0` GPU quota burn, `<= 11 h` soft time budget, `< 5 GB` disk footprint)
- **Predecessor:** `EXP-D5` (`3,887` `hw-score-sim` `v0.10.10` `--v2` pages, `PROMOTE`)

## Hypothesis & Upgrades over `EXP-D5`
1. **Latest `hw-score-sim` (`main` @ `c6d7f06+`):** Round 18 `v0.10.11` realism + Fixer X4 visual-to-MusicXML parity (`C-1`/`C-2`/`C-4`/`F-3` clefs, `8va`/`8vb` ottavas, 6 articulations, multi-`<words>`, `<time symbol>`, dynamics, and `_STROKE_FONT` Unicode diacritics).
2. **Native `assembly-serialize bekern --full` (`<schema:full>`, `746`-vocab, Layer 0+1+2+3):** Built from `mscz-rs@944aee5+` and invoked strictly on each page's re-exported per-system MusicXML (`<schema:full>` on `s00`, stripped on `s01+`), validated through Gate 5.3 (`encode_bekern_full_sequence`, `<= 3950` tokens on both heads, `0` OOV, `BekernFullGrammarState(strict=False)`, UTF-8 round-trip).
3. **Hard-pinned decorative text suppression (PLAN.md Hardened v3 §2.3):**
   - `chord_symbols_prob = 0.0`
   - `annotation_persona = "none"`
   - `overlay_density = 0.0`
   - `caret_callout_prob = 0.0`
   - `margin_annotations_prob = 0.0`
   - Hard runtime assert on every page that `manuscript_summary["counts_by_layer"]` has `0` entries for `chord_symbols`, `overlay_persona`, and `caret_callout`.
4. **Exact `_STROKE_FONT` & `<metronome>` parity gate:**
   - Every character of emitted Layer-3 text (after stripping structural anchors `v=<N>` / `@<N>`, ligature expansion, NFKD base decomposition matching `renderer.py`, and `.lower()`) is checked against `set(_STROKE_FONT.keys()) | {" "}`, and every page is checked for flattened `<metronome>` (`q = 120` / `quarter=60` or `<metronome>` XML).
   - Pages with any unrendered Layer-3 glyph or flattened metronome receive `layer_mask = 14` (`0b1110`, L3 CE loss masked); clean pages receive `layer_mask = 15` (`0b1111`).
5. **Full surgical provenance on every row:** `source_score`, `source_sha256`, `page_idx_1based`, `measure_ranges`, `hw_sim_commit`, `mscz_rs_commit`, `bekern_version: "full"`, `layer_mask`, `layer3_counts`, `domain: "synth_hw"`.
6. **Fixes `EXP-D5`'s `dense_piano_2staff` queue exhaustion:** Oversampling raised from `14x` to `40x` so all `4,500 / 4,500` pages (`6` shards × `750` pages) complete cleanly.

## Quick Links
- Kaggle Kernel: `gregoreesmaa/omr-exp-d6-hwsim-v01012-full` ([kaggle_kernel/run_exp_d6.py](kaggle_kernel/run_exp_d6.py))
- HF Dataset Target: `datasets/iter19/exp_d6_hwsim_v01012_full/` (`exp_d6_hwsim_v01012_full_shard_00..05.tar` + `manifest_shard_00..05.jsonl` + `manifest_exp_d6.jsonl` + `summary_exp_d6.json`)
- HF Run Ledger: `runs/2026-12-02T13-30-exp-d6-hwsim-v01012-full.json`
