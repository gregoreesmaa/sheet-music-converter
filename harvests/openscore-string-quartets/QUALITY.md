# Quality — `openscore-string-quartets`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Metrics (`v5` Non-HW Slice: `549` rows)
- **Exact Symbolic Ground Truth:** 100% deterministic `bekern --full` targets compiled directly from verified CC0 `.mscx`/`.mscz`/`.mxl` scores via `mscz-rs` (`0` OCR or teacher-model noise).
- **Layer-3 Coverage:** **`549 / 549` (`100.0%`)** `layer_mask=15` (full L0+L1+L2+L3 including `clef-C-3` viola alto clef, slurs, dynamics, articulations, and multi-staff synchronization).
- **File Integrity (`mscx-5000` Sanity Check):** `196 / 196` (`100%`) files verified valid XML (`<?xml` + `<museScore>`) or valid ZIP containing XML `.mscx`; `0` duplicates against `big500` or Lieder.
- **Eval Isolation (`sq-stage-exclusion-report.json` + `audit_hw_variance.py --strict`):**
  - All `26` eval/test quartet works (`24` `test-works` + `3` `gate20` `sq*` works) strictly excluded at work level; **`0` eval-set leakage** against `suite31_hw`, `gate20`, and `OMR-NorthStar v0.3`.
- **Known Metadata & Balance Caveats (Non-Blocking):**
  - **Legacy `source_id` Tagging:** `361` printed `sq*` rows from the joint `T3.2` farm carry `source_id="t32farm_lieder"` in `v5` (identifiable cleanly via `sq\d+` image filenames such as `sq7313978_Petaluma-7_*.jpg`).
  - **Printed Photo Ratio & Engraver Diversity:** Printed slice is `77.41%` clean / `22.59%` photo and `100%` MuseScore 4 (multi-font: `Petaluma`, `Emmentaler`, `Gonville`, `Bravura`, `Leland`); future printed re-renders can add `Verovio`/`LilyPond` and bump photo ratio toward `65%`.
  - **Legacy `tier` Labeling on Parts:** Single-instrument part sheets and multi-movement extracts carry legacy `T1_solo` (`77`) / `T3_keyboard` (`123`) / `T5_vocal_ensemble` (`289`) labels alongside `T4_quartet_satb` (`60`), whereas downstream `hw_sim` rows (`2,918`) are `100%` `T4_quartet_satb`.
