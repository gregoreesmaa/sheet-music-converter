# Quality — `openscore-lieder`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Metrics (`v5` Non-HW Slice: `2,436` rows)
- **Exact Symbolic Ground Truth:** 100% deterministic `bekern --full` targets compiled directly from verified CC0 `.mscx`/`.mscz`/`.mxl` scores via `mscz-rs` (`0` OCR or teacher-model noise).
- **Layer-3 Coverage:** **`2,436 / 2,436` (`100.0%`)** `layer_mask=15` (full L0 pitch/rhythm + L1 stems/beams/accidentals + L2 slurs/ties/tuplets + L3 lyrics, dynamics, hairpins, tempo, articulations).
- **File Integrity (`mscx-5000` Sanity Check):** 100% of `2,314` kept files verified valid XML (`<?xml` + `<museScore>`) or valid ZIP containing XML `.mscx`; `500/500` `big500` files verified byte-identical modulo CRLF→LF.
- **Legal & Eval Hygiene (`audit_hw_variance.py --strict`):**
  - **`0` EU-blocked lyricist works** (`lc6245973`, `lc6198815`, `lc6990723` verified absent).
  - **`0` eval-set leakage** against `test-works` (`168`), `gate20` (`14` upstream `lc*`), `suite31_hw`, and `OMR-NorthStar v0.3`.
- **Optical & Engraver Diversity:** Spans 4 independent engraving engines (`MuseScore 4`, `Verovio 6.4.1`, `OSMD 1.8.x`, `LilyPond 2.24.4`), multiple SMuFL music fonts, and `58.66%` phone-photo (`doc-photo-degrade`) vs `41.34%` clean scans.
- **Known Caveats:**
  - `361` StringQuartets (`sq*`) printed rows in `v5` inherit the legacy `source_id="t32farm_lieder"` tag from the joint `T3.2` render farm (separated by stem regex here and attributed to `openscore-string-quartets`).
  - Heavily 19th-century (`94.13%` `19c`), so its `v5` printed share is intentionally capped to preserve `VARIANCE.md v5` era balance.
