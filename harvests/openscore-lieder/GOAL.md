# Goal — `openscore-lieder`

## Objective
Harvest, deduplicate, legally vet, and render the complete **OpenScore Lieder** corpus (`https://github.com/OpenScore/Lieder`) as a commercial-clean (`CC0-1.0`) printed & multi-engraver (`MuseScore 4`, `Verovio`, `OSMD`, `LilyPond`) full-page OMR training corpus with **100% exact `bekern --full` ground truth** (`L0+L1+L2+L3`), specializing in 19th-century voice+piano (`T5_vocal_ensemble` / `T3_keyboard`) layouts, lyrics, beams, dynamics, and expressive markings.

## Target Characteristics (`VARIANCE.md v5`)
- **Domain & Role:** Primary `printed` (and `pre_engraved` / multi-engraver) voice+piano vocal-score backbone, plus upstream CC0 symbolic score pool feeding `hw-score-sim-synth` (`hw_sim`) and `openscore-hw-matches` (`real_hw_gold`).
- **Capture & Optical Parity:** Clean engraving + `doc-photo-degrade` phone-photo parity (`~60/40` photo/clean in `v5`), multi-font engraving (`Bravura`, `Leland`, `Petaluma`, `Emmentaler`, `Gonville`, `Gootville`, `Leipzig`), and multi-engraver diversity.
- **Legal Hygiene (`DATA_PROVENANCE_AND_LEGALITY.md`):** Strict dual-jurisdiction EU/US `life+70` enforcement (`composer_death_year <= 1950` AND `lyricist_death_year <= 1950`), permanently purging the 3 post-1950 EU-copyrighted lyricist works (`lc6245973`, `lc6198815`, `lc6990723`).
- **Eval Isolation:** Zero overlap with `test-works` (`168`), `gate20` upstream `lc*` works (`14`), `suite31_hw`, and `OMR-NorthStar v0.3`.
