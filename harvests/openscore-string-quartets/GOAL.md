# Goal — `openscore-string-quartets`

## Objective
Harvest, isolate from evaluation sets, and render the complete **OpenScore StringQuartets** corpus (`https://github.com/OpenScore/StringQuartets`, plus sibling `malerlab_ossq_omr` derivatives) as a commercial-clean (`CC0-1.0`) printed multi-staff chamber corpus with **100% exact `bekern --full` ground truth** (`L0+L1+L2+L3`), specifically covering 4-staff string quartet layouts (`T4_quartet_satb`), alto clef (`clef-C-3`), bass/treble cross-staff bowing/articulations, and multi-movement chamber engraving.

## Target Characteristics (`VARIANCE.md v5`)
- **Domain & Role:** Core `printed` 4-staff chamber/string-quartet (`T4_quartet_satb`) and `clef-C-3` (viola) coverage — directly closing the historical `big500` `0%` string-quartet blind spot — plus upstream CC0 symbolic source pool feeding `hw-score-sim-synth` (`cont_clef_sq`, `2,918` `hw_sim` rows in `v5`) and `openscore-hw-matches` (`real_hw_gold`).
- **Eval Isolation (`sq-stage-exclusion-report.json`):** Strict work-level exclusion of all `26` eval/test scores (`24` `test-works` + `3` `gate20` `sq*` works: `sq7070319`, `sq7070781`, `sq8438915`, union `26`) plus `suite31_hw` and `OMR-NorthStar v0.3` (`mozart-k458`, etc.).
- **Optical & Capture Parity:** Multi-font MuseScore 4 engraving (`Petaluma`, `Emmentaler`, `Gonville`, `Bravura`, `Leland`) + `doc-photo-degrade` phone-photo parity (currently `22.6%` photo in printed `v5` slice — candidate for higher photo ratio on future printed re-renders).
