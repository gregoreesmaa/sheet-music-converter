# Goal — `openscore-orchestra`

## Objective
Harvest, legally verify, and render the **OpenScore Orchestra** corpus (curated under the OpenScore initiative and hosted via Mark Gotham's `Hauptstimme` / `When-in-Rome` orchestral collections, `~96–100+` transcribed multi-movement orchestral full scores) as a commercial-clean (`CC0-1.0`) **`T6_large_band_orch`** (`8–24` staves) full-page OMR corpus with **100% exact `bekern --full` ground truth** (`L0+L1+L2+L3`).

## Target Characteristics (`VARIANCE.md v5`)
- **Domain & Role:** High-density `printed` (MuseScore 4 / Verovio / LilyPond) and cutaway orchestral full scores (`8–24` staves, landscape & portrait), directly strengthening `VARIANCE.md v5` Cutaway Vocal & Orchestral (`>= 2.0%` corpus) and `T6_large_band_orch` quotas without relying exclusively on `PDMX` curated orchestral subsets (`i24_orch_8_12_pdmx_curated` / `i24_orch_6_7_pdmx_curated`).
- **Secondary Symbolic Reuse:** Feed verified `CC0-1.0` orchestral MusicXML/MSCX scores into `hw-score-sim-synth` (`dense_choir_orch` / `EXP-D31`) and `doc-photo-degrade` (`65/35` photo/clean parity).
- **Eval Isolation:** Screen all works against the Global EvalBlocklist (`OMR-NorthStar v0.3`, `suite31_hw`, `gate20`) and enforce `composer_death_year <= 1950` before manifest promotion.
