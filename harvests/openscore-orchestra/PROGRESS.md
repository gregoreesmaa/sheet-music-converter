# Progress — `openscore-orchestra`

## Current Status
- **Not yet cloned, downloaded, rendered, or ingested (`0` files on disk, `0` rows in manifests).**
- Earlier bulk `.mscx` acquisition (`data-gen/score-corpus/mscx-5000/SOURCES.md`, `2026-10-24`) harvested `OpenScore/Lieder` and `OpenScore/StringQuartets` only; `OpenScore Orchestra` (`MarkGotham/Hauptstimme` / OpenScore orchestral collection) was not yet mirrored.
- Existing `T6_large_band_orch` (`8–24` staves) printed orchestral training rows (`D:\tmp\iter24_orchestral_boost\`, `i24_orch_8_12_pdmx_curated`, `i24_orch_6_7_pdmx_curated`) are sourced exclusively from `PDMX`, leaving `openscore-orchestra` completely untapped.

## Planned Next Steps
1. Clone `https://github.com/MarkGotham/Hauptstimme` (and verify upstream OpenScore Orchestra score tree + `LICENSE` / `CC0-1.0` legal code) into `D:\tmp\openscore-orchestra\`.
2. Audit every work against `DATA_PROVENANCE_AND_LEGALITY.md` (`composer_death_year <= 1950`, zero `©` markers, 14-field legal chain) and the Global EvalBlocklist (`OMR-NorthStar v0.3`, `suite31_hw`, `gate20`).
3. Compile exact `bekern --full` ground truth via `mscz-rs` (`<= 3,950` tokens/head check; cutaway/system-density filtering) and render multi-engraver (`MuseScore 4` + `Verovio` + `doc-photo-degrade` `65/35` photo/clean) on free CPU (`$0 / 0 CU`).
4. Audit with `tmp-train/mvd/audit_hw_variance.py --strict --v5-10d --require-legal-chain` before promoting into the next training manifest.
