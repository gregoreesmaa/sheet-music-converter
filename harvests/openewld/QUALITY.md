# Quality — `openewld`

- **Quality Enum:** `SYNTHETIC_EXACT` *(502 symbolic `.mxl` jazz/pop lead sheets rendered via `musescore-batch` with exact SVG/MusicXML/JSON ground-truth twins — `671` PNGs, zero stubs; quarantined strictly on EU `life+70` copyright grounds, not rendering or label quality)*

## Measured Quality & Verification
- **Render Yield:** `502 / 502` (`100.0%`) rendered cleanly via `musescore-batch` under the `--require-backend` stub-poison guard (`43ba7ea`).
- **Artifacts per Work:** `671` PNGs + `671` SVGs (`~1.34` pages/lead-sheet average) + `502` JSON metadata sidecars + `502` `.musicxml` files (`2,346` files in `renders/`).
- **Notation Coverage:** Verified real engraving containing chord symbols, volta brackets, and vocal lyrics (`lead-sheet`, `jazz-standards`, `chord-symbols` strata).
- **Training Eligibility:** **Ineligible (`0` rows)** until/unless a per-work metadata audit cryptographically verifies `composer_death_year <= 1950` **AND** `lyricist_death_year <= 1950` for an eligible subset.
