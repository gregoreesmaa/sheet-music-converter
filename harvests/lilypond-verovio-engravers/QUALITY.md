# Quality — `lilypond-verovio-engravers`

- **Quality Enum:** `SYNTHETIC_EXACT` *(for `Verovio`, `OSMD`, and `lilypond_pdmx_wave1` born-digital MusicXML renders; paired with `GOLD_AUTO_ALIGNED` for `mutopia_wave1` native LilyPond PDF ↔ `.ly`-converted MusicXML pairs)*

## Measured Quality & Verification Gates
- **Verovio (`6,594` in `v5`) & OSMD (`898` in `v5`):**
  - Born-digital exact GT: MusicXML → SVG/PNG rasterization (`verovio@6.4.1`, `osmd@1.8.x`) paired with exact per-page/per-system `bekern-full` compiled via `assembly-serialize.exe`.
  - `verovio_engraved_wave1` spans 5 SMuFL fonts (`Leipzig`, `Bravura`, `Gootville`, `Petaluma`, `Leland`), all 4 DPI buckets (`dpi_115_145`: `231`, `dpi_150_185`: `399`, `dpi_190_240`: `584`, `dpi_250_300`: `586`), `32.6%` landscape (`586 / 1,800`), and exact `65.0%` photo parity (`1,170 / 630`).
- **LilyPond Live (`lilypond_pdmx_wave1`, `1,100` in `v5`):**
  - Born-digital exact GT from curated PDMX (`1,076`), OpenScore Lieder (`23`), and Bach Chorales (`1`) across `505` verified works, all 4 DPI buckets (`207` / `247` / `351` / `295`), and exact `65.0%` photo parity (`715 / 385`).
- **Mutopia Native LilyPond (`mutopia_wave1`, `945` in `v5` / `1,095` on disk):**
  - Converted native `.ly` sources via dual-converter fallback (`python-ly`: `476` pieces, `ly-to-musicxml`: `149` pieces) and aligned against native Mutopia PDFs with strict bar-number/span/creator verification (`571 / 1,348 = 42.36%` piece pass rate; `161` HTTP 404, `19` unverified `dvips` creator, and `300+` `.ly` parse/span mismatches strictly rejected rather than guessed).
  - Eval-leakage audit: `29` eval-overlap Mutopia pieces excluded (`excluded_eval_leaks.json`), `0` post-filter overlap with `OMR-NorthStar v0.3` / `suite31_hw` (incl. `aloha-oe`).
- **Legacy Quarantine Note:** `iter15-lilypond-500` (`500` rows, `bekern-v2a`) is **excluded** from `v5` (`0` rows) due to legacy schema and `154` `openewld_jazz` rows.
