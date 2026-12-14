# Progress — `lilypond-verovio-engravers`

## Timeline & Completed Milestones
1. **Early Multi-Engraver Pilots (`iter10` & `iter15`, `2026-11`):**
   - `uni-verovio-iter10` (`3,005` on disk) + `uni-verovio-spacing-iter10` (`1,002` on disk) → `120` rows retained in `v5` (`81` + `39`).
   - `uni-osmd-iter10` (`1,313` on disk) + `uni-osmd-spacing-iter10` (`556` on disk) → `42` rows retained in `v5` (`34` + `8`).
   - `iter15-lilypond-500` (`500` pages from `302` works via `LilyPond 2.24.4`, `50%` landscape): legacy `bekern-v2a` pilot; **`0` rows carried into `v5`** (legacy schema + contained `154` `openewld_jazz` rows excluded under commercial-clean rules).
2. **`rerender_full` Multi-Engraver Core (`2026-12-01..03`):**
   - `rerender_full_v1_verovio` (`verovio@6.4.1`): **`4,700`** rows (+ `23` empty-source `verovio@6.4.1`) certified in `v5` (`3,325` photo / `1,375` clean).
   - `rerender_full_v1_osmd` (`osmd@1.8.x`): **`853`** rows (+ `3` empty-source `osmd@1.8.x`) certified in `v5` (`617` photo / `236` clean).
3. **`verovio_engraved_wave1` (`2026-12-05`):** Rendered **`1,800`** pages across **`762`** verified works and 5 SMuFL fonts (`Leipzig` `375`, `Bravura` `373`, `Gootville` `360`, `Petaluma` `348`, `Leland` `344`; `1,170` photo / `630` clean; `586` landscape) in `357.82 s` → **`1,751`** certified in `v5` (`1,692` PDMX curated + `54` OpenScore Lieder + `5` Bach Chorales).
4. **`lilypond_pdmx_wave1` (`2026-12-05`):** Rendered **`1,100`** `LilyPond` pages across **`505`** verified works (`715` photo / `385` clean; all 4 DPI buckets) in `1,491.73 s` → **`1,100`** (`100%`) certified in `v5` (`1,076` PDMX curated + `23` OpenScore Lieder + `1` Bach Chorale; `domain="pre_engraved"`).
5. **`mutopia_wave1` (`2026-12-05..06`):** Processed `1,348` Mutopia Project catalog works (`571` succeeded = `42.36%` piece pass rate via `python-ly` [`476`] / `ly-to-musicxml` [`149`]; `29` eval leaks excluded) → **`1,095`** verified native LilyPond PDF pages (`702` photo / `393` clean) → **`945`** certified in `v5` (`539` unique works, `595` photo / `350` clean).
6. **Queued Next Wave — `EXP-D22` (`2026-12-06`, `PLAN.md`):** Planned CPU harvest of remaining Mutopia `.ly`+PDF works + CPDL-PD Finale/Sibelius/Dorico pairs (`D2-12` `score-render` native `musicxml2ly` hook deferred post-goal).
