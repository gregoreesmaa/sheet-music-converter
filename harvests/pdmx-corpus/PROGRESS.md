# Progress — `pdmx-corpus`

- **2026-11-18..19 (Bulk Acquisition & Quota Census):**
  - Downloaded Zenodo v8 record `14984509` (`mxl.tar.gz` `1.89 GB`, `PDMX.tar.gz` `2.43 GB`, `subset_paths.tar.gz` `30.3 MB`) to `D:\tmp\corpus10x\pdmx\`. Corrected earlier v5 symbolic-only finding (`14004826` superseded): verified `254,035` valid `.mxl` files on disk (`254,077` `no_license_conflict`, `102,635` deduplicated, `13,187` `rated_deduplicated`).
  - Completed header census on `13,370` rated-sample files (`0` errors; `9,812` single-staff, `1,758` 2-part, `947` 3–4-part, `450` 5+-part, `1,351` volta endings, `1,208` odd-meter `5/8`+`7/8` segments) and locked `D:\tmp\corpus10x\pdmx\quota_recipe.json`.
- **2026-11-25 (`corpus100k` Streaming Quota Pull):**
  - `tmp-train/mvd/pull_corpus100k.py` streamed `mxl.tar.gz`, parsed `102,595` deduplicated + `no_license_conflict` records into `D:\tmp\corpus100k\cache\pdmx_meta.jsonl` (`130.1 MB`), and selected **`50,073` quota-balanced PDMX units** (`50.07%` of `100,000`) into `D:\tmp\corpus100k\corpus100k_manifest.jsonl` with `0` eval-blocklist hits and `0` license audit failures.
- **2026-11-26..2026-12-06 (Multi-Engraver & `Font10x` Render Waves):**
  - Rendered PDMX across four distinct engraving engines:
    - **MuseScore 4.4 / 4.7.7:** `pdmx_quota_renders` (`782` in `v5`), `Font10x` `font10x_wave_{a,b,c}` (`899` on disk / `869` in `v5`), `font10x_overnight_7k` (`7,000` on disk / `6,788` in `v5`), and `bigband_jazz` (`343` on disk / `332` in `v5`).
    - **Verovio 6.4.1:** `verovio_wave1_pdmx_curated` (`1,692` in `v5` across 5 fonts: Leipzig, Bravura, Gootville, Leland, Petaluma) + `uni_verovio*_iter10` (`103` in `v5`).
    - **GNU LilyPond 2.24.4:** `D:\tmp\lilypond_pdmx_wave1\` (`1,100` pages / `505` works; `1,076` `lilypond_pdmx_w1_pdmx_curated` + `24` OpenScore/Bach in `v5`).
    - **OSMD 1.8.x:** `uni_osmd*_iter10` (`34` in `v5`).
- **2026-12-13..14 (`v5` Certified Manifest Integration):**
  - **`11,701` PDMX-sourced rows** (`20.05%` of `58,352`) certified `EXIT 0` in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`12,034` rows in `D:\tmp\uni_fullpage_iter29.jsonl`).
