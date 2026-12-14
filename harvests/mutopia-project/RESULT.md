# Result — `mutopia-project`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Stage / Artifact | Count | Details / Breakdown | Status |
|---|---:|---|---|
| **Full Mutopia `.ly` Catalog Scanned** | **`2,305`** dirs | `1,115` PD + `262` CC-BY (`1,377` clean); rejected `822` CC-BY-SA, `9` unk, `97` other | Audited (`pilot_summary.json`) |
| **Eval-Filtered Wave 1 Target Pool** | **`1,348`** pieces | `1,377` clean minus `29` eval-blocklist overlaps (`excluded_eval_leaks.json`) | Cataloged (`mutopia_catalog_1377.json`) |
| **Wave 1 Verified Native PDFs (`mutopia_wave1_engraved.jsonl`)** | **`1,095`** pages | `571` pieces (`42.36%` pass); `702` photo (`64.11%`) / `393` clean (`35.89%`); `2,334` PDFs cached | On disk (`D:\tmp\mutopia_wave1\`) |
| **Wave 2 CPU `.ly` Exhaustion (`D:\tmp\mined_2026_12_14\mined\mutopia_project\`)** | **`393`** pages | **`122 / 584` remaining `.ly` pieces** mined via `ly.musicxml` + Verovio (`462` failed `ly.musicxml`); `100%` within `<= 3,950` tok, `0` missing files (`194` `T3_keyboard`, `98` `T4_quartet_satb`, `53` `T1_solo`, `40` `T6_large_band_orch`, `8` `T5_ensemble`) | Ready for `doc-photo-degrade` (`65/35`) + `iter32` |
| **Certified `v5` SFT Slice (`uni_fullpage_v3_140m_v5.jsonl`)** | **`945`** rows | `100%` `domain=pre_engraved`, `engraver=lilypond` (`1,034` rows in `iter29`) | **ACTIVE IN `v5` SFT** |
| **Unrecovered Commercial-Clean `.ly` Reserve (`EXP-D22`)** | **`462`** pieces | Failed `ly.musicxml` converter (`455` `convert_failed:ly`, `7` `no_valid_pages`); requires local LilyPond 2.24.4 / `ly-to-musicxml` fallback | Queued for `EXP-D22` |

## Certified `v5` Slice Breakdown (`945` rows)
- **Era Breakdown:** `<=18c`: **`596`** (`63.07%`) · `19c`: **`315`** (`33.33%`) · `20c_21c`: **`34`** (`3.60%`) · `unknown`: **`0`**.
- **Capture Parity:** `photo`: **`595`** (`62.96%`) · `clean`: **`350`** (`37.04%`).
- **License Breakdown:** `PDM 1.0`: **`837`** (`88.57%`) · `CC-BY (3.0)`: **`61`** (`6.46%`) · `CC-BY (2.5)`: **`35`** (`3.70%`) · `CC-BY 4.0`: **`12`** (`1.27%`).
- **Complexity Tiers:** `T3_keyboard`: **`521`** (`55.13%`) · `T1_solo`: **`214`** (`22.65%`) · `T5_ensemble`: **`125`** (`13.23%`) · `T4_quartet_satb`: **`85`** (`8.99%`).

## Why `PARTIAL_ACTIVE`
`571` pieces (`1,095` pages on disk; `945` rows certified in `v5` SFT) are already harvested and active as genuine pre-engraved LilyPond training data, while `777` commercial-clean `.ly` pieces (`57.6%` of the eligible pool) remain untapped due to upstream PDF 404s and `.ly`→MusicXML converter edge cases (`EXP-D22`).
