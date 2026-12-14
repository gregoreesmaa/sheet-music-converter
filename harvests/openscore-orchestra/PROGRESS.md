# Progress — `openscore-orchestra`

## Current Status (2026-12-14)
- **Cloned & Mined Wave 1 on CPU (`$0 / 0 CU`, 2026-12-14):**
  - Cloned `https://github.com/MarkGotham/Hauptstimme` (`--depth 1`) into `D:\tmp\mined_2026_12_14\openscore_orchestra\`.
  - Audited upstream `LICENSE` (**`MIT License`**, `Copyright (c) 2025 Mark Gotham`, commercial-clean under `VARIANCE.md v5`) and all score files:
    - **`96` `.mscz`** orchestral movements, **`96` full-score `.mxl`** (`+ 96` `_melody.mxl` = `192` total `.mxl`), `0` parse errors.
    - **Staff distribution (`96` full scores):** **`88` movements with `>= 8` staves** (`T6_large_band_orch`), `8` movements with `3–7` staves; `min=3`, `median=18`, `max=44` staves (e.g., Lili Boulanger *D'un matin de printemps* `44` staves, Beethoven Op.125/4 `36` staves, Amy Beach Op.32 `27` staves, Bruckner WAB 105 `25` staves).
    - **Composers (`100%` `death_year <= 1950`):** Bach (`30`, d. 1750), Beethoven (`37`, d. 1827), Brahms (`17`, d. 1897), Bruckner (`5`, d. 1896), Amy Beach (`4`, d. 1944), Lili Boulanger (`1`, d. 1918), Haydn (`1`, d. 1809), Schubert (`1`, d. 1828).
  - **Wave 1 CPU Mining (`D:\tmp\mined_2026_12_14\mine_digital_sources.py`, Verovio 6.4.1 + `resvg_py` + `assembly-serialize.exe bekern --full`, 4 engraving fonts `Leipzig`/`Bravura`/`Gootville`/`Petaluma`):**
    - **`96 / 96` movements mined (`100%` pass rate)** -> **`427` verified ready-to-train `(PNG + MusicXML + per-system bekern-full)` pages** on disk (`426 / 427` within `<= 3,950` tokens/page, `0` missing files).
- **Not yet merged into `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`** (ready for `doc-photo-degrade` `65/35` photo pass + `audit_hw_variance.py` + `iter32` manifest promotion).

## Next Steps
1. Optionally run full-page exhaustion (`--sources openscore_orchestra --full`) to render remaining interior pages beyond the first 4–5 pages per movement (most movements span 15–46+ pages).
2. Apply `doc-photo-degrade` (`65/35` photo/clean parity) and run `tmp-train/mvd/audit_hw_variance.py --strict --v5-10d --require-legal-chain` + EvalBlocklist check before promoting into `iter32` training manifest.
