# Result — `openscore-orchestra`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Acquisition & Training Funnel

| Stage | Count | Scope / Notes |
|---|---:|---|
| Upstream Corpus (`MarkGotham/Hauptstimme` / OpenScore Orchestra) | **`96` orchestral movements** | `96` `.mscz` + `96` full `.mxl` (`+ 96` `_melody.mxl`); `88` with `>= 8` staves (`min=3`, `median=18`, `max=44`); `MIT License`; `8` composers (`100%` `death_year <= 1950`) |
| Cloned on Disk (`D:\tmp\mined_2026_12_14\openscore_orchestra\`) | **`96` movements (`100%`)** | Cloned `2026-12-14` (`0` parse errors) |
| Mined Wave 1 `(PNG + MusicXML + bekern-full)` (`D:\tmp\mined_2026_12_14\`) | **`427` pages (`96/96` works)** | `426 / 427` within `<= 3,950` tokens/page; `0` missing files; 4 Verovio fonts (`Leipzig`, `Bravura`, `Gootville`, `Petaluma`) |
| Active Non-HW Rows in `iter29` (`56,665` total) | **`0` rows** | — |
| **Active Non-HW Rows in `v5` (`58,352` total)** | **`0` rows** | Ready for photo-degrade + `v5` audit & `iter32` promotion |

## Why `PARTIAL_ACTIVE`
All **`96 / 96`** `MarkGotham/Hauptstimme` orchestral movements are cloned on disk and Wave 1 mined **`427` verified pages** (`426` within `<= 3,950` tokens/page, `T6_large_band_orch`). Additional interior pages (beyond the first 4–5 pages/movement) remain available for `--full` exhaustion, and `doc-photo-degrade` (`65/35`) + `audit_hw_variance.py` promotion into `iter32` is the next step.
