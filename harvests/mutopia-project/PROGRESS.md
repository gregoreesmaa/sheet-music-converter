# Progress — `mutopia-project`

- **Pilot & Full Catalog Audit (`D:\tmp\mutopia_pilot\`):**
  - Scanned all **`2,305` `.ly` directories** in the Mutopia repository (`mutopia_inventory_and_pdf_test.py`, `pilot_summary.json`).
  - License triage yielded **`1,377` commercial-clean pieces** (`1,115` Public Domain `PDM 1.0` + `262` `CC-BY`) recorded in `mutopia_pd_ccby_catalog.json`. Strictly rejected `822` `CC-BY-SA`, `9` `UNKNOWN`, and `97` `OTHER` (historical publisher/copyright strings).
  - Validated dual `.ly` → MusicXML conversion stack (`python-ly` + `ly-to-musicxml 0.1.1` MIT + local `GNU LilyPond 2.24.4`).
- **Wave 1 Native-PDF Harvest (`D:\tmp\mutopia_wave1\`):**
  - Excluded **`29` eval-blocklist overlaps** (`excluded_eval_leaks.json`), leaving **`1,348` target pieces**.
  - `harvest_mutopia_wave1.py` ran in `343.3 s`, passing **`571 / 1,348` pieces (`42.36%`)** (`476` via `python-ly`, `149` via `ly-to-musicxml`) and producing **`1,095` verified native LilyPond-engraved pages** (`mutopia_wave1_engraved.jsonl`: `702` photo `64.11%` / `393` clean `35.89%`; `867` `python-ly` + `228` `ly-to-musicxml`; dropped `34` skewed-span and `22` p1-collapsed-bar pages).
  - Main Wave 1 failure modes across the remaining `777` pieces: `161` PDF HTTP 404, `400+` `python-ly`/`ly-to-musicxml` conversion or bar-span mismatches, and `19` non-LilyPond (`dvips`) creator rejections.
- **2026-12-13..14 (`v5` Certified Manifest & Wave 2 Remaining `.ly` CPU Mining):**
  - **`945` Mutopia Wave 1 rows** (`100%` `domain=pre_engraved`, `engraver=lilypond`) certified `EXIT 0` in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`1,034` rows in `D:\tmp\uni_fullpage_iter29.jsonl`).
  - **2026-12-14 Full CPU `.ly` Exhaustion (`D:\tmp\mined_2026_12_14\mine_digital_sources.py --sources mutopia_project --full --workers 8 --resume`):** Exhausted all **`584 / 584` (`100%`)** remaining commercial-clean (`PDM-1.0` / `CC-BY-4.0`) local `.ly` pieces in `MutopiaProject-master\ftp` not in Wave 1 and not in `excluded_eval_leaks.json`. Recovered **`122` new works -> `393` verified `(PNG + MusicXML + per-system bekern-full)` pages** (`100%` within `<= 3,950` tokens/page, `0` missing files; `194` `T3_keyboard`, `98` `T4_quartet_satb`, `53` `T1_solo`, `40` `T6_large_band_orch`, `8` `T5_ensemble`) in `D:\tmp\mined_2026_12_14\mined\mutopia_project\`. The remaining **`462`** pieces failed `ly.musicxml` (`455` `convert_failed:ly`, `7` `no_valid_pages`).
  - **`EXP-D22`** (`todo.md`) tracks optional recovery of those `462` `ly.musicxml`-failing `.ly` pieces via local LilyPond 2.24.4 + `ly-to-musicxml` fallback alongside CPDL-PD.
