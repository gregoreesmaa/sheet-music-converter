# Result — 21st-Century & Contemporary Handwritten Sheet Music Wave

- **Outcome Enum:** `DOWNLOADED_UNLABELED`
- **Public-API Yield Status:** `EXHAUSTED` for commercial-clean true-21c real HW (`0` eligible public academic 21c HW datasets; only `1` true `2000+` page + `15` `1951–1999` pages across Wikimedia Commons, Openverse, and Internet Archive).

## Quantitative Inventory (Verified on Disk 2026-12-14)

| Metric | Value | Notes |
|---|---:|---|
| Target max pages | 2,000 | `harvest_21c_contemporary.py` |
| Raw JPGs after QA purge | **273** | `114.50 MB` (`612` QA-purged: `595` printed, `16` blank/few-bars, `1` 19c title page) |
| **Verified unique pages** | **249** | `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` (`0` license violations, `0` eval overlaps) |
| Active in `uni_fullpage_v3_140m_v5.jsonl` | **0** | `0` labeled / `249` (`100%`) unlabeled on disk |

## Platform, Collection & Era Breakdown (`273` Raw Pages)

| Platform / Collection | Raw Pages | Era Bucket | License |
|---|---:|---|---|
| Wikimedia Commons (`wikimedia_commons`) | **1** | `2000+` (`year=2014`) | `CC0` |
| Internet Archive (`ia_20c21c_hw_scores`) | **15** | `1951–1999` | `CC-BY-4.0` |
| Internet Archive (`uclamusiclibrary_20c`) | **179** | `1900–1950` | `PDM 1.0` |
| Internet Archive (`californiarevealed_csuf`) | **52** | `1900–1950` | `PDM 1.0` |
| Internet Archive (`californiarevealed_autry`) | **26** | `year=None` (20c archival) | `PDM 1.0` |
| **Total** | **273** | **`1` true 21c, `15` late-20c, `231` early/mid-20c, `26` undated** | `257` PDM 1.0, `15` CC-BY-4.0, `1` CC0 |

## Academic Repository Audit Disposition (`eligible_21c_hw_datasets_found = []`)
All `11` audited OMR datasets were rejected/blocked:
- **Hard-Blocked (`CC-BY-NC` / Gallica):** `CVC-MUSCIMA / MUSCIMA++` (`CC-BY-NC-SA 4.0`), `PRAIG/JAZZMUS` (`293` HW jazz lead sheets, `cc-by-nc-4.0`), `MusiCorpus` (`1,309` HW pages, `CC-BY-NC-SA 4.0`), `HugoSchtr/debussy-omr-dataset` (`Gallica / NOASSERTION`).
- **Rejected (License / Modality / Scope):** `HOMUS` (unknown license, isolated symbols only), `RicordiArchiveOMR` (`cc-by-sa-4.0`, 19c), `Handwritten Jeongganbo` (non-Western notation), `FLSS Dataset` (typeset), `MALerLab/ossq-omr` (typeset), `gregology/sheet-music-scanner-eval` (printed eval), `FAAM-dataset` (19c printed).
