# Progress — `europeana-pdm-mss`

## Chronological Log
- **2026-12-17 (Data Worker 6 — Initial Index & High-Yield IIIF Pull):**
  - Resolved exact Europeana `DATA_PROVIDER` facet strings (`Library of the Wroclaw University` with ASCII `l`, `Liszt Ferenc Memorial Museum and Research Centre`, `Leiden University Libraries`, `Warsaw University Library`, `Kuyavian-Pomeranian Digital Library`).
  - Cursor-paginated Europeana API v2 (`wskey=api2demo`, `reusability=open`, `qf=RIGHTS:*publicdomain*`, `profile=rich`) across all 5 providers and saved **6,635** full metadata records to `D:\tmp\europeana-pdm-mss\index_all.jsonl`.
  - Filtered to explicit `PDM-1.0` records with direct IIIF/JPEG endpoints (`2,066` direct image candidates; `4,455` remaining records use PDF/DjVu/HTML viewers preserved in `index_all.jsonl`).
  - Downloaded **552** verified high-resolution RGB JPEGs (`487` Wroclaw University Library IIIF `2000px` + `65` Leiden University Libraries IIIF `2000px`) to `D:\tmp\europeana-pdm-mss\images\` with strict `OMR-NorthStar v0.3` + `Vault-60` zero-leakage checks (`0` overlaps).
  - Merged into combined staging manifest `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`.

## Next Concrete Action
- Stream the remaining `~1,500` Wroclaw IIIF direct-image candidates from `index_all.jsonl` if additional Central European PDM pages are needed, and optionally add a permissive PDF/DjVu page-extraction pass (`pypdfium2` / Apache-2.0) for the `1,758` Liszt Ferenc Museum PDFs.
- Run Kaggle `2×T4` dual-teacher consensus PSEUDO + `neg_control_gate` on `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`.
