# Result — `europeana-pdm-mss`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Verified Counts (2026-12-17)
| Provider | Indexed (`index_all.jsonl`) | Direct IIIF/JPEG Candidates | Downloaded RGB JPEGs |
|---|---:|---:|---:|
| Library of the Wroclaw University (`wroclaw_ul`) | 2,500 | 1,989 | **487** |
| Leiden University Libraries (`leiden_ul`) | 66 | 65 | **65** |
| Liszt Ferenc Memorial Museum (`liszt_museum`) | 1,758 | 12 | 0 (12 `mandadb.hu` timeouts; rest are PDFs) |
| Warsaw University Library (`warsaw_ul`) | 1,958 | 0 (Crispa viewer links) | 0 |
| Kuyavian-Pomeranian Digital Library (`kuyavian_dl`) | 353 | 0 (DjVu links) | 0 |
| **TOTAL** | **6,635** | **2,066** | **552** |

## Rejections & Filters
- `rejected_license`: `0` (100% explicit `PDM-1.0`)
- `rejected_non_music`: `114`
- `no_direct_image_url` (PDF/DjVu/HTML viewer): `4,455` (retained in `index_all.jsonl`)
- `non_rgb:L`: `8` (strict RGB-only filter)
- `dup_sha256`: `4`
- `blank_or_flat`: `1`
- `download_failed`: `12` (`mandadb.hu` timeouts)
- `northstar_leakage`: **`0`**

## Summary Verdict
**READY FOR STAGING** — `552` high-res (`~2000px`) RGB `PDM-1.0` JPEGs staged in `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`, with `1,500+` more Wroclaw IIIF URLs and `1,758` Liszt Museum PDF URLs indexed for rapid follow-up streaming.
