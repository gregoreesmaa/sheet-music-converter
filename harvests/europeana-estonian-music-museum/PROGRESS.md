# Progress — `europeana-estonian-music-museum`

## Chronological Log
- **2026-12-17 (Data Worker 6 — Full 6k Index & Fast High-Yield Batch):**
  - Cursor-paginated Europeana API v2 (`wskey=api2demo`, `reusability=open`, `qf=RIGHTS:*zero*`, `query=DATA_PROVIDER:"Estonian Theater and Music Museum" AND (noodikäsikiri OR noodikogu OR "sheet music" OR music)`, `profile=rich`) across `61` pages and indexed all **6,049 / 6,049** records to `D:\tmp\europeana-estonian-cc0\index_all.jsonl`.
  - Filtered out `2,551` non-music titles (photos, portraits, concert programs, posters, instruments, letters), retaining **3,498** eligible `CC0-1.0` image candidates (`206` high-priority explicit manuscript/sheet-music items).
  - Discovered two `muis.ee` server traits: (1) `api/meedia/originaal` caps public JPEG long-edge at `~799–800px` (adjusted min-long-edge gate to `750px` so `799px` scans are not dropped), and (2) `muis.ee` aggressively rate-limits/drops concurrent requests (`~68%` transient timeouts at 16 workers).
  - Downloaded **400** verified RGB JPEGs (`0` NorthStar leakage; `1` dHash near-dup caught and rejected by `NorthStarLeakageGuard`) to `D:\tmp\europeana-estonian-cc0\images\`.
  - Merged into combined staging manifest `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`.

## Next Concrete Action
- Stream additional batches from the remaining `2,202` unscanned eligible candidates in `D:\tmp\europeana-estonian-cc0\index_all.jsonl` (using lower concurrency `4–6` workers with polite backoff for higher `muis.ee` hit rate).
- Run Kaggle `2×T4` dual-teacher consensus PSEUDO + `neg_control_gate` on `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`.
