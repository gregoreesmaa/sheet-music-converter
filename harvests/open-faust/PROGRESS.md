# Progress — `open-faust`

## Chronological Log
- **2026-12-17 (Data Worker 6 — Full MEI Index & High-Yield Facsimile Pull):**
  - Verified live open access on RADAR4Culture (`https://doi.org/10.22000/uupxmgkq94r0jpsk`, `CC BY 4.0`), ZenMEM GitLab (`https://git.uni-paderborn.de/kio/open-faust`), and Digilib IIIF (`https://digilib.lilienteich.de/IIIF/open-faust!...`).
  - Pulled all `7` source MEI XML files (`source_a1.xml`, `source_a2.xml`, `source_a3.xml`, `source_a4.xml`, `source_at1.xml`, `source_b.xml`, `source_c.xml`) plus all `edition/` MEI files to `D:\tmp\open-faust\mei\`.
  - Parsed and indexed **1,273** facsimile pages and **22,686** `<zone type="measure">` bounding boxes (`1,031` pages with `>= 1` measure zone) into `D:\tmp\open-faust\zones_index.jsonl`.
  - Downloaded **600 / 600** balanced round-robin RGB high-res (`2000px`) facsimile JPEGs across all 7 sources (`0` errors, `0` NorthStar leakage) to `D:\tmp\open-faust\images\`.
  - Merged into combined staging manifest `D:\tmp\iter36_europeana_cc0_pdm_hw.jsonl`.

## Next Concrete Action
- Optionally stream the remaining `431` music pages with measure zones from `D:\tmp\open-faust\zones_index.jsonl`.
- Run Kaggle `2×T4` dual-teacher consensus PSEUDO and/or align `source_a1..c` measure zones against `D:\tmp\open-faust\mei\edition\` for GOLD promotion.
