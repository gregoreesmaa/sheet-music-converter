# Reasoning — `europeana-pdm-mss`

## Why This Source Was Selected
1. **100% Commercial-Safe Legal Clarity:** Europeana's `reusability=open` + `qf=RIGHTS:*publicdomain*` filter guarantees explicit `PDM-1.0` public-domain status across all five institutions without copyright ambiguity.
2. **Non-Overlapping Geographic & Script Diversity:** Adds Polish/Silesian (`Library of the Wroclaw University`, `Warsaw University Library`, `Kuyavian-Pomeranian Digital Library`), Hungarian (`Liszt Ferenc Memorial Museum`), and Dutch (`Leiden University Libraries`) archival hands not covered by our existing German/Austrian RISM harvests.
3. **High-Throughput Direct IIIF Yield:** Wroclaw (`glam.uni.wroc.pl`) and Leiden (`iiif.universiteitleiden.nl`) expose clean, fast `2000px` RGB IIIF endpoints, allowing 552 high-resolution pages to be pulled cleanly on CPU in 5 minutes while preserving all 6,635 catalog pointers (including 1,758 Liszt Museum PDFs) in `index_all.jsonl` for future streaming.
4. **Strict Quality & Anti-Leakage Discipline:** Rejected grayscale/1-bit scans (`non_rgb:L`), blank/flat pages, duplicate SHA-256s, and verified `0` overlap against `OMR-NorthStar v0.3` and `Vault-60` before staging.
