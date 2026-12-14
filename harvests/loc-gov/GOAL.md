# Goal — Library of Congress (`loc-gov`)

## Objective
Harvest commercial-clean (`PDM-1.0` / `NoC-US` / "no known copyright restrictions") 19c–20c handwritten music manuscripts from the **Library of Congress** (`www.loc.gov`, RISM siglum `US-Wc`) — including American and European composer autographs (Sousa, Gershwin pre-1929, MacDowell, Brahms, Liszt, Paganini, Beethoven, Mozart, Moldenhauer Archives) — for:
1. **Paired GOLD alignment** (`scripts/harvest_loc_20c_gold.py` → `D:\tmp\loc_20c_gold\`) against the `12,863`-work digital score catalog (`PDMX` / OpenScore / Humdrum) to close the `VARIANCE.md v5` `20c_21c >= 35%` real-HW era floor.
2. **Unlabeled IIIF real-HW harvesting** via RISM Online `US-Wc` pointers (`harvest_rism_iiif_50k.py`, `harvest_rism_pdm.py`, `harvest_pdm_openscore.py`, `harvest_archives_pd_50k.py`, `harvest_real_hw_20c21c_boost.py`, `harvest_mega_unlabeled_hw.py`).

## Target Quotas & Constraints
- **Era Focus:** `19c` and `20c_21c` (`composer_death_year <= 1950` and `lyricist_death_year <= 1950`, or US pre-1929 verified PD).
- **Legal Standard:** 100% `PDM-1.0` / `CC0-1.0` / `NoC-US`; zero copyright-restricted modern holdings.
- **Anti-Bot / Access Policy:** Honest User-Agent only; strictly NEVER bypass Cloudflare or WAF anti-bot challenges (stop cleanly on HTTP `403` challenge).
