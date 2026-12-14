# Progress — Library of Congress (`loc-gov`)

## Timeline of Attempts
- **Early RISM / OpenScore IIIF probes (`harvest_pdm_openscore.py`, `harvest_rism_pdm.py`, `harvest_rism_iiif_50k.py`):** Configured `loc.gov` (`US-Wc`) in the IIIF allowlist (`https://www.loc.gov/item/<id>/manifest.json`). Live probes yielded `0` saved pages from `US-Wc` (`rism-pdm-hw`: `0` `US-Wc` rows; `pdm-openscore-hw`: `0` rows).
- **20c Modernist & Archive Boost probes (`harvest_20c_modernist.py`, `harvest_archives_pd_50k.py`, `harvest_real_hw_20c21c_boost.py`, `archive_onb_loc_bach`):** Every automated request to `www.loc.gov` JSON / IIIF endpoints returned **HTTP `403`** (Cloudflare WAF / `Just a moment...` anti-bot challenge). Skipped cleanly without bypass; `archive_onb_loc_bach` filled its `1,978` pages exclusively from `A-Wn` (`850`), `D-LEb` (`850`), `CH-E` (`200`), and `CH-Zz` (`78`), with `0` `loc.gov` pages.
- **Mega-Corpus 200GB probe (`scripts/harvest_mega_unlabeled_hw.py`, 2026-12-04):** Live probe of `loc.gov` again returned HTTP `403`; skipped cleanly (`0` rows in `manifest_all_fleets.jsonl`).
- **Dedicated 20c Paired GOLD attempt (`scripts/harvest_loc_20c_gold.py`, 2026-12-07):** Built dedicated harvester targeting `https://www.loc.gov/notated-music/?fo=json` paired with the `12,863`-work digital catalog into `D:\tmp\loc_20c_gold\`. Live probe hit `HTTP 403` (`server=cloudflare`, `Just a moment...` challenge) and terminated cleanly, logging `cloudflare_blocked: true` in `D:\tmp\loc_20c_gold\harvest_report.json` (`0` matched works, `0` jobs, `0` canvases).

## Current Status
- **Active harvester running:** None.
- **Blocked at:** Cloudflare anti-bot challenge (`HTTP 403`) on `www.loc.gov`.
- **Unblock path (sanctioned only):** Supply `--input-json` exported from an unblocked human browser session, or use official bulk data downloads / Library of Congress Labs bulk datasets if made available without anti-bot gating.
