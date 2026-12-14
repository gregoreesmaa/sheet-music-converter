# Pointers — Library of Congress (`loc-gov`)

## Repo Scripts & Tests
- `scripts/harvest_loc_20c_gold.py` — Dedicated 19c–20c paired GOLD harvester with `--input-json` fallback and clean Cloudflare `403` abort.
- `scripts/harvest_mega_unlabeled_hw.py` — Mega-corpus harvester (`loc.gov` allowlisted at line 228; skipped on HTTP 403).
- `tmp-train/mvd/harvest_rism_iiif_50k.py` — RISM IIIF harvester with `loc.gov/item/<id>/manifest.json` resolver.
- `tmp-train/mvd/harvest_rism_pdm.py` & `tmp-train/mvd/harvest_pdm_openscore.py` — Earlier RISM / OpenScore `US-Wc` IIIF allowlist entries.
- `tmp-train/mvd/harvest_real_hw_pseudolabels.py` — References `loc_20c` archive key.
- `tmp-train/mvd/test_harvest_gold_v2.py` & `tmp-train/mvd/test_harvest_real_hw_pseudolabels.py` — Unit tests for `loc.gov` URL allowlist.

## Local Disk Artifacts (`D:\tmp`)
- `D:\tmp\loc_20c_gold\harvest_report.json` — Official block report (`cloudflare_blocked: true`, `digital_catalog_loaded: 12863`, `matched_works_count: 0`, `jobs_count: 0`).
- `D:\tmp\loc_20c_gold\jobs.jsonl` (`0` bytes) & `D:\tmp\loc_20c_gold\matched_works.jsonl` (`0` bytes).
- `D:\tmp\hw_scale_100x\archive_onb_loc_bach\summary.json` — Confirms `0` `US-Wc` pages harvested (`1,978` from `A-Wn`/`D-LEb`/`CH-E`/`CH-Zz`).

## Related Conversations
- `0f2e375a-a5e1-47e2-a271-4a9891241388` — `scripts/harvest_loc_20c_gold.py` build & live Cloudflare 403 block verification.
- `dd842155-8931-4f97-9016-33cda7cc365a` — Multiple live 403 probes across `archives_pd`, `archive_onb_loc_bach`, `archive_20c21c_boost`, and `mega_corpus_200gb`.
