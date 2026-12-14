# PROGRESS — `ulb-muenster` (ULB Münster)

- **2026-12-14 (Probe & Wave 1 Live Harvest — `harvest_high_roi_pd_iiif.py`):**
  - Probed `https://sammlungen.ulb.uni-muenster.de/oai?verb=ListSets` (`ulbmshs` Handschriften set) and `search/quick` + `i3f/v20/{vid}/manifest`.
  - Enforced strict commercial-clean gate: accepted ONLY IIIF manifests with explicit `https://creativecommons.org/publicdomain/mark/1.0/deed.de` (`PDM-1.0`), rejecting all `rightsstatements.org/vocab/InC/1.0/` manifests.
  - Discovered `3` verified `PDM-1.0` works in 35s discovery cap; harvested **`10` verified music-only pages** (`4.64 MB`) across `2` works into `D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14\images\ulb_muenster\`.
- **2026-12-14 (Wave 2 Continuation Pass — `harvest_high_roi_pd_iiif.py --resume --target-pages 1200 --max-pages-per-work 25`):**
  - Discovered `1` new verified `PDM-1.0` work (`ulbm_7434466`) -> **`+1` new verified music-only page**, bringing `ulb_muenster` cumulative total to **`11` verified music-only JPEGs (`5.15 MB`, `3` works, `0` missing files, `0` eval/SHA leaks)**. Most other quick-search results remain `InC/1.0` and were strictly rejected.
- **Next Action:** Enrich publication/manuscript dates from Visual Library `titleinfo` metadata (currently `era=unknown` on 11/11 rows) and optionally harvest deeper via OAI-PMH `ulbmshs` set with `--resume`.
