# PROGRESS — `ulb-muenster` (ULB Münster)

- **2026-12-14 (Probe & Wave 1 Live Harvest — `harvest_high_roi_pd_iiif.py`):**
  - Probed `https://sammlungen.ulb.uni-muenster.de/oai?verb=ListSets` (`ulbmshs` Handschriften set) and `search/quick` + `i3f/v20/{vid}/manifest`.
  - Enforced strict commercial-clean gate: accepted ONLY IIIF manifests with explicit `https://creativecommons.org/publicdomain/mark/1.0/deed.de` (`PDM-1.0`), rejecting all `rightsstatements.org/vocab/InC/1.0/` manifests.
  - Discovered `3` verified `PDM-1.0` works in 35s discovery cap; harvested **`10` verified music-only pages** (`4.64 MB`) across `2` works into `D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14\images\ulb_muenster\`.
- **Next Action:** Enrich publication/manuscript dates from Visual Library `titleinfo` metadata (currently `era=unknown` on 10/10 rows) and optionally harvest deeper via OAI-PMH `ulbmshs` set with `--resume`.
