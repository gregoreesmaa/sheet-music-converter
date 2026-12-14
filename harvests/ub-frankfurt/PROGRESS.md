# PROGRESS — `ub-frankfurt` (UB Frankfurt)

- **2026-12-14 (Probe & Wave 1 Live Harvest — `harvest_high_roi_pd_iiif.py`):**
  - Probed `https://sammlungen.ub.uni-frankfurt.de/search/quick` + `content/titleinfo/{vid}` + `i3f/v20/{vid}/manifest`.
  - Enforced strict commercial-clean gate: required explicit `https://creativecommons.org/publicdomain/mark/1.0` (`PDM-1.0`) on `titleinfo/{vid}` and rejected all `InC/1.0` or unlicensed records.
  - Discovered `9` verified `PDM-1.0` works in 50s discovery cap; harvested **`43` verified music-only pages** (`22.45 MB`) across `7` works into `D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14\images\ub_frankfurt\`.
  - Resumable state saved in `completed_works.json` and `manifest.jsonl`.
- **2026-12-14 (Wave 2 Continuation Pass — `harvest_high_roi_pd_iiif.py --resume --target-pages 1200 --max-pages-per-work 25`):**
  - Expanded Visual Library queries and skipped `completed_works` before `titleinfo`/manifest fetches.
  - Discovered `8` new verified `PDM-1.0` works (`7` yielding music pages) -> **`+37` new verified music-only pages**, bringing `ub_frankfurt` cumulative total to **`80` verified music-only JPEGs (`38.68 MB`, `14` works, `0` missing files, `0` eval/SHA leaks)**.
- **Next Action:** Enrich publication/manuscript dates from `titleinfo` HTML (currently `era=unknown` because Visual Library IIIF manifests omit date metadata on some items) before supervised manifest promotion, or ingest into unlabeled RLVR.
