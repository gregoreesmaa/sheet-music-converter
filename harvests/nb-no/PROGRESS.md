# PROGRESS — `nb-no` (Nasjonalbiblioteket Norway)

- **2026-12-14 (Probe & Wave 1 Live Harvest — `harvest_high_roi_pd_iiif.py`):**
  - Probed `https://api.nb.no/catalog/v1/items` (`filter=mediatype:noter`, `filter=contentClasses:public`) + IIIF Presentation v2 manifests (`api.nb.no/catalog/v1/iiif/{id}/manifest`).
  - Enforced strict commercial-clean license gate: `accessInfo.isPublicDomain == True`, `accessInfo.viewability == "ALL"`, IIIF manifest `license == "https://www.nb.no/lisens/#public-domain"`, and `year <= 1930`.
  - Discovered `49` verified PD works in 50s discovery cap; harvested **`290` verified music-only pages** (`98.53 MB`) across `44` works (`236` `19c` + `54` `20c`, `0` `<=18c`, `0` `unknown`) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\high_roi_2026_12_14\images\nb_no\`.
  - Resumable state saved in `completed_works.json` and `manifest.jsonl`.
- **2026-12-14 (Wave 2 Continuation Pass — `harvest_high_roi_pd_iiif.py --resume --target-pages 1200 --max-pages-per-work 25`):**
  - Updated `harvest_high_roi_pd_iiif.py` discovery to skip `completed_works` before manifest fetches and added paginated queries (`page=0..1`).
  - Discovered `32` new verified PD works (`26` yielding music pages) -> **`+245` new verified music-only pages**, bringing `nb_no` cumulative total to **`535` verified music-only JPEGs (`185.82 MB`, `70` works, `473` `19c` + `62` `20c`, `0` missing files, `0` eval/SHA leaks)**.
- **Next Action:** Ingest `535` verified 19c–20c Nordic pages directly into unlabeled RLVR / dual-teacher pseudo-labeling, or run Wave 3 (`--resume`) for additional paginated PD slices.
