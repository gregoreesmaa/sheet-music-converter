# Goal — `europeana-pdm-mss`

## Source Overview
Non-overlapping **Public Domain Mark 1.0 (`PDM-1.0`)** historical music manuscripts and archival sheet music aggregated via the **Europeana Search API v2** (`reusability=open`, `qf=RIGHTS:*publicdomain*`) across five Central/Eastern/Western European institutional providers not already covered by our RISM/IIIF harvests:
1. **Library of the Wroclaw University** (`glam.uni.wroc.pl` IIIF)
2. **Leiden University Libraries** (`iiif.universiteitleiden.nl` IIIF)
3. **Liszt Ferenc Memorial Museum and Research Centre** (`mandadb.hu` PDFs/webimages)
4. **Warsaw University Library** (`crispa.uw.edu.pl`)
5. **Kuyavian-Pomeranian Digital Library** (`kpbc.umk.pl` DjVu)

## Target Gap (`VARIANCE.md v5`)
- Expands **19c and 20c–21c** Central/Eastern European & Dutch real handwritten/archival sheet-music diversity (`polish_central_europe`, `central_europe`, `hungarian_central_europe`, `dutch_low_countries`) under 100% commercially permissive **`PDM-1.0`**.
- Feeds **unlabeled RLVR (`--rlvr-grpo`)**, **Kaggle `2×T4` dual-teacher consensus PSEUDO**, and **`PDM/CC0` sprite mining**.

## Target Quality Tier
- Stage 1 (current): `DOWNLOADED_UNLABELED` / `RAW_UNFILTERED` → `UNLABELED_MUSIC_ONLY` after neg-control & staff-density gating.
- Stage 2 (downstream): `PSEUDO_DUAL_TEACHER` via standalone single-page consensus (`pseudo_consensus_filter.py`).
