# Progress — `jazzmus`

- **2026-12 (21c Contemporary HW Harvest Survey):**
  - Identified `PRAIG/JAZZMUS` (2025, `293` handwritten jazz lead sheets) during the `20c–21c` real-HW sourcing audit (`tmp-train/mvd/harvest_21c_contemporary.py`).
  - Initially recorded as `"status": "HARD_BLOCKED_NC"` under the legacy non-TDM allowlist.
- **2026-12-17 (Live Opt-Out Audit & TDM-Cleared Pull):**
  - Audited live Hugging Face API (`https://huggingface.co/api/datasets/PRAIG/JAZZMUS`): verified `"private": false`, `"gated": false`, `"disabled": false`, `license: cc-by-nc-4.0`.
  - Verified live `https://huggingface.co/robots.txt` (`Allow: /`) and unauthenticated `HTTP HEAD` to `data/train-00000-of-00001.parquet` (`HTTP 200 OK`, `tdm-reservation: None`, `Content-Signal: None`, zero click-wrap).
  - Wrote dataset-specific legal dossier [`REASONING.md`](REASONING.md) (`PULLED — Private Training Only, Zero Redistribution`).
  - Downloaded `train-00000-of-00001.parquet` (`136,875,139` bytes / `130.5 MB`) and `README.md` (`3,700` bytes) to `D:\tmp\hw-nc-cleared\jazzmus\`. Verified via `pyarrow.parquet`: exact **`293` rows**, columns `['image', 'id', 'annotation']`.
- **Next Concrete Action:** Run `OMR-NorthStar v0.3` (`261p`) deduplication (`0` overlap), extract images + `MusicXML`/`**kern` → canonical `bekern` (stripping lyrics per Lyrics-Free OMR), and stage into private TDM-cleared training manifest.
