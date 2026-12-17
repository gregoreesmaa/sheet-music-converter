# Progress — `praig-smb`

- **2026-12-17 (Live Opt-Out Audit & Pull):**
  - Audited live Hugging Face API (`https://huggingface.co/api/datasets/PRAIG/SMB`, commit `1b75cc87bb47791c647f4bd1e7a27016246bc1dd`): verified `"private": false`, `"gated": false`, `"disabled": false`, `license: cc-by-nc-4.0`.
  - Verified live `https://huggingface.co/robots.txt` (`Allow: /`) and unauthenticated `HTTP HEAD` to `data/test-00000-of-00001.parquet` (`HTTP 200 OK`, `Content-Length: 366854135`, `tdm-reservation: None`, `Content-Signal: None`, zero click-wrap or signed NC request form).
  - Wrote dataset-specific legal dossier [`REASONING.md`](REASONING.md) (`PULLED — Private Training Only, Zero Redistribution`).
  - Downloaded `test-00000-of-00001.parquet` (`366,854,135` bytes / `349.9 MB`) and `README.md` (`5,459` bytes) to `D:\tmp\hw-nc-cleared\praig-smb\`. Verified via `pyarrow.parquet`: exact **`685` rows**, columns `['image', 'id', 'original_width', 'original_height', 'regions', 'page_texture', 'page', 'original_score']`.
- **Next Concrete Action:** Run strict `OMR-NorthStar v0.3` (`261p`) image-hash and composer/work deduplication (`0` overlap required), convert `**kern`/`ekern` → canonical `bekern`, and stage into private TDM-cleared training manifest.
