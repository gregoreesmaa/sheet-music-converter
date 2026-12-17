# Progress — `cvc-muscima`

- **2026-11-18 – 2026-12-14 (Legacy Pre-TDM Quarantine):**
  - Staged and subsequently removed from `D:\tmp\corpus10x-NC\cvc-muscima` (`0` rows in `iter10–iter35` manifests) under the legacy non-TDM allowlist.
- **2026-12-17 (Live Opt-Out Audit & TDM-Cleared Pull):**
  - Verified live `http://www.cvc.uab.es/robots.txt` (`HTTP 200`, only `/wp-admin/` disallowed) and `https://github.com/robots.txt` (`HTTP 200`, zero TDM opt-out on `/OMR-Research/` or `/apacha/`).
  - Verified unauthenticated `HTTP 200` on `CVCMUSCIMA_WI.zip` (`984,118,102` bytes, `tdm-reservation: None`, `Content-Signal: None`) and `MUSCIMA-pp_v2.0.zip` (`11,080,517` bytes, `tdm-reservation: None`, `Content-Signal: None`), zero click-wrap.
  - Wrote dataset-specific legal dossier [`REASONING.md`](REASONING.md) (`PULLED — Private Training Only, Zero Redistribution`).
  - Downloaded and extracted both archives to `D:\tmp\hw-nc-cleared\cvc-muscima\` (`5,999` `.png` files across `50` writers × `20` pages) and `D:\tmp\hw-nc-cleared\muscima-pp\` (`140` MuNG `.xml` pages + `1` class spec).
- **Next Concrete Action:** Run strict `OMR-NorthStar v0.3` (`261p`) image-hash deduplication (`0` overlap required), convert MuNG/aligned pages to training format (or use `1,000` pages for `21c` HW pseudo-labeling / RLVR), and stage into private TDM-cleared manifest.
