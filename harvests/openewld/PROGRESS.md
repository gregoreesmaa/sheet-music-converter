# Progress — `openewld`

- **2026-11-18 – 2026-11-19 (Initial Intake & Full Render):**
  - Extracted `502` `.mxl` lead sheets from `OpenEWLD.zip` (`MIT` repo license) and rendered `502 / 502` scores via `musescore-batch` into `671` PNGs (`2,346` render artifacts total, `3,353` files on disk).
- **2026-12 (`LegalAudit-08` Legacy Quarantine):**
  - Moved to `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` due to EU `life+70` territorial copyright risk on US-PD-only jazz standards under the pre-TDM allowlist.
- **2026-12-17 (Live Opt-Out Audit & TDM Clearance):**
  - Verified all files intact on disk at `D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\` (`502` `.mxl`, `502` `.musicxml`, `671` `.png`, `3,353` files total).
  - Verified live Zenodo record `https://zenodo.org/api/records/4332855` (`HTTP 200`) and `https://zenodo.org/robots.txt` (`HTTP 200`, zero AI/TDM opt-outs, zero `tdm-reservation` / `Content-Signal` headers, zero click-wrap).
  - Wrote dataset-specific legal dossier [`REASONING.md`](REASONING.md) (`PULLED — Private Training Only, Zero Redistribution`, excluding SecondHandSongs NC metadata and stripping `<lyric>` text).
- **Next Concrete Action:** Run `OMR-NorthStar v0.3` (`261p`) deduplication (`0` overlap), convert `502` MusicXML lead sheets → lyrics-free `bekern` (preserving chord symbols & volta brackets), and stage into private TDM-cleared training manifest.
