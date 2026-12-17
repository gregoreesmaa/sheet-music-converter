# Progress — `musicorpus`

- **2026-12-17 (Live Opt-Out Audit & Pull):**
  - Verified canonical LINDAT handle `http://hdl.handle.net/20.500.12800/1-6147` → `https://lindat.mff.cuni.cz/repository/items/7483c0a9-4184-4b1e-9834-1b8fb7cdd465` (`dc.rights.label: PUB`, `CC BY-NC-SA 4.0`).
  - Verified live `https://lindat.mff.cuni.cz/robots.txt` (`HTTP 200`, zero AI/TDM opt-outs, `/repository/server/api/core/bitstreams/*` allowed) and live `HTTP HEAD` on `musicorpus_v1.0.zip` (`15,096,020,798` bytes, `tdm-reservation: None`, `Content-Signal: None`, zero click-wrap).
  - Wrote dataset-specific legal dossier [`REASONING.md`](REASONING.md) (`PULLED — Private Training Only, Zero Redistribution`).
  - Downloaded `musicorpus_v1.0.zip` (`14.06 GB`) to `D:\tmp\hw-nc-cleared\musicorpus\musicorpus_v1.0.zip` and verified archive integrity.
- **Next Concrete Action:** Extract MusicXML + images, run `OMR-NorthStar v0.3` (`261p`) hash/title deduplication (`0` overlap), convert MusicXML → `bekern` (stripping lyrics per Lyrics-Free OMR), and stage into private TDM-cleared training manifest.
