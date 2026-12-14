# PROGRESS — `kb-dk` (Royal Danish Library, `DK-Kk`)

- **2026-12-14 (Probe 1 — HTTP / IIIF / DCM / RISM):**
  - `https://soeg.kb.dk/discovery/search?...` returned **HTTP 403 Forbidden** (anti-bot / access wall; never bypassed).
  - Legacy `https://www5.kb.dk/manus/vmanus/...` returned **DNS NXDOMAIN** (`Failed to resolve 'www5.kb.dk'`).
  - `https://www.kb.dk/cop/syndication/...` and `https://api.kb.dk/iiif/manifest` returned **HTTP 404**.
  - `https://www.kb.dk/dcm/cnw/index.xq`, `hartw/index.xq`, and `nwgw/index.xq` returned HTTP 200 (thematic catalogue HTML), but sampled work pages (`document.xq?n=1`, `document.xq?n=25`) contain scholarly metadata/PDF journal links only and do not expose open `kb-images.kb.dk` IIIF Presentation manifests.
  - RISM Online (`q=DK-Kk&fq=has-iiif:true`) returned `1,633` records, but sampled items link to third-party exemplars (`iiif.slub-dresden.de`) rather than `DK-Kk` IIIF manifests.
- **Next Action:** Do not re-probe `soeg.kb.dk` or `www5.kb.dk` unless Royal Danish Library publishes an official unauthenticated IIIF Collection / OAI-PMH endpoint for `kb-images.kb.dk`.
