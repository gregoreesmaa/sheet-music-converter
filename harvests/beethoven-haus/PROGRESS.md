# PROGRESS — `beethoven-haus` (Beethoven-Haus Bonn, `D-BNba`)

- **2026-12-14 (Probe 1 — Endpoint & Rights Verification):**
  - Legacy `https://da.beethoven.de/` returned **DNS NXDOMAIN**.
  - `https://www.beethoven.de/en/archive/list/nid/5110991383003136` returned **HTTP 406 Not Acceptable**.
  - RISM Online (`q=D-BNba&fq=has-iiif:true`) returned `173` records, but sampled items link to third-party exemplars (`api.digitale-sammlungen.de` BSB) rather than Beethoven-Haus IIIF manifests.
  - Beethoven-Haus Bonn terms of use restrict commercial re-use of high-resolution digital surrogates (requires permission/licensing fees from Beethoven-Haus Bonn / Verlagshandlung Beethoven-Haus).
- **Action Taken:** Quarantined immediately; added `beethoven.de` to `BLOCKED_DOMAINS`.
