# PROGRESS — `bach-digital` (Bach Digital Portal)

- **2026-12-14 (Probe 1 — Solr API, IIIF Manifest & Official License Verification):**
  - `https://www.bach-digital.de/servlets/solr/select?q=objectType:source+AND+derivates:*&wt=json` returned HTTP 200 with `2,601` digitized sources.
  - Sampled IIIF Presentation v2 manifests (`BachDigitalSource_derivate_00085765`, `00073627`) returned HTTP 200 with `license=None` and `rights=None`.
  - Checked official portal license page `https://www.bach-digital.de/content/license.xml`: explicitly states `"Sofern nicht anders angegeben, stehen sämtliche Inhalte auf www.bach-digital.de unter einer Creative Commons Namensnennung-Nicht kommerziell 4.0 International Lizenz"` (**`CC BY-NC 4.0`**).
- **Action Taken:** Quarantined immediately BEFORE downloading any images; added `bach-digital.de` to `BLOCKED_DOMAINS`.
