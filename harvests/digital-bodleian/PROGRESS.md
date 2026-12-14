# PROGRESS — `digital-bodleian` (Digital Bodleian, `GB-Ob`)

- **2026-12-14 (Probe 1 — IIIF Top Collection & License Audit):**
  - `https://iiif.bodleian.ox.ac.uk/iiif/collection/top` returned HTTP 200 with open IIIF subcollections: `modern-music-manuscripts` (`87` manifests, including Elgar `MS. Mus. b. 32` [382p] and Mendelssohn `MS. M. Deneke Mendelssohn d. 71` [44p]), `music-objects` (`4,273` manifests), and `whats-the-score` (`4,018` manifests).
  - Audited 20 sampled manifests across `modern-music-manuscripts` (10) and `whats-the-score` (10):
    - `modern-music-manuscripts`: **4/10 `CC BY-NC 4.0`** (`© Bodleian Libraries, University of Oxford. Terms of use: CC BY-NC 4.0`), **6/10 `All rights reserved`** (Christ Church College, Oxford).
    - `whats-the-score`: **10/10 `CC BY-NC 4.0`**.
  - **0/20** manifests carried a commercial-clean license (`PDM-1.0` / `CC0` / `CC-BY-4.0`).
- **Action Taken:** Quarantined immediately BEFORE downloading any images; added `bodleian.ox.ac.uk` to `BLOCKED_DOMAINS` in `harvest_high_roi_pd_iiif.py`.
