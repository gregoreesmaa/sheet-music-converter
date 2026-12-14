# License & Provenance — Internet Archive (`internet-archive`)

- **Platform:** Internet Archive (`archive.org` / `iiif.archive.org`)
- **Allowlist Status (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1):** **Allowed (per-work PD check)** — Verified Public Domain (`PDM-1.0` / `NoC-US`), `CC0-1.0`, and `CC-BY-4.0` works only.
- **License Breakdown (`HWFleet-06`, `5,849` pages):**
  - `PDM-1.0`: **`5,848` pages (`99.98%`)** — Commercial use allowed; no attribution required.
  - `CC-BY-4.0`: **`1` page (`0.02%`)** — Commercial use allowed; attribution required.
  - `CC-BY-NC` / `CC-BY-ND` / `CC-BY-SA` / `InC`: **`0` pages** (`commercial_use_allowed: true` enforced on `100.0%` of rows; `0` missing legal fields).
- **ToS & Metadata Audit (`ATTRIBUTION_fleet_06.md`):** Verified Internet Archive metadata (`licenseurl`, `rights`, `possible-copyright-status`) and IIIF Presentation manifest; `composer_death_year <= 1950` / pre-1929 US PD enforced; zero banned poets; zero eval overlap.
- **Verified Rights URLs:** `http://creativecommons.org/publicdomain/mark/1.0/`, `https://creativecommons.org/publicdomain/mark/1.0/`, `https://creativecommons.org/licenses/by/4.0/`.
- **Active Training Manifest Contribution:** `18` `real_hw_pseudo` rows (`PDM 1.0`) in `uni_fullpage_v3_140m_v5.jsonl` and `uni_fullpage_iter29.jsonl`.
