# License & Commercial Legality — ÖNB Vienna (`A-Wn`)

- **Institutional Status:** **Commercial-Clean Allowlisted** (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1).
- **RISM Siglum:** `A-Wn` — Österreichische Nationalbibliothek (Austrian National Library).
- **SPDX Licenses Observed:**
  - `PDM-1.0` (`https://creativecommons.org/publicdomain/mark/1.0/`): `21,083 / 21,083` (`100%`) in `fleet_03_onb`; `46 / 57` in `uni_fullpage_v3_140m_v5.jsonl`.
  - `CC0-1.0`: `11 / 57` rows in `uni_fullpage_v3_140m_v5.jsonl` (paired with CC0 symbolic scores).
- **Commercial Training Allowed:** **Yes (`commercial_use_allowed = true`)** under strict dual-jurisdiction (`US + EU life+70`) gating:
  - Per-manifest IIIF v3 rights verified (`verify_onb_v3_manifest`): zero `NoC-NC`, `InC`, `CC-BY-NC`, `ND`, or `ARR` flags.
  - All listed composers and creative contributors verified `death_year <= 1950` (and no open birth `>= 1860`); `496` manifests (`50,446` pages) in `onb_musman` were hard-rejected for missing/post-1950 death years.
  - Zero banned EU post-1950 lyricists (`lc6245973`, `lc6198815`, `lc6990723`).
- **Attribution Notice (Observed in IIIF Metadata):**
  - `Bereitgestellt von | Attribution | Österreichische Nationalbibliothek | Austrian National Library`
  - Every `fleet_03_onb` row carries the 14-field legal chain-of-custody record (`missing_legal_rows = 0`).
