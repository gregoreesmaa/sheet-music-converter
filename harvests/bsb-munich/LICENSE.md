# License & Commercial Legality — BSB Munich / MDZ (`D-Mbs`)

- **Institutional Status:** **Commercial-Clean Allowlisted** (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1).
- **RISM Siglum:** `D-Mbs` — Bayerische Staatsbibliothek (BSB Munich) — Münchener DigitalisierungsZentrum (MDZ).
- **SPDX Licenses Observed:**
  - `PDM-1.0` (`https://creativecommons.org/publicdomain/mark/1.0/`): `21,075 / 21,075` (`100%`) in `fleet_01_bsb`; `206 / 206` (`100%`) in `uni_fullpage_v3_140m_v5.jsonl`.
- **Commercial Training Allowed:** **Yes (`commercial_use_allowed = true`)**:
  - Per-manifest BSB MDZ IIIF Presentation v2 rights audited for `PDM-1.0` / `CC0-1.0` only; all `NC`, `InC`, and `VG-Wort` items hard-rejected.
  - Dual-jurisdiction `composer_death_year <= 1950` and `lyricist_death_year <= 1950` enforced across every manifest row; zero banned EU post-1950 poets, zero Gallica/BnF contamination.
- **Attribution Notice:**
  - `Bayerische Staatsbibliothek (BSB Munich) — Münchener DigitalisierungsZentrum (MDZ)`
  - Every `fleet_01_bsb` row carries the 14-field legal chain-of-custody record in `manifest_fleet_01.jsonl` (`missing_legal_rows = 0`).
