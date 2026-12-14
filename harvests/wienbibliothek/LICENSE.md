# License & Commercial Legality — Wienbibliothek im Rathaus (`A-Wst`)

- **Institutional Status:** Commercial-clean `PDM-1.0` archive (verified per-record via OAI-PMH `<dc:rights>` + IIIF v2 manifest audit in `HWFleet-05` and `scripts/harvest_wien_gold.py`).
- **RISM Siglum:** `A-Wst` — Wienbibliothek im Rathaus (Vienna City Library).
- **SPDX Licenses Observed:**
  - `PDM-1.0` (`https://creativecommons.org/publicdomain/mark/1.0/`): `15,488 / 15,488` (`100%`) in `fleet_05_wien_us`; `269 / 269` (`100%`) in `wien_gold_w2`; `20 / 20` (`100%`) in `uni_fullpage_v3_140m_v5.jsonl`.
- **Commercial Training Allowed:** **Yes (`commercial_use_allowed = true`)**:
  - Per-record `<dc:rights>` gated by `is_pdm_rights()` requiring explicit `PDM 1.0` / `PDM-1.0` / `creativecommons.org/publicdomain/mark/1.0/`.
  - Paired digital scores in `wien_gold_w2` restricted strictly to commercial-clean licenses (`CC0-1.0` OpenScore Lieder/StringQuartets & PDMX-CC0, `MIT` Hauptstimme).
  - Dual-jurisdiction `composer_death_year <= 1950` and `lyricist_death_year <= 1950` enforced (Schubert d. 1828, Brahms d. 1897, Hugo Wolf d. 1903); zero `CC-BY-NC`, `InC`, or banned EU post-1950 poets.
- **Attribution Notice:** Public Domain Mark 1.0 (no attribution legally required; institutional credit: `Wienbibliothek im Rathaus — Vienna City Library (A-Wst)`). All `fleet_05_wien_us` rows carry the 14-field legal chain-of-custody record.
