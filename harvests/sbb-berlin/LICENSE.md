# License — `sbb-berlin`

## Commercial-Clean Legal Proof

- **Allowlist Status:** Explicitly **Allowed** in `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.1): `SBB Berlin (Staatsbibliothek zu Berlin, D-B)` — `PDM 1.0 / CC0-1.0`.
- **ToS Audit (`ATTRIBUTION_fleet_04.md`):** Verified SBB Berlin IIIF API per-manifest rights for `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0` (`https://creativecommons.org/publicdomain/mark/1.0/`); polite concurrency `<= 3`; commercial reuse permitted for Public Domain Mark 1.0.
- **Verified License Counts:**
  - `fleet_04_sbb` (`8,098` final manifest rows; `8,280` in `ATTRIBUTION_fleet_04.md`): `100.0%` `PDM-1.0` (`commercial_use_allowed = true`, `composer_death_year <= 1950`, `lyricist_death_year <= 1950`).
  - `hw_scale_100x\archive_bsb_sbb` (`308` SBB pages): `100.0%` `PDM 1.0`.
  - Active `uni_fullpage_v3_140m_v5.jsonl` (`44` rows): `100.0%` `PDM-1.0` (`PDM-1.0`: `35`, `PDM 1.0`: `9`).

## Skipped / Quarantined

- **Skipped at Harvest (`archive_bsb_sbb`):** `227` NC/InC manifests rejected across the joint BSB+SBB run (`by-nc`, `rightsstatements`, `NoC-NC`).
- **Eval Isolation (Hard-Blocked in CI):** Held-out `suite31_hw` SBB Lieder (`hw-hensel-morgengruss-d-b`, `hw-mendelssohn-herbstlied-d-b`, `hw-beethoven-das-blumchen-wunderhold-d-b`, etc.) plus `gate20` and `OMR-NorthStar` are hard-excluded (`eval_dropped_after_composer_fix = 0` in `archive_bsb_sbb`; `0` eval leakage in `fleet_04_sbb` and `uni_fullpage_v3_140m_v5.jsonl`).
- **Zero Quarantined Leaks:** Zero BnF Gallica, zero `CC-BY-NC` / `ND` / `SA` / `InC`, zero post-1950 composers or lyricists/poets.
