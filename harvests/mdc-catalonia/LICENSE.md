# LICENSE — `mdc-catalonia` (Memòria Digital de Catalunya — MDC CSUC)

- **SPDX License:** `PDM-1.0` (Public Domain Mark 1.0)
- **Commercial Training Status:** **ALLOWED** — `51,318 / 51,318` (`100.0%`) rows verified `PDM-1.0` with `commercial_use_allowed: true` and `composer_death_year <= 1950` enforced at harvest time (`2,911` non-compliant MDC records rejected via `mdc_legal_reject`).
- **Verified Rights URLs:** `http://creativecommons.org/publicdomain/mark/1.0/`, `https://creativecommons.org/publicdomain/mark/1.0/`
- **ToS Audit Note (`ATTRIBUTION_ALL_FLEETS.md`):** Verified via Europeana Open API (`reusability=open`, provider=`Digital Memory of Catalonia`): explicit `PDM-1.0` rights URL verified live; commercial use permitted; `composer_death_year <= 1950` enforced; zero `CC-BY-NC`, `ND`, `SA`, `InC`, or `UND`.
- **Attribution Notice (non-mandatory for `PDM-1.0`, recorded for provenance):** `Digital Memory of Catalonia (MDC CSUC)` (aggregating Biblioteca de Catalunya, Orfeó Català, and partner Catalan institutions).
- **Legal Hygiene Audit Note (Actionable Check for Commercial GA):**
  - `ATTRIBUTION_ALL_FLEETS.md` (L320) records one sub-collection free-text note from *Biblioteca Pública Episcopal del Seminari de Barcelona* (`"Accès i còpia permesa amb finalitat d'estudi o recerca citant la font... Per a qualsevol altre ús cal demanar autorització"`) co-occurring alongside an upstream `PDM-1.0` rights URL. Before final commercial GA signoff, verify/exclude any rows carrying that specific sub-institution free-text restriction if present in active training manifests (`37`–`39` rows in `v3_140m_v5`/`iter29`, which are predominantly `mdc_enricmorera_*` / `mdc_partiturBC_*` / `mdc_PMautors_*`).
  - Not yet listed explicitly by name in `docs/DATA_PROVENANCE_AND_LEGALITY.md §3.1` table (covered via `PDM-1.0` + `audit_hw_variance.py --strict --require-legal-chain`); candidate for explicit §3.1 addition after verifying the sub-institution note above.
