# LICENSE — `polona-pl`

- **Commercial Training Status:** **ALLOWED** (Commercial-Clean Institutional Allowlist — `docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1).
- **Primary License / Legal Basis:** **Domena Publiczna / `PDM-1.0`** (National Library of Poland / Biblioteka Narodowa, `PL-Wn`, explicit commercial-use permission on Public Domain holdings).
- **Active `v5` Manifest License Breakdown (`67` rows):**
  - `PDM-1.0`: `50` rows
  - `CC0-1.0`: `15` rows
  - `CC-BY-4.0`: `2` rows (symbolic ground truth paired with `nifc_chopin` / NIFC; attribution in `THIRD_PARTY_NOTICES.md`)
- **Dual-Jurisdiction PD Compliance (`US` & `EU life+70`):**
  - Enforced `composer_death_year <= 1950` and `lyricist_death_year <= 1950` in `scripts/harvest_rism_polona_gold.py` (`22` works skipped for `death > 1950` or unknown) and `tmp-train/mvd/audit_hw_variance.py --strict`.
- **Technical / TDM Compliance:**
  - `polona2.pl` TDM opt-out & rate-limit guards are unit-tested (`tmp-train/mvd/test_harvest_20c_modernist.py`, `test_harvest_20c_stage_salon_pedagogy.py`).
  - Zero `CC-BY-NC`, zero `gallica.bnf.fr`, zero eval leakage.
