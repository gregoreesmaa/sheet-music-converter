# License & Legal Provenance — Wikimedia Commons (`wikimedia-commons`)

- **Allowlist Status:** **Allowed (per-work license check)** per `docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1 (`commons.wikimedia.org`: verified PD / CC0 / CC-BY works only).
- **Commercial Use Allowed:** `100.0%` (`commercial_use_allowed: true` enforced on every harvested row).
- **Dual-Jurisdiction PD Floor:** `composer_death_year <= 1950` and `lyricist_death_year <= 1950` enforced for all `PDM-1.0` rows.

## SPDX Breakdown
- **`HWFleet-07` (`manifest_fleet_07.jsonl`, `4,416` rows):**
  - `PDM-1.0`: `4,373` pages (No attribution required)
  - `CC0-1.0`: `43` pages (No attribution required)
- **Earlier `unlabeled_hw/manifest.jsonl` (`1,333` rows):**
  - `PDM-1.0`: `1,203` pages
  - `CC0-1.0`: `106` pages
  - `CC-BY-4.0`: `24` pages (Attribution required if promoted)
- **Active Training Subset (`uni_fullpage_v3_140m_v5.jsonl`, `13` rows):**
  - `100%` `PDM-1.0` (including Chopin Op.18 p1 `wc_11233741`, death year `1849`).

## Enforced Exclusions
Zero `CC-BY-SA`, zero `CC-BY-NC`, zero `CC-BY-ND`, zero `GFDL`, zero `Fair Use`, zero `InC`, zero BnF Gallica (`gallica.bnf.fr` / `btv1b`) re-uploads, zero post-1950 composers or banned poets.
