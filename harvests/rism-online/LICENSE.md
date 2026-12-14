# License — `rism-online`

## Commercial-Clean Legal Proof

- **Allowlist Status:** Explicitly **Allowed** in `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.1): `RISM (rism.online)` — `CC0-1.0` / `PDM` catalog metadata + allowlisted IIIF holding libraries only (`D-Dl`, `D-B`, `D-Mbs`, `A-Wn`, `PL-Wn`, `CH-*`).
- **Active Training Manifest (`uni_fullpage_v3_140m_v5.jsonl`, `88` rows):** `100%` Public Domain Mark (`PDM-1.0`: `84`, `PDM 1.0`: `3`, `PDM 1.0 (ONB verified death<=1945)`: `1`).
- **Downloaded Pools:**
  - `D:\tmp\rism-pdm-hw\` (`11,125` pages) & `rism-pdm-hw-extra` (`66` pages): `100%` per-manifest verified `PDM-1.0` (`6,479` verified in `rism-pdm-hw`, `69` in `rism-pdm-hw-extra`).
  - Mega-corpus RISM fleets (`rism_slub`, `rism_onb`, `rism_sbb`, `rism_bsb`): `100%` `commercial_use_allowed = true` (`PDM-1.0` / `CC0-1.0` with `composer_death_year <= 1950` and `lyricist_death_year <= 1950`).

## Skipped / Rejected / Quarantined

- **Skipped at Harvest (`rism-pdm-hw`):** `596` sources license-rejected (`464` `rejected_license_token` including NC/ND/InC, `131` `no_license_metadata`, `1` `unrecognized_license`), `1,445` skipped for `no_iiif_url` / non-allowlisted IIIF host (including BnF Gallica), and `2` excluded for eval overlap (`1` `eval_standalone`, `1` `held_out_hw_pair`).
- **Hard-Quarantined in CI (`audit_hw_variance.py`):**
  - `rism-pdm-hw-intl`: quarantined for data hygiene (opening-staff incipits only, not full-page aligned).
  - Any BnF Gallica (`gallica`, `bnf.fr`, `btv1b`) or `CC-BY-NC` / `InC` IIIF manifests referenced by RISM records are hard-blocked at both harvest time and CI audit time.
