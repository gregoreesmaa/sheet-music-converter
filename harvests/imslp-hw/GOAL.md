# Goal — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

## Objective
Use IMSLP (`Category:Manuscripts` and legacy holograph-century categories) strictly as a **metadata & persistent-identifier crosswalk** (`harvest_imslp_ppns.py`) to resolve upstream commercial-clean IIIF / Public Domain Mark (`PDM-1.0`) manuscripts hosted by allowlisted national/research libraries (SBB Berlin, SLUB Dresden, ÖNB Vienna, BSB Munich, Library of Congress, Polona, Sibley, Wienbibliothek) — avoiding direct scraping of IMSLP-hosted files — and pair them with local permissive digital scores (`pdmx_curated`, `openscore_lieder`, `openscore_sq`, `bach_chorales_fb`, `nifc_polish`) for single-page `real_hw_gold` forced alignment.

## Target Criteria
- **Crosswalk-Only Provenance:** Resolve concrete upstream library IDs (e.g., `SBB PPN*`, `BSB bsb*`, `SLUB id*`, `ÖNB`, `Wienbibliothek vlid*`) and verify `HTTP 200` + `PDM-1.0` / `CC0-1.0` directly from the holding institution's IIIF manifest.
- **Dual-Jurisdiction PD Floor:** Hard-exclude composers with `death_year > 1950` or unknown death year, plus all `eval_blocklist` works.
- **Single-Page GOLD Promotion:** Every promoted page must pass staff-count verification, DP forced alignment (`[m_start, m_end)` + `<sys>` slicing), and visual QA per `.agents/skills/hw-gold-harvest/SKILL.md`.
