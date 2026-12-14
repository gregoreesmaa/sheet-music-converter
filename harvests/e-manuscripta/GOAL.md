# GOAL — `e-manuscripta` (Swiss Archival Consortium)

- **Slug:** `e-manuscripta`
- **Source Institution:** `e-manuscripta.ch` — Swiss Libraries & Archives Consortium (`CH-Zz` Zentralbibliothek Zürich, `CH-Bu` Universitätsbibliothek Basel, `CH-SO` Zentralbibliothek Solothurn, `CH-SH` Schaffhausen)
- **Harvest Mission:** Acquire commercial-clean (`PDM-1.0` / `CC0-1.0`) historical and modern handwritten music manuscripts via OAI-PMH (`set=noten`) + IIIF Presentation API v2 (`https://www.e-manuscripta.ch/i3f/v20/<id>/manifest`) to diversify non-German/non-US handwriting styles, 19c–20c Swiss/European autographs, and portrait/landscape layouts for `UniOMR` unlabeled RLVR, pseudo-labeling, and style-pool synthesis.
- **Target Quota (`HWFleet-05`):** `16.0 GB` raw unlabeled handwritten manuscript pages under `VARIANCE.md v5` 14-field legal chain-of-custody, strict `composer_death_year <= 1950`, and zero overlap with held-out eval sets (`NorthStar v0.3`, `Vault-60`, `suite31_hw`, `gate20`).
- **Success Criteria:**
  1. High music-page purity (low correspondence/prose/cover contamination).
  2. Clean 19c–21c era balance (avoiding `<=18c` cap overrun).
  3. Downstream promotion into music-only RLVR pools (`rlvr_megacorp_unlabeled_10k`) or verified full-page GOLD / dual-teacher pseudo-labels (`uni_fullpage_*`).
