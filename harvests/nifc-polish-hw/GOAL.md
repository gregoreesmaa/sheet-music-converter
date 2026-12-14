# GOAL — `nifc-polish-hw` (NIFC Polish Music Heritage & Chopin Digital Scores, `PL-Wnifc`)

- **Archive / Institution:** Narodowy Instytut Fryderyka Chopina (The Fryderyk Chopin Institute, `PL-Wnifc`) — `pl-wnifc/humdrum-polish-scores` (`8,918` `.krn` files across `24` Polish & European archives) + `pl-wnifc/humdrum-chopin-first-editions` (`512` `.krn` files), paired with NIFC Islandora / `polish.musicsources.pl` (`/rekopisy/` manuscripts and engraved prints) + SBB Berlin (`d-b`) `PDM-1.0` scans.
- **Strategic Objective:**
  1. Harvest diplomatic full-score `19c`–`20c` (`death_year <= 1950`) handwritten manuscripts with global `!!LO:PB` / `!!LO:LB` page/system breaks to build eyeball-verified single-page `real_hw_gold` (`65/35` photo/clean) training pairs.
  2. Harvest NIFC historic engraved prints (`pre_engraved` `65/35`) and unlabeled `/rekopisy/` manuscript pages for Stage-1 SSL (`D:\tmp\unlabeled-10k-real\nifc_hw`).
  3. Stage and GPU-align standalone NIFC partbook works (`1,158` works / `25,970` pages) on Kaggle `2×T4` (`$0 / 0 CU`) into promoted `real_hw_gold` pages.
  4. Use NIFC `CC-BY-4.0` symbolic MusicXML scores as a clean permissive source pool for `hw-score-sim` (`hw_sim` / `synth_hw`) generation.
- **Guardrails:** Strictly `CC-BY-4.0` symbolic `.krn` + `EU-POPC2-PD-Art14` / `PDM-1.0` scans, `composer_death_year <= 1950`, hard-exclude `gallica.bnf.fr` (`37` works), `NC`/`InC`, Sandomierz DjVu-only (`1,007`), and zero overlap with `OMR-NorthStar v0.3`, `Vault-60`, `suite31_hw`, or `gate20`.
