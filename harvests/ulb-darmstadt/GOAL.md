# GOAL — `ulb-darmstadt` (ULB Darmstadt — *TUdigit*, `D-DS`)

- **Slug:** `ulb-darmstadt`
- **Source Institution:** Universitäts- und Landesbibliothek Darmstadt — *TUdigit* (`tudigit.ulb.tu-darmstadt.de`, RISM Siglum `D-DS`, Hesse, Germany).
- **Harvest Mission:** Acquire commercial-clean (`CC0-1.0`) 18c–20c Darmstadt court and German Romantic handwritten music manuscripts via TUdigit OAI-PMH (`set=musikhandschriften`) + IIIF v2 (`https://tudigit.ulb.tu-darmstadt.de/show/<Mus-Ms-id>/manifest.json`) to supply ultra-high-purity, dense multi-staff (`5+` staves) archival scores (Carl Amand Mangold, Christoph Graupner, Georg Joseph Vogler, Carl Maria von Weber, Beethoven, J.S. Bach, Telemann, Mozart) for `UniOMR` RLVR, pure-HW pseudo-labeling, and GOLD cross-corpus alignment.
- **Target Quota (`HWFleet-05` Final):** `2.858 GB` backfill quota assigned to `HWFleet-05` (`fleet_05_de_leipzig_darmstadt`) after `e-manuscripta.ch` and `fleet_05_wien_us`, under `VARIANCE.md v5` 14-field legal chain-of-custody, strict `composer_death_year <= 1950`, and zero overlap with held-out eval sets (`NorthStar v0.3`, `Vault-60`, `suite31_hw`, `gate20`).
- **Success Criteria:**
  1. Hit `100%` of the `2.858 GB` `HWFleet-05` backfill quota with `100%` `CC0-1.0` licensing.
  2. Maximize 19c multi-staff purity while capping 18c court repertoire (Graupner/Telemann) within `VARIANCE.md v5` era limits.
  3. Feed `rlvr_megacorp_unlabeled_10k`, pure-HW pseudo-labeling (`Wave 10`, `Wave 13`, `Wave 15b`), and GOLD alignment queues (`Wave 10`/`Wave 11`).
