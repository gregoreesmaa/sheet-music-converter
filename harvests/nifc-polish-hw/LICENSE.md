# LICENSE — `nifc-polish-hw`

- **Commercial Training Status:** **ALLOWED** (Commercial-Clean Institutional Allowlist — `docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1, line 44).
- **Symbolic Ground Truth (`**kern` → MusicXML → `bekern`):**
  - `pl-wnifc/humdrum-polish-scores` (`8,911` verified files; `7` empty-header files excluded) & `pl-wnifc/humdrum-chopin-first-editions` (`512` files): **`CC-BY-4.0`** (The Fryderyk Chopin Institute / NIFC, `https://nifc.pl`, `https://polishscores.org`, `https://chopinscores.org`). Commercial use explicitly permitted; attribution recorded in `THIRD_PARTY_NOTICES.md`.
- **Manuscript & Print Scans:**
  - `polish.musicsources.pl` / `repozytorium.nifc.pl`: **EU CDSM Directive 2019/790 Art. 14 / EU POPC 2.3.2 Open Access (`EU-POPC2-PD-Art14`)** (explicitly user-approved Option 2 for 16th–20th c. Public Domain holdings).
  - Staatsbibliothek zu Berlin (`d-b`) subset (`32` candidates): verified per-PPN **`PDM-1.0`** via SBB METS XML.
- **Active `v5` Manifest License Breakdown (`712` real-scan rows):**
  - `CC-BY-4.0` / `CC-BY 4.0`: `695` rows
  - `PDM-1.0`: `17` rows
  - *(Plus `3,223` `hw_sim`/`synth_hw` rows under `CC0-1.0` / `CC-BY-4.0`)*
- **Exclusions Enforced:**
  - `composer_death_year <= 1950` enforced (`81` `death > 1950` works excluded).
  - `37` `gallica.bnf.fr` works hard-blocked; `432` rejected `YEM` license entries excluded; any `NC` / `InC` / restricted `rights_note` hard-rejected; zero eval leakage.
