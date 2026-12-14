# License & Legal Provenance — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

- **Allowlist Status:** **Metadata Crosswalk Only → Upstream Allowlisted IIIF Libraries (`PDM-1.0` / `CC0-1.0`).**
- **Legal Mechanism:** Rather than redistributing or scraping IMSLP-hosted PDFs, `harvest_imslp_ppns.py` parses IMSLP `Category:Manuscripts` wikitext solely to extract upstream persistent identifiers (`PPN`, `bsb`, `id`, `vlid`, `hdl`) and downloads images directly from commercial-clean allowlisted libraries listed in `docs/DATA_PROVENANCE_AND_LEGALITY.md` §3.1:
  - **SBB Berlin (`D-B`)**: `1,191` files — `Public Domain Mark 1.0` (verified live `HTTP 200`)
  - **SLUB Dresden (`D-Dl`)**: `531` files — `Public Domain Mark 1.0` (verified live `HTTP 200`)
  - **ÖNB Vienna (`A-Wn`)**: `479` files — `PDM-1.0` / `CC0-1.0`
  - **BSB Munich (`D-Mbs`)**: `406` files — `Public Domain Mark 1.0` (verified live `HTTP 200`)
  - **Library of Congress (`LoC`)**: `82` files — Public Domain / `NoC-US`
  - **Polona (`PL-Wn`)**: `37` files — `Domena Publiczna` / `PDM-1.0`
  - **Sibley Music Library (`SibleyScan`)**: `27` files — PD manuscript (`HTTP 200`)
  - **Wienbibliothek im Rathaus**: `20` files — `PDM-1.0` / `CC0-1.0`
- **Dual-Jurisdiction PD Floor:** Hard-enforced `composer_death_year <= 1950` (`958 + 688 = 1,646` post-1950 works skipped; `2,332 + 212 = 2,544` unknown-death works skipped).
- **Quarantine Enforcement:** Zero BnF Gallica (`btv1b`), zero `CC-BY-NC`, zero `CC-BY-SA`, zero eval-blocklist works (`31` skipped across Phases 1–2).
- **Digital Score Pairing Licenses:** Matched against commercial-clean local digital scores (`pdmx_curated`, `openscore_lieder` `CC0-1.0`, `openscore_sq` `CC0-1.0`, `bach_chorales_fb`, `nifc_polish` `EU-POPC2-PD-Art14` / `CC-BY-4.0`).
