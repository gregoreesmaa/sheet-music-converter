# Goal — Digital Commonwealth (`digital-commonwealth`)

## Objective
Harvest commercial-clean (`PDM-1.0` / `CC0-1.0` / `NoC-US`) handwritten music manuscripts from **Digital Commonwealth / Boston Public Library** (`www.digitalcommonwealth.org`, RISM siglum `US-Bp`, including Harvard Musical Association & BPL Allen A. Brown collections) via its JSON + IIIF Presentation v2 API.

## Role in Mega-Corpus Fleet
- Assigned to **HWFleet-05 Reassigned** (`D:\tmp\mega_corpus_200gb\tmp\run_fleet_05_wien_us.py` → `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_wien_us\`) alongside Wienbibliothek im Rathaus (`A-Wst`, `wienbibliothek`) after `e-manuscripta.ch` hit early exhaustion, to add US archival manuscript diversity under a combined `12.572 GB` quota.
- Enforced `commercial_use_allowed: true`, `composer_death_year <= 1950`, explicit `"No known copyright restrictions"` (`rights_ss`), atomic `global_ledger.sqlite` dedup, and zero eval-set overlap.
