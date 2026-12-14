# Goal — Internet Archive (`internet-archive`)

## Objective
Harvest commercial-clean (`PDM-1.0` / `CC0-1.0` / `CC-BY-4.0` / `NoC-US`) handwritten music manuscripts and vintage pre-1929 public-domain scores from **Internet Archive** (`archive.org` / `iiif.archive.org`) across multiple waves:
1. **Unlabeled Real-HW Mega-Corpus (`HWFleet-06`):** Dedicated `22.0 GB` quota (`D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_06_ia\`, `run_fleet_06.py`) targeting handwritten manuscript books (19c/20c band books, vocal/choral tunebooks, manuscript collections) via `archive.org/advancedsearch.php` + `iiif.archive.org/iiif/<id>/manifest.json`.
2. **20c–21c Real-HW Boost & Corpus Expansion:** Targeted 20c–21c folk, choral, jazz, stage/salon, and contemporary manuscripts (`harvest_20c_folk_choral_jazz.py`, `harvest_20c_modernist.py`, `harvest_20c_stage_salon_pedagogy.py`, `harvest_21c_contemporary.py`, `harvest_real_hw_20c21c_boost.py`, `harvest_unlabeled_10k.py`).
3. **Noisy-Student Pseudo-Labeling & GOLD Alignment:** Decode verified IA manuscript pages via Kaggle `2×T4` waves (`Wave 5`, `Wave 8`, `Wave 9`, `Wave 10`, `Wave 12`) and route archival printed plates to `megacorp_archival_prints_music_only.jsonl` for pre-engraved RLVR (`exp-l8`).

## Legal & Quality Constraints
- Per-work PD/license verification (`licenseurl`, `rights`, `possible-copyright-status`), `composer_death_year <= 1950` / pre-1929 US PD, zero `CC-BY-NC`/`ND`/`SA`/`InC`, zero eval-set overlap (`suite31_hw`, `OMR-NorthStar`, `gate20`, `Vault-60`).
