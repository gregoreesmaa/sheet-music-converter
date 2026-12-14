# Progress — Internet Archive (`internet-archive`)

## Timeline Across Harvest Waves
1. **20c–21c Targeted Corpus (`D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl`):** Harvested **`153` verified pages** (`internet_archive`) across folk/choral/jazz, modernist, and stage/salon/pedagogy sub-corpora.
2. **Unified 11k Real-HW Scale Corpus (`D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl`):** Consolidated **`2,311` IA-hosted pages** (`1,837` `Internet Archive (PDM 1.0)`, `220` `internet_archive`, `204` `Gaylord Music Library, Washington University in St. Louis (Archive.org)`, `50` `Archivo Histórico / Archive.org (MEX-SCah)`). `archive_20c21c_boost` added `2` IA pages.
3. **Mega-Corpus Base Harvest (`D:\tmp\mega_corpus_200gb\unlabeled_hw\summary.json`):** Initial 21k base harvest saved `1,007` `internet_archive` pages (`78` files remain in `unlabeled_hw\internet_archive\`).
4. **Dedicated `HWFleet-06` (`D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_06_ia\`, finalized `2026-12-04T13:13:42Z`):** Ran to natural query exhaustion (`EXHAUSTED | filled_gb=3.330 | unfilled_gb=18.670` of `22.0 GB` quota), saving **`5,849` verified commercial-clean pages** across **`146` unique works** (`3,575.7 MB` in `manifest_fleet_06.jsonl` / `manifest_all_fleets.jsonl`).
5. **Music-Only Pruning & Archival Print Routing (`prune_megacorp_music_only.py`):** **`5,347` pages (`140` works, `3,342.0 MB`)** survived into `manifest_all_fleets_music_only.jsonl` (`502` pruned); **`5,251` JPEGs (`3,284.34 MB`)** currently reside on disk in `fleet_06_ia\` (`598` pruned from disk). All `5,347` survivors were routed to `megacorp_archival_prints_music_only.jsonl`.
6. **Pseudo-Labeling & GOLD Queue Waves:**
   - Wave 3 initially dropped IA via `check_noisy_archive()` default quarantine; Wave 4 added `--include-noisy-archives`.
   - Pseudo-label wave yields: `Wave 5` (`7` pruned), `Wave 8` (`15` pruned), `Wave 9` (`6` pruned), `Wave 10` (`16` pruned / `17` local).
   - Wave 12 pre-engraved GOLD candidates: `25` ranked / `24` vetted; `gold_harvest_v3` `wave10_gold_priority_queue.jsonl`: `167` IA entries (`3` in `manifest_pre_engraved_v3.jsonl`, `1` in `clean_verified_pre_qa.jsonl`); `gold_harvest_v4_full97k`: `2` in `clean_verified_pre_qa.jsonl`.
   - Wave 13 pure-HW explicitly excluded `archive.org` (`0` rows) to avoid print-vs-HW contamination.
7. **Active Training Manifests:** **`18` pseudo-labeled rows** are currently active in both `D:\tmp\uni_fullpage_iter29.jsonl` and `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`.

## Current Status
- **Active harvester running:** None (`HWFleet-06` finalized as `EXHAUSTED` on `2026-12-04`).
- **On-disk unlabeled pool:** `5,251` JPEGs in `fleet_06_ia\` (`3.28 GB`) + `78` in `unlabeled_hw\internet_archive\` + `2,311` in `hw_scale_100x` + `153` in `hw-corpus-20c21c`.
