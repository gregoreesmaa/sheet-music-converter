# PROGRESS — `e-manuscripta` (Swiss Archival Consortium)

## Timeline & Harvest Waves

1. **Early RISM / International Pilot (`rism-pdm-hw-intl` & `unlabeled-10k-real/intl_hw`):**
   - **Labeled incipits (`D:\tmp\rism-pdm-hw-intl\`):** `300 / 300` Swiss `e-manuscripta.ch` (`299` `CH-Bu`, `1` `CH-SO`; `22` portrait / `278` landscape) paired with RISM `CC-BY 4.0` MEI opening incipits. **Later quarantined** in `docs/DATA_PROVENANCE_AND_LEGALITY.md §3.2` ("Opening-staff incipits only — not full-page aligned") and removed from disk.
   - **Unlabeled full pages (`D:\tmp\unlabeled-10k-real\intl_hw\`):** `450` verified real handwritten music pages across `126` distinct manuscripts (`227` UB Basel, `217` ZB Zürich, `4` Solothurn, `2` Schaffhausen; `76.7%` portrait; `0.189 GB`). **Still present on disk.**
   - **Legacy `hw-corpus-50k` (`D:\tmp\hw-corpus-50k\archives_pd\images\e_manuscripta\`):** `15` JPEG pages (`0.004 GB`) on disk.

2. **Mega-Corpus 200 GB Sweep (`HWFleet-05`, `2026-12-04`):**
   - Cached `1,979` OAI-PMH `set=noten` records in `D:\tmp\mega_corpus_200gb\tmp\emanuscripta_oai_cache.jsonl`.
   - Harvested **`5,967` pages** (`3.428 GB` summary / `3.680 GB` manifest byte sum) across **`457` unique works** (`CH-Zz`: `3,777`, `CH-Bu`: `2,049`, `CH-SO`: `140`, consortium: `1`) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_emanuscripta\`.
   - Quota stopped at `3.43 GB / 16.0 GB` (`12.57 GB` unfilled) because `set=noten` was exhausted/noisy; `HWFleet-05` was reassigned to `fleet_05_wien_us` (`16,528` pages) and `fleet_05_de_leipzig_darmstadt` (`4,620` pages).

3. **Music-Only Pruning, RLVR Packing & Supervised Inclusion:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`4,590` / `5,967`** (`76.9%`) retained across `417` works (`19c`: `2,514`, `<=18c`: `1,896`, `20c_21c`: `140`, `unknown`: `40`).
   - **Current disk state (`fleet_05_emanuscripta/`):** Only **`138` JPEGs** (`0.078 GB`; `131` in music-only manifest) remain on disk across `457` work subdirectories (`unlabeled_hw/e_manuscripta/` has `50` empty subdirs, `0` JPEGs) after downstream cleanup/packing.
   - **RLVR 10k tar (`rlvr_megacorp_unlabeled_10k.tar`):** **`228` pages** packed (`<=18c`: `142`, `19c`: `86`).
   - **EXP-L8 pre-engraved pool (`exp_l8_pre_engraved_house_balanced.jsonl`):** **`12` pages** (`2` works) kept out of `21` routed into `megacorp_archival_prints_music_only.jsonl`.
   - **Active supervised training (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`):** **`1` row** (`noisy_student_iter25_s2_4k_bekern_full_v4_wave13_pure_hw_t4`, `fleet_05_emanuscripta\2336\p0004.jpg`, `19c`, `PDM-1.0`).
   - **GOLD alignment (`gold_v2` / `gold_v3` / `gold_v4`):** **`0` rows** (1 raw cross-corpus match in `megacorpus_gold_harvest/cross_corpus_matches.jsonl`, never promoted).
