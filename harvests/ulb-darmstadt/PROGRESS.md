# PROGRESS — `ulb-darmstadt` (ULB Darmstadt — *TUdigit*, `D-DS`)

## Timeline & Harvest Waves

1. **Mega-Corpus 200 GB Sweep (`HWFleet-05` Final, `2026-12-04`):**
   - Harvested **`4,620` pages** across **`186` unique works** (`2.8578 / 2.8580 GB` summary quota = `99.99%` filled, `unfilled_gb: 0.0002`; `3.069 GB` manifest byte sum; `396.5` pages/min) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_de_leipzig_darmstadt\ulb_darmstadt\`.
   - `100%` `CC0-1.0` licensed, dominated by 19c (`3,234` pages = `72.30%` known) and `<=18c` (`1,109` = `24.79%`), with `130` `20c_21c` (`2.91%`) and `147` `unknown` (`3.18%`).
   - Top composers: Carl Amand Mangold (`2,204` pages), Christoph Graupner (`633`), Georg Joseph Vogler (`483`), Anonymus (`388`), Carl Maria von Weber (`201`), Friedrich Noack (`121`), Ludwig van Beethoven (`99`), J.S. Bach (`62`), Georg Philipp Telemann (`40`).

2. **Music-Only Pruning, RLVR Packing & Pre-Engraved Split:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`4,542` / `4,620`** (`98.31%` — highest music-only purity among regional fleets!) retained across **`184+` works** *(note: `manifest_all_fleets.jsonl` also has `411` `rism_slub` rows referencing Darmstadt in metadata, distinct from `ulb_darmstadt`'s `4,620` rows)*.
   - **RLVR 10k tar (`rlvr_megacorp_unlabeled_10k.tar`):** **`345` pages** (`101` works) packed (`230` `19c`, `107` `<=18c`, `8` `20c_21c`).
   - **EXP-L8 pre-engraved pool (`exp_l8_pre_engraved_house_balanced.jsonl`):** **`20` pages** (`2` works, `19c`, e.g. `Mus-Ms-1390`, `Mus-Ms-1522`) kept out of `22` (`2` works) routed into `megacorp_archival_prints_music_only.jsonl`.
   - **Current disk state (`fleet_05_de_leipzig_darmstadt/ulb_darmstadt/`):** **`213` JPEGs** (`0.107 GB`) remain on disk across `186` work subdirectories after post-packing bulk pruning.

3. **GOLD Matching & Supervised Pseudo-Labeling Waves:**
   - **GOLD queues (`gold_v2`, `gold_v3`, `wave10`, `wave11`):**
     - `gold_harvest_v2/pass_a_candidates.jsonl`: `1` work (`Mus-Ms-1323`, Bach BWV 525).
     - `gold_harvest_v3/wave10_gold_priority_queue.jsonl`: `120` rows (`17` works, `19c`, e.g. Berlioz `Mus-Ms-1392`).
     - `gold_harvest_wave10/wave10_hough_hits.jsonl`: `3` hits (`2` works: Weber `Mus-Ms-1377-02`, `Mus-Ms-1377-28`); `1` in `wave10_hough_for_promote.jsonl`.
     - `wave11_matched_hw_gold_queue.jsonl`: `10` rows (`<=18c`, `Mus-Ms-1323`); `2` ranked in `gold_harvest_wave11b/wave11b_ranked_candidates.jsonl`.
     - **`0` final GOLD verified rows** promoted in `gold_v2`–`v4`.
   - **Wave 10 (`noisy_student_exp_l3_400`):** `27` raw / `27` pruned (`19c`; `5` promoted into `v3_140m_v5` & `iter29`).
   - **Wave 11b (`noisy_student_iter25_s2_4k`):** `2` raw / `2` pruned (`<=18c`, `Mus-Ms-1323`).
   - **Wave 13 (`noisy_student_iter25_s2_4k` pure-HW):** `22` raw / `22` pruned (`21` `19c`, `1` `20c_21c`; `9` promoted into `v3_140m_v5`, `19` into `iter29`).
   - **Wave 15b (`noisy_student_exp_l5c_200` pure-HW):** `56` raw / `55` pruned (`19c`; `39` promoted into `iter29`).
   - **Active supervised totals:** **`14` rows** (`100%` `19c`, `CC0-1.0`) in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`; **`63` rows** (`100%` `19c`, `CC0-1.0`) in `D:\tmp\uni_fullpage_iter29.jsonl`.
