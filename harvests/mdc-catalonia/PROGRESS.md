# PROGRESS — `mdc-catalonia` (Memòria Digital de Catalunya — MDC CSUC)

## Timeline & Harvest Waves

1. **Mega-Corpus 200 GB Sweep (`HWFleet-10`, `2026-12-04`):**
   - Harvested **`51,318` pages** across **`2,627` unique works** (`27.047 GB` manifest byte sum; `~25.2 GB` on-disk pre-prune within `HWFleet-10`'s `25.3151 GB / 32.0 GB` total) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_10_anglo_med\mdc_catalonia\`, making `mdc_catalonia` the **#1 largest archive** in the `250,314`-page Mega-Corpus.
   - Strict gate rejections logged in `stats_fleet_10.json`: `mdc_legal_reject: 2,911`, `no_stafflines: 4,098`, `era_cap_unknown: 1,906`, `dup_sha256: 1,245`, `era_cap_<=18c: 1,158`, `era_cap_19c: 802`.
   - Top composers: Enric Morera (`21,562` pages), Felip Pedrell (`4,665`), Enric Granados (`4,048` across date variants), Francesc Forns i Sabater (`3,345`), Josep Martí i Cristià (`1,185`), Richard Wagner (`568`).

2. **Music-Only Pruning & RLVR / Pre-Engraved Packing:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`44,922` / `51,318`** (`87.54%`) retained across **`2,544` works** (`20c_21c`: `35,578`, `19c`: `5,681`, `<=18c`: `2,568`, `unknown`: `1,095`) — #1 largest music-only source in Mega-Corpus.
   - **RLVR 10k tar (`rlvr_megacorp_unlabeled_10k.tar`):** **`2,897` pages** (`809` works) packed — #1 repository in the 10k RLVR benchmark (`2,591` `20c_21c`, `237` `19c`, `69` `<=18c`).
   - **EXP-L8 pre-engraved pool (`exp_l8_pre_engraved_house_balanced.jsonl`):** **`132` pages** (`3` works, `20c_21c`) kept out of `139` (`5` works) routed into `megacorp_archival_prints_music_only.jsonl`.
   - **Current disk state (`fleet_10_anglo_med/mdc_catalonia/`):** **`1,406` JPEGs** (`0.776 GB`) remain on disk across `2,627` work subdirectories after post-packing bulk pruning.

3. **GOLD Matching & Pseudo-Labeling Waves:**
   - **GOLD matching (`gold_harvest_v2` / `v3` / `v4`):** `4` Pass-A candidates in `gold_harvest_v2` (`1` row in `clean_verified_pre_qa.jsonl`, `pa_0065_f00.jpg` — did not survive final GOLD eyeball QA), `315` rows (`67` works) queued in `gold_harvest_v3/wave10_gold_priority_queue.jsonl`; **`0` final GOLD verified rows** promoted.
   - **Wave 10 (`noisy_student_exp_l3_400`):** `6` pages pseudo-labeled (`6` pruned; `2` promoted into `v3_140m_v5` & `iter29`).
   - **Wave 13 (`noisy_student_iter25_s2_4k`):** `2` pages pseudo-labeled (`2` pruned; `1` promoted into `v3_140m_v5` & `iter29`).
   - **Wave 14a (`wave14a_dual_teacher_consensus_iter25_4k_expl5b_200`):** `779` (Teacher A) / `780` (Teacher B) pages inferred; **`34` high-agreement dual-teacher consensus pages** (`26` unique works, `100%` `20c_21c`, `PDM-1.0`) promoted into both `uni_fullpage_v3_140m_v5.jsonl` and `uni_fullpage_iter29.jsonl`.
   - **Wave 15b (`noisy_student_exp_l5c_200`):** `5` raw / `2` pruned pages (`20c_21c`), both included in `uni_fullpage_iter29.jsonl`.
   - **Active supervised totals:** **`37` rows** (`26+` works: `35` `20c_21c`, `2` `19c`) in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`; **`39` rows** (`37` `20c_21c`, `2` `19c`) in `D:\tmp\uni_fullpage_iter29.jsonl`.
