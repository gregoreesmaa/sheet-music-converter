# PROGRESS — `blb-karlsruhe` (Badische Landesbibliothek Karlsruhe — `D-KA`)

## Timeline & Harvest Waves

1. **RISM / IIIF Resolver Setup (`scripts/harvest_mega_unlabeled_hw.py`, `tmp-train/mvd/harvest_real_hw_20c21c_boost.py`):**
   - Verified BLB Karlsruhe IIIF v20 endpoint (`https://digital.blb-karlsruhe.de/i3f/v20/<id>/manifest`) and per-record `<dc:rights>` allowlist filtering (`PDM-1.0` / `CC0-1.0` / `CC-BY-4.0`; all NC/ND/SA/InC rejected).

2. **Mega-Corpus 200 GB Sweep (`HWFleet-08`, `2026-12-04`):**
   - Harvested **`17,874` pages** across **`641` unique works** (`12.073 GB` manifest bytes / `11.244 GB` summary) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\blb_karlsruhe\`.
   - `100%` of harvested pages fall in `19c` (`16,913`) or `20c_21c` (`961`) — **`0` `<=18c` pages** and **`0` `unknown` era pages**.
   - Top identified composers: Ludwig Keller (`924`), Vinzenz Lachner (`411`), Max Brauer (`279`), Margarete Schweikert (`252`), Justus Körnlein (`165`), Carl Berthold Ulrich Friedemann (`149`), Heinrich Proch (`140`); `13,075` pages have `composer=unknown` in OAI-PMH metadata.

3. **Music-Only Pruning, RLVR Packing & Pre-Engraved Split:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`15,387` / `17,874`** (`86.09%`) retained across all **`641` works** (`19c`: `14,570`, `20c_21c`: `817`).
   - **RLVR 10k tar (`rlvr_megacorp_unlabeled_10k.tar`):** **`883` pages** (`338` works) packed (`776` `19c`, `107` `20c_21c`; `p00000.jpg` is `blb_karlsruhe_5434291/p0007.jpg`).
   - **EXP-L8 pre-engraved pool (`exp_l8_pre_engraved_house_balanced.jsonl`):** **`126` pages** (`3` works, `19c`) kept out of `131` (`3` works) routed into `megacorp_archival_prints_music_only.jsonl`.
   - **Current disk state (`fleet_08_nordic/blb_karlsruhe/`):** **`561` JPEGs** (`0.389 GB`) remain on disk across `641` work subdirectories after post-packing bulk pruning.

4. **GOLD Matching & Supervised Pseudo-Labeling Waves:**
   - **GOLD matching (`gold_harvest_v2`–`v4`):** `69` rows (`8` works, e.g. Clara Faisst `blb_karlsruhe_4823758`) queued in `gold_harvest_v3/wave10_gold_priority_queue.jsonl`; **`0` final GOLD verified rows** promoted.
   - **Wave 10 (`noisy_student_exp_l3_400`):** `12` raw / `9` pruned (`3` promoted into `v3_140m_v5` & `iter29`).
   - **Wave 13 (`noisy_student_iter25_s2_4k` pure-HW 19c–21c):** `118` raw / `96` pruned (`19c`: `86`, `20c_21c`: `10`; `9/9` visual eyeball QA PASS — 100% genuine HW); `75` promoted into `v3_140m_v5`, `84` into `iter29`.
   - **Wave 14a (`wave14a_dual_teacher_consensus`):** `22` inferred by both teachers; **`2` dual-teacher consensus pages** (`2` works, `20c_21c`) promoted into both `v3_140m_v5` and `iter29`.
   - **Wave 15b (`noisy_student_exp_l5c_200` pure-HW):** `227` raw / **`200` pruned** (#1 archive in Wave 15b; `190` `19c`, `10` `20c_21c`), `148` promoted into `iter29`.
   - **Active supervised totals:** **`80` rows** (`70` `19c`, `10` `20c_21c`) in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`; **`237` rows** (`217` `19c`, `20` `20c_21c`) in `D:\tmp\uni_fullpage_iter29.jsonl`.
