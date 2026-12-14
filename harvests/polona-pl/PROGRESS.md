# PROGRESS — `polona-pl`

## Completed Waves
1. **RISM `PL-Wn` Incipit Harvest (`tmp-train/mvd/harvest_polona_rism.py` → `D:\tmp\rism-pdm-hw-extra/`):**
   - Exhausted `70` RISM `PL-Wn` sources → `69` PAE converted (`100%`) & license-verified → **`66` verified pairs** (`33` portrait / `33` landscape; `0` eval overlap). Grouped under UNLABELED (opening-staff incipits only).
2. **Chopin Autograph Pairing (`D:\tmp\pdm-bach-chopin-hw/`):**
   - Paired **`18` Polona Chopin autograph works / `136` pages** against `nifc_chopin` `CC-BY-4.0` symbolic scores (`100%` `bekern-decode` `rc=0`).
3. **Bulk Unlabeled Corpus Downloads (`11,440` pages across 5 pools):**
   - `D:\tmp\hw-corpus-50k\archives_pd\images\polona_pl`: **`533`** pages (`PDM-1.0`).
   - `D:\tmp\hw-corpus-20c21c\early20c_modernist\images\polona_pl`: **`1,081`** pages.
   - `D:\tmp\hw-corpus-20c21c\folk_choral_jazz\images` (`polona*`): **`2,266`** pages.
   - `D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images` (`polona*`): **`994`** pages.
   - `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_09_central_eu\polona_pl`: **`6,566`** pages across **`1,134`** non-empty works (`1,223` work dirs).
4. **Offline Cross-Archive Symbolic Join (`scripts/harvest_rism_polona_gold.py` → `D:\tmp\polona_paired_gold/`):**
   - Scanned `703` unique Polona works (`4,874` pages from `hw-corpus-50k` + `hw-corpus-20c21c`) against `digital_97k_meta_index.sqlite` + Mutopia.
   - Produced **`82` matched works / `512` pages** in `D:\tmp\polona_paired_gold\jobs.jsonl` (`47` `19c`, `35` `20c_21c`).
5. **Symbolic GOLD Alignment & Eyeball QA (`D:\tmp\symbolic_hw_gold_polona_snap2220/`):**
   - Aligned **`28`** snapshot pages → eyeball-verified **`24`** pages → **`23`** `65/35` photo/clean GOLD+pre-engraved pages (`13` `real_hw_gold`, `10` `pre_engraved`).
6. **Active Training Manifest Integration:**
   - **`67`** Polona real-scan rows live in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`68` in `D:\tmp\uni_fullpage_iter29.jsonl`).
7. **2026-12-14 CPU Model-Free + RowNet Rescue (`D:\tmp\gold_rescue_2026_12_14\out_polona_paired_gold\`):**
   - Ran upgraded `tmp-train/mvd/modelfree_slicer.py --neural-rescue rownet` (`rownet_v2.onnx`, CPU-only) on all `82` works in `D:\tmp\polona_paired_gold\jobs.jsonl`: rescued **`+1` strict single-page GOLD page** (`rism_polona_polona_MTA5ODIzMzE3_polona_MTA5ODIzMzE3_c0004_4b1f3819`, `5` systems, `m=[0,24)`, `5/5` Rust `bekern2musicxml` compile pass). Rejections: `rej_verovio=40` (`30` `tier1_decoy_fail_s0` — interior pages starting past `m=0`), `rej_staff_mismatch=28`, `rej_part_measure_mismatch=12`, `rej_no_xml=1`. Remaining `81` works remain prime candidates for free Kaggle `2×T4` teacher-guided symbolic DP (`align_cached_hw_symbolic.py`).

## Remaining / Active Backlog
- Run GPU/DP symbolic alignment on the remaining queued works in `D:\tmp\polona_paired_gold\jobs.jsonl` (`82` works / `512` pages) and expand cross-archive matching to the `6,566` `fleet_09_central_eu` pages (`1,134` works).
- Optionally run dual-teacher pseudo-labeling on curated `20c_21c` Polona handwritten pages after `UniOMR-144M` training.
