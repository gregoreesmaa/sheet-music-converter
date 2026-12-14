# Progress — Wikimedia Commons (`wikimedia-commons`)

## Harvest Timeline & Milestones
1. **Initial Mega-Corpus Seed (`unlabeled_hw/wikimedia_commons` & `unlabeled_hw/manifest.jsonl`):**
   - Indexed `1,333` Wikimedia Commons rows (`<=18c: 506`, `19c: 180`, `20c_21c: 480`, `unknown: 167`; licenses: `1,203 PDM-1.0`, `106 CC0-1.0`, `24 CC-BY-4.0`). `73` files remain in `D:\tmp\mega_corpus_200gb\unlabeled_hw\wikimedia_commons\`.
2. **Fleet 07 Bulk Harvest (`HWFleet-07`, `2026-12-04T16:09:57Z`):**
   - Harvested **`4,416` verified commercial-clean music pages** across **`227` unique works** (`2.307 GB`) recorded in `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_fleet_07.jsonl` (`4,038` `.jpg` files currently on disk in `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_07_wikimedia\`).
   - Era split (`manifest_fleet_07.jsonl`): `20c_21c: 3,436` (`77.8%`), `19c: 591` (`13.4%`), `<=18c: 330` (`7.5%`), `unknown: 59` (`1.3%`).
3. **Music-Only Pruning (`prune_megacorp_music_only.py`):**
   - **`4,191` pages** (`219` unique works) survived music-only pruning into `manifest_all_fleets_music_only.jsonl` (`20c_21c: 3,299`, `19c: 514`, `<=18c: 322`, `unknown: 56`).
   - **Important routing outcome:** All `4,191` surviving Wikimedia pages were routed to `megacorp_archival_prints_music_only.jsonl` rather than the pure-HW bucket because Wikimedia Commons music categories mix genuine autographs with vintage engraved/lithographed prints.
4. **Pseudo-Labeling & Gold Cross-Reference:**
   - **Wave 3 (`2026-12-02`):** `harvest_real_hw_pseudolabels.py` (`check_noisy_archive()`) hard-banned `commons_wikimedia` and `wikimedia_commons` by default (`--include-noisy-archives=False`).
   - **Gold Harvest v4 (`2026-12-04`, `gold_harvest_v4_full97k`):** Promoted **`1` eyeball-verified 1-to-1 `real_hw_gold` page** (`gold_v4_hw_09_chopin_valse_op18_p1.jpg`, `wc_11233741`, Chopin Grande Valse Brillante Op.18 p1 autograph, 4 systems `m=1..34`, `PASS_1TO1_VERIFIED`).
   - **Wave 10 (`2026-12-05`, `ns-v4-wave10-megacorp-gold-t4`):** Accepted `42` Wikimedia pages in Wave 10 pseudo-label output (eyeball QA noted ~40–45% vintage engraved prints across the Wave 10 queue); **`12` `real_hw_pseudo` pages** from `fleet_07_wikimedia` were admitted into `iter29` and `v3_140m_v5`.
5. **Current Training Inclusion (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`):**
   - **`13` total rows** (`1` `real_hw_gold` + `12` `real_hw_pseudo`).
