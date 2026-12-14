# PROGRESS — `mzk-czech` (Moravian Library Brno — MZK Kramerius v7)

## Timeline & Harvest Waves

1. **Mega-Corpus 200 GB Sweep (`HWFleet-09`, `2026-12-04`):**
   - Harvested **`5,138` pages** (`3.705 GB` raw manifest bytes) across **`120` unique works** from MZK Kramerius v7 (`accessibility:public`, `licenses:['public']`, `genres.facet:'Hudební rukopisy'`) into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_09_central_eu\mzk_czech_hw\`.
   - Recorded full 14-field legal chain-of-custody in `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_fleet_09.jsonl` (`source: "mzk_czech_hw"`) and `ATTRIBUTION_fleet_09.md`.
   - Era distribution: `19c`: `2,513` (`48.9%`), `20c_21c`: `1,671` (`32.5%`), `<=18c`: `954` (`18.6%`), `unknown`: `0`.

2. **Music-Only Visual Filtering & Disk State:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`4,820` / `5,138`** (`93.8%` retention!) across `120` works (`19c`: `2,340`, `20c_21c`: `1,551`, `<=18c`: `929`).
   - **Current disk state (`fleet_09_central_eu/mzk_czech_hw/`):** **`4,643` JPEGs** (`3.385 GB`) across `120` work subdirectories (`4,637` of `4,820` music-only manifest rows verified present on disk).

3. **Downstream Pool Routing & Training Inclusion:**
   - **Archival prints / `EXP-L8` pool:** Because `fleet_09_central_eu` was omitted from `PURE_HW_FLEET_HINTS` in `prune_megacorp_music_only.py`, all `4,820` music-only `mzk_czech_hw` rows were routed into `megacorp_archival_prints_music_only.jsonl` (rather than `rlvr_megacorp_unlabeled_10k.tar`, which received `0` MZK rows).
   - **`EXP-L8` house-balanced pool (`D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl`):** **`4,624` pages** (`116` works, `19.73%` share of the `23,436`-page L8 pool, max `139` pages/work) retained after Vault-60/EvalBlocklist/hygiene filtering (100% of clean MZK pages preserved).
   - **Active supervised training (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`):** **`0` rows** (note: substring `mzk` appears in Polish `PL-KOZmzk` / unrelated hashes — verified `0` true `mzk_czech_hw` rows).
   - **GOLD alignment (`gold_v2` / `gold_v3` / `gold_v4`):** **`0` rows**.
