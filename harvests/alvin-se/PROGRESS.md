# PROGRESS — `alvin-se` (Alvin Portal — Swedish Cultural Heritage Consortium)

## Timeline & Harvest Waves

1. **Global Public Archive Audit (`progress.md` L2742):**
   - Identified Alvin Portal Sweden (`PDM 1.0 + CC0`) among the Top 3 non-German/non-US commercial-safe manuscript archives alongside BNE Digital Spain and `e-manuscripta.ch`.

2. **OAI-PMH Discovery & Mega-Corpus 200 GB Sweep (`HWFleet-08`, `2026-12-04`):**
   - Probed Alvin OAI-PMH (`D:\tmp\mega_corpus_200gb\tmp\probe_alvin_kb.py`, `probe_alvin_rdf.py`) and built an inventory of **`3,189` OAI-PMH records** in `D:\tmp\mega_corpus_200gb\tmp\alvin_inventory.jsonl`.
   - Harvested **`3,003` pages** (`1.865 GB`) across **`115` unique works** into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\alvin_se\`, finalized `2026-12-04T13:08:54Z` in `manifest_fleet_08.jsonl` and `ATTRIBUTION_fleet_08.md`.
   - All `3,003` rows verified `CC0-1.0`, `commercial_use_allowed: true`, with full 14-field legal chain.

3. **Music-Only Visual Filtering & Disk State:**
   - **Music-only filter (`manifest_all_fleets_music_only.jsonl`):** **`2,212` / `3,003`** (`73.7%` retention) across `115` works (`19c`: `1,654`, `<=18c`: `381`, `20c_21c`: `115`, `unknown`: `62`).
   - **Current disk state (`fleet_08_nordic/alvin_se/`):** **`2,115` JPEGs** (`1.530 GB`) across `115` work subdirectories (`2,054` of `2,212` music-only manifest rows verified present on disk).

4. **Downstream Pool Routing & Training Inclusion:**
   - **RLVR 10k tar (`rlvr_megacorp_unlabeled_10k.tar`):** **`8` pages** packed (`19c`).
   - **`EXP-L8` house-balanced pool (`D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl`):** **`2,045` pages** (`112` works, `8.73%` share of the `23,436`-page L8 pool, max `137` pages/work) retained out of `2,212` routed into `megacorp_archival_prints_music_only.jsonl` (100% of clean Alvin pages preserved).
   - **Active supervised training (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`):** **`0` rows** (note: `2` `v4_wave_pvg_tab` rows matched substring `alvin` in unrelated names — verified `0` true `alvin_se` rows).
   - **GOLD alignment (`gold_v2` / `gold_v3` / `gold_v4`):** **`0` rows**.
