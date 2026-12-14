# Progress — Digital Commonwealth (`digital-commonwealth`)

## Timeline
- **2026-12-04 (`HWFleet-05 Reassigned`):** `run_fleet_05_wien_us.py` queried Digital Commonwealth JSON/IIIF v2 API and downloaded **`1,040` pages (`722.2 MB`)** across **`10` unique works** into `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_wien_us\digital_commonwealth\`, recording all 14 legal chain-of-custody fields in `manifest_fleet_05_reassigned.jsonl` and `ATTRIBUTION_fleet_05_reassigned.md` (finalized `2026-12-04T12:26:23Z`).
- **Mega-Corpus Consolidation & Pruning (`prune_megacorp_music_only.py`):** All `1,040` rows entered `manifest_all_fleets.jsonl` (`250,314` total); **`1,011` rows (`707.0 MB`, `10` works)** passed visual music-only pruning into `manifest_all_fleets_music_only.jsonl` (`29` pages pruned).
- **Post-Harvest On-Disk Cleanup:** All `1,040` JPEGs under `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_wien_us\digital_commonwealth\` were subsequently removed from disk (`0` `.jpg` files currently on disk; `0 / 1,040` manifest paths resolve).
- **Downstream Training / RLVR Ingestion:** `0` rows were selected into `rlvr_megacorp_unlabeled_10k.jsonl`, `megacorp_archival_prints_music_only.jsonl`, `real-hw-pseudolabels-v4-*`, `uni_fullpage_iter29.jsonl`, or `uni_fullpage_v3_140m_v5.jsonl`.

## Current Status
- **Active harvester running:** None.
- **Metadata retained:** `1,040` rows in `manifest_fleet_05_reassigned.jsonl` / `manifest_all_fleets.jsonl` (`1,011` in `manifest_all_fleets_music_only.jsonl`).
- **On-disk images remaining:** `0` (`fleet_05_wien_us\digital_commonwealth\` is empty).
