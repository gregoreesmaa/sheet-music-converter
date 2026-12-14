# Pointers — BSB Munich / MDZ (`D-Mbs`)

## Local Disk (`D:\tmp`)
- **Mega-Corpus Unlabeled (`fleet_01_bsb`):**
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_01_bsb\` (`1,586` `.jpg` currently on disk, `1.11 GB`)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_fleet_01.jsonl` (`21,075` BSB rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\ATTRIBUTION_fleet_01.md`
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets.jsonl` (`21,075` BSB rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`19,672` BSB rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\rism_bsb\` (`275` `.jpg`)
- **Cross-Archive GOLD & IMSLP Wave 1:**
  - `D:\tmp\mega_corpus_200gb\gold_harvest_v4_full97k\manifest_gold_v4.jsonl` (`9` BSB GOLD rows)
  - `D:\tmp\mega_corpus_200gb\gold_harvest_v2\`, `gold_harvest_v3\` (`wave10_gold_priority_queue.jsonl`: `734` BSB entries)
  - `D:\tmp\imslp_sbb_wien_gold1\gold_pages.jsonl` (`2` BSB GOLD rows: `wave_imslp_sbb_wien_gold1_bsb`)
- **Legacy Pools:**
  - `D:\tmp\hw_scale_100x\archive_bsb_sbb\` (`2,285` images across BSB + SBB)
  - `D:\tmp\rism-pdm-hw\` (`11,125` images across SLUB/BSB/SBB)
- **Active Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`206` BSB rows: `117` clean + `89` photo)

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- BSB rows are bundled inside the `iter25`–`iter29` / `v5` dataset shards and Noisy Student Wave 10/11/13/15b pseudo-label artifacts (no standalone BSB-only GOLD alignment shard yet).

## Repository Scripts & Experiment Logs
- `scripts/harvest_mega_unlabeled_hw.py` (`fleet_01_bsb` harvester)
- `scripts/harvest_rism_polona_gold.py`, `scripts/harvest_imslp_mss_full.py`, `scripts/align_cached_hw_symbolic.py`
- `tmp-train/mvd/harvest_rism_pdm.py`, `tmp-train/mvd/harvest_openscore_sq_hw.py`, `tmp-train/mvd/align_gold_via_bekern.py`
- `experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/OUTCOME.md`
- `experiments/2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4/OUTCOME.md`
- `experiments/2026-12-06T14-00-ns-v4-wave15b-pure-hw-expl5c-t4/OUTCOME.md`
