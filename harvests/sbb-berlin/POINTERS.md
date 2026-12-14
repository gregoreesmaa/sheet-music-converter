# Pointers — `sbb-berlin`

## On-Disk (`D:\tmp\...`)

- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_04_sbb\` (`manifest_fleet_04.jsonl` [`8,098` rows], `summary_fleet_04.json`, `ATTRIBUTION_fleet_04.md`, `PPN*` subdirs [`639` `.jpg` currently remaining loose on disk])
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`6,711` `rism_sbb` rows)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl` (`44` `rism_sbb` rows)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` (`551` SBB pages)
- `D:\tmp\hw_scale_100x\archive_bsb_sbb\` (`308` SBB `.jpg` out of `2,285` total in `images\`, `manifest.jsonl`, `final_audit_summary.json`, `harvest_bsb_sbb.py`)
- `D:\tmp\rism-pdm-hw\` (`2,963` `D-B` pages)
- `D:\tmp\imslp_sbb_wien_gold1\` (`promoted_images\SBB_PPN833525425_c008.jpg`, `gold_pages.jsonl`, `summary.json`, `run_gold_harvest_wave1.py`)
- `D:\tmp\pdm-openscore-hw\` (`D-B` Romantic Lieder/chamber autographs)
- `D:\tmp\symbolic_hw_gold\sbb_cached_pages.jsonl` (`0 KB`, empty)

## Active Training Manifests

- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`44` strict SBB rows)

## Hugging Face Private Hub

- Private dataset repo: `datasets/gregoreesmaa/sheet-music-converter-omr` — specific per-source SBB shard filenames on HF Hub unrecorded in local logs.

## Repository & Local Scripts

- `tmp-train/mvd/harvest_rism_pdm.py`
- `tmp-train/mvd/harvest_pdm_openscore.py`
- `tmp-train/mvd/audit_hw_variance.py`
- `D:\tmp\hw_scale_100x\archive_bsb_sbb\harvest_bsb_sbb.py`
- `D:\tmp\imslp_sbb_wien_gold1\run_gold_harvest_wave1.py`
- `D:\tmp\mega_corpus_200gb\prune_megacorp_music_only.py`
- `D:\tmp\mega_corpus_200gb\repack_rlvr_10k.py`
