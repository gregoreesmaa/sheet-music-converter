# Pointers — `slub-dresden`

## On-Disk (`D:\tmp\...`)

- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_02_slub\` (`manifest_fleet_02.jsonl` [`39,187` rows], `summary_fleet_02.json`, `variance_fleet_02.json`, `ATTRIBUTION_fleet_02.md`, `rism_slub\` [`807` `.jpg` currently remaining loose on disk])
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\rism_slub\` (`127` `.jpg`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`35,939` `rism_slub` rows)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` (`1,934` SLUB pages)
- `D:\tmp\hw_scale_100x\archive_slub\` (`2,230` `.jpg` in `images\`, `manifest.jsonl`, `harvest_summary.json`, `harvest_slub_pdm.py`)
- `D:\tmp\rism-pdm-hw\` (`6,317` `D-Dl` pages)
- `D:\tmp\hw_gold_harvest_v2\manuscripts\pages\slub-dresden_211009018_*.jpg`

## Active Training Manifests

- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`178` strict SLUB rows)
- `D:\tmp\uni_fullpage_iter29.jsonl` (`330` strict SLUB rows)

## Hugging Face Private Hub

- Private dataset repo: `datasets/gregoreesmaa/sheet-music-converter-omr` — specific per-source SLUB shard filenames on HF Hub unrecorded in local logs.

## Repository & Local Scripts

- `tmp-train/mvd/promote_slub_bach_gold.py`
- `tmp-train/mvd/harvest_rism_pdm.py`
- `tmp-train/mvd/harvest_gold_v2.py`
- `tmp-train/mvd/audit_hw_variance.py`
- `D:\tmp\hw_scale_100x\archive_slub\harvest_slub_pdm.py`
- `D:\tmp\mega_corpus_200gb\prune_megacorp_music_only.py`
- `D:\tmp\mega_corpus_200gb\repack_rlvr_10k.py`
