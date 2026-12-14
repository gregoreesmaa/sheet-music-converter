# Pointers — `rism-online`

## On-Disk (`D:\tmp\...`)

- `D:\tmp\rism-pdm-hw\` (`11,125` `.jpg`, `manifest.jsonl`, `summary.json`)
- `D:\tmp\rism-pdm-hw-extra\` (`66` `.jpg`, `manifest.jsonl`, `summary.json`)
- `D:\tmp\unlabeled-10k-real\rism_hw\` (consolidated DE+CH RISM unlabeled pool; `17,128` files in parent dir)
- `D:\tmp\rism-pseudolabels-ov39\` (`uni_rism_pseudolabels_ov39.jsonl`, `uni_rism_pseudolabels_ov39.summary.json`, `bekerns\` `1,780` files)
- `D:\tmp\rism-20k-gold-v25\` (`candidates.jsonl`, `match_stats.json`, `sliced\summary.json`)
- `D:\tmp\rism-gold-multicanvas\` (`371` `.jpg`, `fetch_summary.json`, `gold_multicanvas_input.jsonl`)
- `D:\tmp\rism_bulk_gold\` (`21` `.jpg`, `jobs.jsonl`, `summary.json`)
- `D:\tmp\hw_gold_harvest_v2\` (`manifest_gold_promoted_v2.jsonl`, `manuscripts\`)
- `D:\tmp\iter18_rism_all_centuries_style_4096.tar` (`343.7 MB`) + `.meta.json`
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets.jsonl` & `manifest_all_fleets_music_only.jsonl` (`rism_slub`, `rism_onb`, `rism_sbb`, `rism_bsb`)

## Active Training Manifests

- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`88` strict RISM rows)
- `D:\tmp\uni_fullpage_iter29.jsonl` (`141` strict RISM rows)

## Hugging Face Private Hub

- Private dataset repo: `datasets/gregoreesmaa/sheet-music-converter-omr` (`datasets/`, `manifests/`, `checkpoints/`, `evals/`) — specific per-source RISM shard filenames on HF Hub unrecorded in local logs.

## Repository Scripts

- `tmp-train/mvd/harvest_rism_pdm.py`
- `tmp-train/mvd/harvest_rism_iiif_50k.py`
- `tmp-train/mvd/harvest_polona_rism.py`
- `tmp-train/mvd/rism_incipit_pipeline.py`
- `tmp-train/mvd/generate_rism_pseudolabels.py`
- `tmp-train/mvd/build_rism_pseudolabel_manifest.py`
- `tmp-train/mvd/match_rism_20k_gold.py`
- `tmp-train/mvd/fetch_gold_multicanvas.py`
- `tmp-train/mvd/harvest_gold_v2.py`
- `tmp-train/mvd/pretrain_ijepa_rism.py` & `tmp-train/mvd/pretrain_ijepa_rism_v2.py`
- `tmp-train/mvd/train_cut_rism.py`
- `tmp-train/mvd/audit_hw_variance.py`
