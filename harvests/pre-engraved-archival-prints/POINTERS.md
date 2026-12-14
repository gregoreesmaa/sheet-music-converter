# Pointers — `pre-engraved-archival-prints`

## Local Disk Artifacts (`D:\tmp\`)
- **Raw Pruned Music-Only Archival Prints (`44,496` rows):** `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl`
- **House-Balanced Clean Pool (`23,436` rows):**
  - `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl`
  - `D:\tmp\exp_l8_pre_engraved_house_balanced_summary.json`
- **`Wave 12` Pre-Engraved GOLD Queue & Accepted Manifest:**
  - `D:\tmp\wave12_pre_engraved_gold_queue.jsonl` (`2,030` rows) & `D:\tmp\wave12_pre_engraved_gold_queue_summary.json`
  - `D:\tmp\pre-engraved-pseudolabels-v4-wave12\manifest_wave12_pruned.jsonl` (`526` rows, `0` missing)
  - `D:\tmp\pre-engraved-pseudolabels-v4-wave12\prune_report_wave12.json` & `wave12_eyeball_contact_sheet.jpg` (`9/9 PASS`)
- **Auxiliary Engraved Waves:**
  - `D:\tmp\nifc_engraved_wave1\nifc_engraved_wave1_65_35.jsonl` (`331` rows)
  - `D:\tmp\verovio_engraved_wave1\verovio_wave1_65_35.jsonl` (`1,800` rows)
- **Certified `v5` Training Manifest (`2,453` `pre_engraved` rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- `Wave 12` backup: `datasets/iter20/pre_engraved_pseudo_v4_wave12_gold_t4/` (`6` chunks + merged manifest + summary)
- `EXP-D21` consensus preds (live): `datasets/exp_d21_pre_engraved_consensus/preds/`
- `EXP-L8` RLVR shards (planned): `datasets/rlvr/rlvr_engraving_100k/`
- Public HF release (`5,000` pages subset): `Open Sheet Music Archive` → `vintage-engraved-music-5k`

## Repo Scripts, Kaggle Slugs & Experiment Docs
- Queue & pool builders: `D:\tmp\build_wave12_pre_engraved_queue.py`, `D:\tmp\mega_corpus_200gb\repack_rlvr_10k.py`, `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` (`test_prepare_pre_engraved_l8_pool.py`)
- Live Kaggle kernel (`EXP-D21`): `gregoreesmaa/omr-exp-d21-preeng-s0`
- Experiment records:
  - `experiments/2026-12-05T08-00-ns-v4-wave12-pre-engraved-gold-t4/OUTCOME.md`
  - `experiments/2026-12-06T15-40-exp-d21-pre-engraved-consensus-pseudo/PLAN.md`
  - `experiments/2026-12-06T13-37-exp-l8-engraving-rlvr-100k/PLAN.md`
