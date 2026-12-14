# Pointers — ÖNB Vienna (`A-Wn`)

## Local Disk (`D:\tmp`)
- **Full Catalog & Crosswalk:** `D:\tmp\onb_musman\` (`musman_metadata.csv`, `onb_gold_candidates.jsonl`, `summary.json`, `run_onb_crosswalk.py`)
- **GOLD Wave 1 & Canvases:** `D:\tmp\onb_gold1\` (`canvases/` 2,644 files, `manifests/` 103 files, `onb_wave1_gold.jsonl`, `manifest_summary.json`, `scale_summary.json`, `variance_audit.json`, `qa_contact_sheet.png`)
- **Kaggle `onb-t4` Log & HF Cache:** `D:\tmp\hw_gold_onb_out\omr-hw-gold-align-onb-t4.log`, `D:\tmp\hf_cache_onb_gold1\`
- **IMSLP Wave 2 (9 ONB 19c works):** `D:\tmp\imslp_mss_gold_w2\paired_manifest.jsonl`
- **Mega-Corpus Unlabeled (`fleet_03_onb`):**
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_03_onb\` (`1,372` `.jpg` currently on disk, `0.83 GB`; `ATTRIBUTION_fleet_03.md`, `manifest_fleet_03.jsonl`)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets.jsonl` (`21,083` ONB rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`18,928` ONB rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\rism_onb\` (`54` `.jpg`)
- **Legacy Pools:** `D:\tmp\hw_scale_100x\archive_onb_loc_bach\`, `D:\tmp\mega_corpus_200gb\gold_harvest_v3\manifest_gold_v3.jsonl` (`3` ONB rows)
- **Active Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`57` ONB rows)

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- `datasets/iter28/hw_gold_align_onb_t4/gold_pages_onb_t4.jsonl` (`+52` GOLD pages)
- `datasets/iter28/hw_gold_align_onb_t4/bekerns_onb_t4.tar.gz` (`102` bekern files)
- `datasets/iter28/hw_gold_align_onb_t4/summary_onb_t4.json`

## Repository Scripts & Plans
- `scripts/align_cached_hw_symbolic.py` (Kaggle `omr-hw-gold-align-onb-t4` forced aligner)
- `scripts/harvest_mega_unlabeled_hw.py` (`fleet_03_onb` harvester)
- `scripts/harvest_imslp_mss_full.py` (IMSLP -> ONB IIIF matcher)
- `tmp-train/mvd/harvest_real_hw_20c21c_boost.py`, `tmp-train/mvd/harvest_20c_stage_salon_pedagogy.py`
- `experiments/2026-12-13T23-50-exp-d31-20c21c-dense-hw-refresh/PLAN.md` (Part A merge plan for `+52` ONB GOLD)
