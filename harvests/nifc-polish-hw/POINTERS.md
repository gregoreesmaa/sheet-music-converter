# POINTERS — `nifc-polish-hw`

## Repo Scripts & Experiments
- `scripts/harvest_nifc_gold.py` — Diplomatic full-score Real-HW GOLD harvester (`!!LO:PB`/`!!LO:LB` alignment, spread splitting, `bekern-full` + Verovio QA).
- `tmp-train/mvd/harvest_nifc_polish_hw.py` — Stage-1 `/rekopisy/` unlabeled & symbolic bootstrap harvester (`D:\tmp\nifc-polish-hw/`).
- `experiments/2026-12-07T19-50-kaggle-t4-hw-gold-align/kaggle_kernel_nifc_pb/run_align_nifc_pb_t4.py` — Kaggle `2×T4` FP16 standalone partbook GOLD aligner (`+55` promoted pages).
- `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.1, line 44) — Allowlist entry for NIFC (`PL-Wnifc`).

## Hugging Face Private Dataset Hub
- `gregoreesmaa/sheet-music-converter-omr`:
  - `datasets/iter28/hw_gold_align_nifc_pb_t4/gold_pages_nifc_pb_t4.jsonl` (`+55` promoted partbook GOLD pages)
  - `datasets/iter28/hw_gold_align_nifc_pb_t4/bekerns_nifc_pb_t4.tar.gz` (`246` bekern files)
  - `datasets/iter28/hw_gold_align_nifc_pb_t4/summary_nifc_pb_t4.json`

## Local Disk Artifacts (`D:\tmp`, outside git)
- `D:\tmp\nifc-polish-scores-repo\` (`8,918` `.krn` files) & `D:\tmp\nifc_polish_scores\audit_summary.json`
- `D:\tmp\nifc-chopin-repo\` (`512` Chopin `.krn` files)
- `D:\tmp\nifc-polish-hw\` (`150` works / `943` pages, `202` XML/bekern, `summary.json`, `USAGE.md`) & `D:\tmp\unlabeled-10k-real\nifc_hw\` (`985` images)
- `D:\tmp\nifc_wave1\` (`221`), `D:\tmp\nifc_wave2\` (`226`), `D:\tmp\nifc_wave3\` (`63`), `D:\tmp\nifc_wave4\` (`3`), `D:\tmp\nifc_anon_19c\` (`9`)
- `D:\tmp\nifc_all_503_gold_65_35.jsonl` (`501` pre-eyeball rows) & `D:\tmp\nifc_all_clean_gold_65_35.jsonl` (`347` post-eyeball GOLD rows)
- `D:\tmp\nifc_engraved_wave1\` (`331` `pre_engraved` rows) & `D:\tmp\nifc_engraved_wave2\` (`2` rows)
- `D:\tmp\nifc_partbooks_staged\` (`1,158` works / `25,970` images / `13,891` XMLs, `staged_partbooks_manifest.jsonl`)
- `D:\tmp\hw_gold_nifc_pb_out\omr-hw-gold-align-nifc-pb-t4.log` (Kaggle `2×T4` run log)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`712` active NIFC real-scan rows + `3,223` `hw_sim`/`synth_hw` rows; `711` real + `2,670` `hw_sim` in `D:\tmp\uni_fullpage_iter29.jsonl`)
