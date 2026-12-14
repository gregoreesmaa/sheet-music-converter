# Pointers — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

## On-Disk Data, Scripts & Manifests (`D:\tmp`)
- **Crosswalk Script:** `D:\tmp\imslp_ppn_crosswalk\harvest_imslp_ppns.py`
- **Full Allowlisted Crosswalk (`2,773` files / `2,265` works):** `D:\tmp\imslp_ppn_crosswalk\imslp_mss_full_allowlisted.jsonl`
- **Crosswalk Summaries:** `D:\tmp\imslp_ppn_crosswalk\summary.json` (Phase 1) & `D:\tmp\imslp_ppn_crosswalk\summary_full.json` (Phase 2)
- **Phase 1 Gold Candidates (`86` rows):** `D:\tmp\imslp_ppn_crosswalk\imslp_19c20c_gold_candidates.jsonl`
- **Wave 1 Gold Alignment Dir (`494` `.jpg`, `gold_pages.jsonl`):** `D:\tmp\imslp_sbb_wien_gold1\` (`run_gold_harvest_wave1.py`, `run_wien_winterreise_gold.py`, `summary.json`, `wien_summary.json`, `qa_contact_sheet.png`)
- **Wave 2 Paired Download Dir (`10` works / `91` `.jpg` + `10` `.mxl`):** `D:\tmp\imslp_mss_gold_w2\` (`paired_manifest.jsonl`, `imslp_mss_candidates.jsonl`, `download_summary.json`)
- **Wienbibliothek Wave 2 Staging:** `D:\tmp\wien_gold_w2\`
- **Legacy `handwritten-500` Mozart SQ Strips (`4` works / `36` images):** `D:\tmp\real-hw-train\` (`split_manifest.json`)
- **Active Training Manifest (`22` rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`25` rows in `D:\tmp\uni_fullpage_iter29.jsonl`)

## Repo Documentation
- **Legality & Institutional Allowlist:** [DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L32-L48)
- **Mandatory Gold Alignment Pipeline:** [.agents/skills/hw-gold-harvest/SKILL.md](file:///c:/Users/grego/projects/sheet-music-converter/.agents/skills/hw-gold-harvest/SKILL.md)
- **Legacy `handwritten-500` Split Record:** [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2690)
