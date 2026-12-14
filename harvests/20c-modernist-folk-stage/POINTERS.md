# Pointers — 20th-Century Modernist, Folk/Choral/Jazz & Stage/Salon/Pedagogy Real-HW Waves

## Repository Scripts & Tests
- [harvest_20c_modernist.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_20c_modernist.py) (`18aba4d`) & [test_harvest_20c_modernist.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_harvest_20c_modernist.py)
- [harvest_20c_folk_choral_jazz.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_20c_folk_choral_jazz.py) (`ec40b1e`) & [test_harvest_20c_folk_choral_jazz.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_harvest_20c_folk_choral_jazz.py)
- [harvest_20c_stage_salon_pedagogy.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_20c_stage_salon_pedagogy.py) (`57b8770`) & [test_harvest_20c_stage_salon_pedagogy.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_harvest_20c_stage_salon_pedagogy.py)
- [harvest_real_hw_20c21c_boost.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_real_hw_20c21c_boost.py) (`8581f9e`)
- [audit_20c21c_corpus.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_20c21c_corpus.py) & [test_audit_20c21c_corpus.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_audit_20c21c_corpus.py)
- Policy & governance: [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md), [DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md)

## On-Disk Data, Manifests & Audit Reports (`D:\tmp` — Outside Git)
- Master audit & verified index:
  - `D:\tmp\hw-corpus-20c21c\audit_20c21c_summary.json`
  - `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` (`4,882` total rows; `4,633` from the 3 × 20c subdirs)
- Sub-wave directories:
  - `D:\tmp\hw-corpus-20c21c\early20c_modernist\` (`manifest.jsonl` `1,152`, `summary.json`, `images/`)
  - `D:\tmp\hw-corpus-20c21c\folk_choral_jazz\` (`manifest.jsonl` `2,452`, `summary.json`, `images/`)
  - `D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\` (`manifest.jsonl` `1,376`, `summary.json`, `images/`)
- Companion Gap-T9 boost & modern archive:
  - `D:\tmp\hw_scale_100x\archive_20c21c_boost\` (`manifest.jsonl` `2,162`, `summary.json`, `images/`)
  - `D:\tmp\hw_scale_100x\archive_modern_20c21c\` (`manifest.jsonl` `911`, `variance_audit_summary.json`, `dedup_blocklist.json`, `images/`)
  - `D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl` (`859` rows from `archive_modern_20c21c`)
- Downstream training & candidate queues:
  - `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`79` active rows: `13` `hw-corpus-20c21c` + `28` `archive_20c21c_boost` + `38` `archive_modern_20c21c`)
  - `D:\tmp\wave11_matched_hw_gold_queue.jsonl` (`4` candidates)
  - `D:\tmp\wave12_pre_engraved_gold_queue.jsonl` (`92` candidates)
