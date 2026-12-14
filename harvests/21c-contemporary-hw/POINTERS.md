# Pointers — 21st-Century & Contemporary Handwritten Sheet Music Wave

## Repository Scripts & Tests
- [harvest_21c_contemporary.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_21c_contemporary.py) (`514daed`)
- [test_harvest_21c_contemporary.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_harvest_21c_contemporary.py)
- [audit_20c21c_corpus.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_20c21c_corpus.py) & [test_audit_20c21c_corpus.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/test_audit_20c21c_corpus.py)
- Policy & governance: [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md), [DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md)

## On-Disk Data, Manifests & Audit Reports (`D:\tmp` — Outside Git)
- Sub-wave directory:
  - `D:\tmp\hw-corpus-20c21c\contemporary_21c\` (`images/` `273` JPGs, `114.50 MB`)
  - `D:\tmp\hw-corpus-20c21c\contemporary_21c\manifest.jsonl` (`273` lines)
  - `D:\tmp\hw-corpus-20c21c\contemporary_21c\summary.json` (includes `academic_repository_audit` & `qa_purged_counts`)
- Cross-corpus verified index & summary:
  - `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` (`249` rows from `contemporary_21c` out of `4,882` total)
  - `D:\tmp\hw-corpus-20c21c\audit_20c21c_summary.json`
- Active training manifest check:
  - `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`0` rows from `contemporary_21c`)
  - Synthetic modern-pen substitute in `uni_fullpage_v3_140m_v5.jsonl`: `hwsim_v01017_t4_full_modern_*` (`10,215` rows across tablet stylus, ballpoint black/blue, fineliner jazz, HB pencil, rehearsal annotated)
