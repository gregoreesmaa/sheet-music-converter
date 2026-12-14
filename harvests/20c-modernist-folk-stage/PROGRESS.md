# Progress — 20th-Century Modernist, Folk/Choral/Jazz & Stage/Salon/Pedagogy Real-HW Waves

## Chronological Execution Log
- **2026-12-02 (`18aba4d`, `ec40b1e`, `57b8770`):** Built and executed the three core 20c CPU-only harvesters + `audit_20c21c_corpus.py` and unit tests (`test_harvest_20c_*.py`, `test_audit_20c21c_corpus.py`):
  - `early20c_modernist`: `1,152` raw JPGs (`191.96 MB`, `1,557` checked in final session, `33.91%` bar-sanity pass rate, `stop_reason: exhausted_candidates`, `185.2 s`) -> **`1,130`** verified unique.
  - `folk_choral_jazz`: `2,452` raw JPGs (`567.47 MB`, `10,163` rejected `few_staves`, `624` blank, `1,624.8 s`) -> **`2,378`** verified unique.
  - `stage_salon_pedagogy`: `1,376` raw JPGs (`280.99 MB`, `1,022` works discovered, `51` works yielded pages, `6,724` rejected `few_staves`, `stop_reason: completed_candidates`, `591.2 s`) -> **`1,125`** verified unique.
  - Cross-wave dedup & eval audit (`D:\tmp\hw-corpus-20c21c\audit_20c21c_summary.json`): scanned `5,253` total pages (including `273` from `contemporary_21c`), dropped `155` 50k-dHash dups, `34` internal dHash dups, `171` internal SHA-256 dups, and `11` eval-dHash overlaps -> **`4,633`** verified unique 20c pages in `verified_20c21c_index.jsonl` (`4,882` including `249` `contemporary_21c`).
- **2026-12-03 (`8581f9e`):** Built and executed Gap-T9 `harvest_real_hw_20c21c_boost.py` into `D:\tmp\hw_scale_100x\archive_20c21c_boost\`:
  - Harvested **`2,162`** deduplicated `PDM 1.0` pages (`50` unique named composers, `247` unique works, `top_composer_pct = 12.95%`, `860.2 s`; rejected `446` `few_staves`, `129` `blank_staff`, `32` `eval_dhash_overlap`, `28` `composer_cap`, `17` `dup_hash`).
- **Companion `archive_modern_20c21c`:** Harvested **`911`** verified unique pages (`139` unique works across `Polona2`, `IA`, `RISM BSB/SLUB`, `Wikimedia Commons`; `859` merged into `D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl`).
- **Downstream Labeling / Training Intake (as of 2026-12-14):**
  - `D:\tmp\wave11_matched_hw_gold_queue.jsonl`: `4` candidates (`3` `folk_choral_jazz`, `1` `archive_20c21c_boost`).
  - `D:\tmp\wave12_pre_engraved_gold_queue.jsonl`: `92` candidates (`51` `folk_choral_jazz`, `24` `archive_modern_20c21c`, `9` `stage_salon_pedagogy`, `8` `early20c_modernist`).
  - `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (active `58,352`-row training manifest): **`79`** rows total (`13` from `hw-corpus-20c21c`, `28` from `archive_20c21c_boost`, `38` from `archive_modern_20c21c`).

## Remaining Bottleneck
`~7,627` of `7,706` (`99.0%`) verified unique 20c real-HW pages remain unlabeled on disk. Next step is batching these into Dual-Teacher (`iter29_s2` + `iter30_s2` / `UniOMR-144M`) consensus pseudo-labeling or PAE GOLD alignment.
