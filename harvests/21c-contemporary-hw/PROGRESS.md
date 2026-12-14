# Progress — 21st-Century & Contemporary Handwritten Sheet Music Wave

## Chronological Execution Log
- **2026-12-03 (`514daed`):** Built and executed `tmp-train/mvd/harvest_21c_contemporary.py` (with unit tests `test_harvest_21c_contemporary.py`) targeting `2,000` contemporary HW pages into `D:\tmp\hw-corpus-20c21c\contemporary_21c\`:
  - Swept Wikimedia Commons, Openverse, Internet Archive (`uclamusiclibrary_20c`, `californiarevealed_csuf`, `californiarevealed_autry`, `ia_20c21c_hw_scores`), and audited `10` Zenodo repositories + `11` known public OMR datasets.
  - Applied post-harvest QA purge removing **`612`** non-qualifying pages (`595` `uclamusic_99_printed` typeset pages, `16` `qa_interior:too_few_bars_or_blank_paper`, `1` `commons_19c_title_page`) -> **`273`** surviving raw JPGs (`114.50 MB`).
- **2026-12-02/03 Cross-Corpus Audit (`audit_20c21c_corpus.py`):**
  - Scanned `273` raw JPGs in `contemporary_21c`, deduplicated `24` internal/50k duplicates -> **`249`** verified unique pages in `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` with **`0`** license violations and **`0`** eval overlaps.
- **Downstream Labeling & Training Intake (as of 2026-12-14):**
  - **`0`** rows from `contemporary_21c` have entered `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`, `D:\tmp\uni_fullpage_iter29.jsonl`, or any `wave11`/`wave12`/`wave14` pseudo-label/GOLD queue.
  - Because genuine commercial-clean 21st-century real HW is fundamentally copyright-scarce (only `1` true `>=2000` page + `15` `1951–1999` pages found across all open archives), the 21st-century pen/tablet-stylus visual domain is currently covered in training by synthetic `hw-score-sim` modern presets (`modern_tablet_stylus`: `2,906`, `modern_ballpoint_black`: `2,264`, `modern_rehearsal_annotated`: `2,028`, `modern_fineliner_jazz`: `2,019`, `modern_pencil_hb`: `515`, `modern_ballpoint_blue`: `483` in `uni_fullpage_v3_140m_v5.jsonl`).

## Next Action
Include the `249` verified unique pages in the next Dual-Teacher (`iter29_s2` + `iter30_s2` / `UniOMR-144M`) consensus pseudo-labeling pass (prioritizing the `16` `1951–2014` `CC0`/`CC-BY-4.0` pages); do **not** re-crawl public open-web APIs for 21c real HW unless a newly released `CC0`/`CC-BY-4.0` contemporary HW dataset appears.
