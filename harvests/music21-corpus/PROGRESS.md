# Progress — `music21-corpus`

- **2026-12-04 (`MegaCorpus-Digital-15GB` Harvest — `scripts/harvest_mega_digital_sources.py` L309, L1084, L1486–L1495):**
  - Copied `music21`'s built-in corpus into `D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus` (**`3,127` files on disk, `57.79 MB`**).
  - Audited and filtered against Global EvalBlocklist (`suite31_hw`, `gate20`, `NorthStar v0.2/v0.3`, `mozart-k458`) and commercial/franchise guards, landing **`2,865` verified commercial-clean works** (`100%` `BSD-3-Clause`) in `D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl`:
    - Formats: **`1,133` `.abc`**, **`1,100` `.krn`**, **`516` `.mxl`**, **`116` `.xml`**.
    - Eras: **`1,580` `<=18c`** (`55.1%`), **`1,283` `19c`** (`44.8%`), **`2` `20c_21c`** (`0.1%`).
    - Tiers: **`1,210` `T1_solo`**, **`877` `T4_quartet_satb`**, **`745` `T5_vocal_ensemble`**, **`33` `T3_keyboard`**.
    - Top sub-collections: `palestrina` (`1,097`), `ryansMammoth` (`1,046`), `bach` (`412`), `trecento` (`103`), `monteverdi` (`49`), `oneills1850` (`39`), `essenFolksong` (`31`), `beethoven` (`19`), `demos` (`13`), `haydn` (`9`), `mozart` (`9`), `josquin` (`8`), `airdsAirs` (`6`), `schumann_robert` (`5`), `schumann_clara` (`4`).
- **2026-12-04 (`scripts/audit_and_balance_digital_variance.py`):**
  - Selected **`945` `music21_corpus` works** into `D:\tmp\mega_corpus_200gb\digital_sources\render_balanced_manifest.jsonl` (`48,693` total balanced works).
- **2026-12 (`iter24` Orchestral & Printed Tails — `build_iter24_orchestral_boost.py`, `build_iter24_printed_tails.py`):**
  - Listed `music21_corpus` as an eligible pool in `build_iter24_orchestral_boost.py` (L6), but `0` `music21_corpus` (`BSD-3-Clause`) rows were emitted into `iter24_orchestral_boost` (`617` rows), `iter24_printed_tails` (`219` rows), or `phase1_printed_10k` (`6,385` rows).
- **2026-12-14 (Full CPU Exhaustion — `D:\tmp\mined_2026_12_14\mine_digital_sources.py --sources music21_corpus --full --workers 8 --resume`):**
  - Exhausted all remaining `819` works in `render_balanced_manifest.jsonl` (`803` ok, `16` fail -> `+3,022` new pages, `3,014` within `<= 3,950` tok).
  - **Cumulative `music21_corpus` total (`945 / 945` queued works = `100%` EXHAUSTED):** **`929` works ok** (`16` failed: `11` `convert_failed:abc`, `5` `no_valid_pages`) -> **`3,323` verified `(PNG + MusicXML + per-system bekern-full)` pages** (`3,315` within `<= 3,950` tokens/page, `0` missing files) in `D:\tmp\mined_2026_12_14\mined\music21_corpus\` & `D:\tmp\mined_2026_12_14\mined_manifest.jsonl`.
  - Tier breakdown: `3,212` `T4_quartet_satb`, `55` `T5_vocal_ensemble`, `33` `T1_solo`, `23` `T3_keyboard`. Era breakdown: `2,865` `<=18c`, `456` `19c`, `2` `20c_21c`.
- **Current Status (`2026-12-14`):** **`EXHAUSTED`** (`3,323` verified pages on disk in `D:\tmp\mined_2026_12_14\`; ready for `doc-photo-degrade` `65/35` + `audit_hw_variance.py` + `iter32` promotion). *(Note: `D:\tmp\music21\` [`256` `.p.gz` files, `11.23 MB`] is only `music21`'s runtime pickle cache, not a score harvest.)*
