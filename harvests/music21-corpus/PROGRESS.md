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
- **Current Status (`2026-12-14`):** Staged and verified on disk (`2,865` works / `945` render-balanced), with **`0` rendered `(image, bekern-full)` training rows** in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows). *(Note: `D:\tmp\music21\` [`256` `.p.gz` files, `11.23 MB`] is only `music21`'s runtime pickle cache, not a score harvest.)*
