# Result — `music21-corpus`

- **Outcome Enum:** `EXHAUSTED` *(100% of the `945`-work variance-balanced queue in `render_balanced_manifest.jsonl` is now mined on CPU into `3,323` verified `(PNG + MusicXML + per-system bekern-full)` pages; remaining `1,920` raw works are held out by `VARIANCE.md v5` `<=18c` era caps)*

## Measured Inventory Summary

| Stage / Manifest | Works / Files | Disk Size / Breakdown | Active in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows) |
|---|---:|---|---:|
| Disk staging (`D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus`) | `3,127` files | `57.79 MB` | — |
| Curated `digital_sources/manifest.jsonl` (`music21_corpus`) | **`2,865`** works | `1,133` `.abc`, `1,100` `.krn`, `516` `.mxl`, `116` `.xml`; `1,580` `<=18c`, `1,283` `19c`, `2` `20c_21c` | `0` |
| Render-balanced queue (`render_balanced_manifest.jsonl`) | **`945`** works | Filtered for `VARIANCE.md v5` era/tier balance | `0` |
| **Full CPU Exhaustion (`D:\tmp\mined_2026_12_14\mined\music21_corpus\`)** | **`929 / 945` ok** (`16` fail) | **`3,323` verified `(PNG + MusicXML + bekern-full)` pages** (`3,315` within `<= 3,950` tok; `0` missing files; `3,212` `T4_quartet_satb`, `55` `T5_vocal_ensemble`, `33` `T1_solo`, `23` `T3_keyboard`; `2,865` `<=18c`, `456` `19c`, `2` `20c_21c`) | Ready for `doc-photo-degrade` (`65/35`) + `iter32` promotion |

## Why `EXHAUSTED`
All **`945 / 945` (`100%`)** variance-balanced commercial-clean `music21_corpus` works (`BSD-3-Clause`) have been exhausted on CPU via `mine_digital_sources.py --full --resume`, yielding **`3,323` verified ready-to-train pages** (`929` works succeeded, `16` failed on malformed `.abc` / empty pages; `3,315` within `<= 3,950` tokens/page, `0` missing files). Ready for `doc-photo-degrade` (`65/35`) + `audit_hw_variance.py` + `iter32` promotion.
