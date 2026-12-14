# Result — `music21-corpus`

- **Outcome Enum:** `DOWNLOADED_UNLABELED` *(staged symbolic scores on disk with exact notation, but `0` rendered `(image, bekern-full)` training pairs generated yet)*

## Measured Inventory Summary

| Stage / Manifest | Works / Files | Disk Size / Breakdown | Active in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows) |
|---|---:|---|---:|
| Disk staging (`D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus`) | `3,127` files | `57.79 MB` | — |
| Curated `digital_sources/manifest.jsonl` (`music21_corpus`) | **`2,865`** works | `1,133` `.abc`, `1,100` `.krn`, `516` `.mxl`, `116` `.xml`; `1,580` `<=18c`, `1,283` `19c`, `2` `20c_21c` | `0` |
| Render-balanced queue (`render_balanced_manifest.jsonl`) | **`945`** works | Filtered for `VARIANCE.md v5` era/tier balance | `0` |
| `iter24_orchestral_boost` / `phase1_printed_10k` / `iter24_printed_tails` | `0` | `0` `BSD-3-Clause` rows emitted | `0` |

## Why `DOWNLOADED_UNLABELED`
All `2,865` commercial-clean `music21_corpus` works (`BSD-3-Clause`) are downloaded, audited, and staged on disk (`945` queued in `render_balanced_manifest.jsonl`), but none have yet been rendered into `(image, bekern-full)` training pages (`0` rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`).
