# Result — `kernscores-humdrum`

- **Outcome Enum:** `PLANNED_UNTAPPED`

## Measured Inventory Summary

| Sub-Source | Local Disk (`2026-12-14`) | `digital_sources/manifest.jsonl` | `render_balanced_manifest.jsonl` | Active in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows) |
|---|---|---:|---:|---:|
| Direct **KernScores** (`kern.ccarh.org`) | `0` files (never downloaded) | `0` | `0` | `0` |
| **Haydn Op. 20** (`zenodo_haydn_op20`, Zenodo `1095630`, `.krn`) | `76` files (`1.37 MB`) | `48` | `46` | `0` |
| *(Cross-ref only — tracked in `harvests/nifc-polish-hw/`)* NIFC `.krn` repos | `nifc-polish-scores-repo` + `nifc-chopin-repo` | `9,422` (`8,910` + `512`) | `5,454` (`5,303` + `151`) | `3,935` (`669` with `.krn` meta) |
| *(Cross-ref only — tracked in `harvests/music21-corpus/`)* `music21_corpus` `.krn` | `D:\tmp\mega_corpus_200gb\digital_sources\music21_corpus` | `1,100` | *(subset of `945`)* | `0` |

## Why `PLANNED_UNTAPPED`
Direct `kern.ccarh.org` KernScores was demoted to stretch during `corpus10x` (`2026-11-18`) and has never been downloaded (`0` files on disk, `0` rows in `uni_fullpage_v3_140m_v5.jsonl`). The only non-NIFC, non-`music21` Humdrum `.krn` collection on disk (`zenodo_haydn_op20`, `48` works) is staged but unrendered (`0` rows in `v3_140m_v5.jsonl`).
