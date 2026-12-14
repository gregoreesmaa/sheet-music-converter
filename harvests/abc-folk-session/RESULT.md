# Result — `abc-folk-session`

- **Outcome Enum:** `DOWNLOADED_UNLABELED` *(mixed lane: commercial-clean `zenodo_thesession` [`39,290` works, `1.73 GB`] and `zenodo_hymnody` [`688` `.abc` works] are downloaded & staged on disk with `0` rendered `(image, bekern-full)` rows in `uni_fullpage_v3_140m_v5.jsonl`, while direct `session-org`, `nottingham`, and `norbeck` ABC pulls are **`QUARANTINED_LICENSE`**)*

## Measured Inventory Summary

| Sub-Source | License / Legal Status | Local Disk (`2026-12-14`) | `digital_sources/manifest.jsonl` | `render_balanced_manifest.jsonl` | Active in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows) |
|---|---|---|---:|---:|---:|
| **`zenodo_thesession`** (Zenodo `7792125`, `.xml`) | `CC-BY-4.0` (Allowed w/ attribution) | `50,514` files (`1,725.64 MB`) | **`39,290`** | **`2,752`** | `0` |
| **`zenodo_hymnody`** (Zenodo `23798336`, `.abc`) | `CC-BY-4.0` (Allowed w/ attribution) | `2,229` files (`10.97 MB`) | **`688`** | **`688`** | `0` |
| **`session-org`** (`adactio/thesession-data`) | **QUARANTINED** (LLM-use ban) | `0` tunes (`manifest.json` only) | `0` | `0` | `0` |
| **`nottingham`** (Eric Foxley NMD) | **QUARANTINED** (`©` no reuse grant) | `0` tunes (`manifest.json` only) | `0` | `0` | `0` |
| **`norbeck`** (Henrik Norbeck ABC) | **QUARANTINED** (per-file `(c)-NC`) | `0` XMLs (`manifest.json` only) | `0` | `0` | `0` |

## Why `DOWNLOADED_UNLABELED`
The commercial-clean Zenodo replacement (`zenodo_thesession`, `39,290` MusicXML folk tunes + `zenodo_hymnody`, `688` `.abc` works) is fully downloaded, audited, and queued in `render_balanced_manifest.jsonl` (`2,752` + `688` works), but `0` pages have been rendered into `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` yet. All three direct ABC archives (`session-org`, `nottingham`, `norbeck`) are permanently quarantined (`0` training rows).
