# Result — `abc-folk-session`

- **Outcome Enum:** `EXHAUSTED` *(100% of the variance-balanced commercial-clean Zenodo queue is now mined on CPU: `zenodo_hymnody` [`688/688` works -> `602` ok, `796` pages] and `zenodo_thesession` [`2,752/2,752` queued works -> `2,732` ok, `2,748` pages] = **`3,544` verified `(PNG + MusicXML + per-system bekern-full)` pages** on disk; direct `session-org`, `nottingham`, and `norbeck` ABC pulls remain **`QUARANTINED_LICENSE`**)*

## Measured Inventory Summary

| Sub-Source | License / Legal Status | Local Disk (`2026-12-14`) | `render_balanced_manifest.jsonl` | Full CPU Exhaustion (`D:\tmp\mined_2026_12_14\`) | Active in `v5` (`58,352` rows) |
|---|---|---|---:|---|---:|
| **`zenodo_thesession`** (Zenodo `7792125`, `.xml`) | `CC-BY-4.0` (Allowed w/ attribution) | `50,514` files (`1,725.64 MB`, `39,290` works) | **`2,752`** | **`2,732 / 2,752` ok** (`20` fail) -> **`2,748` pages** (`100%` `<= 3,950` tok, `100%` `19c`; `2,688` `T1_solo`, `59` `T3_keyboard`, `1` `T4_quartet_satb`) | Ready for `iter32` |
| **`zenodo_hymnody`** (Zenodo `23798336`, `.abc`) | `CC-BY-4.0` (Allowed w/ attribution) | `2,229` files (`10.97 MB`, `688` works) | **`688`** | **`602 / 688` ok** (`86` fail) -> **`796` pages** (`100%` `<= 3,950` tok, `100%` `19c`, `100%` `T4_quartet_satb`) | Ready for `iter32` |
| **`session-org`** (`adactio/thesession-data`) | **QUARANTINED** (LLM-use ban) | `0` tunes (`manifest.json` only) | `0` | `0` | `0` |
| **`nottingham`** (Eric Foxley NMD) | **QUARANTINED** (`©` no reuse grant) | `0` tunes (`manifest.json` only) | `0` | `0` | `0` |
| **`norbeck`** (Henrik Norbeck ABC) | **QUARANTINED** (per-file `(c)-NC`) | `0` XMLs (`manifest.json` only) | `0` | `0` | `0` |

## Why `EXHAUSTED`
Both commercial-clean Zenodo queues in `render_balanced_manifest.jsonl` have been **100% exhausted on CPU** (`zenodo_hymnody`: `688/688` works -> **`796` verified SATB pages**; `zenodo_thesession`: `2,752/2,752` queued works -> **`2,748` verified 19c pages**, with the remaining `36,538` solo tunes intentionally capped to avoid `T1_solo` saturation). Total **`3,544` verified pages** (`100%` within `<= 3,950` tokens/page, `0` missing files) are ready for `doc-photo-degrade` (`65/35`) + `audit_hw_variance.py` + `iter32` promotion. All three direct ABC archives (`session-org`, `nottingham`, `norbeck`) remain permanently quarantined (`0` training rows).
