# Quality — Library of Congress (`loc-gov`)

- **Quality Enum:** `RAW_UNFILTERED` *(0 pages harvested — blocked at Cloudflare HTTP 403 prior to acquisition)*

## Quality Breakdown
| Tier | Pages | Notes |
|---|---:|---|
| `GOLD_VERIFIED` | `0` | `scripts/harvest_loc_20c_gold.py` blocked before fetching manifests (`matched_works_count: 0`) |
| `UNLABELED_MUSIC_ONLY` | `0` | No IIIF canvases downloaded |
| `RAW_UNFILTERED` | `0` | Endpoint gated (`cloudflare_blocked: true`) |

## Expected Quality If Unblocked
- High-resolution archival digitizations from `US-Wc` (Music Division & Moldenhauer Archives), containing genuine 19c–20c handwritten autographs and sketches alongside printed sheet music; would require standard manuscript-vs-print filtering and `audit_hw_variance.py` verification before training.
- Note: `4` rows in `D:\tmp\mega_corpus_200gb\gold_harvest_v2\pass_a_candidates.jsonl` (`wc_4607374`, `wc_116173312`, `wc_116173340`, `wc_5013727`) mention Library of Congress in upstream provenance text but are hosted on **Wikimedia Commons** (`wikimedia-commons`), not harvested from `loc.gov`.
