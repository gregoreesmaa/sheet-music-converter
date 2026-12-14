# Result — Library of Congress (`loc-gov`)

- **Outcome Enum:** `FAILED_TECHNICAL`

## Summary Numbers
| Metric | Measured Value |
|---|---:|
| Digital catalog loaded (`D:\tmp\loc_20c_gold\harvest_report.json`) | `12,863` works |
| Matched works (`loc_20c_gold`) | `0` |
| Harvested canvases / pages on disk (`D:\tmp\loc_20c_gold\canvases\`) | `0` |
| Rows in `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets.jsonl` | `0` |
| Rows in `D:\tmp\hw_scale_100x\archive_onb_loc_bach\` (`US-Wc`) | `0` (`1,978` total from `A-Wn`/`D-LEb`/`CH-E`/`CH-Zz`) |
| Rows in `D:\tmp\rism-pdm-hw\manifest.jsonl` (`US-Wc`) | `0` |
| Active rows in `D:\tmp\uni_fullpage_iter29.jsonl` | `0` |
| Active rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` | **`0`** |

## Bottleneck / Next Action
All automated HTTP/JSON/IIIF requests to `www.loc.gov` (`https://www.loc.gov/notated-music/` and `https://www.loc.gov/item/*/manifest.json`) are gated by a **Cloudflare anti-bot challenge (`HTTP 403`, `server=cloudflare`, `Just a moment...`)**. Per strict project policy, no CAPTCHA/Cloudflare bypass is ever attempted. `scripts/harvest_loc_20c_gold.py` remains ready to ingest `--input-json` if a user-exported JSON dump or official non-gated bulk dataset from LoC Labs is provided later.
