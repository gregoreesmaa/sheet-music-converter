# Result — Wikimedia Commons (`wikimedia-commons`)

- **Outcome Enum:** `DOWNLOADED_UNLABELED`

## Summary Numbers
| Metric | Measured Value |
|---|---:|
| `manifest_fleet_07.jsonl` verified rows | `4,416` (`227` unique works, `2.307 GB`) |
| `.jpg` files on disk (`fleet_07_wikimedia/`) | `4,038` |
| Earlier `unlabeled_hw/manifest.jsonl` rows | `1,333` (`73` files on disk in `unlabeled_hw/wikimedia_commons/`) |
| Music-only pruned survivors (`manifest_all_fleets_music_only.jsonl`) | `4,191` (`219` works; `20c_21c: 3,299`, `19c: 514`, `<=18c: 322`, `unknown: 56`) |
| Routed to `megacorp_archival_prints_music_only.jsonl` | `4,191` (`100%` of pruned survivors) |
| Wave 10 pseudo-label accepted (raw) | `42` |
| Active rows in `uni_fullpage_iter29.jsonl` | `12` (`12` `real_hw_pseudo`) |
| Active rows in `uni_fullpage_v3_140m_v5.jsonl` | **`13`** (`1` `real_hw_gold` + `12` `real_hw_pseudo`) |

## Bottleneck / Next Action
Over `99.6%` of the `4,038`–`4,416` downloaded Wikimedia Commons pages sit unlabeled on disk. Because Wikimedia music categories heavily mix vintage engraved prints with genuine handwritten manuscripts (~40–45% engraved prints observed in Wave 10 eyeball QA, and `check_noisy_archive()` hard-banned `wikimedia_commons` by default), unlocking the remaining `4,191` music-only pages for HW training requires an automated HW-vs-print classifier pass before pseudo-labeling or RLVR packing.
