# Result — Digital Commonwealth (`digital-commonwealth`)

- **Outcome Enum:** `DOWNLOADED_UNLABELED`

## Summary Numbers
| Metric | Measured Value |
|---|---:|
| `manifest_fleet_05_reassigned.jsonl` verified rows | `1,040` (`10` unique works, `722.2 MB`) |
| Era breakdown (`manifest_all_fleets.jsonl`) | `<=18c: 900` (`86.5%`), `unknown: 139` (`13.4%`), `19c: 1` (`0.1%`), `20c_21c: 0` (`0.0%`) |
| Music-only pruned survivors (`manifest_all_fleets_music_only.jsonl`) | `1,011` (`10` works, `707.0 MB`; `<=18c: 872`, `unknown: 138`, `19c: 1`, `20c_21c: 0`) |
| `.jpg` files currently on disk (`fleet_05_wien_us\digital_commonwealth\`) | `0` (all `1,040` JPEGs pruned/deleted from disk) |
| Rows in `rlvr_megacorp_unlabeled_10k.jsonl` | `0` |
| Rows in `real-hw-pseudolabels-v4-*` / `gold_harvest_*` | `0` |
| Active rows in `D:\tmp\uni_fullpage_iter29.jsonl` | `0` |
| Active rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` | **`0`** |

## Bottleneck / Next Action
Yield was dominated by `<=18c` medieval/early-modern liturgical books and prayerbooks (`7 / 10` works, `765 / 1,040` pages) rather than 19c–20c Common Western Music Notation (CMN), and all `1,040` JPEGs have already been cleared from disk (`0` files remain). Re-harvesting Digital Commonwealth is low-ROI unless queries are tightly filtered to 19c–20c CMN manuscript collections (e.g., BPL Allen A. Brown & Harvard Musical Association post-1800 autographs) to avoid medieval neume/prayerbook noise.
