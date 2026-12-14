# Result — Internet Archive (`internet-archive`)

- **Outcome Enum:** `DOWNLOADED_UNLABELED`

## Summary Numbers
| Metric | Measured Value |
|---|---:|
| `HWFleet-06` (`manifest_fleet_06.jsonl` / `manifest_all_fleets.jsonl`) | `5,849` pages (`146` unique works, `3.330 GB` / `3,575.7 MB`; fleet stop: `EXHAUSTED`) |
| `HWFleet-06` era breakdown (`manifest_all_fleets.jsonl`) | `19c: 4,913` (`87.25%` known), `<=18c: 592` (`10.51%`), `20c_21c: 126` (`2.24%`), `unknown: 218` (`3.73%` total) |
| Music-only pruned survivors (`manifest_all_fleets_music_only.jsonl`) | `5,347` pages (`140` works, `3,342.0 MB`; `19c: 4,528`, `<=18c: 539`, `unknown: 164`, `20c_21c: 116`) |
| `.jpg` files on disk (`fleet_06_ia\` + `unlabeled_hw\internet_archive\`) | `5,251` (`3,284.34 MB`) + `78` |
| Routed to `megacorp_archival_prints_music_only.jsonl` | `5,347` (`100%` of pruned Mega-Corpus survivors) |
| Earlier `unified_real_hw_new_11k.jsonl` IA rows | `2,311` (`1,837` IA PDM 1.0, `220` `internet_archive`, `204` Gaylord/WUSTL, `50` MEX-SCah) |
| Earlier `verified_20c21c_index.jsonl` IA rows | `153` |
| Pseudo-label wave yields (pruned) | Wave 5: `7` · Wave 8: `15` · Wave 9: `6` · Wave 10: `16` |
| Active rows in `D:\tmp\uni_fullpage_iter29.jsonl` | `18` (`real_hw_pseudo`) |
| Active rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` | **`18`** (`14` Wave 8, `3` Wave 10, `1` patchmerger v1; `0` `real_hw_gold`) |

## Bottleneck / Next Action
Over `99.7%` of downloaded Internet Archive pages (`5,251` on disk in `fleet_06_ia\` plus `2,311` in `hw_scale_100x` and `153` in `hw-corpus-20c21c`) sit unlabeled on disk. Because IA music items heavily mix 19c/early-20c vintage engraved/lithographed books with genuine handwritten tunebooks (`check_noisy_archive()` quarantines `internet_archive` by default unless `--include-noisy-archives` is passed, and Wave 13 excluded `archive.org` completely), unlocking the `5,347` pruned pool requires a visual HW-vs-print classifier pass to separate true handwritten manuscripts from pre-engraved archival plates (`exp-l8` RLVR).
