# RESULT — `mdc-catalonia` (Memòria Digital de Catalunya — MDC CSUC)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Flagship `20c_21c` real-handwritten anchor of the Mega-Corpus (`51,318` raw pages / `2,627` works; `44,922` music-only pages / `2,544` works; `79.5%` `20c_21c`). Provides `#1` share in `rlvr_megacorp_unlabeled_10k.tar` (`2,897` pages, `809` works) and **`34` dual-teacher consensus pages** (`Wave 14a`, `26` works) in `uni_fullpage_v3_140m_v5.jsonl` (`37` total rows) and `uni_fullpage_iter29.jsonl` (`39` total rows). Local bulk JPEGs were pruned to `1,406` files (`0.776 GB`) post-packing, while upstream CONTENTdm/Europeana collections and `Wave 14a`-style dual-teacher consensus remain viable for further `20c_21c` expansion.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| `HWFleet-10` harvested pages | `51,318` (`2,627` works) | `27.047 GB` manifest bytes (`100%` `PDM-1.0`) |
| Music-only filtered pages | `44,922` (`2,544` works) | `87.54%` retention in `manifest_all_fleets_music_only.jsonl` |
| Remaining on disk (`mdc_catalonia/`) | `1,406` JPEGs (`0.776 GB`) | Across `2,627` work subdirs (bulk pruned post-packing) |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `2,897` pages (`809` works) | #1 repo (`2,591` `20c_21c`, `237` `19c`, `69` `<=18c`) |
| Included in `exp_l8_pre_engraved_house_balanced` | `132` pages (`3` works) | Out of `139` (`5` works) in `megacorp_archival_prints_music_only.jsonl` |
| Dual-teacher consensus (`Wave 14a`) | `34` pages (`26` works) | Out of `779`/`780` inferred (`100%` `20c_21c`) |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `37` rows | `34` Wave 14a + `2` Wave 10 + `1` Wave 13 (`35` `20c_21c`, `2` `19c`) |
| Included in `uni_fullpage_iter29.jsonl` | `39` rows | `34` Wave 14a + `2` Wave 15b + `2` Wave 10 + `1` Wave 13 (`37` `20c_21c`, `2` `19c`) |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | `4` Pass-A candidates (`1` pre-QA in `gold_v2`), `315` in `wave10_gold_priority_queue` |

## Era & Layout Breakdown (`HWFleet-10`, `51,318` pages)

- **Era:** `20c_21c`: `40,788` (`79.48%` total / `81.40%` known), `19c`: `6,543` (`12.75%`), `<=18c`: `2,775` (`5.41%`), `unknown`: `1,212` (`2.36%`).
- **Orientation:** `36,495` portrait (`71.12%`), `14,823` landscape (`28.88%`).
- **Staff Buckets:** `1–2` staves: `13,673` (`26.64%`), `3–4` staves: `2,654` (`5.17%`), `5+` staves: `34,991` (`68.18%`; `73.36%` multi-staff `3+`).
