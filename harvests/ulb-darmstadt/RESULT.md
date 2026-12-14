# RESULT — `ulb-darmstadt` (ULB Darmstadt — *TUdigit*, `D-DS`)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Ultra-clean `CC0-1.0` German manuscript archive (`4,620` raw pages / `186` works, filling `99.99%` of its `2.858 GB` `HWFleet-05` quota; **`4,542` music-only pages = `98.31%` retention** and **`93.66%` multi-staff `3+`**). Active contributor to pure-HW pseudo-labeling (`63` rows in `uni_fullpage_iter29.jsonl`, `14` in `uni_fullpage_v3_140m_v5.jsonl`) and `rlvr_megacorp_unlabeled_10k.tar` (`345` pages, `101` works). Only a `2.858 GB` slice of TUdigit `set=musikhandschriften` was harvested (local JPEGs pruned to `213` files / `0.107 GB` post-packing); further `19c` harvesting and `Mus-Ms-1323`/`Mus-Ms-1377` GOLD alignment remain viable, though `<=18c` Graupner/court holdings are constrained by `VARIANCE.md v5` era caps.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| `HWFleet-05` harvested pages | `4,620` (`186` works) | `2.8578 GB` summary (`3.069 GB` manifest bytes; `100%` `CC0-1.0`) |
| Music-only filtered pages | `4,542` (`~184` works) | `98.31%` retention in `manifest_all_fleets_music_only.jsonl` |
| Remaining on disk (`ulb_darmstadt/`) | `213` JPEGs (`0.107 GB`) | Across `186` work subdirs (bulk pruned post-packing) |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `345` pages (`101` works) | `230` `19c`, `107` `<=18c`, `8` `20c_21c` |
| Included in `exp_l8_pre_engraved_house_balanced` | `20` pages (`2` works) | Out of `22` (`2` works) in `megacorp_archival_prints_music_only.jsonl` |
| Wave 10 / 11b / 13 / 15b pruned pseudo-labels | `27` / `2` / `22` / `55` | Total `106` pruned pure-HW pages across 4 waves |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `14` rows | `9` Wave 13 + `5` Wave 10 (`100%` `19c`, `CC0-1.0`) |
| Included in `uni_fullpage_iter29.jsonl` | `63` rows | `39` Wave 15b + `19` Wave 13 + `5` Wave 10 (`100%` `19c`, `CC0-1.0`) |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | `120` in `wave10_gold_priority_queue`, `10` in `wave11_matched_hw_gold_queue`, `3` Wave 10 Hough hits |

## Era & Layout Breakdown (`HWFleet-05`, `4,620` pages)

- **Era:** `19c`: `3,234` (`70.00%` total / `72.30%` known), `<=18c`: `1,109` (`24.00%` / `24.79%` known), `20c_21c`: `130` (`2.81%` / `2.91%` known), `unknown`: `147` (`3.18%`).
- **Orientation:** `2,457` portrait (`53.18%`), `2,163` landscape (`46.82%`).
- **Staff Buckets:** `1–2` staves: `293` (`6.34%`), `3–4` staves: `303` (`6.56%`), `5+` staves: `4,024` (`87.10%`; `93.66%` multi-staff `3+`).
