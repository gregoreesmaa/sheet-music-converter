# RESULT — `blb-karlsruhe` (Badische Landesbibliothek Karlsruhe — `D-KA`)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** High-yield, `100%` `19c–20c` (`0` `<=18c`) German regional handwritten manuscript archive (`17,874` raw pages / `641` works; `15,387` music-only pages / `641` works). Top contributor to pure-HW pseudo-labeling (`#1` archive in Wave 15b with `200` pruned pages; `#3` in Wave 13 with `118` raw / `96` pruned), contributing **`237` supervised rows** to `uni_fullpage_iter29.jsonl` (`80` to `uni_fullpage_v3_140m_v5.jsonl`) and **`883` pages** (`338` works) to `rlvr_megacorp_unlabeled_10k.tar`. Local bulk JPEGs were pruned to `561` files (`0.389 GB`) post-packing; `D-KA` IIIF v20 remains active for targeted `19c–20c` pseudo-labeling and RLVR.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| `HWFleet-08` harvested pages | `17,874` (`641` works) | `12.073 GB` manifest bytes (`11.244 GB` summary; `100%` `PDM-1.0`) |
| Music-only filtered pages | `15,387` (`641` works) | `86.09%` retention in `manifest_all_fleets_music_only.jsonl` |
| Remaining on disk (`blb_karlsruhe/`) | `561` JPEGs (`0.389 GB`) | Across `641` work subdirs (bulk pruned post-packing) |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `883` pages (`338` works) | `776` `19c`, `107` `20c_21c` (`0` `<=18c`) |
| Included in `exp_l8_pre_engraved_house_balanced` | `126` pages (`3` works) | Out of `131` (`3` works) in `megacorp_archival_prints_music_only.jsonl` |
| Wave 13 pure-HW pseudo-labels | `118` raw / `96` pruned | `86` `19c`, `10` `20c_21c` (`9/9` eyeball QA PASS) |
| Wave 14a dual-teacher consensus | `2` pages (`2` works) | Out of `22` inferred (`20c_21c`) |
| Wave 15b pure-HW pseudo-labels | `227` raw / `200` pruned | #1 archive in Wave 15b (`190` `19c`, `10` `20c_21c`) |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `80` rows | `75` Wave 13 + `3` Wave 10 + `2` Wave 14a (`70` `19c`, `10` `20c_21c`) |
| Included in `uni_fullpage_iter29.jsonl` | `237` rows | `148` Wave 15b + `84` Wave 13 + `3` Wave 10 + `2` Wave 14a (`217` `19c`, `20` `20c_21c`) |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | `69` rows (`8` works) in `wave10_gold_priority_queue.jsonl` |

## Era & Layout Breakdown (`HWFleet-08`, `17,874` pages)

- **Era:** `19c`: `16,913` (`94.62%`), `20c_21c`: `961` (`5.38%`), `<=18c`: `0` (`0.00%`), `unknown`: `0` (`0.00%`).
- **Orientation:** `9,663` portrait (`54.06%`), `8,211` landscape (`45.94%`).
- **Staff Buckets:** `1–2` staves: `3,360` (`18.80%`), `3–4` staves: `2,315` (`12.95%`), `5+` staves: `12,199` (`68.25%`; `81.20%` multi-staff `3+`).
