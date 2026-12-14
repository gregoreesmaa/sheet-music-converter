# RESULT — `polona-pl`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Exact Funnel
| Stage | Works | Pages / Rows | Notes |
|---|---:|---:|---|
| Bulk unlabeled downloads (`hw-corpus-50k` + `hw-corpus-20c21c`) | `703` | `4,874` | `533` archives_pd + `1,081` early20c + `2,266` folk/choral/jazz + `994` stage/salon |
| Bulk unlabeled downloads (`mega_corpus_200gb/fleet_09_central_eu`) | `1,134` (`1,223` dirs) | `6,566` | Unlabeled music scans on disk |
| Paired Chopin autographs (`pdm-bach-chopin-hw`) | `18` | `136` | Paired with `nifc_chopin` `CC-BY-4.0` symbolic `.krn` |
| RISM `PL-Wn` incipit pairs (`rism-pdm-hw-extra`) | `66` (`70` inspected) | `66` | `33` portrait / `33` landscape; incipits only (grouped unlabeled) |
| **Total Polona scans on disk** | **`1,921`** | **`11,642`** | Commercial-clean `PDM-1.0` / `Domena Publiczna` |
| Cross-archive symbolic join (`polona_paired_gold/jobs.jsonl`) | `82` | `512` | From `703` works (`430` unmatched, `169` no composer, `22` death>1950/unk); `47` `19c`, `35` `20c_21c` |
| Symbolic GOLD snapshot (`symbolic_hw_gold_polona_snap2220`) | — | `28` → `24` → **`23`** | Raw `28` → eyeball-verified `24` → `65/35` manifest **`23`** (`13` `real_hw_gold`, `10` `pre_engraved`) |
| **Active in `uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows)** | — | **`67`** | `8` `real_hw_gold`, `44` `pre_engraved`, `15` `real_hw_pseudo` (`68` in `iter29`) |

## Summary
- High-volume unlabeled acquisition is complete (`11,642` pages on disk) and `67` curated Polona scan rows are actively training `UniOMR-144M` (`v5`), while `82` paired works (`512` pages) in `polona_paired_gold/jobs.jsonl` and `6,566` `fleet_09` pages remain available for further GOLD alignment or pseudo-labeling.
