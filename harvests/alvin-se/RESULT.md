# RESULT — `alvin-se` (Alvin Portal — Swedish Cultural Heritage Consortium)

- **Outcome Enum:** `DOWNLOADED_UNLABELED`
- **Summary Verdict:** Commercial-clean (`100%` `CC0-1.0`) Swedish/Nordic manuscript harvest (`3,003` harvested pages across `115` works / `1.865 GB`; `2,212` music-only [`73.7%`]; `2,115` JPEGs / `1.530 GB` live on disk; `2,045` hygiene-clean in `EXP-L8`). Notably **landscape-rich (`71.6%` landscape)** and **19c-dominant (`71.6%` `19c`)**, with `3,189` OAI-PMH inventory records cataloged (so additional untapped records remain in `alvin_inventory.jsonl` if Nordic expansion is needed). Currently **untapped for supervised training (`0` rows in `uni_fullpage_v3_140m_v5.jsonl`, `0` GOLD rows; only `8` pages in `rlvr_megacorp_unlabeled_10k.tar`)**.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| OAI-PMH inventory (`alvin_inventory.jsonl`) | `3,189` records | Discovered via Alvin OAI-PMH (`ksamsok-rdf` / `oai_dc`) |
| `HWFleet-08` harvested pages | `3,003` (`115` works) | `1.865 GB` (`manifest_fleet_08.jsonl`, finalized `2026-12-04`) |
| Music-only filtered pages | `2,212` (`115` works) | `73.7%` retention (`manifest_all_fleets_music_only.jsonl`) |
| Live JPEGs on disk | `2,115` (`1.530 GB`) | `2,054` of `2,212` music-only rows present in `fleet_08_nordic/alvin_se/` |
| Clean `EXP-L8` pool pages | `2,045` (`112` works) | `8.73%` share of `23,436`-page `exp_l8_pre_engraved_house_balanced.jsonl` |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `8` pages | All `19c` |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `0` rows | Verified `0` true `alvin_se` rows |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | Untapped for GOLD digital-twin alignment |

## Era & Layout Breakdown (`manifest_fleet_08.jsonl`, `3,003` pages)

- **Era:** `19c`: `2,149` (`71.56%`), `<=18c`: `634` (`21.11%`), `20c_21c`: `134` (`4.46%`), `unknown`: `86` (`2.86%`).
- **Orientation:** `2,150` landscape (`71.60%`), `853` portrait (`28.40%`).
