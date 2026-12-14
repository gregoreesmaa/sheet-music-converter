# Result — `sbb-berlin`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Quantitative Funnel

| Stage | Count | Breakdown / Notes |
|---|---:|---|
| **Hoped** | `20.0 GB` (`HWFleet-04`) + `36` works (`imslp_sbb_wien_gold1`, shared w/ BSB & Wien) | `HWFleet-04` stopped at `4.94 / 20.0 GB` (`24.7%` of quota) due to `disk_guard_triggered:<55.5GB` |
| **Discovered** | `518+` works (`fleet_04_sbb`) + `46+` works (`archive_bsb_sbb`) | `fleet_04_sbb`: `518` works saved, `215` pages rejected during harvest (`153` no stafflines, `34` dup dhash, `14` bad luminance, `10` bad ink frac, `2` low res, `2` dup sha256); total upstream SBB catalog candidates scanned unrecorded |
| **Downloaded** | `8,098` (`fleet_04_sbb`) + `308` (`archive_bsb_sbb`) + `2,963` (`rism-pdm-hw` `D-B`) | `fleet_04_sbb`: `8,098` pages (`4.9386 GB`, `518` works, `100% 20c_21c`, `76.3%` 3+ staves; `639` `.jpg` currently loose on disk after packing/pruning); `archive_bsb_sbb`: `308` SBB pages (`46` works); plus `D-B` autographs in `pdm-openscore-hw` |
| **Kept (Filtered / Packed)** | `6,711` (music-only) / `551` (RLVR 10k tar) | `manifest_all_fleets_music_only.jsonl`: `6,711` (`100% 20c_21c`; `1,387` pruned; `44` also in `megacorp_archival_prints_music_only.jsonl`); `rlvr_megacorp_unlabeled_10k.tar`: `551` pages |
| **In-Training (`v5` active manifest)** | **`44`** | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`27` `real_hw_pseudo`, `17` `real_hw_gold`; eras: `20c_21c` `25`, `19c` `15`, `<=18c` `4`). Note: `4` rows overlap with `rism-online` (`D-B` RISM paths). |

## Status Summary

- High-value `100% 20c_21c` `PDM-1.0` archive (`6,711` music-only pages kept, `551` in RLVR 10k tar) plus `17` verified `real_hw_gold` pages in `uni_fullpage_v3_140m_v5.jsonl`.
- Still `PARTIAL_ACTIVE` with `~15 GB` of untapped `HWFleet-04` `20c_21c` headroom once disk space permits, and `6,711` kept pages available for further dual-teacher pseudolabeling.
