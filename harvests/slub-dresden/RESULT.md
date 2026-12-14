# Result — `slub-dresden`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Quantitative Funnel

| Stage | Count | Breakdown / Notes |
|---|---:|---|
| **Hoped** | `22.0 GB` (`HWFleet-02`) + `1,403` works (`archive_slub`) | `HWFleet-02` target quota `22.0 GB` (100% met); `archive_slub` queued `1,403` unique RISM works |
| **Discovered** | `3,551` RISM records (`archive_slub`) + `1,650+` works (`fleet_02_slub`) | `archive_slub`: `3,551` scanned -> `2,148` pre-dedup -> `1,403` queued -> `1,152` attempted; raw upstream candidate count for `fleet_02_slub` unrecorded |
| **Downloaded** | `39,187` (`fleet_02_slub`) + `2,230` (`archive_slub`) + `6,317` (`rism-pdm-hw` `D-Dl`) | `fleet_02_slub`: `39,187` pages (`22.0 GB`, `1,650` works; eras: `<=18c` `12,510`, `19c` `17,882`, `20c_21c` `7,518`, `unknown` `1,277`; `807` `.jpg` currently loose on disk after packing/pruning, plus `127` in `unlabeled_hw\rism_slub\`); `archive_slub`: `2,230` pages (`308` works, `540.72 MB`) |
| **Kept (Filtered / Packed)** | `35,939` (music-only) / `1,934` (RLVR 10k tar) | `manifest_all_fleets_music_only.jsonl`: `35,939` (`<=18c` `10,983`, `19c` `16,861`, `20c_21c` `6,923`, `unknown` `1,172`; `3,248` pruned); `rlvr_megacorp_unlabeled_10k.tar`: `1,934` pages |
| **In-Training (`v5` active manifest)** | **`178`** | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`170` `real_hw_pseudo`, `8` `real_hw_gold`; eras: `20c_21c` `116`, `19c` `52`, `<=18c` `10`). Note: `68` rows overlap with `rism-online` (`rism_slub`/`D-Dl`). |
| **In-Training (`iter29` manifest)** | `330` | `D:\tmp\uni_fullpage_iter29.jsonl` (`325` `real_hw_pseudo`, `5` `real_hw_gold`; eras: `20c_21c` `241`, `19c` `79`, `<=18c` `10`). |

## Status Summary

- `HWFleet-02` fully hit its `22.0 GB` quota (`39,187` pages, `35,939` music-only), and SLUB is one of the largest real-HW contributors to `uni_fullpage_v3_140m_v5.jsonl` (`178` rows) and `rlvr_megacorp_unlabeled_10k.tar` (`1,934` pages).
- Further 18c–19c ingestion is era-capped (`variance_fleet_02.json`: `20c_21c = 19.83% < 35%`); remaining value comes from pseudolabeling the `6,923` kept `20c_21c` music-only pages and targeted GOLD alignment.
