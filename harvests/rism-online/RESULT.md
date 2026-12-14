# Result — `rism-online`

**Outcome Enum:** `PARTIAL_ACTIVE`

## Quantitative Funnel

| Stage | Count | Breakdown / Notes |
|---|---:|---|
| **Hoped** | `16,000` (Route A) / `50,000+` (IIIF scale) | `harvest_rism_pdm.py` limit `16,000`; `harvest_rism_iiif_50k.py` + mega-corpus RISM fleets |
| **Discovered / Inspected** | `8,592` works (Route A+extra) + `1,052` (GOLD v25) + mega-corpus RISM index | `8,522` (`rism-pdm-hw`) + `70` (`rism-pdm-hw-extra`); `5,707` images discovered for `OV-39`; full upstream mega-corpus catalog scan count unrecorded |
| **Downloaded** | `11,191` (Route A+extra) + `68,368` (mega-corpus RISM fleets) + `390` (GOLD multicanvas/bulk) | `rism-pdm-hw`: `11,125` (`D-Dl` `6,317`, `D-B` `2,963`, `D-Mbs` `1,845`); `rism-pdm-hw-extra`: `66` (`PL-Wn`); `manifest_all_fleets.jsonl`: `rism_slub` `39,187`, `rism_onb` `21,083`, `rism_sbb` `8,098` (plus `rism_bsb` `6,898` in initial `unlabeled_hw/summary.json`); `rism-gold-multicanvas`: `371`; `rism_bulk_gold`: `19` |
| **Kept (Filtered)** | `61,578` (mega-corpus music-only) + `792` (`OV-39` pseudo) + `10` (`hw_gold_harvest_v2`) | `manifest_all_fleets_music_only.jsonl`: `rism_slub` `35,939`, `rism_onb` `18,928`, `rism_sbb` `6,711`; `OV-39`: `792/1,200` (`66.0%` yield); `rism-20k-gold-v25` sliced: `0/130` |
| **In-Training (`v5` active manifest)** | **`88`** | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`82` `real_hw_pseudo`, `6` `real_hw_gold`; eras: `20c_21c` `52`, `19c` `24`, `<=18c` `12`). Note: `68` rows overlap with `slub-dresden` (`rism_slub`/`D-Dl`) and `4` overlap with `sbb-berlin` (`D-B`). |
| **In-Training (`iter29` manifest)** | `141` | `D:\tmp\uni_fullpage_iter29.jsonl` (`137` `real_hw_pseudo`, `4` `real_hw_gold`; eras: `20c_21c` `93`, `19c` `38`, `<=18c` `10`). |

## Status Summary

- Massive commercial-clean PDM-1.0 image inventory is downloaded and music-filtered, and actively feeds Noisy Student pseudolabeling waves, SSL pretraining, and RLVR.
- Only `88` RISM-path rows are currently in `uni_fullpage_v3_140m_v5.jsonl` due to strict `VARIANCE.md v5` era-balance caps and the low yield of automated RISM-to-digital GOLD slicing.
