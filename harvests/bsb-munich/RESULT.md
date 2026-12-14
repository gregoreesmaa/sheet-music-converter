# Result — BSB Munich / MDZ (`D-Mbs`)

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured Funnel

| Stage | Works / Manifests | Pages / Rows | Notes |
|---|---:|---:|---|
| Legacy RISM & Scale-100x pools | — | 2,285+ | `archive_bsb_sbb` (`2,285` images across BSB+SBB) + `rism-pdm-hw` (`11,125` across SLUB/BSB/SBB) |
| Mega-Corpus `fleet_01_bsb` downloaded | 1,339 | 21,075 | `13.237 GB`, 100% `PDM-1.0` (`19c`: 14,964 · `<=18c`: 5,973 · `20c_21c`: 118 · `unk`: 20) |
| Mega-Corpus `fleet_01_bsb` music-only pruned | — | 19,672 | `93.34%` survival (`19c`: 13,930 · `<=18c`: 5,615 · `20c_21c`: 111 · `unk`: 16); +6 archival prints |
| Noisy Student pseudo-label waves accepted | — | 449+ | Wave 10 (`93`) + Wave 13 (`211`, `9/9` eyeball PASS) + Wave 15b (`145`) + earlier waves |
| GOLD cross-matching (`v2`/`v3`/`v4` + `imslp_gold1`) | — | 11+ | `9` in `gold_harvest_v4_full97k/manifest_gold_v4.jsonl` + `2` in `imslp_sbb_wien_gold1` (`wave_imslp_sbb_wien_gold1_bsb`) |
| **Active in `uni_fullpage_v3_140m_v5.jsonl`** | — | **206** | `117` clean + `89` photo (`201` `real_hw_pseudo`, `5` `real_hw_gold`; `19c`: 193, `<=18c`: 9, `20c_21c`: 4) |

## Remaining Potential / Blockers
- **`19,672` music-only pages** remain in `mega_corpus_200gb/unlabeled_hw/manifest_all_fleets_music_only.jsonl` (highest visual survival rate of the three archives at `93.34%`).
- **Soft Era-Cap Constraint (`VARIANCE.md v5`):** `fleet_01_bsb` is `71.0%` `19c` and `28.3%` `<=18c` (only `111` `20c_21c` music-only pages), so scaling BSB further into training manifests requires paired `20c_21c` real-HW additions to maintain the `20c_21c >= 35%` floor.
