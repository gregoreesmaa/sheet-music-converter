# Quality — BSB Munich / MDZ (`D-Mbs`)

- **Quality Enum:** `PSEUDO_SINGLE_TEACHER` *(dominant active training contribution in `v5`: `201` pseudo rows; also holds `GOLD_VERIFIED` and `UNLABELED_MUSIC_ONLY` pools)*

## Breakdown by Quality Tier

| Tier | Quality Enum | Count | Scope / Verification |
|---|---|---:|---|
| Active `v5` Single-Teacher Pseudo | `PSEUDO_SINGLE_TEACHER` | 201 | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`: Wave 13 (`152`, `9/9` eyeball PASS), Wave 10 (`32`), Wave 11 (`17`) — `112` clean + `89` photo-degraded |
| Active `v5` GOLD | `GOLD_VERIFIED` | 5 | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`2` `wave_imslp_sbb_wien_gold1_bsb` + `3` legacy/cross-archive GOLD) |
| Cross-Archive GOLD v4 Manifest | `GOLD_VERIFIED` | 9 | `D:\tmp\mega_corpus_200gb\gold_harvest_v4_full97k\manifest_gold_v4.jsonl` (verified 1:1 visual QA) |
| Mega-Corpus Music-Only Pool | `UNLABELED_MUSIC_ONLY` | 19,672 | `manifest_all_fleets_music_only.jsonl` (`93.34%` visual staff-line survival) |
| Archival Prints (Separate Pool) | `UNLABELED_MUSIC_ONLY` | 6 | `megacorp_archival_prints_music_only.jsonl` |

## Known Quality Notes
- **Exceptional Manuscript Purity:** Wave 13 (`211` BSB pages accepted) passed `9/9` visual eyeball QA with **100% genuine handwritten manuscripts and 0 vintage engraved prints** (`wave13_eyeball_contact_sheet.jpg`).
- **Layout Richness:** `fleet_01_bsb` has `87.7%` 3+ staves (`18,477` pages) and `46.7%` landscape orientation (`9,843` pages).
- **Eval Isolation:** `0` eval leakage against `suite31_hw`, `OMR-NorthStar v0.3`, `Vault-60`, and `gate20` under `audit_hw_variance.py --strict --v5-10d`.
