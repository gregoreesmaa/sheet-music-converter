# QUALITY — `polona-pl`

**Quality Enum:** `UNLABELED_MUSIC_ONLY` *(bulk `11,576`-page disk pool; includes `GOLD_VERIFIED` [`23` pages] and `PSEUDO_SINGLE_TEACHER` [`15` rows] active training subsets, plus `66` `WEAK_METADATA_ONLY` RISM incipit pairs)*

## Breakdown by Quality Tier
| Tier | Enum | Count | Era Distribution | Verification |
|---|---|---:|---|---|
| Eyeball-verified GOLD + pre-engraved (`polona_rism_snapshot_2220_verified_65_35.jsonl`) | `GOLD_VERIFIED` | `23` (`13` `real_hw_gold`, `10` `pre_engraved`) | `22` `20c_21c`, `1` `19c` | Visual QA contact sheets (`qa_sheet.png`, `qa_sheet_part2.png`); `120` bekern files; `65/35` photo/clean |
| Active `v5` `real_hw_gold` rows | `GOLD_VERIFIED` | `8` | `8` `20c_21c` | `audit_hw_variance.py --strict --v5-10d` `EXIT 0` |
| Active `v5` `pre_engraved` rows | `GOLD_AUTO_ALIGNED` / `GOLD_VERIFIED` | `44` | `21` `19c`, `17` `20c_21c`, `6` `unknown` | `18` `iter26_ng_pre`, `10` `gold_dp_bekern_ranked_v1`, `10` `polona_snap2220`, `5` `wave12_dp`, `1` `v3_pre_qa` |
| Active `v5` `real_hw_pseudo` rows | `PSEUDO_SINGLE_TEACHER` | `15` | `11` `20c_21c`, `4` `19c` | `11` `noisy_student_patchmerger1x2_v1`, `4` `noisy_student_iter18s2_4k_v4_wave4_t4` |
| RISM `PL-Wn` PAE incipit pairs (`rism-pdm-hw-extra`) | `WEAK_METADATA_ONLY` | `66` | Historic PD | Opening-staff PAE incipits only (`100%` PAE→bekern); never used as full-page labels |
| Unlabeled bulk scans (`hw-corpus-*`, `fleet_09`, `pdm-bach-chopin-hw`) | `UNLABELED_MUSIC_ONLY` | `11,576` | Mixed `19c`–`20c` (`death <= 1950`) | Filtered for commercial PD; `82` works (`512` pages) matched in `polona_paired_gold/jobs.jsonl` awaiting alignment |

## Notes
- In `test_harvest_real_hw_pseudolabels.py`, Polona pseudo-label ingestion is tightly gated (`polona20c_*` in `early20c_modernist`) to prevent historic-engraved bleed into `real_hw_pseudo`.
- Zero evaluation overlap against `OMR-NorthStar v0.3`, `Vault-60`, `suite31_hw`, and `gate20`.
