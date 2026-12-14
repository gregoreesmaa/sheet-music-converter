# Quality — Internet Archive (`internet-archive`)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY` *(bulk `5,347` music-only pruned pool routed to `megacorp_archival_prints_music_only.jsonl`; active training subset consists of `18` `PSEUDO_SINGLE_TEACHER` rows in `uni_fullpage_v3_140m_v5.jsonl` and `iter29`)*

## Quality Breakdown
| Tier | Pages | Source / Verification |
|---|---:|---|
| `GOLD_VERIFIED` | `0` | `0` IA rows promoted to `real_hw_gold` in active training manifests (`24` Wave 12 pre-engraved vetted candidates + `2` `gold_harvest_v4_full97k` pre-QA candidates remain unpromoted) |
| `PSEUDO_SINGLE_TEACHER` | `18` | `uni_fullpage_v3_140m_v5.jsonl` & `iter29`: `14` from `noisy_student_exp_l2b_600_bekern_full_v4_wave8_multistaff_t4` (`9` tagged `archive_modern_20c21c`, `5` untagged), `3` from `noisy_student_exp_l3_400_bekern_full_v4_wave10_megacorp_t4`, `1` from `noisy_student_patchmerger1x2_v1` |
| `UNLABELED_MUSIC_ONLY` | `5,347` | Pruned music-only survivors in `manifest_all_fleets_music_only.jsonl` (`5,251` JPEGs on disk in `fleet_06_ia\`, `70.01%` landscape, `100.0%` 3+ staves) |
| `RAW_UNFILTERED` (legacy pools) | `2,464` | `2,311` in `unified_real_hw_new_11k.jsonl` + `153` in `verified_20c21c_index.jsonl` (partially overlapping with Wave 5/8/9 inputs) |

## Known Quality Caveats
- **Print-vs-HW Mixing & Noisy-Archive Quarantine:** `tmp-train/mvd/harvest_real_hw_pseudolabels.py` (`check_noisy_archive()`) hard-bans `internet_archive` by default (requiring `--include-noisy-archives`) because IA search results mix vintage lithographed/engraved songbooks with handwritten manuscript books. Consequently, all `5,347` Mega-Corpus survivors were routed to `megacorp_archival_prints_music_only.jsonl`, and Wave 13 pure-HW explicitly excluded `archive.org`.
- **19c Landscape Skew:** `HWFleet-06` is `87.25%` `19c` (`2.24%` `20c_21c`) and `70.01%` landscape (band books, sacred-harmony tunebooks, and oblong manuscript albums).
- **Zero Eval Leakage:** All `18` active rows in `uni_fullpage_v3_140m_v5.jsonl` pass `audit_hw_variance.py --strict` with zero eval overlap (`suite31_hw`, `OMR-NorthStar`, `gate20`, `Vault-60`).
