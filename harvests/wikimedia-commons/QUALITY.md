# Quality — Wikimedia Commons (`wikimedia-commons`)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY` *(bulk `4,191` pruned pool on disk; active training subset consists of `1` `GOLD_VERIFIED` page + `12` `PSEUDO_SINGLE_TEACHER` pages)*

## Quality Breakdown
| Tier | Pages | Source / Verification |
|---|---:|---|
| `GOLD_VERIFIED` | `1` | `gold_v4_hw_09_chopin_valse_op18_p1.jpg` (`wc_11233741`, Chopin Op.18 p1 autograph, `PASS_1TO1_VERIFIED`, 4 systems `m=1..34`, `stage3_mean_score=0.1524`, `decoy_margin=0.0353`) |
| `PSEUDO_SINGLE_TEACHER` | `12` | `noisy_student_exp_l3_400_bekern_full_v4_wave10_megacorp_t4` (`fleet_07_wikimedia` pages in `uni_fullpage_v3_140m_v5.jsonl` and `iter29`) |
| `UNLABELED_MUSIC_ONLY` | `4,191` | Pruned music-only survivors in `manifest_all_fleets_music_only.jsonl` (routed to `megacorp_archival_prints_music_only.jsonl`) |

## Known Quality Caveats
- **Print-vs-HW Mixing:** Wikimedia Commons categories include both genuine composer autographs and 19c/early-20c engraved/lithographed scores (e.g., `Die Musik` facsimiles, vintage editions). Wave 10 eyeball QA (`experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/OUTCOME.md`) flagged ~40–45% vintage engraved prints in the upstream Mega-Corpus queue.
- **Noisy-Archive Filter:** `tmp-train/mvd/harvest_real_hw_pseudolabels.py` (`check_noisy_archive()`) excludes `wikimedia_commons` / `commons_wikimedia` unless `--include-noisy-archives` is explicitly passed.
- **Zero Eval Leakage & Zero OOV:** All `13` rows in `uni_fullpage_v3_140m_v5.jsonl` pass `audit_hw_variance.py --strict` with zero eval overlap.
