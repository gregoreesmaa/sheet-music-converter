# Quality — ÖNB Vienna (`A-Wn`)

- **Quality Enum:** `GOLD_VERIFIED` *(primary GOLD stream; also holds `PSEUDO_DUAL_TEACHER`, `PSEUDO_SINGLE_TEACHER`, and `UNLABELED_MUSIC_ONLY` pools)*

## Breakdown by Quality Tier

| Tier | Quality Enum | Count | Scope / Verification |
|---|---|---:|---|
| Active `v5` GOLD | `GOLD_VERIFIED` | 19 | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`real_hw_gold`, incl. `onb_wave1_gold.jsonl` & prior promoted GOLD) |
| Staged HF GOLD (`onb-t4`) | `GOLD_AUTO_ALIGNED` | 52 | `omr-hw-gold-align-onb-t4` (`iter27_s2_6k` teacher, `tf_refine=true`, `102` bekern files; awaiting local compile/eyeball QA merge) |
| Active `v5` Dual-Teacher Pseudo | `PSEUDO_DUAL_TEACHER` | 3 | `wave14a_dual_teacher_consensus_iter25_4k_expl5b_200` |
| Active `v5` Single-Teacher Pseudo | `PSEUDO_SINGLE_TEACHER` | 35 | Wave 10 (`20`), Wave 9 (`7`), Wave 13 (`5`), Wave 8 (`2`), Wave 11 (`1`) |
| Mega-Corpus Music-Only Pool | `UNLABELED_MUSIC_ONLY` | 18,928 | `manifest_all_fleets_music_only.jsonl` (`89.78%` visual staff-line survival; zero blank/cover/double-spread) |
| Archival Prints (Separate Pool) | `UNLABELED_MUSIC_ONLY` | 133 | `megacorp_archival_prints_music_only.jsonl` |

## Known Quality Notes
- **Eval Isolation:** `Mus.Hs.35902` (Schubert Lieder, `13162CE6`, `158` scans) was automatically excluded by `eval_blocklist_catalog`; `0` eval leakage across `suite31_hw`, `OMR-NorthStar v0.3`, `Vault-60`, and `gate20`.
- **20c Alignment Difficulty:** Alban Berg's 20c *Streichquartett* Op. 3 manifests (`1001534E`, `10000B9C`, `10031AC9`) had `0` promotions in the local pilot due to partbook/edition mismatch and low system alignment scores (`0.13–0.23`), leaving most promoted GOLD in `<=18c`/`19c`.
- **Layout Richness:** `fleet_03_onb` is `88.5%` 3+ staves (`18,648` pages) and `36.4%` landscape (`7,672` pages).
