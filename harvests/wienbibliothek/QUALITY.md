# Quality — Wienbibliothek im Rathaus (`A-Wst`)

- **Quality Enum:** `GOLD_VERIFIED` *(primary active GOLD stream; also holds staged paired canvases for alignment, `PSEUDO_SINGLE_TEACHER`, and `UNLABELED_MUSIC_ONLY` pools)*

## Breakdown by Quality Tier

| Tier | Quality Enum | Count | Scope / Verification |
|---|---|---:|---|
| Active `v5` GOLD | `GOLD_VERIFIED` | 18 | `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`real_hw_gold`, 19c Schubert `Wienbibliothek_MHc-5391_vlid435712`) |
| Active `v5` Single-Teacher Pseudo | `PSEUDO_SINGLE_TEACHER` | 2 | `noisy_student_exp_l3_400_bekern_full_v4_wave10_megacorp_t4` (`20c_21c`) |
| Staged Wave-2 Paired Canvases | `WEAK_METADATA_ONLY` | 269 | `D:\tmp\wien_gold_w2\jobs.jsonl` (`22` works paired with CC0/PD MusicXMLs; not yet aligned) |
| Mega-Corpus Music-Only Pool | `UNLABELED_MUSIC_ONLY` | 14,314 | `manifest_all_fleets_music_only.jsonl` (`92.42%` visual staff-line survival) |
| Archival Prints (Separate Pool) | `UNLABELED_MUSIC_ONLY` | 309 | `megacorp_archival_prints_music_only.jsonl` |

## Known Quality Notes
- **Hard Alignment Domain (Schubert Autographs):** Wave 1 *Winterreise* (`run_wien_winterreise_gold.py`) initially hit `0/38` under strict DP due to low Tier-1 decoy z-scores (`z < 2.5`) on dense cursive 19c vocal/piano autographs before subsequent promotion of `18` pages; Wave 2 (`wien_gold_w2`) targets `iter27_s2_6k` TF-refined alignment (`scripts/align_cached_hw_symbolic.py`).
- **Eval Isolation:** `1` matched work in `wien_gold_w2` was automatically excluded by the eval blocklist (`blocked_count = 1`); `0` eval leakage in `v5`.
- **Cross-Harvest Pre-QA Hits:** `gold_harvest_v2/v3/v4` also surfaced `5` / `1` / `3` Wienbibliothek pre-QA candidates and `108` priority-queue entries in `wave10_gold_priority_queue.jsonl`.
