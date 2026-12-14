# Quality — 20th-Century Modernist, Folk/Choral/Jazz & Stage/Salon/Pedagogy Real-HW Waves

- **Quality Enum:** `UNLABELED_MUSIC_ONLY` (primary for `7,627` verified unique pages on disk)
- **Active Subset Enums (in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`, `79` rows total):**
  - `PSEUDO_SINGLE_TEACHER`: `73` rows (`wave6_t4`: `28`, `wave8_multistaff_t4`: `36`, `wave9_multistaff_t4`: `3`, `noisy_student_patchmerger1x2_v1`: `6`).
  - `GOLD_AUTO_ALIGNED`: `4` rows (`real_hw_gold` from `early20c_modernist` / `polona20c_`).
  - `PRE_ENGRAVED` (re-classified `iter26_ng_pre`): `2` rows (`1` `folk_choral_jazz`, `1` `stage_salon_pedagogy`).

## Visual, Dedup & Contamination Gates
- **Music-Page Sanity Filter:** All harvesters enforce CPU horizontal staffline + vertical barline + non-staff ink density checks (`n_staves >= 2`, `n_bars >= 2`), rejecting title pages, covers, and blank staff paper (`10,163` rejected `few_staves` in `folk_choral_jazz`, `6,724` in `stage_salon_pedagogy`, `897` in `early20c_modernist`, `446` in `archive_20c21c_boost`).
- **Resolution Stats (`audit_20c21c_summary.json`):** `median_width = 800 px`, `median_height = 1,130 px`, `min_width = 324 px`, `max_width = 1,600 px` (compact RGB JPEG `q=85`).
- **Eval Overlap & Dedup Audit:**
  - `hw-corpus-20c21c`: `audit_20c21c_corpus.py` checked against `145` eval SHA-256s, `387` eval dHashes, `277` eval stems, `47,687` 50k-corpus SHA-256s, and `128,087` 50k-corpus dHashes. It quarantined & excluded **`11` eval dHash overlaps** (Hamming `d <= 4`: `3` in `early20c_modernist`, `3` in `folk_choral_jazz`, `5` in `stage_salon_pedagogy`), plus `155` 50k-corpus dHash dups, `34` internal dHash dups, and `171` internal SHA-256 dups. Zero eval overlaps remain in `verified_20c21c_index.jsonl`.
  - `archive_20c21c_boost`: `32` eval dHash overlaps and `17` duplicate hashes were rejected inline (`0` remaining).
  - `archive_modern_20c21c`: `0` eval overlaps (`62` pre-1900 RISM dates, `9` work-cap, `9` composer-cap, `2` non-music titles dropped).

## Known Caveats
- **Composer Concentration in `early20c_modernist`:** Polona dominates (`1,060 / 1,130 = 93.8%`), with `Jarecki, Henryk` (`395`) and `Sołtys, Mieczysław` (`407` across two spelling variants) forming `~70%` of that sub-wave. Downstream samplers MUST apply `VARIANCE.md v5` per-composer caps (`<= 10%`) when selecting pages for pseudo-labeling.
- **No Ground-Truth Notation Yet:** `99.0%` of pages have `bekerns: []` (`layer_mask: 0`) and require Dual-Teacher consensus (`PSEUDO_DUAL_TEACHER`) or PAE GOLD alignment (`hw-gold-harvest`) before entering SFT.
