# Result — ÖNB Vienna (`A-Wn`)

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured Funnel

| Stage | Works / Manifests | Pages / Rows | Notes |
|---|---:|---:|---|
| ÖNB Labs `musman_metadata.csv` catalog | 5,309 | 643,185 | Full open-metadata music manuscript catalog |
| Commercial-safe (`death <= 1950`, verified creators) | 4,813 | 592,739 | `<=18c`: 479,516 · `19c`: 100,342 · `20c`: 12,881 (496 manifests / 50,446 pp rejected) |
| Mega-Corpus `fleet_03_onb` downloaded | 883 | 21,083 | `10.843 GB`, 100% `PDM-1.0` (`20c_21c`: 10,673 · `19c`: 5,951 · `<=18c`: 4,410 · `unk`: 49) |
| Mega-Corpus `fleet_03_onb` music-only pruned | — | 18,928 | `89.78%` survival (`20c_21c`: 9,631 · `19c`: 5,321 · `<=18c`: 3,931 · `unk`: 45); +133 archival prints |
| `onb_musman` GOLD crosswalk candidates | 103 | 13,464 | 104 matched minus 1 eval-blocked (`Mus.Hs.35902`); `<=18c`: 57 · `19c`: 41 · `20c`: 5 manifests |
| `onb_gold1` canvases downloaded locally | 46+ | 2,644 | Plus `9` 19c ONB works in `D:\tmp\imslp_mss_gold_w2\` |
| GOLD promoted (local Wave 1 + Kaggle `onb-t4`) | — | 55 | `3` local Wave 1 (`onb_wave1_gold.jsonl`) + `52` Kaggle `omr-hw-gold-align-onb-t4` (on HF, pending merge) |
| **Active in `uni_fullpage_v3_140m_v5.jsonl`** | — | **57** | `53` clean + `4` photo (`19` `real_hw_gold`, `38` `real_hw_pseudo`; `20c_21c`: 45, `19c`: 12) |

## Remaining Potential / Blockers
- `+52` Kaggle-aligned GOLD pages (`datasets/iter28/hw_gold_align_onb_t4/`) are complete on HF and unblocked for `iter31` (`EXP-D31` Part A) once paired with `20c_21c` rows (they add `0` `20c_21c` rows).
- `18,928` music-only unlabeled pages (`9,631` `20c_21c`) remain a deep reservoir for future dual-teacher pseudo-labeling and GOLD alignment.
