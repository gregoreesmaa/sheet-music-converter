# Quality — OpenScore & Sibling PDM Handwritten Matches (`openscore-hw-matches`)

- **Quality Enum:** `GOLD_VERIFIED` *(for the `10` single-page aligned `real_hw_gold` pages in `uni_fullpage_v3_140m_v5.jsonl`; the remaining `~357` OpenScore + `376` Bach/Chopin downloaded work-level pages are `WEAK_METADATA_ONLY` / work-level paired awaiting single-page forced alignment)*

## Quality Breakdown
| Tier | Pages | Details |
|---|---:|---|
| `GOLD_VERIFIED` | `10` | `7` OpenScore Lieder (`schumann`, `cornelius`, `hensel` — SBB Berlin `PDM 1.0`, `19c`) + `3` OpenScore StringQuartets (`mendelssohn` Op.44/1, `beethoven` Op.127, etc. — SBB/BSB `PDM-1.0`, `19c`) in `uni_fullpage_v3_140m_v5.jsonl` |
| `WEAK_METADATA_ONLY` *(work-level paired, unaligned)* | `733` | `~264` Lieder + `~93` StringQuartets + `376` Bach/Chopin full pages on disk with work-level `MusicXML` + `bekern` (`47/48` Lieder, `8/8` SQ, `48/48` Bach/Chopin `bekern` decode pass) |
| Legacy System Strips (`GOLD_VERIFIED` strip) | `36` | `4` Mozart SQ works (`12` clean + `24` degraded strips) in `D:\tmp\real-hw-train\` — legacy strip format, not full-page |

## Known Quality Caveats
- **Work-Level vs Page-Level Gap:** Downloading a multi-page manuscript paired with a whole-work `MusicXML`/`bekern` file does NOT yield page-level ground truth; injecting whole-work `bekern` against single pages would corrupt training, so unaligned pages are strictly quarantined from training manifests until forced-aligned.
- **High-Value Multi-Staff Diversity:** The unaligned OpenScore StringQuartets (`93` remaining pages) and Lieder (`264` remaining pages) represent rare, authentic 3-staff vocal-piano and 4-staff chamber autographs (Mozart, Beethoven, Mendelssohn, Cherubini, Boccherini, Hensel, Schumann, Cornelius) with exact human-engraved `CC0-1.0` ground truth once aligned.
- **Zero Eval Overlap:** `16` eval works excluded in `harvest_openscore_sq_hw.py`; `0` eval overlap across all `3` `pdm-*-hw` directories and `real-hw-corpus`.
