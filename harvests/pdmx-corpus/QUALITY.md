# Quality — `pdmx-corpus`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Gates
- **Exact Symbolic Ground Truth:** All `11,701` active `v5` rows are rendered deterministically from engraved MusicXML (`.mxl`) inputs and converted directly to `bekern --full` via `mscz-rs` (`0` OCR/teacher noise).
- **Multi-Engraver & Font Diversity:** Prevents MuseScore-only overfitting by distributing PDMX renders across **4 independent engravers** (`MuseScore 4.4/4.7.7`, `Verovio 6.4.1`, `GNU LilyPond 2.24.4`, `OSMD 1.8.x`) and `60` SMuFL music fonts × `102+` text fonts (`Font10x`).
- **Audit & Hygiene Compliance (`VARIANCE.md v5`):**
  - **`0` Eval-Blocklist Hits:** Filtered against `EvalBlocklist` (`suite31_hw`, `OMR-NorthStar v0.2/v0.3`, `gate20`, `mozart-k458`) during both `pull_corpus100k.py` and `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`).
  - **LilyPond Wave 1 QA (`D:\tmp\lilypond_pdmx_wave1\qa_sheet.png`):** `1,100` pages across `505` works verified across 4 DPI buckets (`115–145`: `207`, `150–185`: `247`, `190–240`: `351`, `250–300`: `295`) and 4 staff sizes (`sz16`/`sz18`/`sz20`/`sz22`).
- **Known Limitations:** Upstream PDMX metadata genre tags are thin and heavily skewed toward modern/community `20c_21c` single-staff arrangements (`73.4%` single-staff in rated sample); handled via content-based XML stratification (`quota_recipe.json`) and strict era/source balancing in `build_v3_140m_v5_manifest.py`.
