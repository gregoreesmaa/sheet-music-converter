# Quality — `openscore-orchestra`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Materialized Quality Tier & Pre-Promotion Verification Status
- **Current Materialized Rows (`D:\tmp\mined_2026_12_14\mined_manifest.jsonl`):** **`427` verified pages (`96/96` works)** (`426 / 427` within `<= 3,950` tokens/page, `0` missing PNG/MusicXML/bekern files, `0` parse errors across all `96` orchestral full scores).
- **Ground-Truth Fidelity:** 100% deterministic `bekern --full` (`layer_mask=15`, L0+L1+L2+L3) compiled directly from curated OpenScore/Hauptstimme MusicXML orchestral transcriptions via `assembly-serialize.exe bekern --full` matched to exact Verovio SVG per-system `[m_start, m_end]` measure spans (`0` OCR or teacher noise).
- **Pre-Promotion Gates Required:**
  - `mscz-rs` lossless compile + `train_uni_v2.validate_bekern_full_gt_rows` (`0` OOV against 746-vocab `bekern_full.py`, `<= 3,950` tokens/head — critical for dense `12–24`-staff orchestral systems).
  - Visual contact-sheet eyeball QA for multi-staff transposition/clef layout, cutaway staves, bracket/brace grouping, and zero page-edge clipping.
  - `tmp-train/mvd/audit_hw_variance.py --strict --v5-10d --require-legal-chain` (`EXIT 0`, zero eval leakage against `OMR-NorthStar v0.3` / `suite31_hw`).
