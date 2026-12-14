# Quality — `openscore-orchestra`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Expected Quality Tier & Pre-Promotion Verification Plan
- **Current Materialized Rows:** **`0`** (`PLANNED_UNTAPPED`; quality enum reflects the exact symbolic ground-truth tier once rendered, matching `openscore-lieder` and `openscore-string-quartets`).
- **Expected Ground-Truth Fidelity:** 100% deterministic `bekern --full` (`layer_mask=15`, L0+L1+L2+L3) compiled directly from curated OpenScore MusicXML/MSCX orchestral transcriptions via `mscz-rs` (`0` OCR or teacher noise).
- **Pre-Promotion Gates Required:**
  - `mscz-rs` lossless compile + `train_uni_v2.validate_bekern_full_gt_rows` (`0` OOV against 746-vocab `bekern_full.py`, `<= 3,950` tokens/head — critical for dense `12–24`-staff orchestral systems).
  - Visual contact-sheet eyeball QA for multi-staff transposition/clef layout, cutaway staves, bracket/brace grouping, and zero page-edge clipping.
  - `tmp-train/mvd/audit_hw_variance.py --strict --v5-10d --require-legal-chain` (`EXIT 0`, zero eval leakage against `OMR-NorthStar v0.3` / `suite31_hw`).
