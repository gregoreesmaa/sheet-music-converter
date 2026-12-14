# Quality — `negative-controls-corpus`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Gates
- **Exact Ground-Truth Fidelity:** `100%` deterministic procedural non-music pages with exact empty notation targets (`bekerns=[]`, `layer_mask=15`, `domain="neg_control"`), zero OCR or teacher label noise.
- **File & Manifest Integrity:** **`1,709 / 1,709` (`100%`)** image paths verified present on disk in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`0` missing files).
- **Unit Test & Variance CI Coverage:**
  - Generator & schema tests: `tmp-train/mvd/test_gen_neg_controls_v3.py`, `tmp-train/mvd/test_neg_control_gate.py`, and `tmp-train/mvd/test_audit_hw_variance.py`.
  - Passes `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`): `2.93%` share inside `[2.0%, 3.5%]` (`<= 4.0%` cap), all 4 width buckets populated (`14.3%–30.7%`), `32.97%` landscape (inside `[25%, 40%]`), `neg-controls-v3` category split `36.0%` hard confounders (`>= 30%`) / `32.1%` blank staves (`<= 35%`) / `31.8%` prose (`<= 35%`).
- **Measured Eval Impact (`OMR-NorthStar v0.3`):**
  - Eliminated `nc03-hard-chord-lyric-01` and `neg-program-notes-01/02` false-positive note hallucinations.
  - Locks **`24 / 24` (`100%`, `0.0%` NMHR)** Negative Control PASS on `iter27_s2_6k` (`NS = 59.88`) and `iter29_s2_4k_reval_v2` (`NS = 62.46`).
- **Known Metadata / Parity Gaps (Low Priority):**
  - Legacy `neg-controls-iter14` (`250` rows) lacks `photo` captures, `era`, `orientation`, and `neg_category`/`neg_subtype` tags, pulling the aggregate capture ratio to `57.4%` clean / `42.6%` photo (vs. exact `50/50` on all `1,400` v3 + hard rows).
  - `chord_lyric_hard_200` (`200`), `program_notes_hard_200` (`200`), and `rerender_full_v1_neg_control` (`54`) carry `era="unknown"` (`454` rows total) and omit `neg_category`/`neg_subtype`.
