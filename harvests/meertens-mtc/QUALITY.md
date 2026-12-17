# QUALITY — `meertens-mtc`

- **Quality Enum:** `GOLD_AUTO_ALIGNED`
- **Eyeball QA Notes:** Visually inspected `NLB070000_01/02`, `NLB070001_01/02`, `NLB070030_01/03`, and `NLB070075_01/03`. Recto `_01.jpg` scans show clean 1950s–1980s handwritten monophonic Dutch folk-song notation (`T1_solo`) on pre-printed staff paper with typed Dutch lyrics underneath; verso `_02.jpg` archival stamp PII pages are strictly excluded.
- **Known Noise / Filters Applied:**
  - `90°`-rotated vertical-staff scans (`col_hp > 1.25 * row_hp`) rejected (`2` dropped).
  - Multi-page music continuations on `_03.jpg` rejected via staff-line energy filter (`857` dropped).
  - All `**text` lyric spines and all `!`/`!!`/`!!!` comments/metadata stripped prior to conversion (`0` `<lyr>`/`lyr-` tokens across all `1,874` rows; GDPR + Lyrics-Free OMR compliant).
  - Note: A minority of strophic songs in MTC have repeat barlines unrolled in `wce2krn` (`**kern`); single-page integrity and Rust `bekern-decode` (`rust_compile_ok=true`, `bekern_canon` idempotent) pass `100%` (`1,874/1,874`).
- **Eval-Overlap Verification:** `0` leakage against `OMR-NorthStar v0.3` (`261p`), `Vault-60`, and `suite31_hw` (exact SHA256 + `EvalLeakageGuard` metadata + `v03_eval_blocklist.json` + perceptual `dHash64 <= 10`; `656` conservative collisions dropped).
- **`audit_hw_variance.py` Status:** `v3_schema` PASS (`1,874/1,874`), `Vault-60` PASS (`0` hits), `ART4_ALLOWED_LICENSE_RE` PASS (`CC-BY-NC-SA-3.0`); pending parent adding `"meertens-mtc"` to `ART4_PRIVATE_TRAIN_SLUGS` in `tmp-train/mvd/audit_hw_variance.py`.
