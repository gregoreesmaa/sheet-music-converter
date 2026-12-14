# Quality — `hw-score-sim-synth`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Gates (`EXP-D25..D30` Certified Pool)
- **Exact Ground-Truth Fidelity:** 100% deterministic `bekern --full` targets generated directly from commercial-clean symbolic MusicXML/MSCX scores via `mscz-rs` (`0` OCR/teacher noise).
- **Strict Grammar & Token Validator (`train_uni_v2.validate_bekern_full_gt_rows`):** **`0` offending rows** across all `32,942` certified pages (`EXP-D25..D30`: `0` OOV against 746-vocab `bekern_full.py`, `0` `U+26A0`/`U+FFFD`, `<schema:full>` on `s00` only, `<= 3,950` tokens/head, `100%` Rust `assembly-serialize` compile pass).
- **Visual Eyeball QA:** **`54 / 54` (`100%`) PASS** across `EXP-D25..D30` (`9/9` per wave contact sheet; crisp dotted notes, authentic graphite/blue/black ballpoint/fineliner/tablet-stylus strokes, dense choir/orchestral layouts, realistic phone-photo degradations, zero clipping or broken glyphs).
- **Layer-3 & Expressive Coverage (`EXP-D30` exemplar, `5,458` rows):** `100%` Layer-3 (`layer_mask=15`: `72.4%`, `layer_mask=14`: `27.6%`); `>90%` expressive token coverage.
- **Capture & Optical Variance (`VARIANCE.md v5`):** `64.6%–65.3%` photo (`*_photo.jpg`) / `34.7%–35.4%` clean; passes `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`), including `variance_ratio ∈ [0.85, 1.25]` and `within_page_std_ratio >= 0.85`.
- **Quarantined Defects (Excluded):**
  - `hw-sim-train-v03-clean/stage2_strips`: legacy `80.8%` barline-corrupted synthetic strips (hard-blocked in `audit_hw_variance.py`).
  - `EXP-D22..D24` (incl. `EXP-D22b` `3,750` rows): pre-`sim50_r4` Bug-B GT-fidelity & R1–R8 sepia/hairline mode-collapse waves (quarantined; `0eded2c` pruned `1,522` legacy poisoned rows).
- **Realism Gap Monitoring:** Synthetic-only training is paired with real handwritten manuscripts (`real_hw_gold` + `real_hw_pseudo`) and `RLVR-Next` on `rlvr-megacorp-10k` to close the synthetic-to-real transfer gap on `OMR-NorthStar v0.3` `HWM`.
