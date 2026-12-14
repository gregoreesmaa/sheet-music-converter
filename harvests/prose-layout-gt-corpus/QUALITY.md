# Quality — `prose-layout-gt-corpus`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Gates
- **Pixel-Exact Deterministic Ground Truth:** Zero human crowd-labeling noise and zero teacher-OCR noise across all 4 strata:
  - `real_musicxml_verified` (`987` total rows): exact engraved MusicXML `<credit>` coordinates snapped directly to rendered ink pixels.
  - `composited_prose_on_score` (`2,590` total rows): exact Pillow glyph bounding boxes rendered strictly into verified-quiet margin/header/footer slots (zero collision with staff/note ink).
  - `rotated_90deg` / `rotated_270deg` (`900` total rows): exact affine 90°/270° coordinate and `orientation_deg` transformations.
  - `neg_control_empty` (`400` total rows): strictly restricted to `_SAFE_NEG_SUBTYPES` (`blank_staves_printed`, `blank_staves_hand_ruled`, `notebook_grid`, `unreadable_glare_blur`) so real prose pages are never falsely penalized as background.
- **Split Hygiene & File Integrity:**
  - Strict piece-level disjointness: `2,933` train `prose_piece_key`s vs. `312` val `prose_piece_key`s → **`0` overlap**.
  - Zero missing images across all `4,877` rows (`4,438` train + `439` val).
  - Zero overlap with `OMR-NorthStar v0.3`, `Vault-60`, `suite31`, or `gate20`.
- **Unit Test & Export Verification:**
  - `tmp-train/mvd/test_build_prose_layout_gt_manifest.py`, `tmp-train/mvd/test_prose_layout_head.py`, and `tmp-train/mvd/test_prose_onnx_export.py` verified green.
- **Downstream Model Signal (`Task 4` Initial Run):**
  - `pn->comp = 0 / 174 (0.00%)` confirms clean separation of `is_boilerplate=True` `page_number` boxes from `composer` boxes.
  - `orient = 97.0%–98.1%` confirms clean `{0, 90, 270}` orientation supervision.
  - `class-agn Recall@0.5 = 0.7126` in the initial frozen-backbone 2,500-step run indicates the need for joint/unfrozen backbone refresh (`UniOMR-144M`) rather than GT noise.
