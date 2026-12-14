# Goal — `prose-layout-gt-corpus`

## Objective
Build a deterministic, pixel-exact **11-class + `orientation_deg ∈ {0, 90, 270}` prose-region localization corpus** to train and validate the detached **`ProseLayoutHead`** (`98,962` params on `p3.detach()`) of `UniOMR-144M` (`Task 4` / `Phase 2.1`, Final v14 spec). The head emits normalized `ocr_regions[]` bounding boxes, semantic class labels, and orientation angles for downstream customer OCR engines while preserving the repo's strict OCR scope boundary (flagging/localizing prose without running external prose OCR).

## Target Characteristics (`VARIANCE.md v5` & Final v14 Spec)
- **11 Canonical `PROSE_CLASSES`:** `title`, `subtitle`, `composer`, `lyricist_arranger`, `part_label`, `section_header`, `tempo_prose`, `verbal_directive_comment`, `copyright_footer`, `lyric_block`, `page_number` (`is_boilerplate=True` on `page_number`).
- **Orientation Coverage (`ORIENTATION_CLASSES`):** `orientation_deg ∈ {0, 90, 270}` across both vertical margin labels (`part_label` at `90°`/`270°`) and full-page `90° CW` / `270° CW` rotated pages with exact transformed boxes.
- **Four Complementary Strata:**
  1. `real_musicxml_verified` — engraved MusicXML `<credit>` coordinates snapped to actual ink pixels.
  2. `composited_prose_on_score` — pixel-exact multilingual/musical prose composited into verified-quiet margin/header/footer slots across `printed`, `photo`, `hw_sim`, `synth_hw`, and `pre_engraved` pages.
  3. `rotated_90deg` & `rotated_270deg` — full-page rotated score pages with exact box & orientation transforms.
  4. `neg_control_empty` — pure non-prose negative controls (`blank_staves_printed`, `blank_staves_hand_ruled`, `notebook_grid`, `unreadable_glare_blur`) with `prose_gt_boxes: []` (explicitly excluding `prose_text` / `chord_lyric_sheet` confounders).
- **Strict Disjointness & Release Gates:** Zero piece-level overlap (`prose_piece_key`) between train and val, zero overlap with `OMR-NorthStar v0.3` / `Vault-60` / `suite31` / `gate20`, `pn->comp` confusion `0%`, `orient >= 97%`, and target `class-agn Recall@0.5 >= 0.96`.
- **Compute Rule:** 100% deterministic CPU-only dataset build (`0` GPU / `0` Colab CU burn).
