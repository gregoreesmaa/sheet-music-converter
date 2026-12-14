# Quality — `musescore-cc0-renders`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Quality Gates
- **Zero-Noise Symbolic Ground Truth:** Rendered deterministically via headless `MuseScore 4.4 / 4.7.7` (`-j` batch mode, `--musescore-dpi 300`, `clear_stem_outputs` hygiene, zero stub fallbacks) and paired with exact `mscz-rs` `bekern --full` targets (`0` OCR/teacher noise).
- **`Font10x` Optical & Typography Diversity (`d7b0362`):** Covers `60` SMuFL music fonts × `102+` OFL/permissive text fonts, including zero-tofu SIL-OFL-1.1 multilingual scripts (`nonlatin_unicode` + `v2`: `661` rows covering Cyrillic, Greek, CJK, Hebrew, Arabic) and European metric page sizes (`a4`, `a4_land`, `a5`, `b4`, `folio`).
- **Strict Hygiene & Audit Compliance (`VARIANCE.md v5`):**
  - Passes `train_uni_v2.validate_bekern_full_gt_rows` (`0` OOV against 746-vocab `bekern_full.py`, `0` replacement chars, `100%` Rust `assembly-serialize` compile pass).
  - Passes `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`), including `0` eval-blocklist hits (`suite31_hw`, `OMR-NorthStar v0.2/v0.3`, `gate20`, `mozart-k458`), `0` purged EU-copyrighted OpenScore Lieder IDs (`lc6245973`, `lc6198815`, `lc6990723`), and `doc-photo-degrade` (`61.2%` photo / `38.8%` clean).
- **Engraver-Bias Mitigation:** Capped inside the `v5` printed mix alongside `Verovio 6.4.1` (`6,446+` rows), `OSMD 1.8.x` (`898` rows), `GNU LilyPond 2.24.4` (`2,045` rows), and real archival plates so the model generalizes across unseen commercial engravers (`Sibelius`, `Finale`, `Dorico`, `Capella`).
