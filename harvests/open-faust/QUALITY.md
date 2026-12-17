# Quality — `open-faust`

**Quality Enum:** `UNLABELED_MUSIC_ONLY`

## Verification & QA Notes
- **100% Music-Page Purity:** Every downloaded page was gated by `n_measure_zones >= 1` directly from the scholarly Edirom/MEI `<facsimile><zone type="measure">` annotations, automatically excluding blank covers, bindings, and pure-text libretto folios (especially in `source_at1.xml`).
- **Resolution & Color:** All `600` images verified as 3-channel `RGB` JPEGs (`2000px` wide via Digilib IIIF, grayscale `std >= 12.0`, `0` corrupt/blank/grayscale images).
- **Measure Bounding Boxes:** Exact pixel coordinates (`ulx`, `uly`, `lrx`, `lry` relative to `orig_width × orig_height`) for all `22,686` measures are preserved in `D:\tmp\open-faust\zones_index.jsonl`.
- **Eval-Overlap Verification:** Checked all `600` images against `OMR-NorthStar v0.3` (`261` pages) and `Vault-60` (`60` pages) via exact `sha256`, 64-bit `dHash` (Hamming `<= 6`), `work_id`, and `url`. **`0` overlaps detected.**
- **`audit_hw_variance.py` Status:** Pending full training-manifest merge after consensus pseudo-labeling / GOLD alignment.
