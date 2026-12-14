# Quality — 21st-Century & Contemporary Handwritten Sheet Music Wave

- **Quality Enum:** `UNLABELED_MUSIC_ONLY` (`249` verified unique pages on disk; `0` ground-truth or pseudo-label `bekern` tokens).

## Visual & Content Sanity Metrics (`contemporary_21c/summary.json`)
- **Staff & Bar Density:** `mean_staves = 10.1`, `mean_bars = 162.09` across the `273` surviving pages (high-density full-page handwritten scores).
- **Medium Hints (`273` raw):** `20c_pencil_or_ink_on_staff_paper`: `225`, `pen_or_ink_on_staff_paper`: `32`, `contemporary_pen_or_pencil`: `16`.
- **Strict Visual & QA Filtering Applied:**
  - Pre-save rejections: `275` `sanity:too_few_staves`, `268` `sanity:too_few_lines`, `27` `sanity:no_stafflines`, `3` `sanity:too_small`, plus `87+` non-music title exclusions (`programmaboekje`, `cover`, `missal`, `songs list`, etc.).
  - Post-harvest QA purge: `595` printed pages purged from `uclamusic_99_printed`, `16` blank/few-bar interior pages purged, `1` 19c title page purged.
- **Zero Eval Contamination:** `audit_20c21c_corpus.py` verified **`0` eval overlaps** against `suite31_hw`, `OMR-NorthStar v0.2/v0.3`, and `gate20` (all `11` eval overlaps in `hw-corpus-20c21c` occurred in the three 20c subdirs, `0` in `contemporary_21c`).

## Known Caveats
- **Era Drift (94% Pre-1951):** Despite the `contemporary_21c` label, `231 / 273` (`84.6%`) of surviving pages are `1900–1950` archival manuscripts (`uclamusiclibrary_20c` + `californiarevealed_csuf`) and `26` (`9.5%`) are undated; only `16` pages (`5.9%`) are `1951–2014` (`1` page `2014`, `15` pages `1951–1999`). Downstream manifests should tag them accurately under `era="20c_21c"` without assuming modern ballpoint/stylus visual distribution.
- **Unlabeled:** Requires Dual-Teacher consensus pseudo-labeling (`PSEUDO_DUAL_TEACHER`) before entering `UniOMR` training.
