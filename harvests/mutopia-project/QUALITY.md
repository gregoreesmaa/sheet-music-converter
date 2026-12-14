# Quality — `mutopia-project`

- **Quality Enum:** `GOLD_AUTO_ALIGNED`

## Verification & Quality Gates
- **Authentic Pre-Engraved PDF Provenance:** Every retained page comes from an upstream Mutopia PDF whose `/Creator` metadata was verified as GNU LilyPond (explicitly rejecting `19` legacy `dvips` / non-LilyPond PDFs).
- **Automated Page-to-Measure Alignment (`harvest_mutopia_wave1.py`):**
  - Converts `.ly` source to MusicXML via `python-ly` (`867` pages) with `ly-to-musicxml 0.1.1` fallback (`228` pages), then extracts per-page bar numbers from the native PDF text layer to slice exact page-level `bekern --full` targets via `mscz-rs`.
  - Strict alignment hygiene gates rejected `34` skewed-span pages, `22` page-1 collapsed-bar pages, and all `missing_bar_numbers_on_page` / `xml_tail_mismatch` candidates (`42.36%` strict piece pass rate).
- **Visual & Optical Variance (`VARIANCE.md v5`):**
  - Contact-sheet QA verified in `D:\tmp\mutopia_wave1\qa_contact_sheet.png`.
  - Spans 3 DPI buckets (`dpi_150_185`: `375`, `dpi_190_240`: `419`, `dpi_250_300`: `301`) with `64.11%` photo (`doc-photo-degrade`) / `35.89%` clean parity.
  - Passes `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`) with `0` eval-blocklist overlaps (`29` excluded up front).
- **Known Limitations:** `.ly`→MusicXML conversion (`python-ly` / `ly-to-musicxml`) loses some advanced LilyPond Scheme/ornament constructs on complex scores, causing `~400+` candidate pieces to fail alignment; accepted pages pass strict bar-span and `bekern --full` grammar checks.
