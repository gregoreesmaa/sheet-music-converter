# Quality — `scorestroke`

- **Quality Enum:** `GOLD_VERIFIED`

## Eyeball QA & Conversion Verification
- Visually inspected `D:\tmp\music_ocr_vectors\contact_sheet_10.png` (`10` samples spanning `treble`, `bass`, and `alto` clefs, `2/4`, `3/4`, `4/4`, `6/8`, keys `C/G/D/F/Bb`, chords, slurs, ties, rests, and ledger lines). Hand-drawn strokes match ABC/LilyPond ground truth accurately.
- **Clef Fidelity Check:** Verified `music21` ABC parser `bestClef()` bug was fixed — `K:... clef=alto` now emits `clef-C-3`, `clef=bass` emits `clef-F-4`, `clef=treble` emits `clef-G-2` (`100%` match to drawn clef).
- **Pixel & Naming Hygiene:** All `200` raw RGBA PNGs composited onto white `(255, 255, 255)` RGB; `0` uncomposited alpha; `0` `_PRE_DEGRADED_RE` false matches; `0` double-degraded rows; `144` `*_photo.jpg` via `photo-degrade.exe` + `95` clean RGB PNGs.
- **Compile & Grammar Gate:** `239 / 239` pass `bekern_canon.canonicalize_bekern()` and Rust `assembly-serialize.exe bekern-decode` (`rust_compile_ok=true`).
- **CI Auditor (`audit_hw_variance.py --strict --require-v3-schema --require-bekern-full`):** **PASS (EXIT 0, 0 P0 blockers)**.
- **Eval-Overlap Verification:** `0` matches across `OMR-NorthStar v0.3` (`manifest.json`, `v03_eval_blocklist.json`), `Vault-60`, and `suite31_hw`.
