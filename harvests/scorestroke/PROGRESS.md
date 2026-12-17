# Progress — `scorestroke`

- **2026-12-17 (Discovery & Audit):** Located on-disk Hugging Face snapshot at `D:\tmp\music_ocr_vectors\repo\` (`28` folders, `239` PNG + SVG + ABC + LilyPond rows). Ran `D:\tmp\music_ocr_vectors\audit_vectors.py` and visually inspected `D:\tmp\music_ocr_vectors\contact_sheet_10.png` (10 diverse samples across `treble`, `bass`, and `alto` clefs) confirming clean hand-drawn notation matching ABC/LilyPond ground truth.
- **2026-12-17 (Clef & Hygiene Fixes):**
  - Caught and fixed `music21` ABC parser `bestClef()` bug that silently replaced `K:... clef=alto` with treble/bass; explicitly injected `TrebleClef`/`BassClef`/`AltoClef` from `K:... clef=<name>` before MusicXML export.
  - Normalized 1-based measure numbering (`m.number = idx + 1`, `paddingLeft = 0.0`) to eliminate spurious `<pickup>` tokens and removed synthetic final double barlines not present in the hand drawings.
  - Composited all `200` RGBA PNGs onto solid white `(255, 255, 255)` RGB (`0` uncomposited alpha).
  - Renamed stems to `scorestroke_s0001`..`scorestroke_s0239` (eliminating `11` false `_d\d+` matches against `_PRE_DEGRADED_RE`).
  - Applied CPU `photo-degrade.exe` (`--seed 20261217`) to `144/239` (`60.25%`) rows (`*_photo.jpg`) and kept `95/239` (`39.75%`) clean.
- **2026-12-17 (Conversion & Strict CI Gate):** Converted `239 / 239` rows via `music21` → MusicXML → `assembly-serialize.exe bekern --full` → `bekern_canon.canonicalize_bekern()` → `assembly-serialize.exe bekern-decode` (`239/239` `rust_compile_ok=true`). Passed `tmp-train/mvd/audit_hw_variance.py --strict --require-v3-schema --require-bekern-full` with **EXIT 0 (`PASS`, 0 P0 blockers)**.
- **Next Action:** Merge `D:\tmp\iter36_scorestroke_ossq_hw.jsonl` into `iter36` training manifest.
