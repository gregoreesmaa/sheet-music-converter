# Goal — `scorestroke`

## Objective
Promote **ScoreStroke** (`Dddixyy/music-ocr-vectors` on Hugging Face, MIT license) — `239` real 21c contemporary hand-drawn single-system musical scores with exact ABC + LilyPond + SVG ground truth — into `VARIANCE.md v5` `real_hw_gold` training rows (`bekern-full`, `layer_mask=15`, `rust_compile_ok=true`).

## Target Characteristics (`VARIANCE.md v5`)
- **Era Gap Closed:** `100%` `20c_21c` (`contemporary_1960_2026`) real handwritten notation — directly boosting the scarce `20c_21c >= 35%` real-HW era floor without touching historical `<=18c` caps.
- **Clef & Layout Diversity:** Single-staff (`T1_solo`, `landscape`) hand-drawn scores spanning all three core clefs (`treble` `clef-G-2`, `bass` `clef-F-4`, `alto` `clef-C-3`), five key signatures (`C`, `G`, `D`, `F`, `Bb`), four meters (`2/4`, `3/4`, `4/4`, `6/8`), chords, slurs, ties, rests, dotted rhythms, and ledger lines across `28` writer/session folders.
- **Capture Parity:** `60.25%` (`144/239`) offline phone-photo degraded (`photo-degrade.exe`, `*_photo.jpg`, `capture="photo"`) + `39.75%` (`95/239`) clean RGB-composited (`capture="clean"`), achieving standalone `p_eff = 0.6025 ∈ [0.55, 0.68]` with `0` duplicate works.
- **Target Quality Tier:** `GOLD_VERIFIED`.
