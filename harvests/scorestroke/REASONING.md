# Reasoning — `scorestroke`

## Why Promote ScoreStroke Now
1. **100% Commercial-Clean Real 21c Handwriting (`MIT`):** Real contemporary handwritten OMR datasets with permissive commercial licenses are extremely scarce (most archival RISM manuscripts are 18c–19c, while CVC-MUSCIMA is CC-BY-NC-SA quarantined). ScoreStroke provides `239` genuine 21c hand-drawn scores under an explicit `MIT` / unrestricted commercial license.
2. **Closes `20c_21c` Real-HW Era Floor & Alto-Clef Hand-Drawn Coverage:** All `239` rows are `era="20c_21c"` and evenly cover `treble` (`clef-G-2`), `bass` (`clef-F-4`), and `alto` (`clef-C-3`) clefs, chords, slurs, ties, rests, and ledger lines.
3. **Zero Eval Leakage:** Confirmed `0` overlap against `OMR-NorthStar v0.3` (`manifest.json`, `v03_eval_blocklist.json`), `Vault-60`, and `suite31_hw`.
4. **Engineering Safeguards Applied During Promotion:**
   - **Fixed `music21` ABC Clef Bug:** `music21`'s ABC parser ignores `clef=alto` and auto-selects clefs via `bestClef()`; we explicitly replaced the parsed clef with the exact clef declared in `K:... clef=<treble|bass|alto>` so `bekern-full` matches the drawn clef 100%.
   - **Eliminated Spurious `<pickup>` & Final Barlines:** Normalized 1-based measure numbers (`paddingLeft=0.0`) and stripped un-drawn synthetic final double barlines.
   - **RGBA Compositing & Clean Stems:** Composited all `200` RGBA PNGs onto white RGB (`0` alpha violations) and used deterministic `scorestroke_s0001`..`scorestroke_s0239` stems (`0` false `_PRE_DEGRADED_RE` matches).
   - **60/40 Photo/Clean Parity (`p_eff = 0.6025`):** Applied `photo-degrade.exe` to `144/239` strips (`*_photo.jpg`) and kept `95/239` clean so the dataset passes `VARIANCE.md v5` `p_eff ∈ [0.55, 0.68]` standalone and when merged, with `0` duplicate works.
