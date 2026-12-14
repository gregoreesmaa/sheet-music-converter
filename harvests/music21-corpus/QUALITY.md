# Quality — `music21-corpus`

- **Quality Enum:** `SYNTHETIC_EXACT` *(exact symbolic `.abc` / `.krn` / `.mxl` / `.xml` ground truth once converted and rendered via MuseScore/Verovio/LilyPond/`hw-score-sim`; `0` rendered pages active in `uni_fullpage_v3_140m_v5.jsonl` yet)*

## Quality Notes
- **Symbolic Fidelity:** High-accuracy scholarly encodings curated by MIT's `music21` project across 4 formats (`.abc` `1,133`, `.krn` `1,100`, `.mxl` `516`, `.xml` `116`).
- **Stratum & Era Profile:**
  - Strong `T1_solo` folk/dance coverage (`1,046` `ryansMammoth`, `39` `oneills1850`, `31` `essenFolksong`, `6` `airdsAirs` — mostly `19c`) useful for ornaments, grace notes, compound meters, and repeat/volta structures.
  - Strong `T4_quartet_satb` (`877`) and `T5_vocal_ensemble` (`745`) polyphony (`1,097` `palestrina`, `412` `bach`, `103` `trecento`, `49` `monteverdi`).
  - Heavy `<=18c` skew (`1,580 / 2,865 = 55.1%`), which is why `audit_and_balance_digital_variance.py` down-sampled the render queue to `945` works to protect `VARIANCE.md v5` era caps.
- **Known Conversion Watch Item:** `.abc` tunes with additive meters (e.g., `M:2+2+2+2+3+2+2/16`) or non-standard bagpipe grace syntax can stall or error in `music21` if unconverted without meter normalization and per-work timeouts (`progress.md` L2542–L2546).
