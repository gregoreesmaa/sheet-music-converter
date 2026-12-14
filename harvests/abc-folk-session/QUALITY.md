# Quality — `abc-folk-session`

- **Quality Enum:** `SYNTHETIC_EXACT` *(exact symbolic MusicXML / ABC notation producing exact `bekern-full` ground truth once rendered via MuseScore/Verovio/LilyPond/`hw-score-sim`; `0` rendered rows active in `uni_fullpage_v3_140m_v5.jsonl` yet)*

## Quality Notes
- **Commercial-Clean `zenodo_thesession` (`39,290` `.xml` works):** Pre-converted to clean MusicXML (`Clean-MusicXML-CRE-TheSession`), avoiding raw ABC parser quirks. Dominated by `T1_solo` (`39,191 / 39,290 = 99.7%`) `19c` traditional Irish/Celtic dance tunes (jigs, reels, hornpipes, slip jigs) rich in compound meters (`6/8`, `9/8`, `12/8`), pickup bars (`<pickup>`), repeat/volta brackets, and grace ornaments — directly targeting `VARIANCE.md v5` §1.5 folk/traditional structural strata. Because of its `99.7%` `T1_solo` skew, `audit_and_balance_digital_variance.py` caps its render-balanced quota at `2,752` works (`5.65%` of `48,693`).
- **Commercial-Clean `zenodo_hymnody` (`688` `.abc` works):** Clean SATB hymnody `.abc` corpus useful for `T4_quartet_satb` / chorale voice-leading diversity (`688 / 688` kept in `render_balanced_manifest.jsonl`).
- **Engineering Lessons Banked from Quarantined ABC Validation (`norbeck`, `2026-11-19`):**
  - `music21` infinite-loops on additive ABC meters (e.g., `M:2+2+2+2+3+2+2/16`) unless normalized prior to parse; always run ABC-to-MusicXML conversion with additive-meter normalization, per-work watchdogs, and resume-skip (`build_norbeck2.py`).
  - Bagpipe grace-note shorthand (`{W}`, `{j}`) fails loudly in `music21` (`343 / 3,473` tunes in validation).
