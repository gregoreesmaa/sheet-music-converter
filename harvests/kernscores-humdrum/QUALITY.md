# Quality — `kernscores-humdrum`

- **Quality Enum:** `SYNTHETIC_EXACT` *(symbolic Humdrum `**kern` encodings produce exact MusicXML → `bekern-full` ground truth when rendered via MuseScore/Verovio/LilyPond/`hw-score-sim`; `0` KernScores or `zenodo_haydn_op20` pages have been rendered into `uni_fullpage_v3_140m_v5.jsonl` yet)*

## Quality Notes
- **Symbolic Fidelity:** Humdrum `**kern` files encode exact pitch, duration, voice/spine structure, clefs, key/time signatures, dynamics, and lyrics. Deterministic `.krn` → MusicXML conversion via `music21.converter.parseData(..., format="humdrum")` is already battle-tested on `>9,400` NIFC `.krn` scores.
- **Era & Stratum Utility:** Most KernScores and `zenodo_haydn_op20` repertoire is `<=18c` / `19c` classical chamber, keyboard, and choral (`Haydn`, `Mozart`, `Beethoven`, `Bach`, `Chopin`, `Josquin`), so any future ingestion must respect `VARIANCE.md v5` era caps (`<=18c` cap, `19c–21c` balance) and Global EvalBlocklist filtering (e.g., `mozart-k458`, `NorthStar v0.3`).
- **Active Training Share:** `0` rows from direct KernScores or `zenodo_haydn_op20` in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`.
