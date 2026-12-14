# Goal — 21st-Century & Contemporary Handwritten Sheet Music Wave

## Purpose
Source up to **`2,000`** commercial-clean, real contemporary (`21c` and late-`20c`, `1950–2026`) handwritten sheet music pages (ballpoint pen, gel pen, fineliner, pencil on modern printed staff paper, tablet/stylus, modern lead sheets & rehearsal sketches) into `D:\tmp\hw-corpus-20c21c\contemporary_21c\` to close the **`VARIANCE.md v5`** real-HW `20c_21c >= 35%` era floor and reduce reliance on purely synthetic modern-pen renders.

## Target Platforms & Academic Audit Scope
1. **Wikimedia Commons** — CirrusSearch + `imageinfo` `extmetadata` per-file license verification (`CC0`, `CC-BY-4.0`, `PDM 1.0`).
2. **Openverse** — open-licensed contemporary handwritten score image search (strictly filtering out `CC-BY-2.0` where non-whitelisted, `CC-BY-SA`, `NC`, `ND`).
3. **Internet Archive** — modern/contemporary California Revealed (`Autry`, `CSUF`), `uclamusiclibrary_20c`, and `ia_20c21c_hw_scores` handwritten collections with explicit commercial-safe licenses (`CC0`, `CC-BY-4.0`, `PDM 1.0`).
4. **Academic Repository Audit (Zenodo, Figshare, HuggingFace, GitHub)** — systematically audit existing public OMR handwritten datasets to identify any commercial-safe (`CC0`, `CC-BY-4.0`, `MIT`, `BSD`, `Apache-2.0`) 21st-century HW corpora while hard-blocking all `CC-BY-NC` / `CC-BY-SA` / Gallica datasets.

## Hard Guardrails
- **Strict Commercial Whitelist:** `CC0`, `CC-BY-4.0`, `MIT`, `BSD`, `Apache-2.0`, `PDM 1.0` ONLY.
- **Hard-Blocked:** `CVC-MUSCIMA`, `MUSCIMA++`, `PRAIG/JAZZMUS`, `MusiCorpus`, `debussy-omr-dataset`, `gallica`/`bnf.fr`, `CC-BY-NC`, `CC-BY-ND`, `CC-BY-SA`.
- **Visual & Eval Gates:** CPU staffline + barline + ink sanity gate, printed-score purge (`uclamusic_99_printed`), and zero eval overlap (`suite31_hw`, `OMR-NorthStar`, `gate20`).
