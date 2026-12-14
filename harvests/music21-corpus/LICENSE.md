# License — `music21-corpus`

- **Commercial Training Allowed:** **YES (`BSD-3-Clause` — Attribution Required)**
- **Upstream License:** **`BSD-3-Clause`** (`https://opensource.org/license/bsd-3-clause`) covering the `cuthbertLab/music21` symbolic corpus (`2,865 / 2,865` curated works verified `commercial_use_allowed: true` in `D:\tmp\mega_corpus_200gb\digital_sources\ATTRIBUTION.md`).
- **Required Attribution Notice:**
  > `Michael Scott Cuthbert & Christopher Ariza, music21 corpus (BSD-3-Clause)`
- **Compliance & Guardrails:**
  - Filtered against Global EvalBlocklist (`suite31_hw`, `gate20`, `NorthStar v0.2/v0.3`, `mozart-k458`) and commercial/franchise denylist (`scripts/harvest_mega_digital_sources.py`).
  - Note: `scripts/harvest_imslp_mss_full.py` (L170) excludes `music21_corpus` from IMSLP real-HW matching by design (keeping `music21_corpus` strictly in the symbolic/synthetic digital lane).
  - Must propagate `BSD-3-Clause` attribution to `THIRD_PARTY_NOTICES.md` and `cc_by_attributions.md` whenever rendered rows enter an active training manifest.
