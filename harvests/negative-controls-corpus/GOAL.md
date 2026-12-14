# Goal — `negative-controls-corpus`

## Objective
Generate a deterministic, commercial-clean **negative-control page corpus** (`domain="neg_control"`, `bekerns=[]`, `layer_mask=15`) covering blank staves, music-adjacent prose/program notes, and hard visual confounders (chord-over-lyric sheets, lined/grid notebooks, tables/charts, unreadable glare/blur) so `UniOMR` achieves **`0.0%` Non-Music Hallucination Rate (NMHR)** (`24 / 24` NC PASS on `OMR-NorthStar v0.3`) without relying on brittle visual shortcuts.

## Target Characteristics (`VARIANCE.md v5 §1.4` & `Matrix C`)
- **Corpus Mix Quota (`[P0]`):** **`2.0%–3.5%`** of active full-page SFT manifests (**`<= 4.0%` hard cap**), with exact empty target `bekerns=[]` and `layer_mask=15`.
- **Category Composition (`VARIANCE.md §1.4`):**
  - `<= 35%` **Blank Staves** (`1–16` staves, printed & hand-ruled aged/skewed paper, `0` pencil markup).
  - `<= 35%` **Prose / Text** (title pages, concert program notes, opus/movement lists, multilingual UTF-8 commentary/lyrics).
  - `>= 30%` **Hard Confounders** (lined/graph/dot-grid/ledger notebooks, guitar chord-diagram & chord-over-lyric sheets with no staves, tables/diagrams/charts, unreadable specular glare/motion blur).
- **Geometry, Capture & Anti-Shortcut Parity:**
  - `50/50` clean vs. phone-photo (`photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo`), JPEG `q < 70 <= 6%` & `q < 65 <= 3%`.
  - `25%–40%` landscape orientation across `>= 80%` of canonical `(H, W)` width buckets (`<1200`, `1200–1549`, `1550–1999`, `>=2000`).
  - Anti-shortcut parity (`[P1]`): `NMI(visual_bucket; neg_control) <= 0.15`; 5-fold linear probe AUC from `(W/H, mean_Lab, border_frac) <= 0.65`; paired with positive `<frame>` chord-box non-NC rate `>= 2.0%` so chord diagrams never act as an NC-only shortcut.
- **Compute Rule:** 100% CPU-only deterministic generation (`0` GPU / `0` Colab CU burn).
