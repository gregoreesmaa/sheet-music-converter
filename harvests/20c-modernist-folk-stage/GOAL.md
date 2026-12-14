# Goal — 20th-Century Modernist, Folk/Choral/Jazz & Stage/Salon/Pedagogy Real-HW Waves

## Purpose
Close the `[P0]` **`VARIANCE.md v5`** real-handwritten era-balance gap (`20c_21c >= 35%`, combined `19c–21c >= 55%`, `<=18c <= 45%`) by harvesting commercial-clean, real 20th-century (`1900–1950`) handwritten music manuscripts across underrepresented musical idioms, instruments, and functional layouts.

## Sub-Waves Covered (Flat Consolidation)
1. **`early20c_modernist`** (`tmp-train/mvd/harvest_20c_modernist.py`, target `2,500` pages) — 1900–1950 orchestral, chamber, string quartet, piano, vocal/lieder, and pencil/fountain-pen composer sketches.
2. **`folk_choral_jazz`** (`tmp-train/mvd/harvest_20c_folk_choral_jazz.py`) — 20c–21c folk/ethnomusicology, choral/hymn, brass/wind band marches, jazz/ragtime lead sheets, and amateur manuscripts.
3. **`stage_salon_pedagogy`** (`tmp-train/mvd/harvest_20c_stage_salon_pedagogy.py`, target `2,000` pages) — 1900–1950 operetta/theater stage scores, salon dance/vocal manuscripts, conservatory pedagogy/etudes, and rehearsal/conductor sketches.
4. **Companion Gap-T9 Boost (`archive_20c21c_boost`)** (`tmp-train/mvd/harvest_real_hw_20c21c_boost.py`, target `2,800` pages) — deduplicated 20c–21c archival boost with `<= 10%` per-composer concentration cap and `<= 16` pages/work cap.
5. **Companion Modern Archive (`archive_modern_20c21c`)** — earlier multi-archive 20c harvest (`Polona2`, `Internet Archive`, `RISM BSB/SLUB`, `Wikimedia Commons`) feeding `unified_real_hw_new_11k.jsonl`.

## Target Specifications & Guardrails
- **Strict Commercial Allowlist:** `PDM 1.0`, `CC0`, `CC-BY-4.0` ONLY; composer death year `<= 1950` for all PD items (EU `life+70` + US PD safe). Zero Gallica/BnF, zero `CC-BY-NC`/`ND`/`SA`.
- **Visual & Content Gate:** Inline CPU staffline + barline + ink sanity check (`n_staves >= 2`, `n_bars >= 2`), compact RGB JPEG (`max_dim=1600`, `q=85`).
- **Zero Eval Contamination:** Hard SHA-256 + dHash (`Hamming <= 5`) + slug exclusion against `suite31_hw`, `OMR-NorthStar v0.2/v0.3`, `gate20`, and `hw-mozart-k458`, plus dedup against `D:\tmp\hw-corpus-50k\`.
- **Downstream Goal:** Promote verified unique pages into single-page PAE GOLD matches (`hw-gold-harvest`) or Dual-Teacher / Noisy-Student `bekern-full` pseudo-labels for `UniOMR` SFT.
