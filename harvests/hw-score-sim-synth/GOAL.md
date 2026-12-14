# Goal — `hw-score-sim-synth`

## Objective
Generate a large-scale, procedurally synthesized **handwritten music manuscript corpus** (`domain="hw_sim"` / `"synth_hw"`) with **100% exact full-page `bekern --full` ground truth** (L0+L1+L2+L3) using the companion `hw-score-sim` engine (`C:\Users\grego\projects\hw-score-sim`) paired with `doc-photo-degrade` (`C:\Users\grego\projects\doc-photo-degrade`) and `mscz-rs` (`C:\Users\grego\projects\mscz-rs`), bridging the scarcity of labeled real handwritten manuscripts across all 18c–21c eras, scripts, instruments, and capture conditions.

## Target Characteristics (`VARIANCE.md v5`)
- **Era Balance (`[P0]` Gate):** `20c_21c ∈ [50.0%, 65.0%]` of `hw_sim` (currently `64.20%` in `v5` — at builder cap), balancing all 6 modern presets (`modern_pencil_hb`, `modern_ballpoint_blue`, `modern_ballpoint_black`, `modern_fineliner_jazz`, `modern_rehearsal_annotated`, `modern_tablet_stylus`) against 18c–19c historical ink/parchment/sepia scripts (`dense_choir_orch`, `dense_piano_2staff`, `cont_clef_sq`, `cont_clef_chamber_vocal`).
- **Capture & Optical Parity:** `65/35` phone-photo (`*_photo.jpg`, `do_archival=0` on aged pages) vs. clean scan parity, 4 DPI/width buckets (`<1200`, `1200–1549`, `1550–1999`, `>=2000`), and anti-variance-collapse gates (`variance_ratio ∈ [0.85, 1.25]`, `within_page_std_ratio >= 0.85`).
- **Compute Rule:** 100% generated on **free Kaggle CPU** (`5-way` parallel CPU shards, `0` GPU burn, `$0 / 0 CU`) and local CPU.
- **Next Target (`EXP-D31`):** `~6,000–7,500` dense `T6` (`8–24` staves) landscape jazz/big-band, 2-voice `clef-p-2` percussion, dual Standard+TAB (`>= 95%` `fret-*` + `hopo`/`bend`), `nh-slash` (`0` pitch leak), and `11-class ProseLayoutHead` GT rows (routed `>= 50%` to `printed` or balanced `hw_sim` to stay strictly under the `65.0%` `hw_sim 20c_21c` cap).
