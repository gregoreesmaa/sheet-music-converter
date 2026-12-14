# Goal — `omr-northstar-eval-pack`

> **STRICTLY EVAL-ONLY — ZERO TRAINING ROWS — ZERO-LEAKAGE QUARANTINED (`eval_only: true`, canary `omr-northstar:local-eval-pack-v0.3-merged-staging:2026-12-03:DO-NOT-TRAIN`). NEVER harvest, sample, pseudo-label, or train on any page, work, or sibling part from `OMR-NorthStar` or `NorthStar-Vault-60`.**

## Objective
Maintain the frozen, commercial-clean **`OMR-NorthStar v0.3` (`261` pages, `101` unique works, `24` negative controls)** evaluation pack as the **sole canonical benchmark** for `sheet-music-converter` (replacing `suite31_hw`, which was formally deprecated on `2026-12-13`), measuring apples-to-apples headline quality (`NS`), geometric mean (`M_geom`), catastrophic failure rate (`CFR_max`), domain deltas (`delta_photo`, `delta_engraver`), expressive/structural axes (`S_note`, `S_struct`, `S_expr`, `S_play`), and `24/24` negative-control safety (`NMHR == 0.0%`).

## Benchmark Coverage (`v0.3` `dev-v1`, `track="core_permissive"`)
- **Four Primary Domains (`261` pages):**
  - `CDR` (Clean Digital Renders): **`109`** pages (`95` music + `14` negative controls) across `MuseScore 4`, `Verovio`, `LilyPond 2.24.4`, and `OSMD`
  - `RWP` (Real-World Phone Photos): **`89`** pages (`79` music + `10` negative controls)
  - `ALS` (Archival / Library Scans): **`43`** music pages
  - `HWM` (Historical Handwritten Manuscripts): **`20`** music pages (`10` clean scan + `10` phone photo, double-blind human adjudicated)
- **Hard Isolation Contract:** Every training manifest (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl` and all future harvests) MUST contain **`0`** rows matching any `OMR-NorthStar v0.2/v0.3` work, sibling part (incl. `065-1-BH-004-violoncello`), or `NorthStar-Vault-60` item, enforced as a `[P0]` `eval_leakage` CI blocker (`exit 2`) in `tmp-train/mvd/audit_hw_variance.py`.
