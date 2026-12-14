# Quality — `printed-tails-perc-tab-jazz`

- **Quality Enum:** `SYNTHETIC_EXACT`

## Verification & Hygiene Gates
- **Exact Born-Digital Ground Truth:** Every row in `jazz_slash_600`, `perc_tab_rare_500`, `bigband_jazz`, `pvg_tab`, `cutaway_parts_perc`, and `iter24_printed_tails` is rendered deterministically from canonical MusicXML via `MuseScore 4` (`score-render` / `--musescore-dpi 300`), `Verovio`, or `OSMD`, with per-system ground truth compiled directly from the same MusicXML via `assembly-serialize.exe` into strict `bekern-full` (`<schema:full>`, `layer_mask=15`).
- **Strict `VARIANCE.md` Audits:**
  - `iter25_v4_waves` (`bigband_jazz` + `pvg_tab` + `cutaway_parts_perc` + `font10x`) passed `audit_hw_variance.py --strict` (`audit_strict_combined.json`: `0` P0 blockers, `3 -> 0` zero-cell blind spots).
  - Certified `v5` rows (`2,057` core + `3,610` companion) pass `validate_bekern_full_gt_rows` (`0` OOV, `100%` Rust round-trip compile) and `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`, `0` eval leakage against `OMR-NorthStar v0.3` / `suite31_hw` / `Vault-60`).
- **Capture Parity:** `1,388` photo / `669` clean (`67.5%` photo) across the `2,057` core rows via `doc-photo-degrade` (`photo-degrade.exe --profile-mix variance_v4`, `*_photo.jpg` suffix rule, `0` double-degradation).
- **Known Residual `v5 (10D)` Deficits Targeted by `EXP-D23`:**
  - `v5_nh_slash_pitched_leak`: `80` legacy rows flagged in `iter26` deficit scan (targeted for `0` pitched leak in `EXP-D23` canonical unpitched `nh-slash` emission).
  - `t6_landscape_jazz_font_share`: `13.86%` baseline → target `>= 35.0%`; `tacet_squiggle`: `0p` → target `>= 30p / 5w`; `spiral_left_share`: `0.44%` → target `>= 15%`.
