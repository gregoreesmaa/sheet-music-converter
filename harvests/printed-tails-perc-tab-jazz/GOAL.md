# Goal — `printed-tails-perc-tab-jazz`

## Objective
Generate, audit, and maintain commercial-clean **printed long-tail notation waves** (`domain="printed"`, `bekern-full`) targeting the hardest `VARIANCE.md v5` 10D hypercube blind spots: **Percussion & Drum Kits** (`clef-p-2`, `lines-1..4`, `nh-x`/`circle-x`, 2-voice drumsets), **Native Guitar/Bass TAB** (`clef-T-*`, `str-*`/`fret-*` `>= 95%` non-empty, `hopo`/`bend`, dual standard+TAB), **Jazz / Big Band / Slash Comping** (`12–24`st landscape, `MuseJazz`/`Petaluma`, `nh-slash` + `<harm>` with `0` pitched leaks, `mrep-1/2/4`, curved tuplets, `TACET` staves), **Cutaway & Dense Stand Parts** (`min_st < max_st`, `<multirest> >= 2`, `cue`, `<transpose>`), and **PVG / Non-Latin Unicode Tails**.

## Target Quotas (`VARIANCE.md v5`)
- **Percussion & Drum Kit:** Non-zero `[P0]` true `clef-p-2` / `lines-1..4` (never `clef-G-2` fallback); `[P1]` drum kit `>= 2.0%`, 1–4-line marching/snare `>= 1.0%`, `R`/`L` stickings `>= 0.3%`.
- **Native TAB & Guitar:** `[P0]` total true TAB `>= 2.0%`, dual standard+TAB `>= 1.5%`, `>= 95%` non-empty `fret-*` GT guard; `[P1]` `4.0–7.0%` total TAB, `hopo`/`bend >= 0.3%`.
- **Jazz / Big Band Patch (`v5.2`):** `[P0]` `harm_leaked_into_dir <= 0.1%`, `nh_slash_pitched_leak == 0`; `[P1]` `t6_landscape_jazz_font_share >= 35%`, `spiral_left >= 15%`, `tacet_squiggle >= 30p / 5w`, `nh-slash >= 15%` & `mrep-1/2/4 >= 15%` inside `8–24`st.
- **Cutaway & Stand Parts:** `[P0]` `cutaway > 0%`, ban degenerate `<multirest> 1`; `[P1]` `cutaway >= 3%` corpus-wide (`>= 8%` of `8–24`st), dense 1-staff stand parts `>= 1.5%`.
- **Capture & Hygiene:** `65/35` phone-photo parity (`*_photo.jpg` suffix rule, `--profile-mix variance_v4`), `100%` `bekern-full` round-trip compile, `0` eval leakage.
