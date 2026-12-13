# VARIANCE.md — Mandatory Training-Data Variance Standard (v5 — 10D Variance Hypercube Production Standard, 2026-12-06; Handoff Aligned 2026-12-13)

> **Single source of truth** for training-data variance across **all** pipelines in `sheet-music-converter`: live printed re-renders (`score-render`, Verovio, OSMD), external pre-engraved scores, synthetic handwriting (`hw-score-sim`), real handwritten manuscripts (GOLD, IIIF, Noisy-Student, `real_hw_stitched`), and `neg_control`.
>
> **v5 Invariant — 10D Variance Hypercube (`--v5-10d` + `--emit-deficits`):** Upgrades v4's 3 matrices / 8 triples into a **10-Dimensional Orthogonal Hypercube (`D1..D10`)** audited via a **2-Way Pairwise Covering Array (`t=2`, `C(10,2)=45` pairs, explicit Incompatibility Mask, `[P0]` `>= 15` pages & `>= 5` works per valid cell)** + **12 Critical `t=3` Risk Slices** + **Jazz/Big Band & 5 Non-Jazz Blind-Spot Families** (`audit_hw_variance.py --v5-10d --emit-deficits <path.json>`, `< 5s` on 44k rows). All v4 `--strict` gates remain 100% backwards-compatible.
>
> **Tiering:** **`[P0]`** Hard CI blocker (`audit_hw_variance.py --strict` Exit 2) · **`[P1]`** Active `iter20+` target quota (audited & logged) · **`[P2]`** Stretch / `iter21+` backlog (non-blocking). Upper-bound caps accompany floors so variance never erodes clean printed F1 (`0.98`), faint real-HW recall, or `24/24 NC PASS`.

**Quick Nav:** [10D Variance Hypercube (v5)](#10d-variance-hypercube-v5--45-pairs-12-t3-slices--blind-spot-families) · [Joint-Coverage Contract (v4)](#joint-coverage-contract-v4--3-matrices-8-triples-14-primitives) · [Axis 1: Musical & L3](#axis-1--musical-content-polyphony-instruments--layer-3) · [Axis 2: Layout & Engravers](#axis-2--page-layout-engraving--pre-engraved-coverage) · [Axis 3: Era & Handwriting](#axis-3--era-balance-handwriting--writing-implements) · [Axis 4: Resolution & Capture](#axis-4--resolution-capture--physical-degradation) · [Axis 5: Distribution & Hygiene](#axis-5--statistical-distribution-alignment--hygiene) · [Axis 6: Governance & Gate Index](#axis-6--governance-ownership-schema--gate-index)

---

## 10D Variance Hypercube (v5 — 45 Pairs, 12 `t=3` Slices & Blind-Spot Families)

### v5.1 Ten Orthogonal Dimensions (`D1..D10`) & Backwards-Compatible `"var10"` Sub-Object

| Dim | Axis | Cardinality | Canonical Values |
|---|---|---:|---|
| **`D1`** | `genre` | 5 | `classical`, `romantic_art_song`, `jazz_bigband`, `pop_rock_folk_hymnal`, `contemporary_20c21c` |
| **`D2`** | `era` | 5 | `<=18c`, `19c`, `early_20c_1900_1959`, `contemporary_1960_2026`, `unknown` *(excluded from required cells; `<= 5%` cap)* |
| **`D3`** | `tier_staves` | 6 | `T1_1st`, `T3_2st`, `T4_4st`, `T5_3_5_7st`, `T6_8_24st` *(incl. `T6_16_24st`)*, `T7_25plus_st` |
| **`D4`** | `engraver_style` | 6 | `musescore`, `verovio_osmd`, `lilypond`, `pre_engraved_plate`, `hw_sim`, `real_hw` |
| **`D5`** | `idiom` *(multi-label)* | 7 | `standard_poly`, `jazz_slash_mrep`, `tab_guitar`, `percussion_drumkit`, `choral_vocal`, `keyboard_organ_harp`, `cutaway_part_multirest` |
| **`D6`** | `font_script` | 6 | `std_engraving`, `jazz_copyist_font`, `vintage_baroque_font`, `latin_ext_diacritics`, `nonlatin_unicode`, `hw_script` |
| **`D7`** | `scale_dpi` | 4 | `dpi_115_145`, `dpi_150_185`, `dpi_190_240`, `dpi_250_300` |
| **`D8`** | `media_binding` | 5 | `flat_clean_sheet`, `aged_archival_paper`, `spiral_3ring`, `book_gutter_spread`, `tablet_stylus_eink` |
| **`D9`** | `capture_geom` | 5 | `clean_portrait`, `clean_landscape`, `photo_portrait`, `photo_landscape`, `xerox_scan` |
| **`D10`** | `l3_control` | 5 | `l3_instrumental_pure`, `l3_harm_chords`, `l3_lyrics_vocal`, `l3_dir_tempo_reh_fb`, `neg_control` |

- **2-Way Pairwise Covering Array (`t=2`):** All `C(10,2) = 45` dimension pairs are audited after filtering physically/historically impossible cells via the explicit **Incompatibility Mask** (`variance_v5_10d.is_incompatible_pair`: e.g. `neg_control` × musical idioms, `dpi_115_145` × `>4` staves, `hw_sim/real_hw` × printed engraving fonts, `<=18c` × `jazz_bigband`/`spiral_3ring`/`tablet_stylus_eink`, `pre_engraved_plate` × `contemporary_1960_2026`). Every valid cell requires **`>= 15` pages & `>= 5` unique works** (`[P0]` on `>= 10k` manifests).
- **Optional `"var10"` Sub-Object:** New rows may carry `"var10": {"genre", "era", "tier_staves", "engraver_style", "idiom", "font_script", "scale_dpi", "media_binding", "capture_geom", "l3_control"}` alongside the 14-field v4 schema; legacy v4 rows are deterministically backfilled in `< 5s` on 44k rows.
- **`--emit-deficits <path.json>` Auto-Planner:** Outputs prioritized `p0_hygiene`, `p0_t3_deficits`, `p0_primitive_deficits`, `p0_t2_zero_cells`, and `p1_shortfalls` with exact `pages_needed` / `works_needed`.

### v5.2 Jazz / Big Band Patch & 5 Non-Jazz Blind-Spot Families (12 Critical `t=3` Risk Slices)

- **Jazz / Big Band Patch:**
  - **`t6_landscape_jazz_band`** (`12–24`st × `landscape` × `jazz_font` / `nh-slash` / `mrep-1/2/4` / `<harm>`)
  - **`jazz_curved_tup`** (`tup-open-3:2` curved/bracketless jazz triplets — **NEVER** `slur + fing-3`)
  - **`tacet_squiggle`** (`bar-rest` + `<dir> TACET` with `0` pitched notes)
  - **Hygiene `[P0]`:** `harm_leaked_into_dir <= 0.1%`, **`nh_slash_pitched_leak == 0`**
  - **Quotas `[P1]`:** `t6_landscape_jazz_font_share >= 35%`, `spiral_left >= 15%`
- **All 5 Non-Jazz Blind-Spot Families:**
  1. **Classical:** `25+`st A3 conductor scores (`T7_25plus_st`), `clef-C-3` & `clef-C-4` (`>= 1.5%` each `[P1]`), **2-piano 4-staff** (`[P0]`), multi-span solo `<multirest>` (`>= 3` spans/page).
  2. **Piano / Organ / Harp:** **`xstaff-1..16`** (`[P0]` — fixes v4 `xstaff-up/down` typo!), 3-staff × pedaling × `xstaff`, `arp-up/down/non`, grace clusters (`>= 2` consecutive `grace`).
  3. **Choral / Vocal:** Melisma (`___`/`‿`), `v >= 3` stacked verses (`>= 0.8%` `[P1]`), vocal+piano brace + cue notes.
  4. **Pop / Rock / Guitar / Drums:** **2-voice drum kits** (`clef-p-2` + `nh-x`/`nh-circle-x` + `voice-2`, `[P0]` `>= 1.5%`), dual standard+TAB (`>= 95%` non-empty `fret-*` + `hopo`/`bend`), `nav_volta` (`D.S.`/`D.C.`/`Segno`/`Coda`/`volta-1..2`).
  5. **Folk / Traditional:** **`mid_piece_pickup`** (`<pickup>` at `bar_idx > 0`, `[P0]` `>= 15p / 5w`, `[P1]` `>= 1.5%`), `ornaments` (`mordent-up/lo`, `turn`).

---

## Joint-Coverage Contract (v4 — 3 Matrices, 8 Triples, 14 Primitives)

> **Non-Zero Blind-Spot Guard (`[P0]`):** Every active cell in Matrices A–C, every Production Triple (1–8), and every Notation Primitive (1–14) MUST satisfy **`>= 15` pages AND `>= 5` unique works** in any full `>= 10k`-row training manifest (scaled proportionally on smaller ablation manifests). Any `0` cell triggers `audit_hw_variance.py --strict` Exit 2 (`FAIL (0-CELL BLIND SPOT)`).

### 0.1 Three Compact 2D Joint-Coverage Matrices

- **Matrix A — `StaffBand × Orientation` (`9 × 2`):**
  `StaffBand ∈ {1, 2, 3, 4, 5–7, 8–11, 12–15, 16–19, 20–24}` × `Orientation ∈ {Portrait, Landscape}`.
  - `[P0]` Every `(StaffBand, Orientation)` cell non-zero (`>= 15` pages, `>= 5` works).
  - `[P1]` `Landscape` holds `30–40%` inside **each** of `8–11`, `12–15`, `16–19`, `20–24` staves (and `30–38%` corpus-wide).
- **Matrix B — `StaffBand × Modality` (`9 × 4`):**
  `StaffBand ∈ {1, 2, 3, 4, 5–7, 8–11, 12–15, 16–19, 20–24}` × `Modality ∈ {printed, pre_engraved, hw_sim, real_hw_*}`.
  - `[P0]` Non-zero in all `printed`, `pre_engraved`, and `hw_sim` cells across `1–24`st, and in `real_hw_*` across `1–11`st (`12–24`st `real_hw_*` tracked `[P1]` as Mega-Corpus GOLD/stitched scales).
  - `[P1]` `hw_sim` holds `>= 15%` inside `12–24`st combined.
- **Matrix C — `Modality × Capture` (`5 × 2`):**
  `Modality ∈ {printed, pre_engraved, hw_sim, real_hw_*, neg_control}` × `Capture ∈ {clean, photo}`.
  - `[P0]` Every cell non-zero; effective phone-photo rate `p_eff ∈ [0.55, 0.68]` globally AND per clean-source modality (§4.2); `neg_control` `50/50` clean/photo (§1.4).

### 0.2 Eight Surgical Production Triples (`[P0]` Non-Zero Guard + `[P1]` Target)

| # | Production Triple | Required Joint Intersection | `[P1]` Target |
|---|---|---|---|
| **1** | **Landscape Big Band / Concert Band** | `8–24`st × `landscape` × (`jazz_font` / `mrep-1/2/4` / `nh-slash`) | `>= 1.5%` corpus (`>= 20%` of `8–24`st) |
| **2** | **3-Staff PVG / Pop / Worship** | `3`st × (`<harm>` + `<sys_lyr>`) × (positive `<frame>` chord boxes / `D.S. al Coda`) | `>= 2.0%` corpus |
| **3** | **Dual Standard + TAB** | (`clef-[GFC]` + `clef-T-*`) × (`str-*` / `fret-*`, `>= 95%` non-empty) × (`hopo` / `bend`) | `>= 1.5%` `[P0]` (`2.5–4.5%` `[P1]`) |
| **4** | **Drum Kit & Marching Percussion** | (`clef-p-2` / `lines-1..4`) × (`nh-x` / `circle-x`) × (`mrep-1/2` / `R`/`L` stickings) | `>= 1.5%` corpus |
| **5** | **Closed-Score 2-Staff SATB Hymnal** | `2`st × (`sv0 >= 2 & sv1 >= 2`) × (`<sys_lyr>` `v >= 3` verses) | `>= 0.5%` corpus (`>= 1.5%` `[P0]` all closed-score SATB) |
| **6** | **Cutaway Vocal & Orchestral** | `min_st < max_st` × (`6–7`st SATB+Piano/Organ OR `8–24`st Orchestral) | `>= 2.0%` corpus (`>= 3%` all cutaway) |
| **7** | **Dense 1-Staff Stand Part** | `1`st × `10–14` sys/page × (`<multirest> >= 2` + `cue` + `<transpose>`) | `>= 1.5%` corpus |
| **8** | **Contemporary Everyday HW** | `hw_sim` `contemporary_1960_2026` × (bright-white / spiral / tablet) × (`<harm>` / pencil / ballpoint) | `>= 3.0%` corpus |

### 0.3 Fourteen Mandatory Zero-Blind-Spot Notation Primitives (`[P0]` Non-Zero Guard)

Every primitive below MUST have `>= 15` pages & `>= 5` unique works in any full `>= 10k` manifest (`--strict` Exit 2 if `0`):

1. **`mrep-1/2/4`** (`%` / `//` 1-, 2-, and 4-measure repeats)
2. **`nh-slash`** (rhythm/comping slash noteheads paired with `<harm>`, `0` hallucinated pitches)
3. **`clef-p-2` & `lines-1..4`** (true percussion clef & 1–4-line percussion staves — NEVER `clef-G-2` fallback)
4. **`clef-T-*` / `fret-*` + `hopo` / `bend`** (with **`[P0]` `>= 95%` non-empty `fret-*` GT guard** on TAB staves)
5. **`<multirest> >= 2`** (**`[P0]` ban degenerate `<multirest> 1`**; span buckets `2–3`, `4–7`, `8–15`, `16–31`, `32+`)
6. **`cue`** (small-scale cue notes — **explicitly decoupled from `grace`!**)
7. **`cutaway`** (`min_st < max_st` via `align_cutaway_staves`; `[P0] > 0%`, `[P1] >= 3%` corpus-wide, `>= 8%` of `8–24`st)
8. **`Ped.` / `pedal-sost` / `pedal-uc`** (text & bracketed sustain/sostenuto/una-corda pedals)
9. **`8vb` / `15ma` / `15mb`** (octave & two-octave ottava spans beyond `8va`)
10. **`tup-open-(5|7|9|11)`** (non-triplet quintuplets, septuplets, nontuplets, undecuplets)
11. **`harmonics` / `nh-diamond`** (natural/artificial string & harp harmonics)
12. **`breath` / `caesura`** (comma breath marks & railroad-track caesuras)
13. **`<reh>`** (rehearsal letters, boxed bar numbers, circled numerals)
14. **`a2` / `div.` / `unis.` + pitched `<inst-change>` with `<transpose>`** (ensemble division & mid-piece instrument doubling)

---

## Axis 1 — Musical Content, Polyphony, Instruments & Layer-3

### 1.1 Target Volume Distributions (`[P1]`, every column midpoints = `100.0%`)

| Instrumentation Tier | Target % | Musical Style / Genre | Target % | Functional Purpose | Target % |
|---|---:|---|---:|---|---:|
| **`T1_solo`** (`1` staff) | **20–26%** | Baroque / Classical | **26–31%** | Solo Piano / Keyboard | **19–23%** |
| **`T3_keyboard`** (`2` staves) | **24–30%** | 19c Romantic / Art Song | **26–31%** | Performance Parts (`<multirest>`) | **16–20%** |
| **`T4_quartet_satb`** (`4` staves; see §1.5, §3.2) | **16–22%** | Folk / Pop / Hymnal / Liturgical | **15–21%** | Chamber / String Quartet (`T4`) | **15–20%** |
| **`T5_ensemble`** (`3`, `5–7` staves: PVG, Organ, SATB+Pno) | **18–24%** | **Jazz / Swing / Real-Book** | **10–15%** | Vocal / PVG / Lieder / Choral SATB | **15–20%** |
| **`T6_large_band_orch`** (`8–24+` staves; see below) | **8–12%** | 20c–21c Contemporary / Band / Stage | **10–15%** | Conductor / Large Band & Orch (`8–24+` st.) | **10–14%** |
| — | — | — | — | Lead Sheets / Rhythm / Slash / TAB Charts | **6–10%** |
| — | — | — | — | Pedagogical / Etudes & Composer Drafts | **4–7%** |

- **`T6_large_band_orch` (`8–24+` staves) Sub-Buckets & Joint Floors:**
  - **Staff-count sub-buckets (`[P1]`):** `8–11`st **`>= 3.5%`** · `12–15`st **`>= 2.0%`** · `16–19`st **`>= 1.5%`** · `20–24`st **`>= 1.0%`**, with **`30–40%` landscape floors inside each sub-bucket**.
  - **Joint floors inside `8–24`st (`[P1]` unless noted):** Jazz/Modern Fonts (`MuseJazz`/`Petaluma`/`Finale Broadway`/`LilyJazz` **`>= 25%`**) · Slash Comping (`nh-slash` + `<harm>` **`>= 15%`**) · `%` Measure-Repeats (`mrep-1/2/4` **`>= 15%`**) · Transposing Horns (`Bb`/`Eb`/`F` **`>= 40%`** combined, **`>= 25%`** multi-key `diffkeys`) · Rehearsal Boxes (`<reh>` **`>= 35%`**) · Cutaway/Tacet (`min_st < max_st` **`>= 8%`** of `8–24`st; `>= 3%` corpus-wide, **`[P0]` `> 0%`**) · Spiral/Wire-O Binding (**`>= 12%`** of `8–24`st photo) · `hw_sim` on `12–24`st (**`>= 15%`**).

**Overall `iter29+` / Phase 3–4 Domain Mix (midpoints = `100.0%`):** `synth_hw` **34–39%** · `real_hw_stitched` **18–22%** · `real_hw_archival + GOLD` **12–16%** · `real_hw_pseudo` **10–14%** (`[P0] <= 15%` cap) · `printed + pre_engraved` **13–17.5%** · `neg_control` **2.0–3.5%** (`[P0] <= 4.0%` cap). *(Aggregate `real_hw_*` floor **`>= 15%` `[P0]`** once Mega-Corpus GOLD/stitched scales.)*

### 1.2 Notation Breadth (`bekern-full` `747`/`750`-vocab + `mscz-rs@ac51588` & `bekern_full.py`)

| Category (`[P1]` Native Today) | Floor / Cap | Required Constructs |
|---|---|---|
| **Polyphony & Cross-Staff** | `>=15%` multi-voice; `>=4%` xstaff | `>=2` `<voice>`/staff (incl. 2-staff SATB short-scores), **`xstaff-1..16`** (canonical numeric staff target; v4 `xstaff-up/down` retired), 2nd/cluster opposite-stem voicings, exact per-voice duration parity. |
| **Dynamics, Articulations & Spans** | Active across all styles | `dyn-*` (`pp..ff`, `sfz`, subito/stacked), `hairpin-cresc/dim`, `staccato`/`tenuto`/`accent`/`marcato`/`fermata`/`breath`/`caesura`, `ped`/`pedal-sost/uc` (text & brackets), `8va`/`8vb`/`15ma`/`15mb`. |
| **Ornaments, Tuplets & Repeats** | `>=6%` grace; `>=2%` `cue` (decoupled); `>=6%` tup; `>=4%` trem; `>=8%` rep; `>=3%` mrep | `cue` (decoupled from `grace`/`grace-slash`), `>=30%` non-triplet/nested `tup-open-(5\|7\|9\|11)`, `art-tremolo`/`tremolo-2n`/`trill-line`/`mordent`/`turn`/`gliss`/`arp-up/down`/`harmonics`/`nh-diamond`, double-dotted (`..`), breve/64ths, `volta-1/2`/`D.C.`/`D.S.`/`Segno`/`Coda`/`Fine`, `mrep-1/2/4` (`%`/`//`), `<multirest> >= 2` (`2–3`, `4–7`, `8–15`, `16–31`, `32+`; `[P0]` ban `<multirest> 1`). |
| **Key & Meter Anti-Collapse** | `<=45%` `{C,G,F}`; `>=15%` `>=4` `#/b`; `<=55%` `4/4`; `>=8%` asym/comp | Explicit natural key cancellations on modulations; `C`/`¢` common/cut-time; `5/4, 7/8, 6/8, 9/8, 12/8`; `>=5%` mid-bar/mid-system clef/key/meter switches. |
| **Clefs, Accidentals & Register** | `>=10%` `>=2` ledger lines | `C-1..5`, `F-3`, `F-5`, `G-1`, `G-2-8va/8vb`, `clef-T-*` (TAB), `clef-p-2`; `acc-caut`/`acc-paren` & `x`/`bb`; distinct `slur-*` vs. `tie-*`. |
| **TAB, Percussion, Slash & Shape-Notes** | See §1.5 for TAB & Perc; `>=3%` slash; `>=2%` shape | Native `clef-T-*` + `str-*`/`fret-*` + `hopo`/`bend`; `clef-p-2` & `lines-1..4` (NEVER `clef-G-2` fallback); `nh-x/diamond/slash/triangle/circle-x/square`, 2-voice drumset, `R`/`L` stickings; `nh-slash` + `<harm>` (`0` hallucinated pitches). |

- **Visual-Only Distractors (excluded from GT today):**
  - *In-staff:* Ossia staves, fingerings/bowings (`>=6%`, `0` tuplet/`<fb>` confusion), **positive `<frame>` guitar chord-box fret grids & strum arrows** (mandatory on `>=2.0%` of non-NC guitar/PVG/lead-sheet pages paired with `<harm>` text GT, `0` hallucinated notes — see §1.4 anti-shortcut rule), organ registrations (`"Sw."`, `"16'"`), harp pedal diagrams, accordion couplers, hand cues (`m.d.`/`m.s.`/`L.H.`/`R.H.` unless `<dir>`).
  - *Page/margin:* Every-bar measure numbers (`>=10%`), plate numbers/footnotes/copyrights (`>=15%`, `0` L3 leak), bottom-of-page extra-stanza lyric blocks (verses 3–6+ below last staff).
- **`[P2]` Schema Extensions (non-blocking):** `<slash>` measure-style spans, polymeter, unmetered cadenzas, `volta-3+`, mid-page `<movement>` resets, cross-barline/feathered beams, stemless chant, microtones.

### 1.3 Instrument Labels, Transposition vs. Concert-Pitch & Doubling (`[P1]`, `iter20+`)
- **Model-learned concert pitch:** No post-hoc transposition overrides. Train **70/30**: **transposed** conductor scores (differing part keys → `<transpose> <dia> <chr>`, incl. Piccolo `+12`, Tenor `-14`, Bari `-21`, Contrabass/Guitar `-12`, Glockenspiel `+24`) vs. **concert-pitch** (shared part keys, ±`"Concert Pitch"`/`"Score in C"`/`"Klingend"` → octave-only shifts).
- **Single-part edge headers, divisi & doubling:** Include 1-part sheets with page-1 top/edge instrument headers + `<transpose>` GT, `a2`/`div.`/`unis.` ensemble cues, and `>=2–3%` mid-piece pitched doubling (`"To Flute"`, `"Take Clarinet in Bb"`, `"Mut. in Cor Anglais"`) paired with `<inst-change>` + updated `<transpose>`. *(Native in `747`-vocab: `<transpose>` `-24..24`, `<inst-change>`, `<part_name>`, and mid-bar `<transpose>` emit — landed in `mscz-rs@c980f2a` & `bekern_full.py@c9cbe4d`.)*

### 1.4 Layer-3 Text Tags, Multilingual UTF-8 & Negative Controls
- **`[P0]` Printed `<harm>` hygiene & PVG anti-shortcut:** `harmony_page_rate ∈ [0.08, 0.16]` (`HARM_RATE_MIN = 0.08`, `HARM_RATE_MAX = 0.16` enforced in `audit_hw_variance.py`, raised from `0.10` to accommodate PVG/worship/lead-sheet/Big Band coverage) across all 3 live renderers + 1-staff & PVG; `0%` `<harm>` regex leaks (`^[A-G][#b]?...`).
- **`[P0]` Positive `<frame>` chord-box anti-shortcut:** Render positive `<frame>` guitar chord-diagram boxes on **`>= 2.0%` of non-NC guitar/PVG/lead-sheet pages** (paired with `<harm>` text GT, `0` hallucinated notes) so chord diagrams stop acting as a `neg_control`-only visual shortcut.
- **`[P0]` Unicode NFC normalization & corrupt-glyph strip:** `100%` of UTF-8 text spans across all `<schema:full>` Layer-3 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`, `<part_name>`) MUST be Unicode NFC-normalized (`unicodedata.normalize("NFC", s)`) with corrupt `U+26A0` (`⚠`) / `U+FFFD` replacement characters stripped (`bekern_full.py@bdac136`) — prevents precomposed `é` (`U+00E9`) vs. decomposed `e + U+0301` from splitting byte-level token probability and blocks warning/replacement glyph leaks.
- **`[P1]` All 6 Layer-3 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`):**
  - `<harm>`: slash-bass (`G7/B`), altered tensions (`#9`/`b13`/`sus4`), `N.C.`, `>=15%` jazz shorthand (`Δ`/`ø`/`-7`), `>=8%` Continental `H`/`B` visual renders mapped to canonical targets.
  - `<fb>` (`>=4%` Baroque/continuo): multi-row stacks (`6/4`, `7/#5/3`), chromatic slashes/accidentals, extenders (`6___`).
  - `<tempo>`: graphic metronome & metric-modulation equations (`♩ = 120`, `♩. = 66`, `♩ = ♩.`, swing `♫ = ♩³♪`), `0` note hallucinations.
  - `<sys_lyr>` & `<reh>` (native 259-byte UTF-8): `>=25%` vocal/choral & `>=15%` `<tempo>`/`<dir>` with Latin-Extended/Nordic/Baltic/Slavic diacritics (`ä/ö/ü/õ/é/ñ/ł/ž/å/ø/æ`), `>=5%` bilingual stacked verses & 3–4+-verse melismatic stacks (`___`, hyphens, `‿`); `<reh>` `50%` letters / `35%` boxed bars / `15%` circled numerals. Include pure instrumental `layer_mask=15` true-negatives.
  - **`[P1]` Language & Non-Latin `<sys_lyr>` quotas (audited separately on `printed`, `hw_sim`, `real_hw_*`):** **Italian `>= 4%`**, **Latin `>= 5%`**, **Polish `>= 2%`**, **Cyrillic `>= 3%`** (Russian/Ukrainian/Bulgarian), plus `>= 6%` total Non-Latin covering **Cyrillic, Greek, CJK (Japanese/Chinese/Korean), and RTL (Hebrew/Arabic)**, plus European typographic ligatures/punctuation (`ß`, `œ`, `„…“`, `«…»`, `—`) across `<dir>`/`<tempo>`/`<sys_lyr>`.
  - **`[P0]` Zero-tofu OFL font coverage:** All live renderers and `hw-score-sim` MUST ship verified zero-tofu OFL fonts covering **`>= 2` Cyrillic** and **`>= 1` each Greek, CJK, Hebrew, Arabic** (`0` missing-glyph tofu boxes).
- **`[P0]` Negative Controls (`neg_control`):** **`2.0–3.5%`** (`<=4.0%` hard cap), `bekerns=[]`, `layer_mask=15`, `50/50` clean/photo, `0` pencil markup, `>=80%` of `(H,W)` buckets (`25–40%` landscape): `<=35%` blank staves (1–16 staves, hand-ruled, aged/skewed), `<=35%` prose/titles/covers/programs, `>=30%` **hard confounders** (lined/grid notebooks, chord-diagram/lyric-only sheets, tables/diagrams, unreadable glare/blur).

### 1.5 Mandatory Instrument, TAB, Percussion, Choral & Solo Family Floors

| Domain | `[P0]` Hard Floor / Guard | `[P1]` Production Target Breakdown |
|---|---|---|
| **Native `bekern-full` TAB & Guitar** | Total True TAB **`>= 2.0%`**; Dual Standard+TAB **`>= 1.5%`**; **`>= 95%` non-empty `fret-*` GT guard** on TAB staves | Total True TAB `4.0–7.0%`; Dual Standard+TAB `2.5–4.5%`; TAB-only `>= 1.0%`; 6-str Guitar `>= 2.5%`; 4/5-str Bass `>= 0.8%`; 4-str Ukulele `>= 0.4%`; `hopo` `>= 0.3%`; `bend` `>= 0.3%`; Classical Guitar `>= 1.5%`. |
| **Percussion & Drum Kit** | True `clef-p-2` / `lines-1..4` non-zero (NEVER `clef-G-2` fallback) | Drum Kit (`clef-p-2`) **`>= 2.0%`** (`>= 15%` of percussion in `hw_sim` with true `clef-p-2`, NEVER `clef-G-2` fallback); 1-line/2-line/3-line/4-line marching/snare **`>= 1.0%`**; `R`/`L` stickings **`>= 0.3%`**. |
| **Choral, Hymnal & Vocal** | Closed-score 2-st SATB **`>= 1.5%`**; Open-score 4-st real SATB **`>= 3.0%`** (excl. synthetic boost); SATB+Piano/Organ 6–7st **`>= 1.5%`** | Closed-score 2-st SATB with `v >= 3` verses **`>= 0.5%`**; SATB+Piano/Organ `>= 25%` cutaway; SSAATTBB **`>= 0.8%`**; Opera/Cantata **`>= 0.5%`**; Solo Voice+Piano **`8–18%`**. |
| **Keyboard, Harp & Accordion** | 3-st Organ **`>= 0.5%`** | 2-Piano 4-st **`>= 0.25%`**; Solo Harp **`>= 0.25%`**; Accordion **`>= 0.20%`**. |
| **Solo Strings** | All 4 instruments non-zero | Solo Strings **`>= 2.0%`** combined; Violin, Viola, Cello, Contrabass **each `>= 0.25%`**. |
| **Solo Winds & Brass** | All 9 families non-zero (`0` `0%` instruments) | Solo Winds & Brass **`>= 2.0%`** combined; all 9 families (**Fl / Ob / Cl / Bsn / Sax / Hn / Tpt / Tbn / Tba**) **each `>= 0.15%`**. |

---

## Axis 2 — Page Layout, Engraving & Pre-Engraved Coverage

### 2.1 Live Re-Renderers, External Pre-Engraved & 10× Rough-Shape Font Diversity (`[P1]`, Printed Split = `100%`)
- **Live re-renders (`65%` of printed, `60/30/10` internal):** `39%` Verovio / `19.5%` MuseScore 4 / `6.5%` OSMD (live LilyPond = Phase-2). Preserve `<musicalTextFont>` & `MScoreBC` across all engraving & text font families.
- **External pre-engraved (`35%` of printed, `[P0]` `0` MuseScore/Verovio mislabels, `[P0]` LilyPond/pre-engraved non-zero floor):** `12%` 19c–20c commercial metal plates (Breitkopf, Peters, Schirmer, Boosey, Ricordi, Dover via `PDM 1.0`/`CC0`, 50/50 EU/US) · **`13%` LilyPond floor** (Mutopia `CC0`/`PD` + DeepScoresV2 `CC-BY-4.0` 5 fonts incl. `lilyjazz`) · `10%` Dorico/Sibelius/Finale/Capella (PDF `/Creator`/`/Producer`-verified `PD`/`CC0`/`CC-BY`; `DoReMi` quarantined until explicit dataset license exists).
- **10× Rough-Shape Font Diversity Standard (`printed`, tracked via `font_diversity_v4`):**
  - **Music Engraving Fonts (`printed`):** **`>= 25`** unique commercial-clean SMuFL/morphed/engraving music fonts (**`[P1]` target `>= 40`**), with **`>= 40%`** distinctive/morphed/non-standard designs (vintage, jazz/copyist, baroque, condensed/expanded/oblique/heavy/hairline/jittered; warn `< 35%`) and **`max_single_music_font_share <= 20%`** (warn `> 25%` — no `Leland`/`Bravura` monopoly!).
  - **Text / Lyric / Chord / Title Fonts (`printed`):** **`>= 40`** unique commercial-clean text fonts (**`[P1]` target `>= 75`**), with **`>= 45%`** distinctive/varied designs (vintage/gothic/handwritten/marker/display/condensed/slab/monospace + multilingual non-Latin) and **`max_single_text_font_share <= 15%`**.
  - **Rationale:** Forces the encoder to learn **topological/rough shapes** rather than memorizing exact `Leland`/`Bravura`/`Edwin` templates.
  - **Implementation Status (2026-12-05):** `Font10x` zoo + `FontWave-Overnight-7k` verified across **`60` SMuFL music × `102` text fonts** (and `iter25` `62` × `115` combined); `font_diversity_v4` is wired into `audit_hw_variance.py`.

### 2.2 Layout Geometry, Page Positions & Structural Edge Cases (`[P1]`)

| Dimension | Target / Cap | Details |
|---|---|---|
| **Margins, Sizes & Orientation** | `3–18%` margins; `30–38%` landscape | `tight`/`normal`/`loose` spacing; intra-page mixed vertical gaps (tight piano + wide vocal/chord); **7 page sizes** (`A4`, `Letter`, `A3`, `Tabloid`, `Octavo`, `B4`, `Folio`) in both portrait & landscape. |
| **Continuation & Page Position** | `>=50%` `p.>1`; `>=40%` `p.1` indent | `p.>1`: no title, active key/time/clef, `m>1`, dangling cross-page ties/slurs/hairpins/voltas; `p.1`: crowded title/composer/dedication/tempo headers; final stubs. |
| **Token, Bar & Rest Tails** | `>=5%` short; `>=5%` dense; `<=8%` crops | Short `1–2` sys (`<150` tok), dense `2,500–3,950` tok (`p95>=2,200`), partial 1–3-sys user screenshots (`W/H∈[1.8,5.0]`), `1–2` vs. `8–12` bars/sys, `>=70%` rests vs. `>=90%` 16th/32nd runs. |
| **Cutaway, Scale & Native TAB** | `[P0] >0%`, `[P1] >=3%` cutaway | `min_staves < max_staves` (`align_cutaway_staves`); intra-system `60–75%` solo staff above `100%` piano (**in-GT**); **native `bekern-full` Dual Standard+TAB & TAB-only** (both standard and `clef-T-*` / `str-*` / `fret-*` in-GT — see §1.5). |
| **Breaks, Reductions & Connectors** | Active across ensemble pool | Mid-system horizontal Coda gaps; piano-conductor reductions w/ inline cue labels (`"Fl."`, `"Tpt."`, `"Tutti"`); `{`/`[`/sub-brackets, broken vocal/piano barlines, Mensurstrich. |
| **Cautionary, Prose & Density** | `>=2%` caut; `>=1.5%` split; `>=2%` prose | End-of-system cautionary changes (non-duplicated); split anacrusis; mixed textbook prose (`25–75%` prose); `<=8%` pocket (`>=12` st.) + `>=5%` large-print (`1–3` st.). |

---

## Axis 3 — Era Balance, Handwriting & Writing Implements

### 3.1 Unified 18c–21c Era Floors & Caps (`[P0]`)
- **Real HW (GOLD, IIIF, Noisy-Student, Stitched):** **`<=18c <= 45%`**, **`19c >= 20%`**, **`20c–21c >= 35%`** (computed over known-era rows; **`era=unknown <= 5%`** hard cap). Actively down-weight saturated 18c pockets during GOLD/IIIF harvests. Aggregate `real_hw_*` share **`>= 15%` `[P0]`** once Mega-Corpus GOLD/stitched scales (`real_hw_pseudo <= 15%` hard cap).
- **Synthetic HW (`hw-score-sim`):** **`50–65%` 20c–21c modern presets** (`<=65%` cap protects 18c–19c historical HW).
  - **20c–21c Contemporary Split (`[P1]`):** Split `20c_21c` into **`early_20c_1900_1959`** vs. **`contemporary_1960_2026`**, with **`contemporary_1960_2026 >= 65%` of `hw_sim` `20c_21c`** (preventing 1900s archival presets from masquerading as modern everyday handwriting).
  - **Contemporary Everyday HW Floors inside `hw_sim` (`[P1]`):** Bright/off-white modern paper **`>= 35%`** · Spiral / 3-hole notebook binding **`>= 15%`** · Digital tablet / stylus / e-ink **`>= 8%`** · `hw_sim` `<harm>` chord-symbol pages **`>= 6%`**.
  - Evaluate realism on **both** RISM 18c–19c and All-Centuries Pure-HW pools (`0` printed leaks).

### 3.2 Implements, Substrates, Ductus & Edits (`hw-score-sim`, `[P1]`)

| Dimension | Status & Caps | Coverage |
|---|---|---|
| **Implements & Nibs** | Mostly built | Quill/iron-gall, fountain, ballpoint, gel, graphite (`HB`/`2B`), fineliner, chisel Sharpie, digital stylus; `>=10%` each hairline (`<=1.2px`), chisel (`3:1–5:1`), bold (`>=3px`); decoupled ink-vs-staff fade. |
| **Substrates & Rastrum** | Built (binders/bleed: see §4.3) | Multi-mode `L*a*b*` paper + decoupled ink warmth; `>=35%` bright/off-white modern paper; `>=15%` spiral/3-hole & 20c–21c pads (green/cyan/faint-gray, lined/grid/freehand); `>=8%` digital tablet/stylus/e-ink; unused inter-system/trailing pre-ruled staves (non-GT, never whole-rests); rastrum 5-nib wobble vs. single-line drift; inter-staff collisions & right-margin extensions; iron-gall corrosion/pinholes (`<=10%`). |
| **Allographs & Shorthand** | Built / small tweak | Right-margin *custodes*, H-shaped C-clefs, reversed-hook/Z quarter rests, single-digit meters (`3`, `2`), octave-doubled keys, omitted continuation clefs/keys; handwritten `%`/`//` ditto & *colla parte* (`c.B.`, `come sopra`, `unis.`). |
| **Morphology & L3 Scripts** | Small tweak | Fast slash/tick heads, crescent hollow heads, curved beams, wrong-side stems, floating beams/flags, stacked seconds, displaced accidentals; 18c–19c cursive/Kurrent vs. 20c–21c ALL-CAPS copyist hand-lettering & everyday casual handwriting; zero-tofu OFL coverage (`>=2` Cyrillic, `>=1` Greek/CJK/Hebrew/Arabic). |
| **Ductus, Multi-Scribe & Edits** | `<=6%` scratch (`hw-score-sim@461f8b5`); `<=5%` edits | Bidirectional slant (`>=15%` `|12°–28°|`, left-hand palm smear), draft vs. fair-copy, multi-scribe copyist + red/blue crayon & `Vi-de` marginalia, white-out/paste-overs/erased ghosts (excluded from GT); `scratch_out_prob <= 0.06` & `in_bar_crossout_prob <= 0.06` enforced in `hw-score-sim@461f8b5`. |

- **`hw-score-sim@a66d471` v4/v5 Compliance Status (2026-12-13):** Strict `VARIANCE.md v4/v5` compliance (`scratch_out_prob <= 0.06`, `max_parts=24` (`T1_solo..T6_large_band_orch`), 6-line TAB (`clef-T-4/5/6`, `fret-*`, `hopo`, `bend`) & positive `<frame>` chord-box diagrams, true `clef-p-2` / `lines-1..4` percussion guard, `allow_non_gt_text=False`, `non_periodic_tile=True` default, 12-key `hw_meta` export, and bundled zero-tofu SIL-OFL-1.1 multilingual fonts).
- **`[P2]` Stretch (`<=3%` combined):** Dark-mode tablet (`#121212`), whiteboard/chalkboard photos, beginner lettered/color-coded noteheads.

---

## Axis 4 — Resolution, Capture & Physical Degradation

### 4.1 DPI, Scale & Legibility
- **`[P1]` 4 DPI buckets:** `115–145` (`<=15%`, strictly `<=4` staves), `150–185` (`30%`), `190–240` (`35%`), `250–300` (`20%`); `0` `>300 DPI` waste; `[P0]` `max_width <= 2480`.
- **`[P0]` Staff-space floor:** `min_staff_space_px >= 6.5` on **raw renders**; downscaled/pocket pages down to **`4.5 px` at `sp@1024`** (`p10≈5, p50≈7, p90≈14–15 px`, `[P1]` `|log(ratio)| <= log(1.25)`).
- **JPEG:** Stored shards `q ∈ [72, 92]` (`4:2:0`, varied resampling); phone-photo/online-aug tail **`q < 70` strictly `<= 6%`** (`q < 65` strictly `<= 3%`) + `enable_double_jpeg`.

### 4.2 Unified 65/35 Photo/Clean Parity, Profile Mix & Zero-Double-Deg Guard (`[P0]`)
- **Effective phone-photo rate (enforced globally AND per clean-source domain):** `p_eff = p_off + (1 - p_off) * p_on ∈ [0.55, 0.68]` (`<=0.70` cap; target `65/35`; `p_on ∈ [0.60, 0.65]` when `p_off = 0`).
- **`[P1]` Photo Profile Mix (`doc-photo-degrade@d49019e`, `--profile-mix variance_v4`, sums to `100%` of photo rows):** **`65% SheetMusic`** + **`15% PhonePhoto`** + **`10% PhotocopyXerox`** (flat-geometry: `0` 3D perspective/glare/vignette, `|rotation_deg| <= 1.5°`) + **`10% BookGutterBend`** (forced spine bend with `bend_spine_cx` biased to left/right edge gutter), with `capture_profile` and `binding_mode` recorded in `DegradeParams`.
- **Zero-double-degradation:** `100%` offline `photo-degrade.exe --cpu` outputs (and repaired `hw-score-sim` batches via `repair_hwsim_batch.py`) MUST end in `*_photo.jpg` (`0` double-deg rows; `0` false `_PRE_DEGRADED_RE` skips); **never** apply `do_archival` on real archival manuscripts or aged `hw-score-sim` pages.

### 4.3 Real-World Capture Artifacts & Upper-Bound Caps (`[P1]`, `doc-photo-degrade`)

| Artifact | Target Band | Hard Cap | Notes |
|---|---:|---:|---|
| Edge occluders (clips, stand ledge, fingers) | `8–10%` photo | `<=10%` (`<=4%` heavy) | `0 px` overlap with `frame_notation_bbox` (+4 px) |
| Laminated / sleeve specular glare | `6–10%` photo | `<=10%` | Residual ink contrast `>=8%` |
| Open-book gutter / **spiral / wire-O / 3-ring binder** | **`8–12%` photo** | `<=14%` | Opposite-page sliver `<=8%` width, non-GT; **`>=12%` of `8–24`st photo** |
| Stage/pit lighting, CCT cast & phone shadow | `12–15%` photo | `<=20%` | `enable_awb`, `enable_phone_shadow`, vignette |
| Multi-gen Xerox / photocopy | `6–10%` | `<=10%` | `PhotocopyXerox` + 1-bit threshold tweak |
| Oblique stand keystone (`>12°`) + screen moiré | `3–5%` photo | `<=5%` | Content-safe homography; 90°/180° orientation gate |
| Non-GT performer **pencil** markup on printed | `6–10%` printed | **`<=12%`** | Non-text graphics only (preserves L3 parity) |
| Non-GT performer **highlighter** markup on printed | `4–8%` printed | **`<=10%`** | Translucent neon yellow/pink/green/blue streaks |
| Mobile scanner-app thresholding (CamScanner/Adobe) | `5–8%` photo | `<=8%` | Adaptive B&W/Magic-Color halos & thin-line erosion |
| Readable motion blur, lens barrel/CA & ISP denoise | `5–8%` photo | `<=8%` | Mild shake, shallow-DoF, wide-angle curvature |
| Archival PDF-scan (JBIG2/DjVu/MRC) & 1-px dropout | `5–8%` printed | `<=8%` | 1-bit foreground masks, fractional-scale PDFs |
| Verso bleed-through, folds, stains, tape & stamps | `6–10%` | `<=10%` | Mirrored show-through, foxing, library stamps/watermarks |
| Rolling-shutter / fluorescent LED PWM banding | `2–4%` photo | `<=4%` | Horizontal brightness/tint stripes |
| Uncropped / low page-fill framing (`55–80%` fill) | `5–8%` photo | `<=8%` | Wood desk, carpet, wire stand, keybed, peeking sheet |
| Digital viewer / app screenshot UI chrome | `2–4%` printed | `<=5%` | PDF viewer / MuseScore / forScore toolbars & scrollbars |
| Two-up open spreads (`[P1/P2]`) | `<=3%` | `<=3%` | Single-page cropped/masked or left→right GT only |

### 4.4 Curriculum Ramp (`[P1]`)
- **Stage 1 (Strips/Warmup):** `0%` extreme keystone, `q<72`, heavy occluders, dark-mode/whiteboard, two-up spreads, or scratch-outs; photo `<=50%`.
- **Stage 2 (Full-Page):** Ramp extreme capture/clutter linearly after `20%` of steps; decay `0.5×` in final `10–15%` cooldown holding clean `>=35%`.

### 4.5 2026-12-13 Handoff Alignment Addendum (Phase 2–4 Parity)
- **Exact Camera & JPEG Tail Sampler Parity (`uni_omr.py`):** Across both branches of `apply_real_hw_phone_photo_augment`, `apply_neg_control_photo_augment`, `UniStripDataset` (`hw_archival_prob = 0.0`), and `apply_online_augment`, preserve the `65/35` non-archival camera geometry/lighting mix (`Matrix C` `Exit 0`), enforce `do_archival = 0`, `verso_bleed_p = 0.0`, and `pencil_lift_p = 0.0` on real-HW and vintage plates, and when `aug_severity is None or aug_severity > 0` sample JPEG quality **`95%` in `[70, 92]`, `3%` in `[65, 69]`, `2%` in `[55, 64]`** (keeping `q ∈ [72, 92]` when `aug_severity == 0.0` per §4.4, satisfying `q < 70 <= 6%` and `q < 65 <= 3%` across all `audit_hw_variance.py` denominators including per-modality `neg_control`).
- **11-Class `ProseLayoutHead` GT Boxes, `tacet_sheet`, & `<prev_state>` Carryover (`Phase 2–4`):**
  - Every new or re-rendered printed/synthetic-HW manifest feeding Phase 2–4 emits normalized GT bounding boxes + `orientation_deg ∈ {0, 90, 270}` across all **11 `ProseLayoutHead` semantic classes** (`title`, `subtitle`, `composer`, `lyricist_arranger`, `part_label`, `section_header`, `tempo_prose`, `verbal_directive_comment`, `copyright_footer`, `lyric_block`, `page_number`), keeping short/abbreviated directives (`"To Piccolo"`, `"D.S. al Coda"`, `"con sord."`) in `verbal_directive_comment` and rotated vertical instrument labels (`90°`/`270°`) in `part_label`.
  - Include `0`-system **`tacet_sheet`** pages (both digital `"TACET"` headings and scanned `part_label` + centered `verbal_directive_comment` sheets) and multi-part packet sequences so `splitAndStitchPacketPages` clears `>= 0.98` packet split F1 without false splits on multi-movement single-part titles.
  - Maintain **`75%` `<staff>`-delimited `<prev_state>` carryover rows** (protecting `<staff>` from `corrupt_prob` in `format_prev_state_prefix`, masking CE/MTP/`BD3`/`tok_dropout`/`CASS`/`text_gate_loss` strictly through `</prev_state>`) alongside `>= 25%` prefix-free rows, matching the `750`-token Phase 4 runtime layout.

---

## Axis 5 — Statistical Distribution, Alignment & Hygiene

### 5.1 Sampling, Dedup & Anti-Collapse
| Gate | Tier | Rule |
|---|---|---|
| **Anti-Collapse** | `[P0]`/`[P1]` | Feature std ratio vs. real reference: `variance_ratio >= 0.35` (`[P0]`) / `∈ [0.85, 1.25]` (`[P1]`); `within_page_std_ratio >= 0.60` (`[P0]`) / `>= 0.85` (`[P1]`). |
| **Concentration Caps** | `[P0]`/`[P1]` | Corpus-wide composer `<=15%` & work `<=5%` (`[P0]`); `<=8` visual variants/`canonical_xml_sha256`, per-`source_score <=0.5%`, train/val MinHash near-dup `<1%` (`[P1]`). |
| **Split & Hash Dedup** | `[P0]` | Group train/val by `(canonical_xml_sha256, work_id, manuscript_id/scribe_id)`; perceptual pHash/dHash dedup across train/val/eval (incl. `real_hw_pseudo` & `neg_control`). |
| **Post-Sampler Audit** | `[P1]` | Audit Axis 0/1/3/5 quotas on the post-sampler stream; cap per-epoch repeats `<=4×`/unique image and `<=8` stitched pages/unique strip. |
| **Shortcut Probe** | `[P1]` | `NMI(visual_bucket; domain \| layer_mask \| neg_control) <= 0.15`; 5-fold linear probe AUC from `(W/H, mean_Lab, border_frac)` `<= 0.65`; `<frame>` chord-box non-NC rate `>= 2.0%` (§1.4). |

### 5.2 Alignment, Canonicalization, Pixel & Drift Guards (`[P0]` unless noted)
- **Cross-Modal Image↔GT Alignment:** On `real_hw_gold`, `pre_engraved`, `real_hw_stitched`: visual system/staff count matches `bekerns`, non-blank ink when `bekerns != []`, `0` unsliced multi-page or off-by-1 drift.
- **Canonicalization & Conflict Precedence:** Pin one `bekern_canon` version with `100%` idempotency (`canon(y) == y`); resolve identical/near-identical image GT collisions by `real_hw_gold > real_hw_stitched > real_hw_pseudo`; `0%` train/val/eval constituent strip overlap in `real_hw_stitched`.
- **Pixel-Decode Hygiene:** `0` corrupt/truncated images, `0` unbaked EXIF orientation `≠ 1`, `0` uncomposited RGBA PNGs.
- **Pseudo-Label Drift Guard:** `real_hw_pseudo <= 15%` (see §1.1), `0` recursive pseudo-on-pseudo, strict `min_mtp_acc >= 0.93` & `min_logprob >= -0.09`; `[P1]` rare-token retention audit (accidentals/tuplets/grace) vs. human HW.
- **Layer-3 Non-Poisoning:** `layer_mask=15` iff all 6 L3 tags rendered (else `14`); `<schema:full>` on `bekerns[0]` only; `0` OOV; `100%` FSA; `<=3,950` tok/head; decorative text overlays `0.0`; XML sanitizer active; `U+26A0`/`U+FFFD` stripped (`bekern_full.py@bdac136`).

---

## Axis 6 — Governance, Ownership, Schema & Gate Index

### 6.1 Commercial & Leakage Hygiene (`[P0]` — 4-Line Rule)
1. **Allowlist only:** `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`; reject unknown licenses by default.
2. **Hard quarantine:** `cvc-muscima` (`CC-BY-NC`), `debussy-omr`/BnF Gallica, `openewld` (unless composer+lyricist death `<=1950`), `DoReMi` (no dataset `LICENSE`), `rism-pdm-hw-intl` incipits, corrupted `hw-sim-train-v03-clean/stage2_strips`.
3. **20c PD gate:** Composer death `<=1950` or verified `Traditional/Folk/Hymn` with XML `<creator>`/`<rights>` clean of `©`/`Copyright`/`All Rights Reserved`.
4. **Zero eval leakage:** `Global EvalBlocklist` (composer+title + interval/rhythm n-grams: `n>=12` w/ `>=4` distinct non-monotonic intervals OR `>=3` rare `n=10`) across `suite31_hw` (45p), `NorthStar v0.2` (excl. `neg_control`), `Vault-60`, `gate20`, `mozart-k458`.

### 6.2 Component Ownership, Canonical Row Schema & `hw_meta` Sub-Schema
- **Ownership:** `score-render`/Verovio/OSMD (§0, §1.1–1.5, §2, §4.1) · `hw-score-sim@a66d471` (§0, §3, §5.2 overlays) · `doc-photo-degrade@d49019e` (§0, §4.1–4.3) · `harvest_*`/GOLD/Pre-Engraved (§1.4 NC, §2.1 plates, §3.1 real-HW, §5.2 alignment/pseudo, §6.1–6.2) · `uni_omr.py` / `uni_omr_v2.py` (§1.1 mix, §4.2/4.4–4.5 online aug/ramp, §5.1 repeats) · `mscz-rs@ac51588` (§0.3, §1.2–1.5 `bekern-full`, §2.2 cutaway/TAB, §5.2 `bekern_canon`/FSA) · `omr-northstar@02a944c` (§6.1 eval-leakage/NorthStar v0.3) · `audit_hw_variance.py` (§0, §5–6.3 CI).
- **14-Field Canonical Row Schema (`[P0]` on new rows; legacy aliases supported):** `image`, `bekerns`, `layer_mask` (`15|14|0`), `domain` (`printed|pre_engraved|hw_sim|real_hw_gold|real_hw_pseudo|real_hw_stitched|neg_control`), `license`, `source_id`, `xml_ref` (`{sha256, xml_entry, page:[i,n], measures:[[s,e],...]} | null`), `generator` (`<family>@<ver>`), `capture` (`clean|photo`), `era` (`<=18c|19c|early_20c_1900_1959|contemporary_1960_2026|20c_21c|unknown`), `style`, `purpose`, `tier` (`T1_solo|T3_keyboard|T4_quartet_satb|T5_ensemble|T6_large_band_orch`), `orientation` (`portrait|landscape`). *(One deduplicated `.musicxml.gz` sidecar per `xml_ref.sha256`.)*
- **`hw_meta` Provenance Sub-Schema (`[P1]` on `hw_sim` & `real_hw_*` rows):**
  `hw_meta: {era_bucket, substrate, paper_tone, binding, implement, nib_width_px, slant_deg, scribe_id, has_harm, is_tablet_stylus, font_family, photo_profile}` — enables deterministic zero-guesswork auditing of §0.2 Triple #8, §3.1 contemporary split (`early_20c_1900_1959` vs. `contemporary_1960_2026`), §3.2 substrates/implements, and §4.2 photo profile mix.
- **2026-12-13 Implementation Status Snapshot:** `mscz-rs@ac51588` (`283/283` cargo test PASS; `bekern-full` `747`/`750`-ready, `U+26A0`/`U+FFFD` strip, mid-bar `<transpose>`, `<other-direction>` for `inst-change`) · `hw-score-sim@a66d471` (strict v4/v5 compliance, `scratch_out_prob <= 0.06`, `max_parts=24`, 6-line TAB & chord frames, 12-key `hw_meta`, zero-tofu OFL fonts) · `doc-photo-degrade@d49019e` (`--profile-mix variance_v4`, flat `PhotocopyXerox`, edge-gutter `BookGutterBend`) · `omr-northstar@02a944c` (`v0.3` `261p`, `24/24` NC-Gate, `decontam` 8-gram scrub) · `audit_hw_variance.py` (`--v5-10d --emit-deficits`, `HARM_RATE_MIN=0.08`..`HARM_RATE_MAX=0.16`, v4 `T1_solo..T6_large_band_orch` tiers, `early_20c_1900_1959`/`contemporary_1960_2026` eras, `font_diversity_v4`) · `FontWave-Overnight-7k` (`60` SMuFL × `102` text) · `repair_hwsim_batch.py` (`*_photo.jpg` suffix rule) · `bekern_full.py` (`U+26A0`/`U+FFFD` strip).

### 6.3 Pre-Training Gate Index (`audit_hw_variance.py --strict`, `< 50s` CPU / 60k rows)
*(Single source of truth for numbers lives in §0 and Axes 1–6.2 above; this index maps every rule to its CI exit behavior.)*

| Axis | `[P0]` Hard Blocker (`--strict` Exit 2) | `[P1]` Tracked Quota (`--strict` Warn) |
|---|---|---|
| **0. Joint Coverage (v4)** | `0-CELL BLIND SPOT` guard (`>= 15` pages & `>= 5` unique works in `>= 10k` manifests) across Matrices A–C, 8 Production Triples, and 14 Notation Primitives (§0.1–0.3); ban degenerate `<multirest> 1`; `>= 95%` non-empty `fret-*` GT on TAB; true `clef-p-2` (no `clef-G-2` fallback). | Matrix A `30–40%` landscape per `8–24`st sub-bucket, Matrix B `>= 15%` `hw_sim` on `12–24`st, §0.2 Triple target percentages. |
| **1. Musical & L3** | `<harm>` rate `∈ [0.08, 0.16]` & regex hygiene, positive `<frame>` chord-box rate `>= 2.0%` on non-NC guitar/PVG/lead-sheet, Unicode NFC normalization, zero-tofu OFL fonts (`>=2` Cyrillic, `>=1` Greek/CJK/Hebrew/Arabic), `neg_control` band & empty `bekerns` (§1.4); TAB `>= 2.0%` / Dual TAB `>= 1.5%`, closed-score 2-st SATB `>= 1.5%`, open-score 4-st SATB `>= 3.0%`, SATB+Pno 6–7st `>= 1.5%`, 3-st Organ `>= 0.5%`, zero `0%` Solo String/Wind/Brass families (§1.5). | §1.1 volume tables (`T1..T6` + `T6` sub-buckets & joint floors), §1.2 notation breadth, §1.3 transposition/doubling, §1.4 L3/UTF-8 + per-modality `<sys_lyr>` language quotas (IT/LA/PL/Cyrillic/Non-Latin), §1.5 detailed TAB/Percussion/Choral/Keyboard/Solo targets. |
| **2. Layout & Engravers** | `0` MuseScore/Verovio mislabeled in `pre_engraved`, LilyPond/pre-engraved non-zero floor, valid dims (§2.1); `cutaway > 0%` (§2.2). | §2.1 `65/35` printed split (`13%` LilyPond) + **10× Rough-Shape Font Diversity** (`font_diversity_v4`: `>=25` music fonts [target `>=40`], `>=40%` distinctive/morphed [warn `<35%`], `max_single_music_font_share <=20%` [warn `>25%`]; `>=40` text fonts [target `>=75`], `>=45%` distinctive, `max_single_text_font_share <=15%`), §2.2 7 page sizes (portrait+landscape), geometry/continuation/tails/cutaway `>=3%`/heterogeneous-scale/native TAB. |
| **3. Era & HW** | Real-HW & synth-HW era floors/caps + `era=unknown <=5%`, `real_hw_* >= 15%` once Mega-Corpus scales (§3.1). | §3.1 `early_20c_1900_1959` vs `contemporary_1960_2026` (`>=65%` of `hw_sim` `20c_21c`), bright paper `>=35%`, spiral/3-hole `>=15%`, tablet/stylus `>=8%`, `hw_sim <harm> >=6%`; §3.2 implements/substrates/allographs/edits (`[P2]` `<=3%`). |
| **4. Resolution & Capture** | Raw/downscaled staff-space floor, `max_width`, `p_eff` (global & per-domain), `*_photo.jpg`, `0` double-deg, `0` false `_PRE_DEGRADED_RE` skips, `0` `do_archival` on real/aged HW (§4.1–4.2). | §4.1 DPI/`sp@1024`/JPEG tail (`q<70 <=6%`, `q<65 <=3%`), §4.2 `65/15/10/10` photo profile mix, §4.3 16 capture artifact bands/caps (`pencil <=12%`, `highlighter <=10%`, spiral `8–12%` / `>=12%` on `8–24`st), §4.4 curriculum ramp. |
| **5. Distribution & Hygiene** | `variance_ratio`/`within_page_std_ratio` hard floors, corpus-wide composer/work caps, group split + pHash/dHash dedup, cross-modal alignment, `bekern_canon` idempotency, strip overlap `0%`, conflict precedence, pixel hygiene, pseudo cap/gating, L3 non-poisoning (§5.1–5.2). | §5.1 anti-collapse target bands, variant/`source_score`/MinHash/repeat caps, visual-shortcut `NMI`/AUC probe, §5.2 pseudo rare-token retention. |
| **6. Governance** | 4-line commercial/quarantine/PD/eval-leakage rule (incl. `Vault-60`) + 14-field Canonical Row Schema (§6.1–6.2). | `.musicxml.gz` sidecar coverage + `hw_meta` sub-schema coverage (§6.2). |
