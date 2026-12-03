# VARIANCE.md — Mandatory Training-Data Variance Standard (v3)

> **Single source of truth** for training-data variance across **all** pipelines in `sheet-music-converter`: live printed re-renders (`score-render`, Verovio, OSMD), external pre-engraved scores, synthetic handwriting (`hw-score-sim`), real handwritten manuscripts (GOLD, IIIF, Noisy-Student, `real_hw_stitched`), and `neg_control`.
>
> **Tiering:** **`[P0]`** Hard CI blocker (`audit_hw_variance.py --strict` Exit 2) · **`[P1]`** Active `iter20` target quota (audited & logged) · **`[P2]`** Stretch / `iter21+` backlog (non-blocking). Upper-bound caps accompany floors so variance never erodes clean printed F1 (`0.98`), faint real-HW recall, or `4/4 NC PASS`.

**Quick Nav:** [Axis 1: Musical & L3](#axis-1--musical-content-polyphony-instruments--layer-3) · [Axis 2: Layout & Engravers](#axis-2--page-layout-engraving--pre-engraved-coverage) · [Axis 3: Era & Handwriting](#axis-3--era-balance-handwriting--writing-implements) · [Axis 4: Resolution & Capture](#axis-4--resolution-capture--physical-degradation) · [Axis 5: Distribution & Hygiene](#axis-5--statistical-distribution-alignment--hygiene) · [Axis 6: Governance & Gate Index](#axis-6--governance-ownership-schema--gate-index)

---

## Axis 1 — Musical Content, Polyphony, Instruments & Layer-3

### 1.1 Target Volume Distributions (`[P1]`, every column midpoints = `100.0%`)

| Instrumentation Tier | Target % | Musical Style / Genre | Target % | Functional Purpose | Target % |
|---|---:|---|---:|---|---:|
| **`T1_solo`** (`1` staff) | **22–28%** | Baroque / Classical | **26–31%** | Solo Piano / Keyboard | **19–23%** |
| **`T3_keyboard`** (`2` staves) | **26–32%** | 19c Romantic / Art Song | **26–31%** | Performance Parts (`<multirest>`) | **16–20%** |
| **`T4_quartet_satb`** (`4` staves; see §3.2) | **18–24%** | Folk / Pop / Hymnal / Liturgical | **15–21%** | Chamber / String Quartet (`T4`) | **15–20%** |
| **`T5_vocal_ensemble`** (`3` or `5–10+` staves) | **22–28%** | **Jazz / Swing / Real-Book** | **10–15%** | Vocal / PVG / Lieder / Choral SATB | **15–20%** |
| — | — | 20c–21c Contemporary / Band / Stage | **10–15%** | Conductor / Full Ensemble (`5–10+` st.) | **10–14%** |
| — | — | — | — | Lead Sheets / Rhythm / Slash Charts | **6–10%** |
| — | — | — | — | Pedagogical / Etudes & Composer Drafts | **4–7%** |

**Overall `iter20+` Domain Mix (midpoints = `100.0%`):** `synth_hw` **34–39%** · `real_hw_stitched` **18–22%** · `real_hw_archival + GOLD` **12–16%** · `real_hw_pseudo` **10–14%** (`[P0] <= 15%` cap) · `printed + pre_engraved` **13–17.5%** · `neg_control` **2.0–3.5%** (`[P0] <= 4.0%` cap).

### 1.2 Notation Breadth (`bekern-full` `747`-vocab + `mscz-rs@c980f2a` & `bekern_full.py@c9cbe4d`)

| Category (`[P1]` Native Today) | Floor / Cap | Required Constructs |
|---|---|---|
| **Polyphony & Cross-Staff** | `>=15%` multi-voice; `>=4%` xstaff | `>=2` `<voice>`/staff (incl. 2-staff SATB short-scores), `xstaff-up/down`, 2nd/cluster opposite-stem voicings, exact per-voice duration parity. |
| **Dynamics, Articulations & Spans** | Active across all styles | `dyn-*` (`pp..ff`, `sfz`, subito/stacked), `hairpin-cresc/dim`, `staccato`/`tenuto`/`accent`/`marcato`/`fermata`/`breath`/`caesura`, `ped`/`pedal-sost/uc` (text & brackets), `8va`/`8vb`/`15ma`. |
| **Ornaments, Tuplets & Repeats** | `>=8%` grace/cue; `>=6%` tup; `>=4%` trem; `>=8%` rep; `>=3%` mrep | `cue`/`grace`/`grace-slash`, `>=30%` non-triplet/nested `tup-open/close`, `art-tremolo`/`tremolo-2n`/`trill-line`/`mordent`/`turn`/`gliss`/`arp-up/down`/`harmonics`, double-dotted (`..`), breve/64ths, `volta-1/2`/`D.C.`/`D.S.`/`Segno`/`Coda`/`Fine`, `mrep-1/2/4` (`%`/`//`). |
| **Key & Meter Anti-Collapse** | `<=45%` `{C,G,F}`; `>=15%` `>=4` `#/b`; `<=55%` `4/4`; `>=8%` asym/comp | Explicit natural key cancellations on modulations; `C`/`¢` common/cut-time; `5/4, 7/8, 6/8, 9/8, 12/8`; `>=5%` mid-bar/mid-system clef/key/meter switches. |
| **Clefs, Accidentals & Register** | `>=10%` `>=2` ledger lines | `C-1..5`, `F-3`, `F-5`, `G-1`, `G-2-8va/8vb`, `TAB`, `clef-p-2`; `acc-caut`/`acc-paren` & `x`/`bb`; distinct `slur-*` vs. `tie-*`. |
| **Percussion, Slash & Shape-Notes** | `>=3%` perc; `>=3%` slash; `>=2%` shape | `lines-1..6`, `nh-x/diamond/slash/triangle/circle-x/square`, 2-voice drumset; `nh-slash` + `<harm>` (0 hallucinated pitches). |

- **Visual-Only Distractors (excluded from GT today):**
  - *In-staff:* Ossia staves, fingerings/bowings (`>=6%`, 0 tuplet/`<fb>` confusion), chord-box fret grids & strum arrows, organ registrations (`"Sw."`, `"16'"`), harp pedal diagrams, accordion couplers, hand cues (`m.d.`/`m.s.`/`L.H.`/`R.H.` unless `<dir>`).
  - *Page/margin:* Every-bar measure numbers (`>=10%`), plate numbers/footnotes/copyrights (`>=15%`, 0 L3 leak), bottom-of-page extra-stanza lyric blocks (verses 3–6+ below last staff).
- **`[P2]` Schema Extensions (non-blocking):** `<slash>` measure-style spans, polymeter, unmetered cadenzas, `volta-3+`, mid-page `<movement>` resets, cross-barline/feathered beams, stemless chant, microtones.

### 1.3 Instrument Labels, Transposition vs. Concert-Pitch & Doubling (`[P1]`, `iter20+`)
- **Model-learned concert pitch:** No post-hoc transposition overrides. Train **70/30**: **transposed** conductor scores (differing part keys → `<transpose> <dia> <chr>`, incl. Piccolo `+12`, Tenor `-14`, Bari `-21`, Contrabass/Guitar `-12`, Glockenspiel `+24`) vs. **concert-pitch** (shared part keys, ±`"Concert Pitch"`/`"Score in C"`/`"Klingend"` → octave-only shifts).
- **Single-part edge headers & doubling:** Include 1-part sheets with page-1 top/edge instrument headers + `<transpose>` GT, and `>=2–3%` mid-piece doubling (`"To Flute"`, `"Take Clarinet in Bb"`, `"Mut. in Cor Anglais"`) paired with `<inst-change>` + updated `<transpose>`. *(Native in `747`-vocab: `<transpose>` `-24..24`, `<inst-change>`, `<part_name>`, and mid-bar `<transpose>` emit — landed in `mscz-rs@c980f2a` & `bekern_full.py@c9cbe4d`.)*

### 1.4 Layer-3 Text Tags, Multilingual UTF-8 & Negative Controls
- **`[P0]` Printed `<harm>` hygiene:** `harmony_page_rate ∈ [0.06, 0.10]` across all 3 live renderers + 1-staff & PVG; `0%` `<harm>` regex leaks (`^[A-G][#b]?...`).
- **`[P0]` Unicode NFC normalization:** `100%` of UTF-8 text spans across all `<schema:full>` Layer-3 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`, `<part_name>`) MUST be Unicode NFC-normalized (`unicodedata.normalize("NFC", s)`) — prevents precomposed `é` (`U+00E9`) vs. decomposed `e + U+0301` from splitting byte-level token probability.
- **`[P1]` All 6 Layer-3 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`):**
  - `<harm>`: slash-bass (`G7/B`), altered tensions (`#9`/`b13`/`sus4`), `N.C.`, `>=15%` jazz shorthand (`Δ`/`ø`/`-7`), `>=8%` Continental `H`/`B` visual renders mapped to canonical targets.
  - `<fb>` (`>=4%` Baroque/continuo): multi-row stacks (`6/4`, `7/#5/3`), chromatic slashes/accidentals, extenders (`6___`).
  - `<tempo>`: graphic metronome & metric-modulation equations (`♩ = 120`, `♩. = 66`, `♩ = ♩.`, swing `♫ = ♩³♪`), 0 note hallucinations.
  - `<sys_lyr>` & `<reh>` (native 259-byte UTF-8): `>=25%` vocal/choral & `>=15%` `<tempo>`/`<dir>` with Latin-Extended/Nordic/Baltic/Slavic diacritics (`ä/ö/ü/õ/é/ñ/ł/ž/å/ø/æ`), `>=5%` bilingual stacked verses & 3–4+-verse melismatic stacks (`___`, hyphens, `‿`); `<reh>` `50%` letters / `35%` boxed bars / `15%` circled numerals. Include pure instrumental `layer_mask=15` true-negatives.
  - **`[P1]` Non-Latin script quota:** `>=6%` of vocal/choral `<sys_lyr>` covering **Cyrillic** (Russian/Ukrainian/Bulgarian), **Greek**, **CJK** (Japanese/Chinese/Korean), and **RTL** (Hebrew/Arabic), plus European typographic ligatures/punctuation (`ß`, `œ`, `„…“`, `«…»`, `—`) across `<dir>`/`<tempo>`/`<sys_lyr>`.
- **`[P0]` Negative Controls (`neg_control`):** **`2.0–3.5%`** (`<=4.0%` hard cap), `bekerns=[]`, `layer_mask=15`, `50/50` clean/photo, 0 pencil markup, `>=80%` of `(H,W)` buckets (`25–40%` landscape): `<=35%` blank staves (1–16 staves, hand-ruled, aged/skewed), `<=35%` prose/titles/covers/programs, `>=30%` **hard confounders** (lined/grid notebooks, chord-diagram/lyric-only sheets, tables/diagrams, unreadable glare/blur).

---

## Axis 2 — Page Layout, Engraving & Pre-Engraved Coverage

### 2.1 Live Re-Renderers vs. External Pre-Engraved (`[P1]`, Printed Split = `100%`)
- **Live re-renders (`65%` of printed, `60/30/10` internal):** `39%` Verovio / `19.5%` MuseScore 4 / `6.5%` OSMD (live LilyPond = Phase-2). Preserve `<musicalTextFont>` & `MScoreBC` across 6 MuseScore + 5 Verovio fonts.
- **External pre-engraved (`35%` of printed, `[P0]` 0 MuseScore/Verovio mislabels):** `12%` 19c–20c commercial metal plates (Breitkopf, Peters, Schirmer, Boosey, Ricordi, Dover via `PDM 1.0`/`CC0`, 50/50 EU/US) · `13%` LilyPond (Mutopia `CC0`/`PD` + DeepScoresV2 `CC-BY-4.0` 5 fonts incl. `lilyjazz`) · `10%` Dorico/Sibelius/Finale/Capella (PDF `/Creator`/`/Producer`-verified `PD`/`CC0`/`CC-BY`; `DoReMi` quarantined until explicit dataset license exists).

### 2.2 Layout Geometry, Page Positions & Structural Edge Cases (`[P1]`)

| Dimension | Target / Cap | Details |
|---|---|---|
| **Margins & Orientation** | `3–18%` margins; `30–38%` landscape | `tight`/`normal`/`loose` spacing; intra-page mixed vertical gaps (tight piano + wide vocal/chord); metric sizes (`a4/a5/b4/folio`). |
| **Continuation & Page Position** | `>=50%` `p.>1`; `>=40%` `p.1` indent | `p.>1`: no title, active key/time/clef, `m>1`, dangling cross-page ties/slurs/hairpins/voltas; `p.1`: crowded title/composer/dedication/tempo headers; final stubs. |
| **Token, Bar & Rest Tails** | `>=5%` short; `>=5%` dense; `<=8%` crops | Short `1–2` sys (`<150` tok), dense `2,500–3,950` tok (`p95>=2,200`), partial 1–3-sys user screenshots (`W/H∈[1.8,5.0]`), `1–2` vs. `8–12` bars/sys, `>=70%` rests vs. `>=90%` 16th/32nd runs. |
| **Cutaway, Scale & TAB** | `>=3%` cutaway | `min_staves < max_staves` (`align_cutaway_staves`); intra-system `60–75%` solo staff above `100%` piano (**in-GT**); coupled Standard+Guitar/Bass TAB (standard in-GT, TAB excluded until P2). |
| **Breaks, Reductions & Connectors** | Active across ensemble pool | Mid-system horizontal Coda gaps; piano-conductor reductions w/ inline cue labels (`"Fl."`, `"Tpt."`, `"Tutti"`); `{`/`[`/sub-brackets, broken vocal/piano barlines, Mensurstrich. |
| **Cautionary, Prose & Density** | `>=2%` caut; `>=1.5%` split; `>=2%` prose | End-of-system cautionary changes (non-duplicated); split anacrusis; mixed textbook prose (`25–75%` prose); `<=8%` pocket (`>=12` st.) + `>=5%` large-print (`1–3` st.). |

---

## Axis 3 — Era Balance, Handwriting & Writing Implements

### 3.1 Unified 18c–21c Era Floors & Caps (`[P0]`)
- **Real HW (GOLD, IIIF, Noisy-Student, Stitched):** **`<=18c <= 45%`**, **`19c >= 20%`**, **`20c–21c >= 35%`** (computed over known-era rows; **`era=unknown <= 5%`** hard cap). Actively down-weight saturated 18c pockets during GOLD/IIIF harvests.
- **Synthetic HW (`hw-score-sim`):** **`50–65%` 20c–21c modern presets** (`<=65%` cap protects 18c–19c historical HW). Evaluate realism on **both** RISM 18c–19c and All-Centuries Pure-HW pools (0 printed leaks).

### 3.2 Implements, Substrates, Ductus & Edits (`hw-score-sim`, `[P1]`)

| Dimension | Status & Caps | Coverage |
|---|---|---|
| **Implements & Nibs** | Mostly built | Quill/iron-gall, fountain, ballpoint, gel, graphite (`HB`/`2B`), fineliner, chisel Sharpie; `>=10%` each hairline (`<=1.2px`), chisel (`3:1–5:1`), bold (`>=3px`); decoupled ink-vs-staff fade. |
| **Substrates & Rastrum** | Built (binders/bleed: see §4.3) | Multi-mode `L*a*b*` paper + decoupled ink warmth; `>=15%` 20c–21c pads (green/cyan/faint-gray, lined/grid/freehand); unused inter-system/trailing pre-ruled staves (non-GT, never whole-rests); rastrum 5-nib wobble vs. single-line drift; inter-staff collisions & right-margin extensions; iron-gall corrosion/pinholes (`<=10%`). |
| **Allographs & Shorthand** | Built / small tweak | Right-margin *custodes*, H-shaped C-clefs, reversed-hook/Z quarter rests, single-digit meters (`3`, `2`), octave-doubled keys, omitted continuation clefs/keys; handwritten `%`/`//` ditto & *colla parte* (`c.B.`, `come sopra`, `unis.`). |
| **Morphology & L3 Scripts** | Small tweak | Fast slash/tick heads, crescent hollow heads, curved beams, wrong-side stems, floating beams/flags, stacked seconds, displaced accidentals; 18c–19c cursive/Kurrent vs. 20c ALL-CAPS copyist hand-lettering. |
| **Ductus, Multi-Scribe & Edits** | `<=6%` scratch; `<=5%` edits | Bidirectional slant (`>=15%` `|12°–28°|`, left-hand palm smear), draft vs. fair-copy, multi-scribe copyist + red/blue crayon & `Vi-de` marginalia, white-out/paste-overs/erased ghosts (excluded from GT). |

- **`[P2]` Stretch (`<=3%` combined):** Digital stylus / dark-mode tablet (`#121212`), whiteboard/chalkboard photos, beginner lettered/color-coded noteheads.

---

## Axis 4 — Resolution, Capture & Physical Degradation

### 4.1 DPI, Scale & Legibility
- **`[P1]` 4 DPI buckets:** `115–145` (`<=15%`, strictly `<=4` staves), `150–185` (`30%`), `190–240` (`35%`), `250–300` (`20%`); `0` `>300 DPI` waste; `[P0]` `max_width <= 2480`.
- **`[P0]` Staff-space floor:** `min_staff_space_px >= 6.5` on **raw renders**; downscaled/pocket pages down to **`4.5 px` at `sp@1024`** (`p10≈5, p50≈7, p90≈14–15 px`, `[P1]` `|log(ratio)| <= log(1.25)`).
- **JPEG:** Stored shards `q ∈ [72, 92]` (`4:2:0`, varied resampling); phone-photo/online-aug tail `<=5%` WhatsApp/messaging `q ∈ [40, 70]` + `enable_double_jpeg` (`q < 65` strictly `<=3%`).

### 4.2 Unified 65/35 Photo/Clean Parity & Zero-Double-Deg Guard (`[P0]`)
- **Effective phone-photo rate (enforced globally AND per clean-source domain):** `p_eff = p_off + (1 - p_off) * p_on ∈ [0.55, 0.68]` (`<=0.70` cap; target `65/35`; `p_on ∈ [0.60, 0.65]` when `p_off = 0`).
- **Zero-double-degradation:** `100%` offline `photo-degrade.exe --cpu` outputs end in `*_photo.jpg` (`0` double-deg rows; `0` false `_PRE_DEGRADED_RE` skips); **never** apply `do_archival` on real archival manuscripts or aged `hw-score-sim` pages.

### 4.3 Real-World Capture Artifacts & Upper-Bound Caps (`[P1]`, 8/14 built in `doc-photo-degrade`)

| Artifact | Target Band | Hard Cap | Notes |
|---|---:|---:|---|
| Edge occluders (clips, stand ledge, fingers) | `8–10%` photo | `<=10%` (`<=4%` heavy) | `0 px` overlap with `frame_notation_bbox` (+4 px) |
| Laminated / sleeve specular glare | `6–10%` photo | `<=10%` | Residual ink contrast `>=8%` |
| Open-book gutter / spiral / 3-ring binder | `8–12%` photo | `<=12%` | Opposite-page sliver `<=8%` width, non-GT |
| Stage/pit lighting, CCT cast & phone shadow | `12–15%` photo | `<=20%` | `enable_awb`, `enable_phone_shadow`, vignette |
| Multi-gen Xerox / photocopy | `6–10%` | `<=10%` | `PhotocopyXerox` + 1-bit threshold tweak |
| Oblique stand keystone (`>12°`) + screen moiré | `3–5%` photo | `<=5%` | Content-safe homography; 90°/180° orientation gate |
| Non-GT performer pencil/highlighter on printed | `6–10%` printed | `<=10%` | Non-text graphics only (preserves L3 parity) |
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

---

## Axis 5 — Statistical Distribution, Alignment & Hygiene

### 5.1 Sampling, Dedup & Anti-Collapse
| Gate | Tier | Rule |
|---|---|---|
| **Anti-Collapse** | `[P0]`/`[P1]` | Feature std ratio vs. real reference: `variance_ratio >= 0.35` (`[P0]`) / `∈ [0.85, 1.25]` (`[P1]`); `within_page_std_ratio >= 0.60` (`[P0]`) / `>= 0.85` (`[P1]`). |
| **Concentration Caps** | `[P0]`/`[P1]` | Corpus-wide composer `<=15%` & work `<=5%` (`[P0]`); `<=8` visual variants/`canonical_xml_sha256`, per-`source_score <=0.5%`, train/val MinHash near-dup `<1%` (`[P1]`). |
| **Split & Hash Dedup** | `[P0]` | Group train/val by `(canonical_xml_sha256, work_id, manuscript_id/scribe_id)`; perceptual pHash/dHash dedup across train/val/eval (incl. `real_hw_pseudo` & `neg_control`). |
| **Post-Sampler Audit** | `[P1]` | Audit Axis 1/3/5 quotas on the post-sampler stream; cap per-epoch repeats `<=4×`/unique image and `<=8` stitched pages/unique strip. |
| **Shortcut Probe** | `[P1]` | `NMI(visual_bucket; domain \| layer_mask \| neg_control) <= 0.15`; 5-fold linear probe AUC from `(W/H, mean_Lab, border_frac)` `<= 0.65`. |

### 5.2 Alignment, Canonicalization, Pixel & Drift Guards (`[P0]` unless noted)
- **Cross-Modal Image↔GT Alignment:** On `real_hw_gold`, `pre_engraved`, `real_hw_stitched`: visual system/staff count matches `bekerns`, non-blank ink when `bekerns != []`, `0` unsliced multi-page or off-by-1 drift.
- **Canonicalization & Conflict Precedence:** Pin one `bekern_canon` version with `100%` idempotency (`canon(y) == y`); resolve identical/near-identical image GT collisions by `real_hw_gold > real_hw_stitched > real_hw_pseudo`; `0%` train/val/eval constituent strip overlap in `real_hw_stitched`.
- **Pixel-Decode Hygiene:** `0` corrupt/truncated images, `0` unbaked EXIF orientation `≠ 1`, `0` uncomposited RGBA PNGs.
- **Pseudo-Label Drift Guard:** `real_hw_pseudo <= 15%` (see §1.1), `0` recursive pseudo-on-pseudo, strict `min_mtp_acc >= 0.93` & `min_logprob >= -0.09`; `[P1]` rare-token retention audit (accidentals/tuplets/grace) vs. human HW.
- **Layer-3 Non-Poisoning:** `layer_mask=15` iff all 6 L3 tags rendered (else `14`); `<schema:full>` on `bekerns[0]` only; `0` OOV; `100%` FSA; `<=3,950` tok/head; decorative text overlays `0.0`; XML sanitizer active.

---

## Axis 6 — Governance, Ownership, Schema & Gate Index

### 6.1 Commercial & Leakage Hygiene (`[P0]` — 4-Line Rule)
1. **Allowlist only:** `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`; reject unknown licenses by default.
2. **Hard quarantine:** `cvc-muscima` (`CC-BY-NC`), `debussy-omr`/BnF Gallica, `openewld` (unless composer+lyricist death `<=1950`), `DoReMi` (no dataset `LICENSE`), `rism-pdm-hw-intl` incipits, corrupted `hw-sim-train-v03-clean/stage2_strips`.
3. **20c PD gate:** Composer death `<=1950` or verified `Traditional/Folk/Hymn` with XML `<creator>`/`<rights>` clean of `©`/`Copyright`/`All Rights Reserved`.
4. **Zero eval leakage:** `Global EvalBlocklist` (composer+title + interval/rhythm n-grams: `n>=12` w/ `>=4` distinct non-monotonic intervals OR `>=3` rare `n=10`) across `suite31_hw` (45p), `NorthStar v0.2` (excl. `neg_control`), `gate20`, `mozart-k458`.

### 6.2 Component Ownership & 14-Field Canonical Row Schema
- **Ownership:** `score-render`/Verovio/OSMD (§1.1–1.4, §2, §4.1) · `hw-score-sim` (§3, §5.2 overlays) · `doc-photo-degrade` (§4.1–4.3) · `harvest_*`/GOLD/Pre-Engraved (§1.4 NC, §2.1 plates, §3.1 real-HW, §5.2 alignment/pseudo, §6.1–6.2) · `uni_omr.py` (§1.1 mix, §4.2/4.4 online aug/ramp, §5.1 repeats) · `mscz-rs` (§1.2–1.4 `bekern-full`, §2.2 cutaway, §5.2 `bekern_canon`/FSA) · `audit_hw_variance.py` (§5–6.3 CI).
- **Canonical Row Schema (`[P0]` on new rows; legacy aliases supported):** `image`, `bekerns`, `layer_mask` (`15|14|0`), `domain` (`printed|pre_engraved|hw_sim|real_hw_gold|real_hw_pseudo|real_hw_stitched|neg_control`), `license`, `source_id`, `xml_ref` (`{sha256, xml_entry, page:[i,n], measures:[[s,e],...]} | null`), `generator` (`<family>@<ver>`), `capture` (`clean|photo`), `era` (`<=18c|19c|20c_21c|unknown`), `style`, `purpose`, `tier`, `orientation` (`portrait|landscape`). *(One deduplicated `.musicxml.gz` sidecar per `xml_ref.sha256`.)*

### 6.3 6-Axis Pre-Training Gate Index (`audit_hw_variance.py --strict`, `< 50s` CPU / 60k rows)
*(Single source of truth for numbers lives in Axes 1–6.2 above; this index maps every rule to its CI exit behavior.)*

| Axis | `[P0]` Hard Blocker (`--strict` Exit 2) | `[P1]` Tracked Quota (`--strict` Warn) |
|---|---|---|
| **1. Musical & L3** | `<harm>` rate & regex hygiene, Unicode NFC normalization on all `<schema:full>` text spans, `neg_control` band & empty `bekerns` (§1.4). | §1.1 volume tables, §1.2 notation breadth, §1.3 transposition/doubling, §1.4 L3/UTF-8, Non-Latin script quota (`>=6%` Cyrillic/Greek/CJK/RTL + typographic ligatures/punctuation), hard NC confounders. |
| **2. Layout & Engravers** | `0` MuseScore/Verovio mislabeled in `pre_engraved`, valid dims (§2.1). | §2.1 `65/35` printed split, §2.2 geometry/continuation/tails/cutaway/heterogeneous-scale/TAB. |
| **3. Era & HW** | Real-HW & synth-HW era floors/caps + `era=unknown <=5%` (§3.1). | §3.2 implements, substrates, allographs, morphology/scripts, edits (`[P2]` `<=3%`). |
| **4. Resolution & Capture** | Raw/downscaled staff-space floor, `max_width`, `p_eff` (global & per-domain), `*_photo.jpg`, `0` double-deg, `0` false `_PRE_DEGRADED_RE` skips, `0` `do_archival` on real/aged HW (§4.1–4.2). | §4.1 DPI/`sp@1024`/JPEG tail, §4.3 15 capture artifact bands/caps, §4.4 curriculum ramp. |
| **5. Distribution & Hygiene** | `variance_ratio`/`within_page_std_ratio` hard floors, corpus-wide composer/work caps, group split + pHash/dHash dedup, cross-modal alignment, `bekern_canon` idempotency, strip overlap `0%`, conflict precedence, pixel hygiene, pseudo cap/gating, L3 non-poisoning (§5.1–5.2). | §5.1 anti-collapse target bands, variant/`source_score`/MinHash/repeat caps, visual-shortcut `NMI`/AUC probe, §5.2 pseudo rare-token retention. |
| **6. Governance** | 4-line commercial/quarantine/PD/eval-leakage rule + 14-field Canonical Row Schema (§6.1–6.2). | `.musicxml.gz` sidecar coverage (§6.2). |
