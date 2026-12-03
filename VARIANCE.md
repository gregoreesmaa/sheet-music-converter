# VARIANCE.md — Training Data Variance & Era-Coverage Engineering Standard

This document is the **mandatory, enforceable data-variance specification** for all OMR training, synthetic-generation, real-corpus harvesting, and re-render pipelines in `sheet-music-converter` (and companion repos `hw-score-sim`, `doc-photo-degrade`, `mscz-rs`). It consolidates every user-mandated variance requirement across eras, visual domains, resolutions, layouts, musical idioms, Layer-3 annotations, manual corrections, and anti-collapse gates.

> **Core Rule:** No new dataset shard, manifest, or flagship training iteration may be promoted to training unless it satisfies the **Mandatory Pre-Training Variance Gate Checklist (§6)**.

---

## 1. Era & Century Coverage Mandate (18c, 19c, 20c, 21c)

Our OMR model must generalize seamlessly across **all four centuries of music notation**, with explicit protection against 18th-century archival over-representation. **19th–21st-century material MUST be strongly represented** in every real, synthetic, and printed pool.

### 1.1 Handwritten Pools (Real HW, Unlabeled HW & Synthetic HW)
| Era | Target Share (All-Centuries Real / Realism Pools) | Target Share (Synthetic HW `hw-score-sim`) | Visual & Material Characteristics |
|---|---:|---:|---|
| **18c–19c Historical Archival** | `<= 65%` (balanced 18c Baroque/Classical + 19c Romantic/late-19c) | `<= 50%` | Iron-gall / sepia / carbon ink, rastrum-ruled & laid rag paper, archival scans, verso bleed, foxing, dense orchestral/chamber/choral/piano autographs & copyist scores |
| **20c–21c Modern Handwritten** | **`>= 35%`** (mandatory floor) | **`>= 50%`** (mandatory floor) | Graphite pencil (`modern_pencil_hb`: 2B/HB grainy strokes, eraser smudge, palm smear), blue/black ballpoint & gel pen (`modern_ballpoint_blue`, `modern_ballpoint_black`: uniform round nib, ink globs, bright-white looseleaf/spiral/3-hole manuscript paper), bold felt-tip/fineliner jazz & lead-sheet charts (`modern_fineliner_jazz`), rehearsal-annotated cream/white scores (`modern_rehearsal_annotated`), wood-pulp buff / photocopy / ivory paper, lined/spiral/stave notebooks |

- **20c–21c Real-HW Sourcing Rules (Commercial-Clean Only):**
  - Early-20c modernist & late-romantic manuscripts (`1900–1950`, composer death `<= 1950`: e.g. Bartók, Rachmaninoff, Ravel, Elgar, Mahler, Gershwin, Holst, Webern, Scriabin) from `PDM 1.0`/`CC0` archives (Polona, e-manuscripta, SLUB, BSB, ÖNB, NYPL PD, RISM).
  - 20c–21c open-license folk-song field notebooks, choral/hymn books, brass/wind band parts, ragtime/early-jazz lead sheets, conservatory harmony/counterpoint notebooks, stage/silent-film cue sheets, and contemporary 21st-century open datasets (`CC0`/`PDM 1.0`/`CC-BY-4.0`/`MIT`/`Apache-2.0`; strictly excluding `CVC-MUSCIMA`/`CC-BY-NC` and BnF Gallica).
  - **Sim-to-Real Parity Rule:** All `hw-score-sim` realism benchmarks and adversarial classifier rounds MUST evaluate against an **All-Centuries Stratified Realism Reference Pool** covering 18c, 19c, 20c, and 21c equivalently — never 18c–19c alone.

### 1.2 Printed Engraving Eras (19c–21c)
- **19c Classical & Romantic Plates:** Real scanned 19th-c. plate engravings (`MALerLab/ossq-omr`, CC0/MIT) plus classic serif/plate engraver styles (`Emmentaler`, `Gonville`, `Leipzig`, `FreeSerif`, `Libertinus Serif`).
- **20c Standard Publishing & Jazz / Lead-Sheet Engravings:** Modern commercial-plate styles (`Bravura`, `Leland`, `Finale Maestro`-class) AND 20c jazz / Real-Book / Broadway styles (`MuseJazz`, `MuseJazz Text`, `Petaluma`, `Carlito`, slash-chord/lead-sheet layouts).
- **21c Digital Engravers (Multi-Renderer Mix):**
  - **Verovio `6.4.1`** (`60%` printed): 5 SMuFL fonts (`Leipzig`, `Bravura`, `Petaluma`, `Gootville`, `Leland`), dynamic version recorded via `tk.getVersion()`.
  - **MuseScore 4** (`30%` printed, `score-render` batch `-j`): 6 valid engraving fonts (`Leland`, `Bravura`, `Emmentaler`, `Gonville`, `Petaluma`, `MuseJazz`) × 6 text fonts (`Edwin`, `FreeSerif`, `Libertinus Serif`, `Carlito`, `MuseJazz Text`, `Bravura Text`).
  - **OSMD / VexFlow** (`10%` printed, single-page `<= 32` bars): `default` / `compact` / `compacttight` layouts across `Bravura`/`Gonville`/`Petaluma` with parameterized `deviceScaleFactor`.
  - *(LilyPond remains opt-in / Phase-2 once deterministic Scheme per-system break dumping and Layer-3 text parity are verified.)*

---

## 2. DPI, Scale & Resolution Variance

Never render all data at a single fixed DPI or staff size, and never waste storage on `350–600 DPI` pixels that get downscaled away.

### 2.1 Four Explicit Render DPI Buckets
| Bucket | Target Share | Guardrails |
|---|---:|---|
| **`115–145 DPI`** | **15%** | Restricted to sparse `<= 4`-staff scores & non-A5 pages only |
| **`150–195 DPI`** | **30%** | General portrait & landscape |
| **`200–250 DPI`** | **35%** | General portrait & landscape |
| **`260–300 DPI`** | **20%** | Dense multi-staff, small-staff, and fine-detail scores |

### 2.2 Legibility, Staff-Space & Compression Contracts
- **Hard legibility floor:** `min_staff_space_px >= 6.5` on every rendered page (reject or re-render at higher DPI/scale if violated).
- **Storage ceiling:** Downscale to `max_width <= 2480` (for raw archive/photo-degrade outputs) and `max_dim <= 1536` (for packed training shards) **before** JPEG encoding.
- **Real staff-space distribution parity (`sp@1024`):** Staff-space height at `1024px` long edge MUST match real score distributions (**`p10 = 5 px`, `p50 = 7 px`, `p90 = 14–15 px`**; `|log(sp_scale_ratio)| <= log(1.25)`).
- **Resampling & codec variance:** Vary downscale interpolation kernels (`LANCZOS`, `AREA`, `BILINEAR`) and JPEG quality **`q ∈ [72, 92]`** with **`4:2:0`** chroma subsampling.
- **Continuous scale variance during training:** Fixed `(H, W)` GPU buckets (`896`, `1024`, `1152`, `1280`, `1408`, `1536` across 16 portrait/landscape aspect buckets) prevent cuDNN/CUDA fragmentation stalls, while continuous scale variation inside the canvas is guaranteed by varying engraver `scale` (`30–50` Verovio; `14–22` LilyPond), `photo-degrade` framing (`0.72–1.0×`), and online perspective/zoom/margin crops.

---

## 3. Capture, Phone-Photo & Anti-Variance-Collapse Laws

### 3.1 Clean Scan vs. Phone-Photo Split
- **Target capture split across both printed and synthetic HW corpora:** **`65%` phone-photo / `35%` clean scan** (for Phase-1 `--full` churn where online photo aug also runs, offline `photo-degrade.exe --cpu` is applied to `>= 30%` printed, `>= 20%` HW, and `50%` `neg_control`, with online phone-photo augmentation bringing effective training exposure to `>= 65%` phone-photo).
- **Mandatory CPU invocation:** Always invoke `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo` (never omit `--cpu` on GPU hosts; never double-degrade).
- **Online phone-photo augmentation parity:**
  - Clean **real-HW** pages receive online phone-photo augmentation at **`p >= 0.60`** (staff-preserving perspective, tilt-shift defocus, fold crease, shadow/vignette, highlighter, JPEG round-trip).
  - Clean **`neg_control`** pages receive phone-photo degradation at **`p = 0.50`** with **zero** synthetic notation markup.
  - **Strict double-degradation guard (`_is_pre_degraded_path`):** Every offline degraded image MUST carry the `*_photo.jpg` suffix so `uni_omr.py` detects pre-degraded files automatically and never double-degrades them (while clean `hw-sim` shards MUST NOT falsely match `_PRE_DEGRADED_RE` and bypass FDA/AdaIN/photo aug).
- **Real-world manual corrections & clutter (both printed & HW):**
  - **Composer scratch-outs & ink deletions:** Cancelled-ink simulation (`_apply_composer_scratchouts`) renders phantom notehead/stem fragments cancelled by diagonal cross-hatching, zig-zag strikethroughs, or smudged ink blotches *without* adding them to ground-truth `bekern`.
  - **Performer pencil & highlighter clutter:** Translucent graphite annotations (circled accidentals/dynamics, underlines, rehearsal brackets/arrows, bowings `V`/`Π`, breath commas) and yellow/pink/green highlighter bands on printed pages without polluting ground truth.

### 3.2 Quantitative Anti-Variance-Collapse Gates (`hw-score-sim` & Realism Pools)
To prevent synthetic generators from collapsing to a narrow "average" look that fools only a single mean statistic:
- **Feature covariance spread:** **`variance_ratio ∈ [0.85, 1.25]`** (`tr(Cov_sim) / tr(Cov_real)` in realism probe embeddings; `< 0.50` warns, `< 0.35` hard-fails).
- **Within-page texture/ink variation:** **`within_page_std_ratio >= 0.85`** target (`< 0.60` triggers hard diagnostic warning across probes `C`–`C6` — catches overly uniform/flat synthetic pages).
- **Multi-mode paper `L*a*b*` chroma & decoupled ink warmth:** Avoid single-mode cool-pale smooth washes; span warm amber/sepia rag parchment, laid-paper micro-grain, neutral cream/ivory, buff wood-pulp, photocopy grey, and bright-white modern stock, with ink warmth/hue decoupled from paper chroma.
- **Bidirectional ductus slant:** Include both upright/back-slanted and forward-slanted handwriting ductus across note stems (including beamed stems — never cap stem slant at `0°` or narrow `±2.8°`).
- **Organic scanner borders & page framing:** Vary natural scanner bed/dark-desk borders, tight crops (clamped to quiet margin minus `>= 3 px` safety buffer so notation never leaves the frame), and inset desk padding (`0.8–4.5%` of min-dim).
- **Orientation parity:** Maintain **`~30–38%` landscape** / `62–70%` portrait across both printed and handwritten pools (never 100% portrait).

---

## 4. Layout, Engraving, Musical & Layer-3 Variance

### 4.1 Page Geometry, Margins & Spacing Stress
- **Margins:** Vary across **`3%–18%`** independently across pages.
- **Horizontal & vertical spacing stress:** Explicitly vary **bar count per system**, inter-note spacing, inter-bar spacing, and inter-system spacing across **`tight` / `normal` / `loose`** presets (`spacingLinear` / `spacingNonLinear` in Verovio; `default` / `compact` / `compacttight` in OSMD; `spacing_jitter` / `bar_width_var` / `end_bar_cram` in `hw-score-sim`).
- **Metric page sizes:** `a4`, `a4_land`, `a5`, `a5_land`, `b4`, `folio`, and explicit `216x279` (mm — never bare `letter`).
- **Multi-page position coverage:** Explicitly sample **opening pages (`p.1`)**, **interior continuation pages (`p.2..N-1`)**, and **final stub pages (`p.N`)** — never page-1-only datasets.

### 4.2 Typography & Engraving-Font Hygiene
- Cycle all 6 MuseScore engraving fonts (`Leland`, `Bravura`, `Emmentaler`, `Gonville`, `Petaluma`, `MuseJazz`) × diverse text fonts (`Edwin`, `FreeSerif`, `Libertinus Serif`, `Carlito`, `MuseJazz Text`, `Bravura Text`) and all 5 Verovio SMuFL fonts (`Leipzig`, `Bravura`, `Petaluma`, `Gootville`, `Leland`).
- **CRITICAL font-preservation rule:** Text-font sweeps MUST NEVER overwrite `<musicalTextFont>` or `MScoreBC` (figured bass font).

### 4.3 Instrumentation, Staff Count & Rare Musical Idioms
Every full-scale printed + HW mix must cover the full breadth of music notation:
- **Staff count (`1–10` staves):**
  - `1`-staff solo / lead sheets / extracted instrument parts.
  - `2`-staff dense piano / keyboard solo (chords, tuplets, pedaling, `8va`/`8vb`, repeats/voltas, cross-staff beaming).
  - `3`-staff PVG (piano-vocal-guitar) & Lieder (dense `<sys_lyr>`, dynamics, slurs).
  - `4`-staff string quartets & SATB choir — explicitly including **omitted-clef continuation systems** on interior pages/systems.
  - `5–10`-staff choral, chamber, wind/brass band, and conductor/orchestral scores (transposing mixed keys, rehearsal marks `<reh>`).
- **Rare clefs, meters & notation idioms:**
  - Rare clefs: **`C-1` (soprano), `C-2` (mezzo-soprano), `C-3` (alto), `C-4` (tenor), `F-3` (baritone), `G-2-8va`, `G-2-8vb`, `TAB`, percussion (`clef-p-2`)**.
  - Rare/asymmetric meters (`5/4`, `7/8`, `4/2`, `3/2`, `9/8`, `12/8`), pickup/anacrusis bars (`implicit="yes"`), mid-bar clef/key/meter changes, double sharps/flats, grace notes, ornaments, tuplets, microtonal/extreme keys.
- **Slurs vs. Ties Visual & Musical Fidelity:**
  - Maintain clean, distinct supervision for **ties** (`tie-start`/`tie-stop` per notehead, including individual chord tones) vs. **slurs** (`slur-start`/`slur-stop` in `v2`; numbered `slur-1..4-open`/`slur-1..4-close` in `bekern-full`).
  - Visually distinguish both in printed engravers AND `hw-score-sim`: ties anchor tightly between adjacent same-pitch noteheads (`±0.42 sp`, flatter inner-chord arch), whereas slurs arch wider outside the full chord/stem envelope across phrases (including cross-system half-arcs).

### 4.4 All 6 Layer-3 Tags (`bekern-full`, `746`-vocab) & True-Negative Balance
All 6 Layer-3 tags MUST be represented with strict visual↔label parity:
1. `<sys_lyr>` — vocal/choral lyrics (multi-verse, melismas, hyphens).
2. **`<harm>` — `6–10%` of printed pages** (hard gate **`harmony_page_rate >= 0.06`**), spanning **all 3 renderers (`60/30/10` Verovio / MuseScore / OSMD)**, diverse chord text fonts (`MuseJazz Text`, `Carlito`, `Edwin`, `FreeSerif`), rich chord qualities & slash `<bass>` inversions (`major`, `minor`, `7`, `maj7`, `m7`, `dim`, `sus4`, slash bass), and **both 1-staff lead sheets AND multi-staff PVG layouts**. Zero rootless chords, zero double-root tokens (`^[A-G](?:##|bb|[#b])?[A-G]`), and zero leaked MusicXML `<kind-value>` enum strings.
3. `<tempo>` — tempo markings and metronome indications.
4. `<dir>` — verbal expressive/performance directions (`<words>`).
5. `<reh>` — rehearsal marks (boxed/circled letters & numbers).
6. `<fb>` — figured bass numerals/accidentals.
- **True-negative Layer-3 balance:** Include genuine instrumental `--full` pages (`has_layer3_text: false`, `layer_mask: 15`) alongside text-rich pages (`has_layer3_text: true`, `layer_mask: 15`) so the model never hallucinates Layer-3 text on pure instrumental scores.

### 4.5 Negative Controls (`neg_control` >= 2.0% Floor)
- Maintain **`>= 2.0%` `neg_control` pages** in full training corpora (and `>= 400` dedicated pages in Phase-1 churn, `domain: "neg_control"`, `layer_mask: 15`, empty target `bekerns: []`).
- Split **50/50** between:
  1. **Blank staves** (empty manuscript/staff paper across varied staff counts, sizes, and margins), and
  2. **Prose / title / libretto / table-of-contents pages** (dense text-only pages with zero music notation).
- Render **50% clean scan / 50% phone-photo (`*_photo.jpg`)** to guard the `4/4 NC PASS` (`NMHR = 0%`) gate.

### 4.6 Musical Styles, Genres & Functional Purposes
Training data MUST NOT over-concentrate on a single genre (e.g., 18c classical chamber music) or a single document purpose (e.g., clean conservatory editions). Every full-scale corpus build MUST cover both **musical style/genre breadth** AND **functional document purposes**:

- **Musical Styles / Genres:**
  1. **Baroque & Early Classical:** continuo / figured bass (`<fb>`), C-clefs (`C-1..C-4`), ornaments, dense contrapuntal voices, chorales.
  2. **Classical & Romantic:** solo keyboard, Lieder / art songs (voice + piano), string quartets & chamber ensembles, orchestral/choral scores, expressive hairpins/tempos/pedaling.
  3. **Jazz, Big-Band, Swing & Real-Book:** chord-symbol lead sheets (`<harm>` with extensions/alterations/slash bass), rhythm-section slash/comping charts, horn/sax/trumpet/vibes/bass/drum parts, jazz/hand-lettered fonts (`MuseJazz`, `Petaluma`, `Finale Broadway`), triplets & heavy syncopation.
  4. **Folk, Traditional, Pop/Rock & Hymnals:** strophic multi-verse lyrics (`<sys_lyr>`), closed- & open-score SATB hymnals, PVG (piano-vocal-guitar) arrangements, guitar TAB + chord symbols, pickup/anacrusis dance tunes.
  5. **20c–21c Contemporary, Film/Stage & Experimental:** asymmetric/changing meters (`5/4`, `7/8`, `11/8`), dense accidentals/chromaticism, rehearsal-lettered pit/studio charts, modern handwritten sketches.

- **Functional Purposes (How Real Musicians Create & Use Scores):**
  1. **Instrumental Performance Parts:** single-staff band/orchestra/jazz parts featuring multi-measure rests (`<multirest>`), `%` bar repeats (`mrep-*`), cue notes, rehearsal letters (`<reh>`), and compact page-turn layouts.
  2. **Conductor / Full Scores:** dense multi-staff vertical systems (`4–15+` staves), transposed parts, omitted-clef/key continuation systems, cutaway/tacet staves, and system braces/brackets.
  3. **Solo Piano / Keyboard & Vocal-Piano (PVG / Lieder):** 2-staff grand staves with cross-staff beaming/voicing/pedaling, and 3-staff voice+piano layouts with aligned multi-verse lyrics.
  4. **Lead Sheets & Rhythm-Section Charts:** single-staff melody + `<harm>` chord changes, slash-rhythm guitar/piano comping bars, walking-bass lines, and drum/percussion charts.
  5. **Choral / Vocal / Hymnal Editions:** 2-staff closed-score SATB and 4-staff open-score SATB with multi-verse strophic lyrics, verse numbers, and melisma extenders.
  6. **Composer Drafts / Working Sketches vs. Copyist Fair Copies:** rapid pencil/ballpoint working manuscripts (uneven bar spacing, scratch-outs, abbreviated headers, margin notes) alongside clean archival/arranger fair copies and rehearsal-marked performer copies (bowings, fingerings, circled dynamics).
  7. **Pedagogical / Study / Method Books:** etudes, scales, fingering/bowing annotations, short numbered exercises, and mixed instructional prose + notation pages.

---

## 5. Commercial Hygiene, Layer-3 Non-Poisoning & Surgical Provenance

### 5.1 Strict Commercial-Clean Positive Allowlist & Zero Eval Leakage
- **Positive allowlist ONLY:** `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0` (with attribution), `MIT`, `Apache-2.0`. Reject unknown licenses by default.
- **Hard-blocked / quarantined sources (NEVER enter commercial training manifests):** `cvc-muscima` (`CC-BY-NC`), `debussy-omr` / BnF Gallica (non-commercial ToS), `openewld` (EU life+70 copyright risk unless composer & lyricist death `<= 1950`), `rism-pdm-hw-intl` (opening incipits only), unverified modern/pop/anime PDMX scores, and barline-corrupted `hw-sim-train-v03-clean/stage2_strips`.
- **PDMX & 20c PD gate:** Require composer death `<= 1950` OR verified `Traditional/Folk/Hymn` with internal MusicXML `<creator>`/`<rights>` inspection rejecting `©`/`Copyright`/`All Rights Reserved` or modern arrangers.
- **`Global EvalBlocklist`:** Enforce exact composer+title blocklists PLUS canonical signed pitch-interval + rhythm n-gram fingerprinting (`n >= 12` with `>= 4` distinct non-monotonic intervals OR `>= 3` rare `n = 10` n-grams) across all 45 `suite31_hw` pieces, `NorthStar v0.2` (excluding `is_negative_control: true`), `gate20`, and `mozart-k458`.

### 5.2 Layer-3 Non-Poisoning (`layer_mask` `15` vs `14`)
- Run the **Pre-Render XML Sanitizer** before rendering AND `assembly-serialize` to strip all `print-object="no"` elements (except timing-bearing `<note>`/`<rest>`).
- On synthetic HW (`hw-score-sim`), hard-pin `chord_symbols_prob = 0.0`, `annotation_persona = "none"`, `overlay_density = 0.0`, `caret_callout_prob = 0.0`, `margin_annotations_prob = 0.0` (assert `counts_by_layer == 0` for unannotated text overlays), and run `assembly-serialize bekern --full` strictly on `hw-score-sim`'s re-exported per-system MusicXML.
- **4-bit `layer_mask` contract:**
  - `layer_mask = 15` (`0b1111`): Full verified Layer-3 visual↔label parity (both text-rich and true-negative instrumental pages).
  - `layer_mask = 14` (`0b1110`): Clear `LAYER_BIT_L3` on legacy `v2`-only pages OR any HW page whose emitted Layer-3 text contains glyphs outside `set(_STROKE_FONT.keys()) | {" "}` or unrendered flattened `<metronome>` text (strip Layer-3 tokens so Layer-3 loss is cleanly masked rather than poisoned).
- Only system `0` (`s00`) carries `<schema:full>`; systems `s01+` MUST strip `<schema:full>`.

### 5.3 Mandatory Per-Row Surgical Provenance
Every newly generated manifest row MUST record full surgical provenance (plus one deduplicated `.musicxml.gz` sidecar per unique `canonical_xml_sha256`) so any future schema/vocab upgrade can re-export exact per-system `.bekern` labels in ~60 seconds without re-rendering PNGs:
- `source_score` (corpus + relative path)
- `source_sha256` (and `canonical_xml_sha256` + `xml_entry` sidecar path)
- `page_idx_1based` (and `n_pages_in_score`)
- `measure_ranges` (`[[m_start, m_end], ...]` in `xml_ordinal_1based_inclusive` indexing)
- `generator_version` (`engraver` + `engraver_version` / `hw_sim_version` / `mscz_rs_commit`)
- `bekern_version` (`"full"` or `"v2"`)
- `era` (`"18c"`, `"19c"`, `"20c"`, `"21c"`, or `"modern_20c_21c"`)
- `style` / `purpose` (when available from metadata or preset, e.g., `"classical_chamber"`, `"jazz_lead_sheet"`, `"band_part"`, `"conductor_score"`, `"pvg_vocal"`, `"hymnal_satb"`, `"composer_draft"`, `"fair_copy"`)

---

## 6. Mandatory Pre-Training Variance Gate Checklist

Every new dataset build or training manifest MUST pass **100% of these checks** before launching GPU training:

| # | Gate | Pass Criterion |
|---|---|---|
| 1 | **19c–21c Era Coverage** | `>= 35%` 20c–21c in all-centuries real/realism HW pools; `>= 50%` 20c–21c presets in synthetic HW; printed spans 19c plates + 20c jazz/standard + 21c multi-renderer (`60/30/10` Verovio/MuseScore/OSMD). |
| 2 | **DPI & Legibility** | All 4 DPI buckets populated (`15% / 30% / 35% / 20%`, zero `> 300 DPI` waste); `min_staff_space_px >= 6.5`; `max_width <= 2480`; `sp@1024` matches `p10≈5px, p50≈7px, p90≈14–15px` (`\|log(ratio)\| <= log(1.25)`); varied resampling kernels & JPEG `q ∈ [72, 92]` `4:2:0`. |
| 3 | **Capture & Double-Deg Guard** | Effective `65%` phone-photo / `35%` clean scan; online phone-photo aug `p >= 0.60` on clean real-HW & `p = 0.50` on `neg_control`; `100%` of offline `photo-degrade.exe --cpu` outputs named `*_photo.jpg`; `0` double-degraded rows; `0` false `_PRE_DEGRADED_RE` skips on clean HW. |
| 4 | **Anti-Variance-Collapse** | `variance_ratio ∈ [0.85, 1.25]`; `within_page_std_ratio >= 0.85` (never `< 0.60`); multi-mode paper `L*a*b*` chroma & decoupled ink warmth; bidirectional ductus slant; `~30–38%` landscape orientation. |
| 5 | **Layout, Fonts & Musical Breadth** | Margins `3%–18%`; `tight`/`normal`/`loose` spacing stress; metric page sizes; 6 MuseScore + 5 Verovio fonts (`<musicalTextFont>` & `MScoreBC` preserved); `1–10` staves (incl. 4-staff SQs with omitted-clef continuations); rare clefs (`C-1/2/3/4`, `F-3`, `G-2-8va/8vb`, `TAB`, percussion) & rare meters; interior & final stub pages included; distinct slur vs. tie tokens & geometry. |
| 6 | **Layer-3 & Negative Controls** | All 6 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`) verified at `>= 0.99` SVG-text parity on smoke gate; `harmony_page_rate ∈ [0.06, 0.10]` across all 3 renderers + 1-staff & PVG; `0%` `<harm>` regex violations; `>= 2.0%` `neg_control` (50/50 blank staves & prose, 50/50 clean & photo); `layer_mask` (`15` vs `14`) strictly enforced. |
| 7 | **Styles & Functional Purposes** | Corpus spans Baroque/Classical/Romantic, Jazz/Real-Book/Swing, Folk/Pop/Hymnal, and 20c–21c contemporary idioms across performance parts (`<multirest>`, `mrep-*`), conductor/full scores, piano/PVG/Lieder, lead sheets/rhythm charts, choral/SATB, composer drafts vs. fair copies, and pedagogical/etude layouts. |
| 8 | **Commercial, Leakage & Provenance** | `100%` positive allowlist (`CC0`/`PDM 1.0`/`CC-BY 4.0`/`MIT`/`Apache-2.0`); `0` quarantined/NC/Gallica rows; `0` `Global EvalBlocklist` or melodic n-gram hits; `0` OOV tokens; `100%` FSA pass & `<= 3950` tokens on both heads; `100%` of new rows carry `source_score`, `source_sha256`, `page_idx_1based`, `measure_ranges`, `generator_version`, `bekern_version`, `era` (+ `style`/`purpose` where available). |
| 9 | **GOLD & Real-HW Harvest Parity (§7)** | Every GOLD matching/slicing batch and normal real-HW harvest (IIIF crawls, Noisy-Student pseudo-label waves, `real_hw_stitched`) passes `audit_hw_variance.py`: per-composer `<= 15%`, per-work `<= 5%`, active 19c–21c era targeting (`>= 35%` 19c–21c real-HW floor), `T4`/`T5`/`T3` + style/purpose stratification, `65/35` phone-photo/clean parity (no double-degradation), and full per-row surgical provenance. |
| 10 | **Instrument Labels, Transposition & Doubling (§8)** | Printed re-renders & synthetic-HW batches include both **transposed** and **concert-pitch** conductor scores (so the model learns concert pitch from cross-part key-signature parity), **single-part scores** with top/edge page-1 instrument headers, and **mid-piece instrument swaps (`<inst-change>` + `<transpose>`)** across brass, woodwinds, saxes, strings, percussion & octave-transposing instruments. |
| 11 | **Non-MuseScore / Non-Verovio Pre-Engraved Coverage (§9)** | Printed training data MUST include pre-engraved scores from outside our own MuseScore/Verovio/OSMD renderers: **Dorico** (e.g., DoReMi `CC-BY-4.0`), **Sibelius / Finale / Capella** (`PD`/`CC0`/`CC-BY` editions), **LilyPond** (e.g., Mutopia `CC0`/`PD`), and **real 19c–20c commercial plate engravings** (Breitkopf, Peters, Schirmer, Dover via `PDM 1.0`/`CC0` archives) — both labelled/GOLD-aligned and pseudo-labeled, `65/35` photo/clean. |

---

## 7. Applying `VARIANCE.md` to GOLD Scores & Normal Real-HW Harvests

`VARIANCE.md` applies **equally** to our **GOLD real-manuscript matching/slicing pipelines** (`match_cross_archive_gold.py`, `align_gold_via_bekern.py`, `harvest_gold_v2.py`) and to every **normal real-HW harvest** (unlabeled IIIF crawls, Noisy-Student pseudo-label waves, and `real_hw_stitched` compositions). Unfiltered archival crawls naturally over-index on 18c Baroque single-composer pockets (e.g., Bach/Telemann/Sammartini copyist sets) and clean flat-bed scans — which directly contradicts our generalization goals unless actively governed.

### 7.1 Era Diversity & Anti-18c Over-Concentration
- **Active 19c–21c targeting:** Every GOLD discovery wave and IIIF real-HW crawl MUST actively target **19c Romantic** (Schubert, Schumann, Mendelssohn, Chopin, Brahms, Liszt, Dvořák, Verdi, Tchaikovsky, Grieg, etc.) and **20c–21c commercial-clean PD/CC0/CC-BY** handwritten manuscripts (early-20c PD composers with death `<= 1950`, folk-song field notebooks, band/choral manuscripts, jazz/lead-sheet sketches, open-license contemporary HW) to achieve and maintain the **`>= 35%` 19c–21c real-HW floor** (and track `20c_21c` separately from `19c` so 19c alone does not hide a 20c–21c blind spot).
- **Avoid 18c Baroque over-concentration:** When ranking GOLD candidates or scheduling IIIF download quotas, down-weight already-saturated `<=18c` composers/archives once `<=18c` exceeds `65%` of the active real-HW pool.

### 7.2 Instrumentation, Style & Purpose Stratification + Hard Concentration Caps
- **Priority tier stratification:** Actively prioritize underrepresented multi-staff and high-leverage tiers in GOLD ranking and IIIF crawling:
  - **`T4`** — 4-staff string quartets & SATB open-score chamber/choral manuscripts (including omitted-clef continuation systems).
  - **`T5`** — 3-staff vocal+piano (Lieder/PVG) and 5+ staff choral/orchestral/band full scores.
  - **`T3`** — 2-staff dense piano / keyboard autographs and fair copies.
  - **Style & purpose breadth:** Actively sample beyond 18c classical chamber parts into **band/orchestral full scores, jazz/lead-sheet charts, folk/hymnal/liturgical books, vocal/choral scores, and pedagogical/educational manuscripts** (both rapid composer drafts and clean copyist fair copies).
- **Hard diversity caps (enforced per harvest batch & pre-merge):**
  - **Per-composer cap:** **`<= 15%`** of any GOLD or real-HW harvest batch (flag & cap before promotion if any single composer exceeds `15%`).
  - **Per-work cap:** **`<= 5%`** of any GOLD or real-HW harvest batch (prevents a single 80-page opera or symphony manuscript from dominating a harvest).

### 7.3 65/35 Photo/Clean Parity on GOLD & Clean Archival Real-HW
- Clean archival GOLD slices and clean IIIF real-HW scans MUST NEVER collapse to clean-scan-only training exposure.
- Every promoted GOLD or real-HW batch MUST achieve effective **`65%` phone-photo / `35%` clean scan** parity via one of two sanctioned paths:
  1. **Offline paired phone-photo variants:** Generate `*_photo.jpg` variants using `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo` (naming them `*_photo.jpg` so `_is_pre_degraded_path` blocks double-degradation).
  2. **Online phone-photo augmentation:** Apply online phone-photo augmentation at **`p >= 0.60`** on clean archival real-HW rows during training (staff-preserving perspective, defocus, crease, lighting/shadow, JPEG round-trip) — **NEVER** apply `do_archival` double-degradation on top of already-archival real manuscripts.

### 7.4 Mandatory Per-Row Surgical Provenance on GOLD & Real-HW Manifests
Every promoted GOLD or real-HW manifest row MUST record (in addition to `image`/`bekerns`/`source_score`/`measure_ranges` where applicable):
- `era_bucket`: `"<=18c"`, `"19c"`, `"20c_21c"`, or `"unknown"` (never leave silently uncategorized if composer/date metadata exists).
- `instrumentation_tier`: `"T4"`, `"T5"`, `"T3"`, `"other_multistaff"`, or `"single_or_unknown"`.
- `style_bucket`: e.g., `"baroque_classical"`, `"romantic"`, `"jazz_lead_sheet"`, `"folk_hymnal_liturgical"`, `"contemporary_20c_21c"`, `"band_orchestral"`, `"unknown"`.
- `purpose_bucket`: e.g., `"chamber_quartet"`, `"vocal_pvg_choral"`, `"solo_piano"`, `"conductor_full_score"`, `"performance_part"`, `"lead_sheet"`, `"composer_draft"`, `"pedagogical"`, `"unknown"`.
- `orientation`: `"portrait"` or `"landscape"` (verified from `width`/`height`; target `~30–38%` landscape).
- `license`: positive commercial allowlist string (`CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`; strictly zero `CC-BY-NC`, BnF Gallica, or unverified OpenEWLD).
- `archive`: canonical source archive identifier (e.g., `slub_dresden`, `bsb`, `sbb`, `onb`, `loc`, `polona_pl`, `e_manuscripta`, `rism_pdm_hw`).
- `photo_or_clean`: `"photo"` or `"clean"` (aligned with `*_photo.jpg` filename guard).

### 7.5 Mandatory Pre-Merge Variance Audit Gate (`audit_hw_variance.py`)
Before merging **any** GOLD manifest or normal real-HW manifest into a training mix, run:
```bash
.\.venv\Scripts\python.exe tmp-train/mvd/audit_hw_variance.py <manifest1.jsonl> [manifest2.jsonl ...] --out <report.json>
```
Verify and record:
- `0` license allowlist violations (zero `CC-BY-NC`, Gallica, OpenEWLD, or unknown licenses).
- Top-composer share `<= 15%` and top-work share `<= 5%` (or apply stratified subsampling / capping before merge).
- Era (`<=18c` / `19c` / `20c_21c`), instrumentation tier (`T4` / `T5` / `T3`), style/purpose, orientation (`portrait` vs `landscape`), and `photo_or_clean` distributions logged, with the **Actionable Gap Report** feeding directly into the next GOLD & real-HW harvest wave's query priorities.

---

## 8. Instrument Labeling, Transposition vs. Concert-Pitch & Mid-Piece Doubling (`iter20+`)

For exported `.mscz` / `.musicxml` files to play back at the exact sounding pitch in MuseScore — without brittle post-hoc overrides — the model MUST learn instrument identity, transposition, concert-pitch detection, and mid-piece instrument swaps **end-to-end** from training data:

### 8.1 Conductor Scores: Transposed vs. Concert-Pitch Contrast
- **Model-learned concert pitch:** Do NOT hardcode transposition rules on top of model outputs. Instead, train on a balanced contrast of:
  - **Transposed conductor scores (~70% of multi-part transposing scores):** Key signatures differ across parts according to each instrument's transposition (e.g., Bb Trumpet / Tenor Sax `+2` fifths, Eb Alto / Bari Sax `+3` fifths, Horn in F `+1` fifth, Clarinet in A `-3` fifths) → ground-truth emits `<part_name>` + exact `<transpose> <dia> <chr>` (including octave-transposing instruments: Piccolo `+12`, Tenor Sax `-14`, Bari Sax `-21`, Contrabass/Guitar `-12`, Glockenspiel `+24`).
  - **Concert-pitch conductor scores (~30% of multi-part transposing scores):** All parts share the same concert key signature (with or without explicit `"Concert Pitch"` / `"Score in C"` / `"Klingend"` headers) → ground-truth emits `<part_name>` with **no chromatic transposition** (preserving only pure octave shifts where written, e.g., Piccolo/Contrabass/Guitar).
- **Multilingual & abbreviated labels:** Include full names on System 1 and abbreviated names on System 2+ across English, German, French, Italian, and Dutch (`Alto Sax 1` / `A. Sax`, `Trumpet in Bb` / `Tpt. 2`, `Horn in F` / `Cor en Fa`, `Trompete in B`, `Klarinette in A`, `Contrabass` / `Cb.`).

### 8.2 Single-Part Scores (Page-1 Top/Edge Instrument Headers)
- Single-part performance sheets (band, big-band, pit orchestra, chamber parts) routinely print the instrument name at the **top-left / top-edge of page 1** (and as a running header on continuation pages), NOT in the left staff margin.
- Printed re-renders and synthetic-HW part generations MUST include **page-1 top-edge / corner instrument headers** paired with the part's `<part_name>` and `<transpose>` ground truth (covering Bb/Eb/F/A/C/octave-transposing solo parts as well as unpitched percussion/drumset).

### 8.3 Mid-Piece Instrument Swaps / Doubling (`<inst-change>`)
- Woodwind/pit/big-band/orchestral parts frequently codify mid-piece instrument switches (e.g., `"To Flute"`, `"Take Clarinet in Bb"`, `"Switch to Soprano Sax"`, `"Mut. in Cor Anglais"`, `"Back to Alto Sax"`).
- Training data MUST include explicit mid-piece doubling examples (target `>= 2–3%` of single-part & ensemble re-renders / synthetic-HW pages) pairing the printed/handwritten cue text with `<inst-change>` + updated `<transpose> <dia> <chr>` tokens, and `mscz-rs` MUST round-trip both mid-score MusicXML `<attributes><transpose>` and `.mscx` `<InstrumentChange>` / `<transposeDiatonic>` / `<transposeChromatic>` cleanly.

---

## 9. Non-MuseScore / Non-Verovio Pre-Engraved Commercial & Third-Party Engravers

Relying solely on our own MuseScore / Verovio / OSMD renders creates an **engraver-style blind spot** when users photograph or scan scores published by **Sibelius, Finale, Dorico, Capella, LilyPond, or 19c–20c commercial metal-plate publishers** (Breitkopf & Härtel, Edition Peters, G. Schirmer, Durand, Dover, Ricordi). Each engraver has distinct glyph proportions, beam thicknesses, slur tapers, chord-symbol fonts, slash-notation styling, and spacing algorithms.

### 9.1 Required Pre-Engraved Source Families (100% Commercial-Clean Allowlist)
1. **Dorico (`CC-BY-4.0`):** Labelled Dorico-engraved corpora (e.g., **DoReMi** MusicXML + PNGs) — modern commercial engraving geometry, slurs, beams, and dense polyphony.
2. **Sibelius & Finale (`PD` / `CC0` / `CC-BY-4.0`):** Pre-engraved Sibelius/Finale PDFs & paired MusicXML editions (e.g., verified `CC0`/`PD` CPDL choral/ensemble editions, open jazz/band charts, commercial-clean academic datasets; inspect PDF `/Producer`/`/Creator` metadata to tag `engraver_family` accurately).
3. **LilyPond (`CC0` / `PD` / `CC-BY-4.0`):** Pre-engraved LilyPond editions (e.g., **Mutopia Project** `CC0`/`PD` PDFs + sources) — distinct classical engraving proportions and micro-spacing.
4. **19c–20c Commercial Metal-Plate / Lithograph Engravings (`PDM 1.0` / `CC0`):** Real scanned published editions (Breitkopf, Peters, Schirmer, Boosey, Ricordi, etc. from Internet Archive, BSB, SLUB, ÖNB `PDM 1.0` — strictly excluding BnF Gallica & `CC-BY-NC`), capturing authentic punch-engraved typography, ink bleed, aging, and non-digital page layout.

### 9.2 Integration & Provenance Rules
- Every pre-engraved page MUST be tagged with `engraver_family` (`dorico`, `sibelius`, `finale`, `lilypond`, `historical_plate_19c`, `historical_plate_20c`, `other_commercial`), `domain` (`pre_engraved_labeled` or `pre_engraved_unlabeled`), `license`, `era_bucket`, and `photo_or_clean` (paired `65/35` with `photo-degrade.exe --cpu` when clean).
- Labelled pre-engraved scores (MusicXML/MXL paired) enter SFT directly after `0`-OOV `bekern --full` verification and `Global EvalBlocklist` filtering; unlabeled pre-engraved scans enter via Noisy-Student self-training or cross-archive GOLD DP alignment (`align_gold_via_bekern.py`).



