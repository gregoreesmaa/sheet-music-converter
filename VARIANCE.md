# VARIANCE.md — Mandatory Training-Data Variance Standard (v2)

> **Single source of truth** for training-data variance across **all** data pipelines in `sheet-music-converter`: live printed re-renders (`score-render`, Verovio, OSMD), external pre-engraved scores, synthetic handwriting (`hw-score-sim`), real historical & modern handwritten manuscripts (GOLD matches, IIIF crawls, Noisy-Student waves, `real_hw_stitched`), and `neg_control`.
>
> **Core principle:** Every gate is tiered into **P0 (Hard CI Blocker)**, **P1 (Active `iter20` Target Quota — audited & logged)**, or **P2 (Stretch / `iter21+` Backlog — non-blocking)**, with **upper-bound caps** alongside floors so aggressive variance never dilutes clean printed precision (`0.98` F1), faint real-HW recall, or `4/4 NC PASS`.

---

## Axis 1 — Musical Content, Polyphony, Instruments & Layer-3 Semantics

### 1.1 Instrumentation Tiers, Styles & Functional Purposes (Target Volume Distributions)
Every full-page training build targets explicit volume bands across four orthogonal slices (each summing to `100%`):

| Instrumentation Tier | Target % | Musical Style / Genre | Target % | Functional Purpose | Target % |
|---|---:|---|---:|---|---:|
| **`T1_solo`** (`1` staff) | **22–28%** | Baroque / Classical | **25–30%** | Solo Piano / Keyboard | **20–25%** |
| **`T3_keyboard`** (`2` staves) | **25–30%** | 19c Romantic / Art Song | **25–30%** | Performance Parts (`<multirest>`, `mrep-*`) | **18–22%** |
| **`T4_quartet_satb`** (`4` staves, incl. omitted-clef) | **18–24%** | Folk / Traditional / Pop / Hymnal / Liturgical | **15–20%** | Chamber / String Quartet (`T4`) | **15–20%** |
| **`T5_vocal_ensemble`** (`3` or `5–10+` staves) | **22–28%** | **Jazz / Swing / Real-Book / Lead Sheet** | **10–15%** | Vocal / PVG / Lieder / Choral SATB | **15–20%** |
| — | — | 20c–21c Contemporary / Band / Film / Stage | **10–15%** | Conductor / Full Ensemble Scores (`5–10+` staves) | **10–14%** |
| — | — | — | — | Lead Sheets / Rhythm / Slash Charts | **6–10%** |
| — | — | — | — | Pedagogical / Etudes & Composer Drafts | **5–8%** |

**Overall Training Domain Mix (`iter20+` target, sums to `100%`):** `synth_hw` **35–40%** · `real_hw_stitched` **18–22%** · `real_hw_archival + GOLD` **12–16%** · `real_hw_pseudo` **10–14%** · `printed + pre_engraved` **14–18%** · `neg_control` **2.0–3.5%**.

### 1.2 Notation Breadth & Schema-Feasible Quotas (`bekern-full` `746`-vocab + `mscz-rs@8743e68`)
- **Native today (P1 target quotas):**
  - **Polyphony & Cross-Staff:** `>= 15%` multi-voice (`>= 2` active `<voice>` layers/staff), `>= 4%` cross-staff beamed piano/organ (`xstaff-up/down`), exact per-voice duration parity.
  - **Ornaments, Tuplets, Tremolos & Navigation:** `>= 8%` grace/cue notes (`cue`, `grace`, `grace-slash`), `>= 6%` tuplets (`>= 30%` non-triplet/nested `tup-open/close`), `>= 4%` tremolos/arpeggios (`art-tremolo`), `>= 8%` repeats/voltas/`D.C.`/`D.S.`/`Segno`/`Coda`/`Fine`.
  - **Key, Meter, Clef & Register Anti-Collapse:** `<= 45%` `{C, G, F}` keys (`>= 15%` with `>= 4` sharps/flats); `<= 55%` `4/4` (`>= 8%` asymmetric/compound `5/4, 7/8, 6/8, 9/8, 12/8`); `>= 10%` notes on `>= 2` ledger lines; rare clefs (`C-1..5`, `F-3`, `F-5`, `G-1`, `G-2-8va/8vb`, `TAB`, `clef-p-2`); distinct `slur-*` vs. `tie-*`.
  - **Percussion, Slash & Shape-Note Heads:** `>= 3%` unpitched 1–5-line percussion (`lines-1..6`, `nh-x/diamond/slash/triangle/circle-x/square`, 2-voice drumset); `>= 3%` jazz rhythmic-slash comping (`nh-slash` + `<harm>`, zero hallucinated pitches); `>= 2%` diamond/shape-note heads.
- **Visual-Only Distractors (excluded from GT today):** Ossia staves, printed fingerings/bowings/`Ped.`/`8va` (`>= 6%`, verified free of tuplet/`<fb>` confusion), guitar/ukulele chord-box fret grids & strum arrows, every-bar measure numbers (`>= 10%`), plate numbers/footnotes (`>= 15%`, `0` Layer-3 leak).
- **P2 Schema Extensions (non-blocking, do NOT mandate in GT yet):** `<slash>` measure-style spans, polymeter, unmetered cadenzas, `volta-3+`, mid-page `<movement>` resets, microtones.

### 1.3 Instrument Labels, Transposition vs. Concert-Pitch & Doubling (`iter20+`)
- **Model-learned concert pitch (P1):** Never hardcode post-hoc transposition overrides on top of model predictions. Train on a **70/30 contrast** of **transposed conductor scores** (key signatures differ across parts → GT emits `<transpose> <dia> <chr>` incl. octave shifts: Piccolo `+12`, Tenor Sax `-14`, Bari Sax `-21`, Contrabass/Guitar `-12`, Glockenspiel `+24`) vs. **concert-pitch conductor scores** (shared key signatures across parts, with or without `"Concert Pitch"` / `"Score in C"` / `"Klingend"` headers → no chromatic `<transpose>`, retaining pure-octave shifts only).
- **Single-part edge headers (P1):** Include single-part sheets with page-1 top-left/edge instrument headers paired with `<transpose>` GT.
- **Mid-piece doubling (`>= 2–3%` of ensemble/part renders, P1):** Include cue text (`"To Flute"`, `"Take Clarinet in Bb"`, `"Mut. in Cor Anglais"`) paired with `<inst-change>` + updated `<transpose>`.
- *Schema note:* `<transpose>` (`-24..24`) and `<inst-change>` are native today; `<part_name>` (`746 -> 747`, append-only via existing 259-byte UTF-8 text head) + mid-bar `<transpose>` emission land pre-`iter20`.

### 1.4 Layer-3 Text Tags, Multilingual UTF-8 & Negative Controls
- **All 6 Layer-3 tags (`<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`):**
  - `harmony_page_rate ∈ [0.06, 0.10]` on printed renders across all 3 renderers + 1-staff & PVG; `0%` `<harm>` regex leaks (`^[A-G][#b]?...`); include `>= 15%` jazz shorthand (`Δ`/`ø`/`-7`) and `>= 8%` Continental `H`/`B` visual renders mapped to canonical targets.
  - **Multilingual UTF-8 (native 259-byte text head, P1):** `>= 25%` vocal/choral & `>= 15%` `<tempo>`/`<dir>` pages use Latin-Extended/Nordic/Baltic/Slavic diacritics (`ä/ö/ü/õ/é/ñ/ł/ž/å/ø/æ`), `>= 5%` bilingual stacked verses; `<reh>` split `50%` letters / `35%` boxed bar numbers / `15%` circled numerals.
  - **True-negative `layer_mask=15`:** Include pure instrumental pages with `0` Layer-3 spans tagged `layer_mask=15` so the model learns *not* to hallucinate text on bare staves.
- **Negative Controls (`neg_control`, P0):** **`2.0–3.5%`** of training mix (**`<= 4.0%` hard cap**), `bekerns = []`, `layer_mask=15`, `50/50` clean/photo, zero pencil markup:
  - `<= 35%` blank staves (1–16 staves, brackets, hand-ruled, aged/skewed),
  - `<= 35%` prose/titles/covers/lyrics/programs,
  - `>= 30%` **hard confounders** (lined/grid notebooks, chord-diagram/lyric-only sheets, tables/diagrams, unreadable glare/blur).
  - Must span `>= 80%` of `(H, W)` aspect buckets (`25–40%` landscape).

---

## Axis 2 — Page Layout, Engraving & Third-Party Pre-Engraved Coverage

### 2.1 Live Re-Renderers vs. External Pre-Engraved Families (Target Printed Split = `100%`)
- **Live synthetic re-rendering (`65%` of printed pool, `60/30/10` internal split — P1):** `39%` Verovio / `19.5%` MuseScore 4 / `6.5%` OSMD (live LilyPond = Phase-2 opt-in). Preserve `<musicalTextFont>` and `MScoreBC` figured bass across all 6 MuseScore + 5 Verovio fonts.
- **External pre-engraved scores (`35%` of printed pool, non-MuseScore/non-Verovio — P1):** **`12%` 19c–20c commercial metal plates** (Breitkopf, Peters, Schirmer, Boosey, Ricordi, Dover via `PDM 1.0`/`CC0`, `50/50` EU/US) · **`13%` LilyPond** (Mutopia `CC0`/`PD` + DeepScoresV2 `CC-BY-4.0` 5 fonts incl. `lilyjazz`) · **`10%` Dorico / Sibelius / Finale / Capella** (verified `PD`/`CC0`/`CC-BY` editions via PDF `/Creator`/`/Producer`; note `DoReMi` is quarantined until explicit dataset license exists).

### 2.2 Layout Geometry, Page Positions & Structural Edge Cases
- **Margins, Spacing & Orientation:** Margins `3%–18%`; `tight`/`normal`/`loose` spacing stress; European metric page sizes (`a4`, `a4_land`, `a5`, `a5_land`, `b4`, `folio`); **`30–38%` landscape** orientation.
- **Page Positions & Tails (P1):** Include `p.1` (indented `>= 40%`), interior pages, and final stub pages (`>= 5%` ultra-short `1–2` sys / `< 150` tok; `>= 5%` ultra-dense `2,500–3,950` tok; `p95 >= 2,200` tok).
- **Structural Edge Cases (P1):** `>= 3%` cutaway/French orchestral scores (`min_staves < max_staves`, native in `decode.rs::align_cutaway_staves`), `>= 2%` end-of-system cautionary clef/key/meter changes (verified non-duplicated), `>= 1.5%` split anacrusis measures, `>= 2%` mixed prose+music textbook pages (`25–75%` prose), and format-density extremes (`<= 8%` pocket scores `>= 12` staves + `>= 5%` large-print `1–3` staves).

---

## Axis 3 — Era Balance, Handwriting & Writing Implements

### 3.1 Unified 18c–21c Era Floors & Caps
- **Real HW (GOLD + IIIF + Noisy-Student + Stitched — P0):** **`<=18c <= 45%`**, **`19c >= 20%`**, **`20c–21c >= 35%`** (track `19c` and `20c_21c` separately; actively down-weight saturated 18c single-composer pockets during GOLD & IIIF harvests).
- **Synthetic HW (`hw-score-sim` — P0):** **`50–65%` 20c–21c modern presets** (**`<= 65%` cap** so 18c–19c historical HW is never starved).
- **All-Centuries Realism Benchmark:** Evaluate `hw-score-sim` on **both** RISM 18c–19c AND the All-Centuries Pure-HW pool (zero printed/typeset leaks).

### 3.2 Implements, Substrates, Ductus & Edits (`hw-score-sim`)
- **Implements & Nibs (P1 — mostly built):** Iron-gall/quill, fountain pen, ballpoint (`blue`/`black`), gel pen, graphite (`HB`/`2B`), felt-tip/fineliner, sharpie chisel; `>= 10%` hairline (`<= 1.2 px`), `>= 10%` chisel (`3:1–5:1`), `>= 10%` bold (`>= 3.0 px`).
- **Substrates & Rastrum (P1 — built):** Multi-mode paper `L*a*b*` chroma + decoupled ink warmth; `>= 15%` non-standard 20c–21c substrates (green/cyan/faint-gray pre-printed pads, spiral/3-hole notebooks, lined/grid/freehand staves).
- **Ductus & Physical Edits (P1):** Bidirectional slant (incl. `>= 15%` extreme `|12°–28°|`, left-hand palm smear), draft vs. fair-copy personas, **capped** scratch-outs (`<= 6%`) and white-out/paste-over/erased-ghost edits (`<= 5%` combined, excluded from GT).
- **P2 Stretch (`iter21+`, hard-capped `<= 3%` combined):** Digital stylus / dark-mode tablet (`#121212`), whiteboard/chalkboard classroom photos, beginner lettered/color-coded noteheads.

---

## Axis 4 — Resolution, Capture & Physical Degradation

### 4.1 DPI Buckets, Scale & Legibility
- **4 DPI buckets (P1):** `115–145` (`<= 15%`, strictly `<= 4` staves), `150–185` (`30%`), `190–240` (`35%`), `250–300` (`20%`); zero `> 300 DPI` waste; `max_width <= 2480`.
- **Staff-Space Floor (P0 — conflict resolved):** `min_staff_space_px >= 6.5` on **raw renders**; downscaled/pocket pages allowed down to **`4.5 px` at `sp@1024`** (`p10≈5px, p50≈7px, p90≈14–15px`, `|log(ratio)| <= log(1.25)`).
- **Stored vs. Re-Compressed JPEG (conflict resolved):** Stored shards at `q ∈ [72, 92]` (`4:2:0`, varied resampling kernels); **phone-photo / online-aug branch** includes a `<= 5%` WhatsApp/messaging low-bitrate tail (`q ∈ [40, 70]` + `enable_double_jpeg`, `q < 65` strictly `<= 3%`).

### 4.2 Unified 65/35 Photo/Clean Parity & Zero-Double-Degradation Guard (P0)
- **Effective phone-photo rate:** `p_eff = p_off + (1 - p_off) * p_on ∈ [0.55, 0.68]` (**`<= 0.70` hard cap**; target `65%` photo / `35%` clean; `p_on ∈ [0.60, 0.65]` when `p_off = 0` on clean real-HW / GOLD / pre-engraved scans).
- **Strict Zero-Double-Degradation Guard:**
  - `100%` of offline `photo-degrade.exe --cpu` outputs MUST end in `*_photo.jpg` so `_is_pre_degraded_path` skips online photo aug (`0` double-degraded rows; `0` false `_PRE_DEGRADED_RE` skips on clean HW).
  - **NEVER** apply `do_archival` on top of real archival manuscripts or already-aged `hw-score-sim` pages.

### 4.3 Real-World Capture Artifacts & Upper-Bound Caps (P1 — 8/14 already in `doc-photo-degrade`)
| Artifact | Target Band | Hard Cap | Notes |
|---|---:|---:|---|
| Edge occluders (clips, stand ledge, fingers) | `8–10%` photo | `<= 4%` heavy | `0 px` overlap with `frame_notation_bbox` (+4 px) |
| Laminated / sleeve specular glare | `6–10%` photo | `<= 10%` | Residual ink contrast `>= 8%` |
| Open-book gutter / spiral / 3-ring binder | `8–12%` photo | `<= 12%` | Opposite-page sliver `<= 8%` width, excluded from GT |
| Stage/pit lighting, CCT cast & phone shadow | `12–15%` photo | `<= 20%` | `enable_awb`, `enable_phone_shadow`, vignette |
| Multi-gen Xerox / photocopy | `6–10%` | `<= 10%` | `PhotocopyXerox` + 1-bit threshold tweak |
| Oblique stand keystone (`> 12°`) + screen moiré | `3–5%` photo | `<= 5%` | Content-safe homography; add 90°/180° orientation gate |
| Non-GT performer pencil/highlighter on printed | `6–10%` printed | `<= 10%` | Non-text graphics only (preserves Layer-3 parity) |
| Two-up open spreads (P1/P2) | `<= 3%` | `<= 3%` | Single-page cropped/masked or left→right GT only |

### 4.4 Curriculum Ramp (Prevents Early-Training Instability)
- **Stage 1 (Strips / Warmup):** `0%` extreme keystone, `q < 72`, heavy occluders, dark-mode/whiteboard, two-up spreads, or scratch-outs; cap photo `<= 50%`.
- **Stage 2 (Full-Page):** Ramp extreme capture/clutter linearly after `20%` of steps; decay by `0.5×` during final `10–15%` cooldown while holding clean share `>= 35%`.

---

## Axis 5 — Statistical Distribution, Anti-Collapse & Shortcut Prevention

- **Anti-Variance-Collapse (P0):** `variance_ratio ∈ [0.85, 1.25]` (hard fail `< 0.35`); `within_page_std_ratio >= 0.85` (never `< 0.60`).
- **Concentration & Amplification Caps (P0/P1):** Per-composer `<= 15%`, per-work `<= 5%` (corpus-level across GOLD, real-HW, and printed/synth pools); `<= 8` visual variants per `canonical_xml_sha256`; per-`source_score <= 0.5%`; train/val MinHash near-duplicate `< 1%`.
- **Visual-to-Domain / `layer_mask` Shortcut Probe (P1):** `NMI(visual_bucket; domain | layer_mask | neg_control) <= 0.15`; 5-fold linear probe AUC from `(W/H, mean_Lab, border_frac)` `<= 0.65`.
- **Layer-3 Non-Poisoning (P0):** `layer_mask=15` iff all 6 Layer-3 tags are faithfully rendered (else `14`); `<schema:full>` on `bekerns[0]` only; `0` OOV; `100%` FSA pass; `<= 3,950` tokens on both heads; decorative text overlays hard-pinned `0.0`; XML sanitizer active.

---

## Axis 6 — Governance, Canonical Row Schema & Pre-Training Audit

### 6.1 Commercial & Leakage Hygiene (P0 — 4-Line Rule)
1. **Allowlist only:** Accept only `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, or `Apache-2.0`; reject unknown licenses by default.
2. **Hard quarantine:** Permanently block `cvc-muscima` (`CC-BY-NC`), `debussy-omr`/BnF Gallica, `openewld` (unless composer+lyricist death `<= 1950`), `rism-pdm-hw-intl` incipits, and corrupted `hw-sim-train-v03-clean/stage2_strips`.
3. **20c PD gate:** Require composer death `<= 1950` or verified `Traditional/Folk/Hymn` with XML `<creator>`/`<rights>` clean of `©`/`Copyright`/`All Rights Reserved`.
4. **Zero eval leakage:** Enforce `Global EvalBlocklist` (composer+title + signed interval/rhythm n-grams: `n >= 12` with `>= 4` distinct non-monotonic intervals OR `>= 3` rare `n=10` n-grams) across `suite31_hw` (45p), `NorthStar v0.2` (excl. `neg_control`), `gate20`, and `mozart-k458`.

### 6.2 Canonical Row Schema (14 Fields — All Domains)
Every new manifest row across `printed`, `pre_engraved`, `hw_sim`, `real_hw_gold`, `real_hw_pseudo`, `real_hw_stitched`, and `neg_control` records:
`image`, `bekerns`, `layer_mask` (`15|14|0`), `domain`, `license`, `source_id`, `xml_ref` (`{sha256, xml_entry, page:[i,n], measures:[[s,e],...]} | null`), `generator` (`<family>@<ver>`), `capture` (`clean|photo`), `era` (`<=18c|19c|20c_21c|unknown`), `style`, `purpose`, `tier` (`T1_solo|T3_keyboard|T4_quartet_satb|T5_vocal_ensemble|other`), `orientation` (`portrait|landscape`). *(Keep one deduplicated `.musicxml.gz` sidecar per `xml_ref.sha256` for ~60s label re-export; `audit_hw_variance.py` supports legacy aliases `era_bucket`, `style_bucket`, `purpose_bucket`, `instrumentation_tier`, `engraver_family`, `photo_or_clean`.)*

### 6.3 6-Axis Pre-Training Gate Checklist (`audit_hw_variance.py --strict`, `< 50s` CPU / 60k rows)
| Axis | P0 Hard Blocker (`--strict` Exit 2) | P1 Tracked Quota (`--strict` Warn -> Steers Next Wave) |
|---|---|---|
| **1. Musical & L3** | `0` OOV, `100%` FSA, `<= 3950` tok, `layer_mask` & `<schema:full>` parity, `0%` `<harm>` regex leaks, `harmony_page_rate ∈ [0.06, 0.10]` (printed), `neg_control ∈ [2.0%, 4.0%]` (`bekerns=[]`). | Multi-voice `>=15%`, cross-staff `>=4%`, tuplets/repeats/percussion/slash, key/meter/register anti-collapse, 70/30 transposed vs. concert-pitch + single-part headers + `>=2%` `<inst-change>`, multilingual UTF-8, hard NC confounders `>=30%`. |
| **2. Layout & Engravers** | `0` MuseScore/Verovio mislabeled in `pre_engraved`; valid dimensions. | `60/30/10` Verovio/MS/OSMD + Dorico/Sibelius/Finale/LilyPond/19c–20c plates (`50/50` EU/US); `30–38%` landscape; margins `3–18%`; cutaway `>=3%`; ultra-short/dense tails `>=5%` each. |
| **3. Era & HW** | Real-HW `<=18c <=45%`, `19c >=20%`, `20c–21c >=35%`; synth-HW `20c–21c ∈ [50%, 65%]`. | Full implement/nib/substrate/ductus breadth; capped scratch-outs (`<=6%`) & edits (`<=5%`); P2 stylus/dark-mode/whiteboard `<=3%`. |
| **4. Resolution & Capture** | `min_staff_space_px >= 6.5` (raw) / `>= 4.5` (`sp@1024`), `max_width <= 2480`, `p_eff ∈ [0.55, 0.70]`, `*_photo.jpg` guard, `0` double-deg, `0` `do_archival` on real HW. | 4 DPI buckets (`15/30/35/20%`), `sp@1024` `<= 1.25×`, stored `q ∈ [72, 92]` + photo WhatsApp tail `<= 5%`, occluders/glare/gutter/shadows/Xerox/keystone/markup within §4.3 caps, Stage-1/2/cooldown ramp. |
| **5. Distribution** | `variance_ratio >= 0.35`; composer `<= 15%` & work `<= 5%` (GOLD/real-HW); zero decorative text overlays. | `variance_ratio ∈ [0.85, 1.25]`, `within_page_std_ratio >= 0.85`, `<= 8` variants/`canonical_xml_sha256`, MinHash near-dup `< 1%`, visual-shortcut `NMI <= 0.15` & probe AUC `<= 0.65`. |
| **6. Governance** | `100%` positive license allowlist, `0` quarantine, `0` `Global EvalBlocklist` / n-gram leaks, `100%` Canonical Row Schema on new rows. | Sidecar `.musicxml.gz` coverage verified for fast label re-export. |
