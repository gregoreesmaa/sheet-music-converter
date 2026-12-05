---
name: hw-gold-harvest
description: Mandatory pipeline for matching real historical handwritten manuscripts (RISM/IIIF/archival) to digital scores and promoting verified GOLD matches into single-page OMR training data. Activate whenever running fingerprint/PAE manuscript matching OR whenever new GOLD matches are detected — GOLD matches MUST be run through this promotion pipeline before ever entering a training manifest.
---

# Real-HW GOLD Matching & Single-Page Promotion Pipeline

Real historical handwritten manuscripts are our highest-leverage training data for closing the `suite31_hw` / `OMR-NorthStar` HWM gap — **but** unverified or unsliced matches poison OMR training (e.g., multi-page labels paired with single pages, 1-staff partbooks paired with 4-staff scores, title pages, or transposed/re-arranged editions).

**Standing Rule:** Whenever GOLD matches are detected (via RISM PAE opening incipits, fingerprint retrieval, or targeted Digital→RISM IIIF API lookups), they **MUST** pass every gate of this promotion pipeline **and** satisfy [`VARIANCE.md`](../../../VARIANCE.md) (v3: §3.1, §4.2, §5–§6) before being merged into any training manifest.

---

## Stage 1 — High-Precision, Variance-Guided GOLD Discovery (CPU)

1. **Corpus Index (`D:\tmp\hw-align\digital_opening_100k_index.pkl.gz`):**
   - Index all properly labeled digital works (`bekern-v2a-cache`, `corpus100k`, `corpus10x`, `openscore-*`, `nifc-*`).
   - **Mandatory Exclusions:** `hwsim_*`, `hw_sim_*`, `synth_*`, quarantined `corpus10x-NC` (`CC-BY-NC`), BnF Gallica (`debussy-omr`), unverified `openewld`, and every normalized slug in `suite31_hw_manifest.json` + `OMR-NorthStar v0.1` / `v0.2` / `v0.3` (plus `hw-mozart-k458`).
   - **Commercial Allowlist Only:** Both the manuscript and matched digital score MUST satisfy the positive allowlist (`CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`). For pre-vetted Public Domain vintage print archives in `tmp-train/mvd/align_gold_via_bekern.py`, pass `--allow-vetted-pd-archives` (`7090337`).
2. **GOLD Match Gate (Zero-Noise PAE Incipit or Attractor-Guarded Fingerprint):**
   - **Pre-filter pure-HW GOLD queues (`Wave 11b` finding):** Before running expensive alignment/eyeball passes, pre-filter candidate pairs by `digital_n_staves == ms_n_staves` and skip multi-movement operas/oratorios (which suffer massive false-positive / movement-drift waste).
   - **Anti-ostinato / entropy filter:** Reject incipits/queries with `unique_pitches < 4` or `nonzero_interval_frac < 0.45` (eliminates repeated-note bassline/ostinato collisions).
   - **Exact notation parity:** Require `work_key == query_key`, `norm_time(work_time) == norm_time(query_time)` (allowing `2/2` (`c/`) ↔ `4/4` (`c`) equivalence), and `delta_midi == 0` (exact non-transposed pitch).
   - **Alignment & rarity thresholds:** `n_notes >= 8`, `interval_f1 >= 0.85`, `rhythm_f1 >= 0.75`, and IDF-weighted `vote_score >= 3.0`.
   - **Attractor guard (for OMR-decoded queries):** Exclude synthetic prefixes at retrieval, reject duplicate normalized decode hashes (`> 1` distinct image), and reject attractor works (`> 2` distinct query images hitting the same `work_id`).
   - **Keep SILVER out:** Empirical eyeball audits showed ~67% of SILVER (transposed/time-mismatched) hits are false positives; do **not** promote SILVER matches in bulk.
3. **Variance-Guided Candidate Ranking & Diversity Caps (`VARIANCE.md` §3.1, §5.1):**
   - **19c–21c Era Targeting (`VARIANCE.md` §3.1):** Actively boost 19c Romantic and 20c–21c PD/CC0/CC-BY manuscripts in candidate ranking and IIIF query queues to satisfy the real-HW era floors/caps (`<=18c <= 45%`, `19c >= 20%`, `20c–21c >= 35%`, combined `19c–21c >= 55%`, `era=unknown <= 5%`) and prevent `<=18c` Baroque over-concentration.
   - **Instrumentation, Style & Purpose Stratification:** Prioritize underrepresented `T4` string quartets/SATB, `T5` vocal+piano/choral/orchestral, and `T3` dense piano alongside band/orchestral, jazz/lead-sheet, folk/liturgical, and pedagogical manuscripts.
   - **Hard Concentration Caps:** Enforce **per-composer `<= 15%`** and **per-work `<= 5%`** in candidate selection and multi-canvas expansion so no single composer or multi-movement manuscript dominates a GOLD wave.

---

## Stage 2 — Visual Canvas & Physical Staff-Count Gate (Mandatory)

PAE/catalog matching identifies the *work*, **not** the downloaded canvas (a canvas can be a title page, blank verso, interior movement, or single-staff partbook).

1. **Non-music / Title-Page Rejection:** Run `neg_control_gate.is_non_music_page` + populated-staff note-ink density check. Reject title pages, covers, and blank ruled sheets immediately.
2. **Physical `visual_n_staves_per_system` Parity:** Detect physical staff lines + inter-staff vertical barline/brace continuity (`visual_n_staves`, `visual_n_systems`) independently of OMR token decodes.
   - **Hard Veto:** Require `visual_n_staves == work.n_staves` and `visual_n_systems >= 1`.
   - Rejects 1-staff Violin/Cello partbooks matched to multi-staff full scores and rejects staff-reduced digital arrangements (e.g., 6-staff MS vs 5-staff PDMX reduction).

---

## Stage 3 — 100% Model-Free Single-Page `[m_start, m_end)` & `<sys>` Slicing (Never Multi-Page, Never Prior OMR Models!)

Every genuine opening manuscript page typically fits **fewer measures and different system breaks** than the digital score's page 1 (e.g., `13` bars `2+3+2+2+2+2` vs digital's `22` bars). **NEVER pair a multi-page digital label with a single manuscript page, and NEVER use an earlier neural OMR model to set measure/system boundaries** (avoids propagating earlier model drops/mistakes into ground truth).

1. **Inter-Staff Barline Hinting (CPU):** On each detected physical system `s = 1..S`, scan vertical ink runs across the inter-staff gaps (with slight horizontal dilation for ±5° slant) to estimate approximate measure count `M_est(s)`.
2. **Whole-System Verovio Render-Compare & Margin Abstention (CPU):**
   - For each system `s`, test candidate end-bars `k ∈ [M_est(s) - 2 .. M_est(s) + 2]` by rendering `(m_start, k)` via the offline-only `verovio` + `resvg_py` data-prep helper (never linked into the shipping Rust/WASM/ONNX converter runtime), piecewise-linearly aligning to manuscript barlines/horizontal extent, and scoring **notehead density + stem/beam rhythm + staff-locked pitch height** against the manuscript pixels.
   - **Abstain on ambiguity:** Require the winning end-bar `k*` to clear `k* ± 1` by a strict margin (rejecting ambiguous 1-staff or low-margin systems rather than guessing).
3. **Exact Single-Page Label Export & Surgical Provenance:**
   - Slice the digital work's MusicXML per system via `assembly-serialize.exe bekern --v2 --measures S..E` (`bekern_version="v2a"`) or per-measure bekern/kern slice (`bekern_version="v1"`).
   - Validate `0` OOV tokens against `data.VOCAB`, `PrefixState(strict=False)` grammar sanity, and `0` eval overlap.
   - Save normalized `1536px` JPEG Q95 pages + per-system `.txt` labels + `manifest.jsonl` (`domain="real_hw_gold"`), recording the mandatory `VARIANCE.md` §6.2 14-Field Canonical Row Schema: `image`, `bekerns`, `layer_mask` (`15|14|0`), `domain`, `license`, `source_id`, `xml_ref`, `generator`, `capture` (`clean|photo`), `era` (`<=18c|19c|20c_21c|unknown`), `style`, `purpose`, `tier`, and `orientation` (`portrait|landscape`).
   - **65/35 Phone-Photo Parity (`VARIANCE.md` §4.2):** Pair clean archival GOLD pages with `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo` phone-photo variants (targeting `65%` phone-photo / `35%` clean scan effective exposure) OR verify they receive online phone-photo aug (`p >= 0.60`, never `do_archival` double-degradation) during training.

---

## Stage 4 — 3-Way Visual Eyeball QA, Variance Audit Gate & Manifest Promotion

1. **3-Way Visual Eyeball Protocol (proven to rescue `+109` spotless GOLD pages from 598 near-GOLD candidates):**
   Open manuscript `.jpg` + sliced per-system `.txt` / Verovio side-by-side render (`read_file`) to verify exact measure count, system count, key/clef/time, and check for manuscript-specific shorthands (e.g., beat-repeat slashes `//` vs written-out arpeggios, `8va` vs ledger lines), classifying every candidate into one of three dispositions:
   - **`PROMOTE-AS-IS`:** Exact 1-to-1 visual and notation parity across all systems and bars.
   - **`SURGICAL-FIX`:** Rescuable near-GOLD page fixed via targeted deterministic edits (`clef_swap`, `shift_bars`, `realign_window`, `fix_sys_breaks`, `slice_part`, `transpose_key`), which **MUST** pass both post-edit gates before promotion:
     - **Gate 1 (Strict Rust Compile):** Pass strict `assembly-serialize.exe bekern2musicxml` compile (`0` errors, clean MusicXML round-trip).
     - **Gate 2 (Post-Edit Verovio 1-to-1 Eyeball QA):** Re-render the edited label via Verovio and visually verify 1-to-1 side-by-side against the manuscript image.
   - **`REJECT`:** Structural/edition mismatch, missing/damaged systems, or unrecoverable misalignment.
2. **Mandatory Pre-Merge Variance Audit Gate (`audit_hw_variance.py`):**
   - Run `.\.venv\Scripts\python.exe tmp-train/mvd/audit_hw_variance.py <gold_manifest.jsonl> --out <audit.json>` before merging into any training manifest.
   - Verify: `0` commercial-allowlist license violations (`VARIANCE.md` §6.1), per-composer `<= 15%`, per-work `<= 5%`, and all 14 `VARIANCE.md` §6.2 canonical fields (incl. `capture`, `era`, `tier`, `orientation`) logged, and review the **Actionable Gap Report** (missing 19c–21c eras, `T4`/`T5`/`T3` tiers, styles/purposes) to steer the next GOLD & real-HW harvest wave.
3. **Promote into Training Manifest:** Only after Stages 1–4 pass, merge `D:\tmp\rism-gold-aligned-*\manifest.jsonl` into the active full-page training manifest and re-verify `0` eval overlap.
4. **Multi-Canvas Expansion (Variance-Capped Follow-Up):** For verified GOLD `work_id`s, fetch remaining IIIF canvases (`total_canvases`) and run Stages 2–4 locked to that known `work_id` to multiply clean real-HW pages by 5–10× — **subject to the `<= 5%` per-work and `<= 15%` per-composer batch caps**.
