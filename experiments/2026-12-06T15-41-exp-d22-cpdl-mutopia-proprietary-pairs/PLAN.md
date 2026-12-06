# Execution Plan — `2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs` (`EXP-D22`)

## 1. Platform Chosen & Rationale

- **Phase 1 (Harvest, License Audit, Single-Page Alignment, `bekern-full` Validation, Photo Degradation & Eyeball QA):** **Local CPU (Ryzen 7 7800X3D, 64 GB RAM, `D:\tmp\`)** — `$0` GPU / `0` Colab CU cost.
  - All raw downloads, PDF rasterization (`150–300 DPI`, `max_width <= 2480`), `.ly` -> MusicXML conversion, model-free single-page alignment (`hw-gold-harvest`), `assembly-serialize.exe` `bekern-full` slicing, `photo-degrade.exe --cpu --profile-mix variance_v4`, and `audit_hw_variance.py --strict --v5-10d` run deterministically on CPU with all scratch/temp pinned to `D:\tmp\` (zero `C:` / `pagefile.sys` pressure).
  - Estimated wall-clock: `~2–4 h` CPU (parallelized across works, fully resumable per-work).
- **Phase 2 (Downstream Model Verification — `iter27+`):** Merged into the `iter27+` flagship SFT manifest on **Colab A100/H100** or **Local RTX 4080 SUPER (BF16, `--no-cudnn`)** after passing the mandatory `.agents/skills/optimize-training-perf/SKILL.md` 20-step perf gate, then evaluated on `NorthStar v0.3` (`261p`, `24/24` NC) + `suite31_hw` (`90p`, incl. LilyPond `aloha-oe`).

---

## 2. Identifiers for Follow-Up Queries

- **Local Workspace & Output Dir (all on `D:\tmp\`):** `D:\tmp\exp_d22_cpdl_mutopia\`
  - Raw archive cache: `D:\tmp\exp_d22_cpdl_mutopia\raw\{cpdl_pd,mutopia}\`
  - License & provenance ledger: `D:\tmp\exp_d22_cpdl_mutopia\license_audit.jsonl`
  - Single-page aligned pairs & per-system GT: `D:\tmp\exp_d22_cpdl_mutopia\aligned\`
  - Eyeball QA gallery & dispositions: `D:\tmp\exp_d22_cpdl_mutopia\eyeball_qa\` (`qa_dispositions.jsonl`)
  - Final promoted manifest (clean + `*_photo.jpg`): `D:\tmp\exp_d22_cpdl_mutopia\manifest.jsonl`
  - `validate_bekern_full_gt_rows` & `audit_hw_variance` reports: `D:\tmp\exp_d22_cpdl_mutopia\bekern_full_validation.json`, `D:\tmp\exp_d22_cpdl_mutopia\variance_v5_report.json`, `D:\tmp\exp_d22_cpdl_mutopia\variance_v5_deficits.json`
  - Build log: `D:\tmp\exp_d22_cpdl_mutopia\build.log`
  - Background `taskId`: *(TBD on launch — record immediately upon starting)*
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs.json`
  - Staged dataset tarball: `datasets/exp_d22_cpdl_mutopia_proprietary_pairs.tar`
  - Manifest: `datasets/exp_d22_cpdl_mutopia_proprietary_pairs_manifest.jsonl`
  - Audit JSON: `evals/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs_audit.json`
  - Downstream OOD eval JSON: `evals/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs_suite31_hw.json`

---

## 3. Required Data, Commercial-Clean Allowlist & Alignment Gates

### 3.1 Candidate Source Archives (Paired Render ↔ Notation)
1. **CPDL-PD (`cpdl.org` Public Domain Choral Editions):**
   - Select ONLY works shipping **both** a pre-engraved PDF **and** a matching MusicXML (`.xml`/`.mxl`) file.
   - Verify PDF `/Creator` / `/Producer` metadata to classify `generator` (`finale@*`, `sibelius@*`, `dorico@*`, `lilypond@*`, `capella@*`). **Hard reject / quarantine** any PDF whose `/Creator`/`/Producer` indicates MuseScore or Verovio (`VARIANCE.md §2.1`: `0` MuseScore/Verovio mislabels in `pre_engraved`).
   - Prioritize multi-verse SATB/SSA/TTBB/choral works (`v1..v4+` stacked `<lyric>` verses, melisma extenders `___`/`‿`, and non-ASCII UTF-8 diacritics across Latin, German, French, Italian, Polish, Nordic/Baltic).
2. **Mutopia Project (`mutopiaproject.org` — `2,124` CC0/PD Works):**
   - Pair native LilyPond-engraved PDFs with their matching `.ly` source files (`generator="lilypond@<ver>"`, `domain="pre_engraved"`, `engraver_style="lilypond"`).
   - Convert `.ly` -> MusicXML cleanly (strictly permissive tooling; zero AGPL/GPL runtime linkage into the shipping Rust/WASM/ONNX converter) and verify note/measure/system fidelity against the native PDF via Stage 3 forced alignment below.
   - Stratify across `T1_solo`, `T3_keyboard`, `T4_quartet_satb`, `T5_ensemble`, and vocal/hymnal/folk works to directly strengthen LilyPond generalization (targeting `aloha-oe Q = 4.49` failure mode: LilyPond beams, slurs, ledger lines, lyrics, and spacing).

### 3.2 Mandatory Commercial-Clean License & Leakage Hygiene (`VARIANCE.md §6.1`)
Every single work MUST pass all 4 `[P0]` rules before PDF rasterization or alignment:
1. **Strict License Allowlist Only:** `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`. **Reject** all `CC-BY-NC*`, `CC-BY-SA*` (unless dual-licensed PD/CC0), `CPDLs` with custom non-commercial clauses, and unknown/missing licenses by default.
2. **Composer + Lyricist Death `<= 1950` Gate (EU/US 20c PD Rule):** Verify BOTH **composer death `<= 1950`** AND **lyricist/text-author death `<= 1950`** (or verified `Traditional/Folk/Hymn` / pre-1950 liturgical text), with MusicXML `<creator>`/`<rights>` and `.ly` `\header` clean of `©`, `Copyright`, `All Rights Reserved`, or `NC`.
3. **Zero Quarantined Sources:** Zero overlap with `cvc-muscima`, `debussy-omr`/BnF Gallica, unverified `openewld`, `DoReMi`, `rism-pdm-hw-intl`, or `mozart-k458`.
4. **Zero Eval Leakage (`Global EvalBlocklist`):** Run composer+title normalization AND musical interval/rhythm n-gram blocklist (`n >= 12` with `>= 4` distinct non-monotonic intervals OR `>= 3` rare `n = 10` n-grams) against `suite31_hw` (`45p`, **explicitly including `aloha-oe`**), `NorthStar v0.3` (`261p`, excl. `neg_control`), `Vault-60`, `gate20`, and `mozart-k458`. **Zero matches allowed.**

### 3.3 Mandatory Single-Page Forced Alignment (`hw-gold-harvest` Stages 1–3)
Because proprietary/LilyPond PDF page breaks and system breaks can differ from MusicXML `<print new-page="yes"/>` / `<print new-system="yes"/>` hints (or `.ly`-converted MusicXML), **NEVER** trust raw multi-page MusicXML labels blindly and **NEVER** use a prior neural OMR model to set boundaries:
- **Stage 1 (Pre-Filter & Concentration Caps):** Require `digital_n_staves == pdf_n_staves`; enforce `per-composer <= 15%` and `per-work <= 5%` across the batch (`VARIANCE.md §5.1`).
- **Stage 2 (Visual Canvas & Physical Staff-Count Gate):** Rasterize native PDF pages at `150–300 DPI` (`max_width <= 2480`, `min_staff_space_px >= 6.5`). Run `neg_control_gate.is_non_music_page` + ink-density check to drop title pages, covers, colophons, and blank versos. Verify physical `visual_n_staves == work.n_staves` and `visual_n_systems >= 1`.
- **Stage 3 (100% Model-Free Single-Page `[m_start, m_end)` & `<sys>` Slicing):**
  - Detect physical systems `s = 1..S` and inter-staff barline hints `M_est(s)`.
  - Run whole-system Verovio render-compare over candidate end-bars `k ∈ [M_est(s)-2 .. M_est(s)+2]` with strict margin abstention (abstain/reject ambiguous pages rather than guessing).
  - Slice exact single-page MusicXML per system via `assembly-serialize.exe` into `bekern-full` (`<schema:full>` on `bekerns[0]` only, `bekern_version="bekern-full"`, `layer_mask=15` when all 6 Layer-3 tags are rendered on the PDF, else `14`).
  - Normalize all UTF-8 Layer-3 text spans to Unicode **NFC** and strip any `U+26A0`/`U+FFFD`.
  - Emit the full **14-Field Canonical Row Schema + `"var10"` sub-object** (`VARIANCE.md §6.2` & `v5.1`), preserving exact `xml_ref: {sha256, xml_entry, page:[i,n], measures:[[s,e],...]}` and `.musicxml.gz` sidecars.
  - Generate `65/35` phone-photo parity variants via `photo-degrade.exe --cpu --format jpeg --max-width 2480 --profile-mix variance_v4 --suffix _photo` (`0` double-degradation, `100%` `*_photo.jpg` suffix rule).

### 3.4 Mandatory `validate_bekern_full_gt_rows` & 3-Way Eyeball QA
1. **Fail-Fast `bekern-full` Validation:** Run `validate_bekern_full_gt_rows(...)` (`tmp-train/mvd/train_uni_v2.py:4657`) over **100%** of emitted rows — must pass with **`0` offending rows** (`0` OOV, `100%` `bekern-full` token validity, `100%` `assembly-serialize.exe bekern2musicxml` compile round-trip, `<= 3,950` tok/head).
2. **3-Way Visual Eyeball QA (`hw-gold-harvest` Stage 4):** Inspect stratified samples (at minimum `100%` of borderline-margin alignments + `>= 30` random pages across CPDL Finale/Sibelius/Dorico and Mutopia LilyPond, plus `>= 15` multi-verse `v3+` choral pages) side-by-side (`PDF render .jpg` vs Verovio re-render of sliced `bekern-full` GT) and assign each candidate:
   - `PROMOTE-AS-IS` (exact 1-to-1 system/bar/pitch/lyric parity)
   - `SURGICAL-FIX` (deterministic fix -> Gate 1 strict Rust `bekern2musicxml` compile + Gate 2 post-edit Verovio 1-to-1 eyeball re-verify)
   - `REJECT` (edition mismatch, lyric/system drift, or unrecoverable `.ly` conversion artifact).
   - **Hard Eyeball Precision Gate:** Random-sample audit precision MUST be **`>= 95%`** (`<= 5%` defect rate) before promoting the wave.

---

## 4. Exact Launch Commands & Verification

*(Harvest script `tmp-train/mvd/harvest_cpdl_mutopia_pairs.py` + unit tests `tmp-train/mvd/test_harvest_cpdl_mutopia_pairs.py` will be implemented, unit-tested on CPU, and committed/pushed before launching Phase 1.)*

### Step 1: Unit Tests (License Allowlist, PDF `/Creator` Classifier, EvalBlocklist, Single-Page Slicer)
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_harvest_cpdl_mutopia_pairs.py -v
```

### Step 2: Harvest, License-Filter, Align & Slice Paired CPDL-PD + Mutopia Pages (CPU, Resumable)
```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"
.\.venv\Scripts\python.exe -u tmp-train/mvd/harvest_cpdl_mutopia_pairs.py `
  --sources cpdl_pd mutopia `
  --out-dir D:\tmp\exp_d22_cpdl_mutopia `
  --max-death-year 1950 `
  --allow-licenses "CC0 1.0,PDM 1.0,CC-BY 4.0,MIT,Apache-2.0" `
  --reject-generators musescore,verovio `
  --dpi-buckets 150,185,220,280 `
  --max-width 2480 `
  --photo-rate 0.65 `
  --photo-profile-mix variance_v4 `
  --resume
```

### Step 3: Mandatory `validate_bekern_full_gt_rows` Gate (100% of Emitted Rows)
```powershell
.\.venv\Scripts\python.exe -u -c "import json, sys; sys.path.insert(0, 'tmp-train/mvd'); from train_uni_v2 import validate_bekern_full_gt_rows; rows = [json.loads(l) for l in open(r'D:\tmp\exp_d22_cpdl_mutopia\manifest.jsonl', encoding='utf-8') if l.strip()]; pairs = [(r['image'], r['bekerns'], r.get('domain',''), r.get('bekern_version','bekern-full')) for r in rows]; validate_bekern_full_gt_rows(pairs, context='EXP-D22'); print(f'PASS: {len(pairs)} rows validated as strict bekern-full')"
```

### Step 4: Mandatory `VARIANCE.md v5` Strict Audit Gate
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  --manifest D:\tmp\exp_d22_cpdl_mutopia\manifest.jsonl `
  --strict --v5-10d `
  --emit-deficits D:\tmp\exp_d22_cpdl_mutopia\variance_v5_deficits.json `
  --out-json D:\tmp\exp_d22_cpdl_mutopia\variance_v5_report.json
```

### Step 5: Eyeball QA Packet Export & Visual Verification
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/harvest_cpdl_mutopia_pairs.py `
  --export-eyeball-packet D:\tmp\exp_d22_cpdl_mutopia\eyeball_qa `
  --manifest D:\tmp\exp_d22_cpdl_mutopia\manifest.jsonl `
  --sample-size 45
```

---

## 5. Checkpointing & Remote HF Resume Plan

- **Per-Work Atomic Checkpointing (CPU Phase 1):** Every work's download, license verdict, PDF rasterization, single-page alignment, and `bekern-full` export writes to `*.tmp` -> `os.replace` with an append-only `.harvest-state` ledger on `D:\tmp\exp_d22_cpdl_mutopia\`. Re-running Step 2 with `--resume` skips completed works cleanly and never leaves partial artifacts.
- **HF Private Hub Sync:** Upon passing Steps 3–5 and Eyeball QA (`>= 95%` precision), pack `D:\tmp\exp_d22_cpdl_mutopia\manifest.jsonl` + images + `.musicxml.gz` sidecars into `D:\tmp\exp_d22_cpdl_mutopia\exp_d22_cpdl_mutopia_proprietary_pairs.tar` and upload to `gregoreesmaa/sheet-music-converter-omr` (`datasets/exp_d22_cpdl_mutopia_proprietary_pairs.tar` + `evals/2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs_audit.json`).
- **Downstream GPU Training (Phase 2 — `iter27+`):** Enforce `--save-every-minutes 5.0` (atomic `.tmp` -> `os.replace` for both raw & EMA checkpoints) and `10–15 min` rolling HF Private Hub checkpoint sync + startup auto-resume on any remote Colab/Kaggle VM.

---

## 6. Evaluation Gate & Hard Decision Tree

### Phase 1 — Data Harvest & Integrity Gate (Required before `iter27+` Merge)
All `[P0]` gates below are mandatory hard blockers:
- **Commercial & Eval Hygiene:** `0` non-allowlist licenses (`VARIANCE.md §6.1`), `0` works with composer or lyricist death `> 1950`, `0` `CC-BY-NC` / quarantined sources, `0` `Global EvalBlocklist` hits (incl. `aloha-oe`), `0` MuseScore/Verovio mislabels in `pre_engraved`.
- **Target Volume & Blind-Spot Closure:**
  - **CPDL-PD Proprietary Choral Pairs:** `>= 400` verified paired pages (`>= 40` unique works, Finale/Sibelius/Dorico/LilyPond `/Creator`-verified), delivering **`choral_melisma_multiverse >= 150` pages** and **`choral_v3plus >= 150` pages** (`>= 25%` Unicode diacritics, `100%` NFC, `0` `U+FFFD`/`U+26A0`).
  - **Mutopia LilyPond Pairs:** `>= 800` verified paired LilyPond pages (`>= 100` unique works across `T1`–`T5`, `per-composer <= 15%`, `per-work <= 5%`).
- **GT & Alignment Integrity:** `validate_bekern_full_gt_rows` **`0` failures**, `100%` Rust `assembly-serialize.exe bekern2musicxml` compile pass, `audit_hw_variance.py --strict --v5-10d` **EXIT 0**, and 3-way Eyeball QA random-sample precision **`>= 95%`**.

### Phase 2 — Downstream Model Eval Gate (`iter27+` on `NorthStar v0.3` 261p + `suite31_hw` 90p)
- **PROMOTE:**
  - Phase 1 passes `100%` of `[P0]` gates AND Eyeball QA `>= 95%`; AND in downstream `iter27+`:
  - LilyPond `aloha-oe` quality lifts from **`Q = 4.49 -> >= 45.0`** (with broad LilyPond/pre-engraved gains); AND
  - Multi-verse choral `lyr F1` lifts from **`0.013 -> >= 0.25`** (zero UTF-8 repetition loops); AND
  - `24/24 NC PASS` preserved with zero regression on `NS v0.3` (`>= 55.17`) and `suite31_hw` (`>= -0.2 pt`).
  - *Action:* Permanently promote `EXP-D22` tarball into the canonical `iter27+` base dataset and update `VARIANCE.md` implementation status.
- **ITERATE:**
  - Phase 1 alignment yield is `< 40%` on `.ly` -> MusicXML conversions or Eyeball QA precision lands in `[85%, 95%)` (e.g., systematic LilyPond repeat/volta unfolding or choral verse-numbering mismatch), OR downstream `aloha-oe` lands in `[15.0, 45.0)` / `lyr F1` in `[0.10, 0.25)`.
  - *Action:* Immediately queue a targeted follow-up experiment (`depends_on: ["2026-12-06T15-41-exp-d22-cpdl-mutopia-proprietary-pairs"]`) fixing the exact diagnosed `.ly` conversion / alignment / `layer_mask` bottleneck and re-running the audit gate.
- **DISCARD:**
  - License/PD audit fails to yield a clean commercial-safe pool (`< 150` verified CPDL-PD pages AND `< 300` verified Mutopia LilyPond pages), OR Eyeball QA precision `< 85%` due to unrecoverable `.ly`->MusicXML semantic drift, OR downstream `iter27+` degrades core printed/HW note F1 by `> 1.0 pt` or breaks `24/24 NC PASS`.
  - *Action:* Quarantine the noisy subset immediately, document exact failure modes in `OUTCOME.md`, and pivot to clean live LilyPond rendering from verified PD MusicXML (`VARIANCE.md §2.1` Phase-2 live LilyPond) + verified `V5Wave-Choir-Unicode-Lyrics`.
