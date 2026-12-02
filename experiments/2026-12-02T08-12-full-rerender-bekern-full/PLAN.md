# Plan: Full Native `bekern-full` Re-Render Churn (`iter19+`)

**Created:** 2026-12-02  
**Status:** Hardened v3 (Round-2 `/thoroughly-review` consolidation across R1, R2, R3, S4, S5)  
**Goal:** Replace legacy `.bekern`-only (`v2`) training pages with **100% native `bekern-full` (`746`-vocab: notes + expressives + exact 6 Layer-3 tags `<sys_lyr>`, `<harm>`, `<tempo>`, `<dir>`, `<reh>`, `<fb>`)** pages across **Synthetic Handwritten** (Priority 1), **Printed** (Phase 1), and **Negative Controls** — matching or exceeding the visual, musical, font, engraver, page-size, DPI, and phone-photo variation of our original corpora, while embedding **full surgical provenance** and deduplicated `.musicxml.gz` sidecars so future schema upgrades never require re-rendering PNGs.

---

## 1. Hard Disk, Zero-Byte `C:` Isolation & Safety Constraints

### 1.1 Drive Budget & Per-Shard Guard (`2026-12-02`)
- **`C:` Drive (`1.1 GB` free) — HARD ZERO-BYTE WRITE RULE:**
  - Every worker, subprocess, Node/Chromium instance, MuseScore batch job, Verovio/resvg call, and HF upload MUST run with the complete environment-variable isolation matrix below pointing strictly under `D:\tmp\rerender_full\...`:

  | Variable / Flag | Target Value |
  |---|---|
  | `TEMP`, `TMP`, `TMPDIR` | `D:\tmp\rerender_full\tmp` (or per-worker `ms_tmp_<pid>` for MuseScore) |
  | `HF_HOME` | `D:\tmp\rerender_full\cache\hf` |
  | `HF_HUB_CACHE` | `D:\tmp\rerender_full\cache\hf\hub` |
  | `HF_XET_CACHE` | `D:\tmp\rerender_full\cache\hf\xet` |
  | `HF_ASSETS_CACHE` | `D:\tmp\rerender_full\cache\hf\assets` |
  | `HF_TOKEN_PATH` | `C:\Users\grego\.cache\huggingface\token` (read-only) or `HF_TOKEN` env var |
  | `LOCALAPPDATA`, `APPDATA` | `D:\tmp\rerender_full\appdata\local`, `D:\tmp\rerender_full\appdata\roaming` |
  | `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME` | `D:\tmp\rerender_full\xdg\{cache,config,data}` |
  | `QML_DISK_CACHE_PATH`, `QT_SHADER_CACHE_PATH` | `D:\tmp\rerender_full\cache\qt\{qml,shader}` |
  | `FONTCONFIG_CACHE` | `D:\tmp\rerender_full\cache\fontconfig` |
  | `GS_TEMP` | `D:\tmp\rerender_full\tmp\gs` |
  | `GUILE_AUTO_COMPILE` | `0` |
  | `npm_config_cache` | `D:\tmp\rerender_full\cache\npm` |
  | Chromium flags (OSMD) | `chromium.launch` ephemeral profile (uses `TEMP`/`TMP` on `D:`; **NEVER** pass `--user-data-dir`, which triggers Playwright's `_createUserDataDirArgMisuseError`) + `--disk-cache-dir=D:\tmp\rerender_full\cache\chromium_cache` `--crash-dumps-dir=D:\tmp\rerender_full\cache\chromium_crashes` |
  | `PYTHONDONTWRITEBYTECODE` | `1` |
  | `MPLCONFIGDIR` | `D:\tmp\rerender_full\cache\mpl` |
  | `music21` `directoryScratch` | `D:\tmp\rerender_full\tmp\music21` via non-persistent `environment.Environment()['directoryScratch']` (NEVER `UserSettings()`, which writes `~/.music21rc` to `C:`; note `music21` is not imported by the rerender pipeline) |
  | MuseScore 4 Crashpad logs | NTFS directory junction `C:\Users\grego\AppData\Local\MuseScore\MuseScore4\logs -> D:\tmp\rerender_full\cache\musescore_logs` (Windows Qt6/Crashpad ignores `%LOCALAPPDATA%` and writes `.dmp` directly to `C:` without this junction) + per-shard dump pruning fallback |

  - **Pre-run `C:` hygiene:** Migrate or purge stale caches under `C:\Users\grego\.cache\huggingface` (preserving only the read-only `token` file if `HF_TOKEN` is unset) and verify the MuseScore 4 `logs` NTFS junction to `D:\tmp\rerender_full\cache\musescore_logs` before launching.
  - **Per-shard `C:` free-space guard & smoke delta check:** Before starting every shard (and after every 250 pages), assert `shutil.disk_usage("C:\\").free >= 500 * 1024 * 1024` (`500 MB`). If `C:` free space drops below `500 MB`, **abort immediately** with a fatal error and log offending temp paths. In the 50-page smoke gate, assert `C:` free-space delta `<= 5 MB` end-to-end.
- **`D:` Drive (`418 GB` free):**
  - Hard ceiling of **`<= 35 GB` working footprint** on `D:`. Stream-tar every `750–1,000` pages into `.tar` shards, verify shard integrity + upload to HF, and delete raw intermediate PNGs/XMLs immediately so `D:` free stays `>= 380 GB`.
- **HF Private Dataset (`gregoreesmaa/sheet-music-converter-omr`, `100 GB` cap, `85 GB` hard cap):**
  - Currently **`70.57 GB`** HEAD. Before uploading Phase-1 shards (`~10.7 GB` total; see §3.3), prune obsolete checkpoints (`iter17a_s2` `2k`/`8k`/`latest`, `exp_arch03` `latest`, non-milestone `iter16a/16b` weights) and run `super_squash_history(branch="main")` to bring HEAD **`< 58 GB`** before upload so `+ 10.7 GB` Phase-1 upload stays **`< 69 GB`** (well below `< 70 GB` target and `85 GB` hard cap).

### 1.2 Windows & GPU Safety Rules
- **CPU-only rendering & degradation:** Set `CUDA_VISIBLE_DEVICES=""` in all workers so PyTorch/Python never touches RTX 4080 SUPER.
- **`photo-degrade.exe --cpu` MANDATORY:** Always invoke `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo`. **NEVER** pass `--gpu` or omit `--cpu` — `degrade-gpu` uses WGPU, which hits RTX 4080 SUPER even when `CUDA_VISIBLE_DEVICES=""`.
- **No double-degradation naming contract:** All `photo-degrade.exe --cpu --suffix _photo` outputs MUST be named `*_photo.jpg` so `uni_omr.py`'s `_is_pre_degraded_path` detects them automatically and never re-degrades them during training.
- **Process hygiene:** `spawn` multiprocessing with `max_tasks_per_child=15`, `OMP_NUM_THREADS=1`, atomic `*.tmp` + `os.replace` writes, `--resume` via append-only JSONL/state ledger.
- **MuseScore headless:** NEVER set `QT_QPA_PLATFORM=offscreen`. Assign per-process `TEMP`/`TMP` on `D:\tmp\rerender_full\ms_tmp_<pid>`, enforce the NTFS directory junction `C:\Users\grego\AppData\Local\MuseScore\MuseScore4\logs -> D:\tmp\rerender_full\cache\musescore_logs` (with per-shard `.dmp` pruning fallback), and assert zero lingering `MuseScore4.exe` processes before/after each batch.

### 1.3 Commercial-Clean Explicit Allowlist & Eval-Leakage Blocklist
- **Explicit Commercial-Clean Allowlist (`(source_id, license, format)`):**
  Only sources present in this allowlist may enter the pipeline (reject all unknown sources by default). **Phase 1 (`10,000` printed pages) draws exclusively from native MusicXML/MXL sources**; `Global EvalBlocklist` is applied uniformly across **all** allowed rows:

  | `source_id` | License / Provenance | Input Format | Phase & Extra Gate |
  |---|---|---|---|
  | `openscore_lieder` | CC0 1.0 (OpenScore Lieder) | `.mscx` / `.mxl` | **Phase 1**; `Global EvalBlocklist` |
  | `openscore_string_quartets` | CC0 1.0 (OpenScore SQ) | `.mscx` / `.mxl` | **Phase 1**; `Global EvalBlocklist` (excl. `mozart-k458`) |
  | `dcml_bach_chorales` | CC0 / CC-BY (DCML) | `.mscx` / `.mxl` | **Phase 1**; `Global EvalBlocklist` |
  | `malerlab_ossq_omr` | CC0 / PD (MalerLab OSSQ) | `.musicxml` | **Phase 1**; `Global EvalBlocklist` (excl. eval overlap) |
  | `pdmx_dedup_clean` | CC0 / PD (PDMX subset) | `.mxl` / `.xml` (streaming `tar.gz::member` extraction — **no bulk unpack**) | **Phase 1**; **STRICT pre-1950 PD composer allowlist (`death <= 1950`) OR verified `Traditional/Folk/Hymn` fallback that ALSO inspects internal MusicXML `<creator>` and `<rights>` tags (rejecting `©`/`Copyright`/`All Rights Reserved` or modern arrangers) + modern-title denylist + `Global EvalBlocklist`** |
  | `nifc_polish_scores` | **CC-BY-4.0** (NIFC; commercial-usable with attribution in notices/model cards) | **`.krn` (100% Humdrum; `0` `.mxl`/`.xml` on disk)** | **DEFERRED to Phase 2** (requires an explicit verified `.krn -> MusicXML` conversion stage) + `Global EvalBlocklist` |
  | `nifc_chopin_first_editions` | **CC-BY-4.0** (NIFC Chopin; commercial-usable with attribution in notices/model cards) | **`.krn` (100% Humdrum; `0` `.mxl`/`.xml` on disk)** | **DEFERRED to Phase 2** (requires an explicit verified `.krn -> MusicXML` conversion stage) + `Global EvalBlocklist` |

  - **Explicitly REJECTED (hard-blocked in code):** `openewld_jazz` (EU life+70 copyright risk), `debussy_bnf_and_real_hw_local` (BnF Gallica non-commercial ToS), `imslp_pd_plates_and_autographs`, `rism_iiif_manuscripts`, `cvc-muscima` (`CC-BY-NC`), and all unverified/user-mislabeled pop/game/anime PDMX scores.
- **Global EvalBlocklist (ZERO Eval Leakage — applied uniformly across all allowed rows):**
  1. Load full **`NorthStar v0.2` (`117` pages)** composer/work/file blocklist; **skip `is_negative_control: true` pages (`4/117`)** during eval melodic fingerprint extraction.
  2. Load all **45 `suite31_hw` pieces** (`31` printed + `14` real HW) PLUS **explicit composer+title blocklist rules for all 10 previously uncovered `suite31_hw` pieces**, `gate20`, and `mozart-k458`.
  3. **Non-trivial melodic pitch+rhythm n-gram fingerprint gate:** Compute canonical signed pitch-interval + rhythm n-grams for every candidate MusicXML score and reject any score matching an eval GT fingerprint across `suite31_hw`, `NorthStar v0.2` (non-NC pages), or `gate20` when it hits **either** a non-trivial **`n >= 12`** n-gram with **`>= 4` distinct non-monotonic pitch intervals**, **OR** **`>= 3` distinct matching rare `n = 10` n-grams** (catches renamed arrangements, transpositions, and alternate editions while avoiding false positives on common scalar runs/cadences). Log the EvalBlocklist false-positive rejection rate in the 50-page smoke gate.

---

## 2. Phase-1 Sizing, Bucket Routing & Quota-Balanced Coverage

Sizing is aligned with `/goal` (**`HW >= 0.85` AND `NS >= 80` priority**; Phase-2 printed expansion gated on **`HW >= 0.70`** OR Layer-3 printed saturation) and uses the new **`v7_hw85_full`** stratified bucket preset in `train_uni_v2.py` (`multi_renderer_printed: 0.120`, `rare_printed: 0.025`, `legacy_printed: 0.000`, `neg_control: 0.005`, `85.0%` HW → **true `14.5%` printed with zero weight collapse**):

| Track | Phase-1 Volume | Est. Storage | `domain` Tag (`classify_fullpage_bucket_v2`) | Execution Host |
|---|---:|---:|---|---|
| **Priority 1: Synthetic HW `--full`** (`EXP-D6/D7/D8`) | `13,500` pages (`4,500 × 3`) | `~5.5 GB` | `synth_hw` | Free Kaggle CPU (`0` GPU burn) |
| **Phase 1: Printed `--full`** (High-Diversity) | `10,000` pages (~1× epoch under `v7_hw85_full`) | `~4.8 GB` | `multi_renderer_printed` / `rare_printed` | Local CPU (`~45–60 min`) |
| **Phase 1: Negative Controls (`--full`)** | `400` pages (clean + `*_photo.jpg`) | `~0.2 GB` | `neg_control` | Local CPU (`~2 min`) |
| **Deduplicated `.musicxml.gz` sidecars** | Per unique `canonical_xml_sha256` | `~0.2 GB` | — | Packed in shard sidecar tar |
| **Phase-1 Total** | **`23,900` pages** | **`~10.7 GB`** | All 4 buckets mapped | Fits HF `100 GB` & Colab `/content` |
| **Phase 2: Printed Expansion (GATED)** | `+15,000–30,000` pages (`25k–40k` total) | `+7–14 GB` | `multi_renderer_printed` / `rare_printed` | **Gated behind `HW >= 0.70` OR Layer-3 printed saturation** |

### 2.1 Printed `--full` Stratum Quotas (`10,000` pages)
- **Vocal + Piano / Lieder** (dense `<sys_lyr>`, dynamics, slurs, `<tempo>`, `<dir>`): **24%** (`domain: "multi_renderer_printed"`)
- **Choral / SATB / 5–8 staff polyphony** (multi-voice, `<sys_lyr>`, C-clefs): **17%** (`domain: "multi_renderer_printed"`)
- **Piano / Keyboard Solo** (dense chords, 2–3 staves, tuplets, pedaling, repeats/voltas, `8va`/`8vb`): **20%** (`domain: "multi_renderer_printed"`)
- **Chamber / String Quartet / Orchestral** (4–10 staves, `C-1/C-3/C-4`, transposing mixed keys, `<reh>`): **19%** (`domain: "multi_renderer_printed"`)
- **Rare Idioms** (odd/asymmetric meters `5/4, 7/8, 4/2, 3/2`, pickup bars, mid-bar clef/key changes, double accidentals, percussion `clef-p-2`, grace notes, ornaments, figured bass `<fb>`): **12%** (`domain: "rare_printed"`)
- **Lead Sheets / `<harmony>` (Commercial-Clean Realistic Quota):** **8%** (target band **`6–10%`**, hard gate `harmony_page_rate >= 0.06`, `domain: "multi_renderer_printed"`):
  - Pull **ALL ~555 verified pre-1950 PD `<harmony>` pages** from `pdmx_dedup_clean` + OpenScore.
  - Supplement the remaining ~245 pages with **procedurally harmonized PD folk/chorale/lieder scores** (emitting valid MusicXML `<harmony>` elements actually rendered by the engravers — zero copyrighted PDMX needed).
  - **Diversity contract across ALL ~800 `<harmony>` pages (real PD + procedural):** span the full **60/30/10 Verovio / MuseScore / OSMD** engraver mix, diverse chord text fonts (`MuseJazz Text`, `Carlito`, `Edwin`, `FreeSerif`), rich MusicXML `<harmony>` qualities & slash `<bass>` inversions (`major`, `minor`, `7`, `maj7`, `m7`, `dim`, `sus4`, slash bass), and **both 1-staff lead sheets AND multi-staff PVG (piano-vocal-guitar) layouts**.
- **Multi-page coverage:** Explicitly sample interior pages (`p.2..N-1`) AND final stub pages (`p.N`), not just page 1.
- **True-negative Layer-3 balance:** Include genuine instrumental `--full` pages (`has_layer3_text: false`, `layer_mask: 15`) alongside text-rich pages (`has_layer3_text: true`, `layer_mask: 15`).

### 2.2 Negative Controls (`400` pages, `domain: "neg_control"`, `layer_mask: 15`)
- Empty target (`bekerns: []` / `""`), split 50/50 between:
  1. **Blank staves** (empty staff paper, varied staff counts/sizes/margins), and
  2. **Dense text-only pages** (title pages, program notes, multi-column lyrics/libretto pages, table of contents — no music notation).
- Render 50% clean and 50% degraded (`*_photo.jpg` via `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo`), directly protecting the **`4/4 NC PASS`** gate (`NMHR`).

### 2.3 Synthetic HW `--full` (`EXP-D6/D7/D8`, `13,500` pages) — Visual↔Label Parity Contract
- Pin **`hw-score-sim@75baf97+` (`v0.10.10+`)** (full expressive MusicXML, `C-1/C-2/F-3` clefs, `max_parts=10`, de-collapsed variance, `MAX_POLYLINE_PTS=8192`).
- Run `assembly-serialize bekern --full` **strictly on `hw-score-sim`'s re-exported per-system MusicXML** (NEVER on the raw input MusicXML).
- **Hard-pin ALL unannotated text/callout/persona keys in `hw-score-sim@75baf97+`:**
  - `chord_symbols_prob = 0.0`
  - `annotation_persona = "none"`
  - `overlay_density = 0.0`
  - `caret_callout_prob = 0.0`
  - `margin_annotations_prob = 0.0`
  - Assert on every generated HW page that `manuscript_summary["counts_by_layer"]` has **`0` entries** for `chord_symbols`, `overlay_persona`, and `caret_callout`.
- **Exact `_STROKE_FONT` / metronome visual↔label gate:** Check every character of emitted Layer-3 text (case-folded with `.lower()`) against the exact supported glyph set **`set(_STROKE_FONT.keys()) | {" "}`** (**NOT** `ch.isascii()`, because `_STROKE_FONT` omits `? ; : ( ) " / + # *`!). On any HW page whose emitted Layer-3 text contains a character outside `set(_STROKE_FONT.keys()) | {" "}` OR flattened `<metronome>` `"q = 120"` that is not faithfully drawn, **strip Layer-3 tokens and clear `LAYER_BIT_L3` (`layer_mask = 0b1110`, i.e., `14`)** until `_STROKE_FONT` and metronome glyph rendering are upgraded upstream in `hw-score-sim`.

---

## 3. Variation Matrix, Engraver Contracts & Storage Math

Every rendered printed page samples independently from a deterministic `(seed, unit_key)` SplitMix64 stream:

### 3.1 Multi-Engraver Mix (Printed — Exact Per-System Break Parity)
1. **Verovio `6.4.1` (`60%`, Python `verovio` + `resvg_py`):**
   - Record version dynamically via `tk.getVersion()`.
   - Extract exact per-system measure ranges from SVG `<g class="system">` → `<g class="measure">` 1-based XML ordinals.
   - Vary 5 SMuFL engraving fonts (`Leipzig`, `Bravura`, `Petaluma`, `Gootville`, `Leland`), `scale` (`30–50`), margins (`3%–18%`), page aspect ratios, and horizontal spacing stress (`tight` / `normal` / `loose` via `spacingLinear` / `spacingNonLinear`).
2. **MuseScore 4 (`30%`, `score-render` batch `-j`):**
   - **Valid 6 engraving fonts:** `Leland`, `Bravura`, `Emmentaler`, `Gonville`, `Petaluma`, `MuseJazz` (**NOT** `Edwin`, which is a text font!).
   - **Text fonts (`--musescore-text-fonts`):** `Edwin`, `FreeSerif`, `Libertinus Serif`, `Carlito`, `MuseJazz Text`, `Bravura Text`.
   - **Page sizes (`--musescore-page-sizes`):** `a4`, `a4_land`, `a5`, `b4`, `folio`, `216x279` (explicit mm dimensions; NEVER `letter`).
   - Group `-j` jobs by `(style, dpi)` and export **BOTH `.png` AND `.musicxml` in the same MuseScore job**.
   - Run `assembly-serialize system-breaks` on the MuseScore-exported `.musicxml` and assert strict **`len(pngs) == len(pages)`** AND **`sum(len(sys_measures)) == total_xml_measures`**. Reject any score failing parity.
3. **OSMD / VexFlow (`10%`, Node `render_osmd_batch.mjs`):**
   - Restricted to **single-page scores (`<= 32` bars)** to guarantee exact page/system mapping.
   - `render_osmd_batch.mjs` is patched to accept `--disk-cache-dir` / `--crash-dumps-dir` (launched via ephemeral `chromium.launch`, never `--user-data-dir`), parameterized `deviceScaleFactor` + horizontal spacing stress (`tight` / `normal` / `loose`), and emit exact `GraphicSheet` `measure_ranges` JSON directly from OSMD.
4. **LilyPond (`0%` — Deferred from Phase 1):**
   - Explicitly excluded from Phase 1 until a deterministic Scheme per-system break dumper and Layer-3 text verifier are built and unit-tested.

### 3.2 DPI, Legibility Floor & Compression (Zero Wasted Pixels)
Delete `350–600 DPI` waste; use **4 realistic DPI buckets** with a hard legibility floor:
- `115–145 DPI` (**15%** — restricted to sparse `<= 4`-staff scores & non-A5 pages only)
- `150–195 DPI` (**30%**)
- `200–250 DPI` (**35%**)
- `260–300 DPI` (**20%**)
- **Hard legibility & resolution gates:**
  - `min_staff_space_px >= 6.5` (reject or re-render at higher DPI/scale if violated).
  - Downscale to `max_width <= 2480` BEFORE JPEG encoding, varying interpolation kernels (`LANCZOS` / `AREA` / `BILINEAR`) and margins (`3%–18%`).
  - JPEG encode with `q ∈ [72, 92]`, `4:2:0` chroma subsampling; preserve natural portrait + landscape aspect ratios.

### 3.3 Phone-Photo & Capture Degradation (`photo-degrade.exe --cpu`)
- Apply `photo-degrade.exe --cpu --format jpeg --max-width 2480 --suffix _photo` to **30%** of fresh `--full` printed pages (output named `*_photo.jpg`), **50%** of `neg_control` pages, and **20%** of fresh `--full` HW pages (keeping 80% clean archival HW scans).
- **Verified Phase-1 Storage Math:**
  - `10,000` printed pages × `~480 KB` avg JPEG + tiny `.txt` = **`~4.8 GB`**
  - `400` negative-control pages × `~500 KB` = **`~0.2 GB`**
  - `13,500` HW pages (`EXP-D6/D7/D8`) × `~407 KB` = **`~5.5 GB`**
  - Deduplicated `.musicxml.gz` sidecars (`~15 KB` × unique scores) = **`~0.2 GB`**
  - **Total Phase 1 = `~10.7 GB`** (easily under HF `100 GB` cap after checkpoint pruning and Colab `/content` disk).

---

## 4. Exact Layer-3 Contracts, Pre-Render Sanitizer & Surgical Provenance

### 4.1 Exact Layer-3 Token & Schema Contract
- **Exact 6 Layer-3 tags** emitted by `assembly-serialize bekern --full` and recognized by `bekern_full.py` (`746`-vocab):
  1. `<sys_lyr>` (lyrics)
  2. `<harm>` (chord symbols / `<harmony>`)
  3. `<tempo>` (tempo / metronome text)
  4. `<dir>` (verbal directions / `<words>`)
  5. `<reh>` (rehearsal marks)
  6. `<fb>` (figured bass)
- **Header stripping (`s01+`):** Only system `0` (`s00`) carries `<schema:full>`; systems `s01+` MUST strip `<schema:full>` (enforced in both `uni_omr.py` and the dataset validator).
- **Full-XML slicing:** Always call `assembly-serialize bekern --full --measures START..END` on the full (post-sanitizer) MusicXML so running key/clef/time/harmony state is preserved accurately across page/system boundaries.
- **Required upstream `mscz-rs` fixes (verified before smoke gate):**
  - `parse_harmony()`: Unicode accidental normalization (`♯`/`♭`/`♮`/`𝄪`/`𝄫`), explicit `<kind text="">` handling, decimal `<root-alter>`/`<bass-alter>` parsing, and full `<kind-value>` mapping table (zero rootless, double-root, or leaked MusicXML enum chord tokens).
  - `attr_value()`: support single+double quotes and surrounding whitespace around `=`.
  - Nested `print-object="no"` filtering across Layer-3 and ancestor elements.
  - Multi-`<words>` handling inside a single `<direction-type>`.
  - Beat-0 duplicate **clef/key/time header** deduplication on `--measures` slices (including `!is_beat_zero_start` fallback).
- **Python Pre-Render XML Sanitizer (runs BEFORE Verovio/MuseScore/OSMD AND `assembly-serialize`):**
  - Strip **all** `print-object="no"` elements **except timing-bearing `<note>`/`<rest>`** so Verovio, MuseScore, OSMD, and `assembly-serialize` agree 100% on what is visible while preserving measure durations.
  - Reject empty-measure XMLs (`0` measures or structurally corrupt empty parts) before rendering.
  - Hash the sanitized canonical XML as `canonical_xml_sha256` and store ONE deduplicated `.musicxml.gz` sidecar per unique `canonical_xml_sha256`.

### 4.2 Surgical Provenance Schema (Mandatory on Every Row)
```json
{
  "image": "rerender_full_pr_00/p_000001.jpg",
  "bekerns": ["rerender_full_pr_00/p_000001_s00.txt", "rerender_full_pr_00/p_000001_s01.txt", "rerender_full_pr_00/p_000001_s02.txt", "rerender_full_pr_00/p_000001_s03.txt"],
  "bekern_version": "full",
  "layer_mask": 15,
  "domain": "multi_renderer_printed",
  "source": "rerender_full_v1_verovio",
  "group": "openscore_lieder__schubert_winterreise_01",
  "width": 1654,
  "height": 2339,
  "provenance": {
    "source_id": "openscore_lieder",
    "source_score": "openscore_lieder/schubert_winterreise_01.mxl",
    "source_sha256": "<sha256_of_raw_source_file>",
    "canonical_xml_sha256": "<sha256_of_sanitized_canonical_xml>",
    "xml_entry": "sidecars/xml/<canonical_xml_sha256>.musicxml.gz",
    "source_converter": "musescore4",
    "source_converter_version": "4.4.4",
    "hw_sim_version": null,
    "page_idx_1based": 2,
    "n_pages_in_score": 4,
    "measure_range_indexing": "xml_ordinal_1based_inclusive",
    "measure_ranges": [[18, 21], [22, 25], [26, 29], [30, 33]],
    "engraver": "verovio",
    "engraver_version": "6.4.1",
    "music_font": "Bravura",
    "text_font": "Edwin",
    "page_size": "a4",
    "dpi": 200,
    "min_staff_space_px": 11.2,
    "jpeg_quality": 85,
    "degraded": false,
    "degrade_seed": null,
    "render_seed": 2026120201,
    "mscz_rs_commit": "<runtime_git_rev_parse_head>",
    "has_layer3_text": true,
    "rendered_layer3_tags": ["<sys_lyr>", "<tempo>", "<dir>"],
    "layer3_counts": {"sys_lyr": 42, "harm": 0, "tempo": 1, "dir": 3, "reh": 0, "fb": 0}
  }
}
```
- **Commit pin note:** `mscz_rs_commit` is populated dynamically via `git rev-parse HEAD` in `mscz-rs` at runtime and MUST be **`>= 1e23e42` + Round-2 hardening**.
- **Indexing note:** `measure_range_indexing: "xml_ordinal_1based_inclusive"` means the first `<measure>` element in the canonical XML is ordinal `1` (including anacrusis/pickup `m0` = ordinal `1`), matching `assembly-serialize bekern --full --measures START..END` verbatim.
- With `canonical_xml_sha256` + `xml_entry` + `measure_ranges` stored on every row, any future vocab/layer upgrade can **surgically re-export exact per-system `.bekern` files in ~60 seconds** without re-rendering a single PNG.

---

## 5. Exact Label Quality Gates & 50-Page Pre-Scale Smoke Gate

### 5.1 Per-Page Automated Gates (Zero Silent Poisoning)
1. **Per-system measure-range parity:** `len(bekerns) == len(measure_ranges)`, contiguous coverage across the page, and `sum(len(sys_measures)) == total_page_measures` (`0` misaligned pages).
2. **Visual↔Label Layer-3 Parity:**
   - Pre-render XML sanitizer strips all `print-object="no"` elements (except timing-bearing `<note>`/`<rest>`) before rendering + serialization.
   - On HW pages, hard-pin `chord_symbols_prob = 0.0`, `annotation_persona = "none"`, `overlay_density = 0.0`, `caret_callout_prob = 0.0`, `margin_annotations_prob = 0.0`, assert `manuscript_summary["counts_by_layer"]` has `0` entries for `chord_symbols`, `overlay_persona`, and `caret_callout`, and clear `LAYER_BIT_L3` (`layer_mask = 14`) on any page whose emitted Layer-3 text (case-folded with `.lower()`) contains a character outside `set(_STROKE_FONT.keys()) | {" "}` or flattened `<metronome>`.
   - **Strict `<harm>` regex checks (zero violations):**
     - Zero rootless chord tokens.
     - Zero double-root chord tokens (`^[A-G](?:##|bb|[#b])?[A-G]`).
     - Zero leaked MusicXML `<kind-value>` enum substrings (`dominant-|major-|minor-|diminished|augmented|suspended-|half-diminished`).
3. **Dual-Head Token Budget, FSA & UTF-8 Gate (Gate 5.3):**
   - Encode every page through the dual-head encoder `enc = encode_bekern_full_sequence(...)` and assert:
     - `len(enc["music_ids"]) <= 3950` **AND** `sum(len(s) - 1 for s in enc["text_spans"]) <= 3950` (strictly below `4096` decoder limit on BOTH heads).
     - `0` OOV tokens against `bekern_full.py` (`746`-vocab).
     - `100%` pass on `BekernFullGrammarState(strict=False)` evaluated over `enc["music_ids"][1:-1]` (note: empty `neg_control` rows with `bekerns: []` encode to `[BOS_ID, EOS_ID]`, so `music_ids[1:-1] == []` and skip the non-empty FSA check).
     - Exact UTF-8 round-trip parity on all Layer-3 text spans.
   - **Dense-overflow recovery:** If a dense score exceeds `3950` tokens on either head, re-render at a larger engraver `scale` (fewer bars/page) rather than silently dropping; enforce a hard **`<= 5%` stratum drop cap**.
4. **Quota & True-Negative Gates:**
   - `harmony_page_rate >= 0.06` (Lead Sheet quota `6–10%`).
   - `neg_control` count == `400` (`domain: "neg_control"`, `layer_mask: 15`, empty target).
   - `C:` free space `>= 500 MB` checked per shard.

### 5.2 Mandatory 50-Page Stratified Pre-Scale Smoke Gate
**HARD STOP:** Do NOT scale to `10,000` printed pages or launch `EXP-D6` until a **50-page stratified smoke run** (covering all 3 printed engravers, all 6 strata, clean + `*_photo.jpg`, `neg_control`, and 10 synthetic HW pages) passes **100%** of:
1. **SVG-text vs `bekern --full` recall/precision audit across ALL 3 renderers** (Verovio + OSMD + MuseScore 4 `.svg` export on the smoke-gate subset): `>= 0.99` text-span match between rendered SVG text nodes and emitted Layer-3 tokens.
2. **`0%` `<harm>` regex violations:** zero rootless chords, zero double-root chords (`^[A-G](?:##|bb|[#b])?[A-G]`), and zero leaked MusicXML enum substrings (`dominant-|major-|minor-|diminished|augmented|suspended-|half-diminished`).
3. **HW visual↔label parity gate:** `manuscript_summary["counts_by_layer"] == 0` for `chord_symbols`, `overlay_persona`, and `caret_callout` on every HW page, and `0` phantom out-of-`set(_STROKE_FONT.keys()) | {" "}` or flattened-metronome Layer-3 tokens with `layer_mask & 1 == 1`.
4. **Gate 5.3 dual-head + FSA + UTF-8 check:** `50 / 50` pass (`0` OOV, `0` FSA failures on non-empty pages, `music_ids[1:-1] == []` on `neg_control`, `<= 3950` on both heads).
5. **Disk & Blocklist telemetry gates:** Assert end-to-end **`C:` free-space delta `<= 5 MB`** across the 50-page smoke run, and log the **EvalBlocklist false-positive rejection rate** on candidate scores.
6. **10-page visual eyeball montage** (5 printed across Verovio/MuseScore/OSMD + 5 HW) overlaid with system bboxes and side-by-side `.bekern` Layer-3 tokens, inspected and signed off before full churn.

---

## 6. Execution Schedule & Rollout

1. **Round 1–N `/thoroughly-review`** on this `PLAN.md`, `mscz-rs` Layer-3 fixes, and `build_full_rerender_v1.py` until **5/5 `CLEAN — ZERO ISSUES FOUND`**.
2. **HF & `C:` Hygiene Pass:** Prune obsolete checkpoints + `super_squash_history` to **`HF < 58 GB` before upload** (so `+ 10.7 GB` Phase-1 stays `< 69 GB`, below `< 70 GB` target and `85 GB` hard cap); verify `C:` cache migration, MuseScore 4 `logs` NTFS junction, and full `D:\tmp\rerender_full\...` env isolation.
3. **50-Page Stratified Pre-Scale Smoke Gate:** Run & pass all 6 checks in §5.2 (including 10-page visual eyeball montage).
4. **Priority 1 — Kaggle HW `--full` Churn (`EXP-D6/D7/D8`, `13,500` pages, `0` GPU burn):** Launch `EXP-D6` (`4,500` `v0.10.10+` `--full` HW pages with strict visual↔label Layer-3 parity) immediately after `EXP-D5` finishes, followed by `EXP-D7` and `EXP-D8`.
5. **Phase 1 — Local CPU Printed + NC Churn (`10,000` printed + `400` `neg_control`, `~45–60 min`, `~5.0 GB`):** Stream-tar + deduplicated `.musicxml.gz` sidecars + `C:` `< 500 MB` guard, upload to HF `datasets/iter19/rerender_full_pr_v1/`.
6. **Phase 2 — Printed Expansion (`25,000–40,000` pages, GATED):** Trigger ONLY after `HW >= 0.70` is achieved OR Layer-3 printed saturation is measured on `suite31_hw` / `NorthStar v0.2`.
