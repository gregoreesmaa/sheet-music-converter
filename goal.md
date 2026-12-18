# Session Goal & PM Handoff Charter — Practical On-Device Universal OMR & Score-Intelligence Engine (`2026-12-13`)

> [!IMPORTANT]
> **Self-Starting PM Directive (Zero Prior Context Required):** If prompted **"start working on goal.md"** (or resuming the active session), execute **Section 1 immediately and autonomously**. Do not pause to ask product or routine engineering questions: the architecture, customer decisions, release gates, and task breakdown are locked and ready to execute.

- **Date:** `2026-12-13`
- **Baseline:** `master @ 134ab04` + companion repos (`mscz-rs@ac51588`, `hw-score-sim@a66d471`, `doc-photo-degrade@d49019e`, `omr-northstar@02a944c`)
- **Canonical Document Graph:**
  - **Technical Specification (Final v14 — Converged Across 11 Blind Multi-Agent Adversarial Verification Rounds):** [`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md)
  - **`20–52` Staff High-Resolution Architecture Spec:** [`docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md`](docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md)
  - **Task-by-Task Implementation Plan (`Tasks 1–10`):** [`docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md)
  - **Live Execution & Engineering Ledgers:** [`AGENTS.md`](AGENTS.md) | [`todo.md`](todo.md) | [`progress.md`](progress.md) | [`VARIANCE.md`](VARIANCE.md) | [`docs/UNIOMR.md`](docs/UNIOMR.md)

---

## 1. Immediate Autonomous Startup Protocol (When Prompted `"start working on goal.md"`)

Execute Steps 1–3 in order without asking for confirmation:

### Step 1 — 5-Minute Context Boot
Read these files before modifying code:
1. [`AGENTS.md`](AGENTS.md) (repo layout, conventions, Windows/CUDA/MuseScore gotchas, `D:\tmp` active map)
2. This [`goal.md`](goal.md) (vision, locked product decisions, gates, standing rules)
3. [`docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md`](docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md) (authoritative Final v14 spec)
4. [`docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md) (`Tasks 1–10` execution plan)
5. Top sections of [`todo.md`](todo.md) and [`progress.md`](progress.md) (current verified state & active checkboxes)

### Step 2 — Environment & Resource Check
1. Check `git status --short` in `sheet-music-converter` and the 4 sibling repos (`C:\Users\grego\projects\{mscz-rs,hw-score-sim,doc-photo-degrade,omr-northstar}`).
2. Confirm Local **RTX 4080 SUPER (`16 GB` WDDM)** availability via `nvidia-smi` and check free **Kaggle `2×T4` GPU quota (`30h/wk` + 30 CPU shards)**.
3. **Enforce `0.00` Colab CU spend throughout December 2026:** preserve all `301.79 CU` untouched until January 2027+. All December training, distillation, eval, and data waves run strictly on Local RTX 4080 SUPER + Kaggle (`$0 / 0 CU`).

### Step 3 — Immediate Parallel Subagent Fan-Out (`superpowers:subagent-driven-development`)
Keep the main thread lean for orchestration, integration, and verification. Delegate implementation gruntwork in parallel across `Model="flash"` subagents on **file-disjoint slices** following [`docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md`](docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md), while **serializing integration edits on shared wiring files (`web/worker.js`, `uni_omr_v2.py`, `train_uni_v2.py`, `export_uni_v2_onnx.py`, `uni_omr.py`)—or running overlapping tasks in `Workspace="share"` checkouts merged sequentially on the main thread**:

- **Track A (`Task 1` — Rust/WASM Compiler & Eval Harness):**
  - `converter/eval-harness/src/strict.rs` (`measure_windows()` onset lookup preventing post-errata bar phase shift) + `mscz-rs` (`wasm.rs`, `decode.rs` `Resume-1` contiguous `<staff>` overflow & `8_168_160` `actual_beats` errata isolation, `lib.rs`, `bekern.rs`, `musicxml_import.rs`).
  - Run `cargo test` in `mscz-rs` & `eval-harness`, then rebuild `converter/assembly-serialize/target/release/assembly-serialize.exe` and `web/wasm/mscz_wasm.wasm`.
- **Track B (`Task 2` — Python/JS Decode Parity & `iter29_s2 4k` Baseline Unlock):**
  - Synchronize `grammar.py`, `data.py`, `bar_kv_rewind.py`, `decode_flags.py` + JS `web/bar_kv_rewind.js`, `web/score_combiner.js`, `web/decode_guards.js`, `web/confidence_overlay.js` (deferring `web/worker.js` / `bekern_full.py` wiring merges until serialized).
  - Run the `iter29_s2 4k` (`D:\tmp\iter29-milestones\step_004000_ema.pt` + cross-iter soup & `exp-v3-03`) re-eval on **`OMR-NorthStar v0.3` (`261p`) ONLY** on Local RTX 4080S once Track A's rebuilt `converter/assembly-serialize/target/release/assembly-serialize.exe` and `web/wasm/mscz_wasm.wasm` land (**Phase 1 target: `NS v0.3 >= 62.5`, `HWM Q >= 48.7`**).
- **Track C (`Task 3` — Safari-Safe W4A16 WebGPU + Opset-17 Static INT8 NPU Export & Offline Web Runtime):**
  - Update `tmp-train/mvd/export_uni_v2_onnx.py` + `web/{v2_runtime.js, model_store.js, sw.js, app.js, index.html, serve_lan.py}` + root `web/models/manifest.json` hygiene (coordinating `web/worker.js` integration sequentially).
  - Run 11s GPU QuantVLA `head_temp` calibration and ship Safari-safe (`<= 72.0 MiB` single buffer) opset-19 W4A16 WebGPU + `TopK`/`Loop`-free opset-17 `FLOAT16`-internal static INT8 NPU/CoreML/QNN ONNX exports (`<= 0.5 pp` quant drift) and Service-Worker offline OPFS caching.
- **Track D (`Tasks 4–6` — Standalone `ProseLayoutHead`, `splitAndStitchPacketPages` & Two-Mode Band Stitcher Modules):**
  - Build standalone modules `prose_layout_head.py`, `prose_layout_gt.py`, `ocr_regions.{py,js}`, `packet_splitter.{py,js}`, `@i`-safe `bekern_canon.py`, and gutter-partitioned `band_tiler.{py,js}` (Mode-A vertical `<staff>` zipper + Mode-B `<sys>` stitcher), before serialized wiring into `uni_omr_v2.py` / `export_uni_v2_onnx.py` / `web/worker.js` (`ProseLayoutHead` `<0.4M` 11-class + `orientation_deg` `Recall >= 0.96`, `Packet Split F1 >= 0.98`).
- **Track E (`Task 7` — Zero-CU Kaggle `2×T4` & CPU Data Waves):**
  - Launch Kaggle `2×T4` FP16 parallel harvests (`hw-gold` `3,776p` `--tf-refine` + `EXP-D21` `23,436p`), CPU interior GOLD slicing (`Wave 11b/12`), `V5Wave-Choir-Unicode` / `EXP-D23`, `soft_mplm_weights.py`, and `uni_omr.py` camera augmentations (`apply_real_hw_phone_photo_augment`, `apply_neg_control_photo_augment`, `apply_online_augment`) to pass `VARIANCE.md v5` strict 10D `audit_hw_variance.py <manifest> --strict --v5-10d` (`EXIT 0`).
- **Track F (`Tasks 8–10` — Fast-Path to Unified Two-Gear `144M` Flagship Training on Local RTX 4080S):**
  - Prepare `bekern_full.py`, `uni_omr_v2.py` (`UniOMR-144M` `v3_rebalanced_140m`, `750+259=1009` vocab, `scale_id_emb` / `scale_id_coord_emb`, `ca_xy_stats`, `p2_subpatch_pack`, 4D GQA, `max_mem_tokens=4096`), `iter_recipe.py`, and surgical projector `project_iter29_to_v3_140m.py` (`cos_sim >= 0.81–0.99`).
  - Pass the mandatory 20-step [`optimize-training-perf`](.agents/skills/optimize-training-perf/SKILL.md) gate (`<= 2.24 MP`, `VRAM <= 13.8 GB` [measured `~8.65 GiB`], `--no-cudnn` + CUTLASS SDPA + `--grad-checkpoint`, `GPU util >= 85%`) and commit+push git checkpoint, then **launch continuous flagship Two-Gear `144M` SFT+KD training on Local RTX 4080 SUPER** monitored via `schedule` timers and [`running-an-experiment`](.agents/skills/running-an-experiment/SKILL.md) / [`experiment-finished`](.agents/skills/experiment-finished/SKILL.md) / [`learn-from-northstar`](.agents/skills/learn-from-northstar/SKILL.md).

---

## 2. Business Vision, Customer Personas & Locked Product Decisions

### 2.1 Customer & Strategic Moat
This project builds the **core OMR and score-intelligence model + on-device inference runtime** powering a **digital sheet music library app/service for music collectives (bands, orchestras, choirs)** and general musicians:
- **Collective Managers & Librarians:** Digitize physical/PDF score collections (including multi-part scanned band-folder packets), detect and fix printing/copyist errata, restore faded or handwritten archival scores into legible symbolic notation, and route parts cleanly to performers.
- **Ensemble Musicians & Choir Singers:** Read scores on smartphones, tablets, and laptops with **true symbolic re-engraving/reflow** at any screen size.

### 2.2 Strict Repo Deliverable Boundary
- `sheet-music-converter` (+ its 4 sibling engine repos) delivers strictly:
  1. Universal OMR + 11-class prose/OCR-need flagging (`ocr_regions[]`)
  2. Automatic multi-part PDF packet splitting (`splitAndStitchPacketPages`)
  3. On-device Browser (`WebGPU`/`WebNN`/`WASM`) & Native-App-compatible (`CoreML ANE`/`Qualcomm QNN`/`DirectML`) ONNX/WASM runtime
  4. Structured outputs: `.mscz`, MusicXML 3.1, and `ScoreConversionResponse` JSON
- `web/` and MuseScore `.mscz` export are the **capability testbench** (not a full cloud library database or WYSIWYG notation editor).
- **No image-sliced bitmap reflow.**
- **Explicit OCR Boundary:** Integrating or bundling external multilingual prose OCR models is **out of scope** and handled downstream by the library app. `UniOMR` detects, classifies, orient-tags (`0/90/270`), musically anchors, and flags every region needing OCR, while retaining its `+0.25 MB` inline Layer-3 UTF-8 draft solely so standalone `.mscz` testbench exports remain self-contained.

### 2.3 The 5 Customer Goals (`§2.2` of Spec)
1. **Editable Errata Fixing:** Preserve literal printed rhythmic mistakes inside isolated numbered measures of exact `actual_beats` duration (never shifting downstream bar numbers or injecting visible rests into sibling staves) and flag `"printed_meter_mismatch"` in `flagged_measures[]` + WebUI overlay.
2. **Old & Handwritten Score Digitization:** Transcribe aged/faded `18c–21c` publisher plates, photocopies, copyist manuscripts, and composer autographs (**`OMR-NorthStar v0.3` `HWM Q >= 80` [clean & photo], `CDR/RWP >= 95`, `S_note >= 0.96`**).
3. **Library Intelligence, Packet Splitting & Symbolic Reflow:** Auto-split multi-part PDFs into `ScoreConversionDocument[]`, extract musical metadata, flag 100% of prose/OCR regions across 11 semantic classes (`Prose/OCR Region Detection Recall >= 0.96`, `< 2%` page-number-as-composer confusion), reach **`OMR-NorthStar v0.3 NS >= 80`** and **`24/24` Negative Controls (`0.0% NMHR`)**.
4. **Zero-Datacenter On-Device Execution:** Export ONNX bundles for both browser (`WebGPU`/`WebNN`/`WASM`) and native mobile/desktop apps (`CoreML`/`QNN`/`DirectML`); `10–65+ s/page` upload latency is acceptable (`2–8 s` laptop / `6–18 s` phone standard pages; `10–35 s` laptop / `25–65 s` phone dense 16–52 staff pages, scaling proportionally across Gear-2 bands).
5. **Rare to Have a Mistake (Even on Edge Cases):** Universal `VARIANCE.md` repertoire (**`1–52` staves** including full orchestral/band conductor scores with **`20+`-staff sub-slice `NS >= 75`, `0%` staff truncation, and `effective_sp >= 10.0 px` on `100%` of `20+`-staff pages**; cutaway orchestral, `<multirest>`, transposing winds, percussion, guitar TAB, chord symbols, multi-verse choir lyrics), `0%` compile failure, `CFR_max <= 5%`, calibrated per-measure confidence.

### 2.4 The 6 Locked Customer Product Decisions (`§7` of Spec — Do Not Re-Litigate)
1. **Auto-Split Multi-Part PDFs** into `ScoreConversionDocument[]` records.
2. **Preserve Literal Printed Errata + Flag** `"printed_meter_mismatch"` verbatim without shifting measure numbers or corrupting adjacent bars/staves.
3. **Browser + Native App Export Capability** (opset-19 W4A16 WebGPU + opset-17 static INT8 NPU/CoreML/QNN; routine testing focused on Python + Browser).
4. **OCR Deferred Downstream — OMR Flags All OCR Needs** via 11-class `ProseLayoutHead` `ocr_regions[]`.
5. **Compute Calendar Rule:** `0.00 CU` Colab spend in December 2026 (`301.79 CU` preserved); Local RTX 4080S + free Kaggle only in Dec 2026; Colab CU bursts unlock Jan 2027+.
6. **Native `20–52` Staff Support & Zero Resolution-Excuse Rule:** Full orchestral and concert-band conductor scores (**`20–52` staves**) are a first-class `[P0]` product target. Input resolution and visual-token bandwidth are part of model capacity — **never** blamed as an external ceiling or excused via crushed downscaling (`3.0 px/sp`). Every `20+`-staff page MUST achieve **`effective_sp >= 10.0 px`** via Gear-2 `Thumb (512×512) || B4p/B4l` band tiling (Mode-A vertical staff-group slicing + Mode-B multi-system packing) and Mode-A/B bar-aligned stitching (`band_tiler`); **never** cap `max_parts < 24` (target `52` orchestral parts).

---

## 3. Verified On-Disk Baseline State (`2026-12-13`)

- **Live WebUI Default (`web/app.js:72`, `web/models/iter27_s2_6k/`):** **`iter27_s2_6k`** — `NS v0.3 = 59.88`, `24/24` NC PASS, `117.82 MB` `int4_sym_b64` WebGPU + OPFS, `suite31_hw PR = 0.9428 / 0.9410`, `HW11v = 0.5792 / 0.4937` (`web/wasm/mscz_wasm.wasm` compiled from `mscz-rs@ac51588`; root `web/models/manifest.json` still carries legacy `d_model=384` metadata and must be cleaned up in Task 3).
- **Latest SFT & All-Time HW Champion on Disk:** **`D:\tmp\iter29-milestones\step_004000_ema.pt`** (trained on `56,665`-row `D:\tmp\uni_fullpage_iter29.jsonl`) — **`HW11v = 0.6425 / 0.5780`**, `HWM Q = 48.72`. Scored `NS v0.3 = 57.32` *before* `f40ffea` (`allow_percussion_tab=True`), `mscz-rs@ac51588`, and `Resume-1`; projected **`NS >= 62.5–64+`** on Task 2 re-eval, and serves as the structured-neuron warm-start + Gear-1 BF16 KD teacher for Phase 4 `UniOMR-144M`.
- **Unscored/Auxiliary Checkpoints & Active `D:\tmp` Datasets:**
  - Auxiliary checkpoints: `exp-v3-03-milestones\step_003000_ema.pt` (unscored on `NS v0.3`), `iter27_s2 6k` / `iter29_s2 4k` soup candidates.
  - Certified `D:\tmp` datasets: `uni_fullpage_iter29.jsonl` (`56,665` rows), `exp_d{25..30}_unpacked\` (`32,942` certified `v0.10.19+` `hw_sim` pages), `exp_l8_pre_engraved_house_balanced.jsonl` (`23,436` vintage plates), `v5wave_choir_unicode\` (`16,405` Unicode rows), `hw-gold\` (`3,776` `onb_gold1` + `nifc_partbooks` pages unblocked by `134ab04`), `rlvr_megacorp_unlabeled_10k.tar` (`10,000` pure-HW pages), plus earlier verified clean real-HW GOLD/pseudo waves (`Near-GOLD +78/+31`, `Wave 10` `317`, `Wave 11b` `71`, `Wave 12` `+26`).
- **Companion Repos Latest:** `mscz-rs@ac51588`, `hw-score-sim@a66d471`, `doc-photo-degrade@d49019e`, `omr-northstar@02a944c`.

---

## 4. Ordered Release Gates & Acceptance Thresholds (Phases 1 → 4)

> [!NOTE]
> **Canonical Benchmark Standard (`OMR-NorthStar v0.3` ONLY):** **`suite31_hw` is DEPRECATED (2026-12-13 — superseded by `OMR-NorthStar v0.3`)**. All release gates and ongoing evaluations use **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1) ONLY** (`NS >= 80`, `HWM Q >= 80` [clean & photo], `CDR/RWP >= 95`, `S_note >= 0.96`, `24/24` NC `0.0% NMHR`, `CFR_max <= 5%`). Historical `suite31_hw` numbers in Section 3 are preserved strictly for provenance.

1. **Phase 1 Gate — Unblock `iter29_s2`, Compiler/JS Parity & Safari/NPU Export (`Tasks 1–3`, Days 1–4):**
   - `mscz-rs`, `eval-harness`, Python, and Node JS tests `100%` green.
   - `0` overfull-bar measure shifts or sibling visible rest injections; numbered `actual_beats` errata isolated with `"printed_meter_mismatch"`.
   - `iter29_s2 4k` post-fix **`NS v0.3 >= 62.5`** (`24/24` NC PASS, **`HWM Q >= 48.7`**).
   - Opset-19 W4A16 WebGPU (`<= 72.0 MiB` Safari single buffer) & opset-17 `TopK`/`Loop`-free static NPU INT8 exports pass `<= 0.5 pp` drift gate; promote new best checkpoint to WebUI default.
2. **Phase 2 Gate — 11-Class `ProseLayoutHead` & Multi-Part Packet Splitter (`Tasks 4–5`, Days 5–8):**
   - `< 0.5 MB` size overhead; **Prose/OCR Region Detection Recall `>= 0.96`** (`IoU >= 0.5`, including rotated `90°/270°` labels and short directives) and **`< 2%` page-number-as-composer confusion**.
   - Multi-part PDF band-packet split **F1 `>= 0.98`**; `0.00 pp` music F1 regression.
3. **Phase 3 Gate — Gutter-Aware Two-Mode Band Stitcher, `@i`-Safe `bekern_canon` & Zero-CU Data Waves (`Tasks 6–7`, Days 9–13):**
   - Synthetic 24-staff & 2×12-staff conductor band round-trip **`100%` part/bar/`@i` conservation** (`0` strophic deletions).
   - **`VARIANCE.md v5` strict 10D audit `EXIT 0`** (`Matrix C` `0.55..0.68`, `q < 70 <= 6%` & `q < 65 <= 3%`, `choral_v3plus >= 150p`, `real_hw >= 15%`).
4. **Phase 4 Gate — Unified Two-Gear `144M` Edge Flagship Ship (`Tasks 8–10`, Days 14–24 Dec on Local 4080S; Jan+ optional CU bursts):**
   - Single unified bundle: **`<= 90 MB` WebGPU INT4** (`~84.5 MB` + `1.2 MB` WASM) and **`<= 155 MB` static INT8 NPU** (deduplicated `.bin` weights).
   - Memory bounds: **`<= 72.0 MiB`** single WebGPU buffer; peak worker RAM **`<= 260 MB` WebGPU / `<= 280 MB` NPU INT8**.
   - Accuracy & robustness (`OMR-NorthStar v0.3` ONLY, **`1–52` staves**): **`NS >= 80`**, **`20+`-staff sub-slice `NS >= 75` (`0%` staff truncation, `effective_sp >= 10.0 px` on `100%` of `20+`-staff pages)**, **`HWM Q >= 80` (clean & photo)**, **`CDR/RWP >= 95`**, **`S_note >= 0.96`**, **`24/24` NC (`0.0% NMHR`)**, **`CFR_max <= 5%`**, **`0%` multi-page part-count drift**, and **`0%` `.mscz`/MusicXML compile failure**.

---

## 5. Converged Architecture Summary (Why Unified Two-Gear `144M`)

- **Adaptive Two-Gear Native-Acuity Vision Engine (`staff_space_norm.py`):**
  - **Gear 1 (1-pass full-page):** `B1` (`1408×1024`), `B2` (`1664×1152`), `B3` (`1152×1664`), `scale_id=0`.
  - **Gear 2 (Global + Gutter-Planned Wide Bands):** `Thumb` (`512×512`, `scale_id=0`) + `B4p` (`896×2496`, `scale_id=1`) or `B4l` (`704×3072`, `scale_id=1`), preserving `13.5–15 px/sp` across full 300-DPI widths while keeping Stage-1/2 FP16 buffers `<= 68.25 MiB` (`< 72.0 MiB` Safari cap).
  - **Two-Mode Stitcher:** Gutter-partitioned `band_tiler.py` uses **Mode-A** (monotonic-DP vertical `<staff>` zipper) for tall systems `height(S_r) > H_b4` and **Mode-B** (`ca_xy_stats`-bounded `<sys>` stitcher) for grouped whole systems.
- **Model Core (`v3_rebalanced_140m`, `~141M` Deployed, `750 + 259 = 1009` Fused Transient-KV Vocab):**
  - `backbone_channels = (64, 192, 320, 512)`, `stage_expand = (1.0, 1.25, 2.0, 2.0)`, split even/odd `_patch_merger_4d_onnx`, 4D `p2_subpatch_pack`, `0` axial + `8` global layers (`max_mem_tokens = 4096`, unrolled `chunk_q=256` SDPA, `n_register_tokens = 8`), `8`-layer YOCO decoder (`yoco_cross_banks = (0, 1, 3, 4, 6, 7)`, `deepstack_bank_map = (0, 0, 1, -1, -1, -1)`, 4D GQA `yoco_cross_kv_heads = 6`, `MTP-4`, `ca_xy_stats` FP32 moments), detached `<0.4M` 11-class `ProseLayoutHead`, and canonical `<staff>`-delimited `<prev_state>` + `<partial_bar>` (`747..749`).
- **Surgical Warm-Start (`project_iter29_to_v3_140m.py`):** Per-`GroupNorm(16)` channel placement, structured-importance bottleneck/SwiGLU selection (`cos_sim = 0.81–0.99`), pair-aligned decoder layer mapping `[0,1,2,3,8,9,10,11]`, and Orthogonal Procrustes head rotation before `(2h, 2h+1)` GQA averaging — avoiding SVD collapse (`0.21–0.41`).
- **5-Layer Verification & Errata Isolation:** `@i`-safe `bekern_canon.py` + `mscz-rs` exact `8_168_160` tick grid → lax-ceiling grammar + rational beat tracker → intra-batch `MTP-4` `bar_kv_rewind` (preserving true errata as `"printed_meter_mismatch"`) → page rescue → document-global diagnostics.

---

## 6. Standing Engineering Rules & Falsified Dead Ends (Never Repeat)

### 6.1 Autonomous PM Execution Rules
- **PM Owns Local & Free-Kaggle GPU Execution:** The obsolete Nov 2026 `"DO NOT launch training processes"` rule is permanently lifted. The PM autonomously runs evals, ablations, Kaggle `2×T4` waves, and flagship RTX 4080 SUPER training (`0.00` Dec Colab CU).
- **Mandatory Pre-Launch Gates:** Before ANY flagship training run, pass the 20-step [`optimize-training-perf`](.agents/skills/optimize-training-perf/SKILL.md) gate (`GPU util >= 85%`, `data-wait <= 15%`, Windows 4080S `VRAM <= 13.8 GB`, `--no-cudnn` + CUTLASS SDPA, `--mixstyle-prob 0.0`) AND commit+push named files cleanly to git (`Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>`). Never run `git add -A` with unstaged scratch/cache files.
- **Closed Learning & Experiment Loops:** Follow [`running-an-experiment`](.agents/skills/running-an-experiment/SKILL.md) before launch, [`experiment-finished`](.agents/skills/experiment-finished/SKILL.md) on completion, and [`learn-from-northstar`](.agents/skills/learn-from-northstar/SKILL.md) (`OMR-NorthStar v0.3` ONLY; `suite31_hw` deprecated 2026-12-13) before launching the next training run. Keep [`progress.md`](progress.md) and [`todo.md`](todo.md) current with measured numbers only.
- **Permissive Stack & Commercial Allowlist:** Keep all weights, code, and training corpora strictly permissive (`MIT`/`BSD`/`Apache-2.0`; `VARIANCE.md v5` commercial allowlist). Never use quarantined NC/copyrighted sources (`cvc-muscima`, `debussy-omr`/`real-hw-train-debussy`, `openewld`, `rism-pdm-hw-intl`, `stage2_strips/`, `EXP-D22..D24`).

### 6.2 Empirically Falsified Dead Ends (Never Repeat)
1. `AnyRes` square grid tiling or zero-retrain band-tiling without cross-band context (`-12.7` to `-26.7 pp`).
2. Generic natural-image ViTs (`SigLIP2-NaFlex` `-52.4 pp`) or `1.5×` global horizontal upscaling (`EXP-A13` `2.3×` slower, `+0.01` text).
3. Disabling `InkTokenRouterV2` (`-6.1 NS`, `4.5×` slower) or stripping `SysYHead + SysCountHead + struct=3.0` (`iter26_s2` `-8.64 NS`).
4. `ViR+ViCO` (`-1.31 pp`), `MixStyle2d` (`ov-24` monotonic degradation — keep `--mixstyle-prob 0.0`), `ColumnarStaffRectifier` (`EXP-A01`), `SoftBandCrossAttn` (`EXP-V3-04` `-1.80 NS`), or unvalidated `TextBandROIBridge` (`EXP-A11`).
5. Hard-masking bar duration overflow/underfill in grammar, post-hoc algebraic duration flipping (`-1.2` to `-18.6 pp`), stochastic `T=0.70` resampling (`0/104` BoN-4 wins), or eval-only `CLAHE`/sepia MBR (`-2.0 pp`).
6. Vision-free symbolic Music-LMs/RMs (`-6.8 pp`), 1D-DTW render-diff RLVR (`EXP-U08/08b`), post-WSD proxy RLVR (`EXP-L6c/L5d`), post-SFT Gram-only SSL (`EXP-SSL-01`), SpinQuant Walsh-Hadamard folding on W4A16 (`-28 pp`), or dense orthogonal SVD across nonlinear `SwiGLU`/`GELU` units (`cos_sim 0.21` vs `0.81–0.99` structured `topk`).
