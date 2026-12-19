# AGENTS.md — sheet-music-converter

Image of sheet music in, MuseScore file (`.mscz`) out. Two pipelines: a
synthetic training-data generator and the image-to-notation converter.
Everything is Rust, split into small single-purpose crates.

## Layout

| Path | What it does |
|---|---|
| `tmp-train/mvd/` | **[ACTIVE]** `UniOMR-v2` / Two-Gear `144M` PyTorch training, evaluation, surgical warm-start projection, and ONNX export engine (`uni_omr_v2.py`, `train_uni_v2.py`, `export_uni_v2_onnx.py`, `eval_uni_suite31.py`, `band_tiler.py`, `bekern_canon.py`, `bar_kv_rewind.py`, `staff_space_norm.py`). |
| `web/` | **[ACTIVE]** Offline-capable Browser (`WebGPU`/`WebNN`/`WASM SIMD`) + static NPU ONNX runtime, OPFS model store, Service Worker, & MuseScore WASM capability testbench (`v2_runtime.js`, `worker.js`, `model_store.js`, `app.js`, `sw.js`, `serve_lan.py`, `wasm/mscz_wasm.wasm`). |
| `converter/eval-harness` | **[ACTIVE]** Rust `suite31_hw` strict/notation evaluator (`strict.rs`) + `mscz-rs` scoring bridge. |
| `data-gen/score-render` | **[ACTIVE]** MusicXML/MEI/ABC/MSCX/MSZ → clean PNG + ground-truth JSON. Prefers the `musescore` backend (headless export, real engraving, plus `.musicxml` ground truth), then `verovio`/`lilypond`, else built-in `StubRenderer`. Zero-dep. `--renderer`, `--musescore-bin`, `--musescore-fonts A,B` (engraving fonts), `--musescore-text-fonts X,Y` (full cross product; sets all 60 `*FontFace` keys), `--musescore-page-sizes` (European metric mm: `a4`, `a4_land`, `a5`, `a5_land`, `b4`, `folio`, `WxH`). JSON records `font` + `text_font`. |
| `data-gen/photo-degrade` | **[ACTIVE]** Thin facade backed by companion `doc-photo-degrade`. Clean PNG → degraded phone-photo PNG/JPEG (`--format png\|jpeg`, `--max-width` default 2480). Stages: paper grain → `degrade_paper` (foxing, mottling, fibers, water damage) → `degrade_ink` (fading, dropout, bleed-through, toner) → page bend (edge/spine/ripple, tear-free) → perspective → ink-aware artifacts (tears, coffee, pencil, folds, highlighter) → `degrade_wear` (heavy ink loss, printer banding/streaks/toner/misregistration, eraser swirl+smudge, water/oil stains) → lens distortion → tilt-shift/uniform focus → lighting → chromatic aberration → `degrade_capture` (motion blur, prints, tape, holes, exposure) → grain → JPEG round-trip. Seeded ChaCha8 RNG; every output paired with a JSON param record. |
| `data-gen/hand-ink` | **[LEGACY — SUPERSEDED BY `hw-score-sim`]** Clean render PNG → handwritten-ink-variant PNG + per-file JSON params. Deterministic Rust port of `tmp-train/hw-synth/v3` level `v3_high`. Do not use for new HW waves; use companion `hw-score-sim`. |
| `data-gen/dataset-pack` | **[ACTIVE]** Validate image↔notation pairs by stem, train/val/test split, SHA-256 manifest, DVC-friendly layout. |
| `data-gen/score-corpus` | Real training & benchmark source: OpenScore Lieder `.mscx`, `suite31/` & `suite31_hw_manifest.json`, `gate20/`, `renders/`, `renders-fonts/`, `degraded10/`. |
| `harvests/` | **[ACTIVE]** Strictly flat, self-contained data-source registry (`harvests/<source-slug>/` with 6 files: `GOAL.md`, `PROGRESS.md`, `RESULT.md`, `QUALITY.md`, `LICENSE.md`, `POINTERS.md`). Check FIRST before probing any archive; governed by `.agents/skills/data-harvests/SKILL.md`. |
| `data-gen/pipeline-orchestrator` | Drives `render → vary → degrade → pack` from one TOML config. Config/RNG/hashing/CLI are std-only, with a single permissive `image 0.25` (`jpeg` feature) dependency for JPEG output. Stage bodies are deterministic placeholders behind the `(seed, stage, key)` contract — see below. |
| `converter/ingest-cleanup` | **[LEGACY CLASSICAL SCAFFOLDING]** Photo → deskewed binary image. EXIF normalize + blur/glare quality gates (superseded in production by `UniOMR` end-to-end preprocessing). |
| `converter/layout-staff` | **[LEGACY CLASSICAL SCAFFOLDING]** Classical staff-system fallback (superseded by `UniOMR` + `staff_space_norm.py`). |
| `converter/symbol-detect` | **[LEGACY CLASSICAL SCAFFOLDING]** Classical glyph-box stub + `OnnxDetectorHook` (superseded by `UniOMR` end-to-end decoder). |
| `converter/assembly-serialize` | **[ACTIVE — BACKED BY `mscz-rs`]** Note list / `bekern` → MusicXML **3.1-first** (4.0 opt-in) + loss table + validators → `.mscx` / `.mscz` (zip). Subcommands: `serialize`, `validate`, `mscz`, `pack`, `example`. |
| `converter/pipeline-orchestrator` | **[LEGACY CLASSICAL SCAFFOLDING]** Drives legacy `ingest → layout → symbols → serialize` from one TOML config. Std-only; layout/symbol stages are deterministic placeholders. |
| `scripts/run-data-generator.sh` | `bash scripts/run-data-generator.sh [CONFIG] [EXTRA...]` → cargo run data-gen orchestrator. Defaults to `config.example.toml`. |
| `scripts/run-converter.sh` | Same shape for the converter orchestrator. |
| `converter/pipeline-orchestrator/samples/` | Local 1×1 test PNGs (`sample-page.png`, `sample-page2.png`). Synthetic only. |
| `converter/pipeline-orchestrator/test-musicxml.toml` | Local test config: `format = "musicxml"`, `input_dir = "samples"`. Not the default. |

## Run

```bash
bash scripts/run-data-generator.sh            # 16 scores → out/{render,vary,degrade,pack}
bash scripts/run-converter.sh converter/pipeline-orchestrator/test-musicxml.toml
cargo run --release -p photo-degrade --manifest-path data-gen/photo-degrade/Cargo.toml -- --input IN --out-dir OUT --format jpeg   # fast path: release + threads
cargo run -p assembly-serialize --manifest-path converter/assembly-serialize/Cargo.toml -- pack --input notes.json --out outdir
```

Both `run-*.sh` wrappers pass `--release`: pixel loops are 10–50× slower
in debug. `photo-degrade` also threads across files (per-file seeds, so
output is bit-identical to sequential runs). Measured: 10 full pages in
~6 s release-parallel vs ~13 min debug-sequential (~130×).

On Windows use Git Bash (`C:\Program Files\Git\bin\bash.exe`); bare `bash`
resolves to the WSL stub and fails. Each crate also runs standalone —
`--help` on any binary lists its flags.

## Conventions (do not break these)

- **Determinism:** every byte derives from `(seed, stage, unit key)` via
  SplitMix64 (`stream_for`) in the orchestrators, ChaCha8 in `photo-degrade`.
  Same config + inputs ⇒ bit-identical outputs. Keep per-unit streams
  independent; never mix run order or history into the RNG.
- **Resume:** stage completion is append-only in `<out>/.pipeline-state`
  (`v1 <stage> <unit>` rows + `seed=` header). Fresh runs truncate it;
  `--resume` skips recorded units and refuses a seed mismatch. Artifacts are
  written to `*.tmp` then renamed so a killed run never leaves a half-file.
- **Seams:** to swap in real backends (Verovio, ONNX detector, tar packer),
  keep the function signatures, the `(seed, …)` stream derivation, the
  `write_artifact` tmp+rename helper, `mark_done` calls, and on-disk
  naming/layout. Downstream stages read fixed filenames — change readers and
  writers together.
- **CLI shape:** `-c/--config`, `--resume`, `--from`, `--only`, `--dry-run`,
  `--seed`, `--fail-after`, `-h/--help`; exit `0` ok / `1` config error /
  `2` fail-after trip. Orchestrator configs: paths resolve relative to the
  config file. `test-musicxml.toml`-style throwaway configs live next to
  `config.example.toml` — don't commit secrets in them (there are none).
- **Deps:** `converter/pipeline-orchestrator` stays std-only; `data-gen/pipeline-orchestrator` keeps config/RNG/hashing/CLI std-only with `image 0.25` (`jpeg`) for JPEG output. Stage crates may use crates.io
  (`image 0.25` with `png`+`jpeg`, `clap 4` derive, `zip 2` for `.mscz`,
  `kamadak-exif`, `rand`/`rand_chacha`, `serde`, `sha2`, `walkdir`).
- **Licenses & Owner's Legal Intent (Plain-Language Mindset):** keep all
  third-party dependencies and training inputs permissive
  (`MIT/BSD/Apache/CC0/PDM-1.0/CC-BY-4.0`; no AGPL/GPL tools in the path, no
  Ghostscript, no MuseScore binary dependency). Outbound repository code
  (`LICENSE` + `NOTICE`) and UniOMR trained weights/ONNX artifacts
  (`MODEL_LICENSE.txt`) are **Proprietary — All Rights Reserved**.
  Gregor's plain-language legal intent (preserve this exact balance in all
  future UI/legal edits):
  1. **Use on `bigband.eesmaa.eu/omr/` is free & easy:** Anyone can convert
     sheet music on the official site for free — personal or commercial.
  2. **Converted `.mscz` / MusicXML outputs are 100% the user's:** Zero
     restrictions, zero attribution required — users may edit, sell, publish,
     or even train AI on their own converted `.mscz` files (subject only to
     third-party copyright in the input sheet music).
  3. **Nobody may copy or re-host the tool, model, weights, or code:** Disallow
     *all* copying, extraction, redistribution, re-hosting, automated scraping,
     or AI-training/distillation on the model/weights/runtime/code — **neither
     commercial NOR non-commercial/hobbyist** — to protect any future business.
  4. **No obligation to keep the site up:** The free webpage is provided
     "as-is" and can be modified or shut down at any time with zero liability.
  5. **Keep legal UI minimal, Estonian-friendly, and enforceable in Estonia:**
     English legal docs (`TERMS.txt`, `LICENSE.txt`) + Estonian `PRIVACY.txt`
     (contact `gregoreesmaa1@gmail.com`), minimal uncluttered clickwrap gate,
     Estonian law (`VÕS` / `AutÕS` / Harju Maakohus) as home base, and
     permanent origin-IP model-download logging (`model_downloads.jsonl`).
- **Notation:** MusicXML 3.1 is the default emit; 4.0 is opt-in with an
  explicit loss table. `assembly-serialize pack` is the reference for
  `.mscz` output. Fixes-per-page vs manual-entry time is the correction-UX
  gate; `fixes-per-page` beats raw SER for product decisions.
- **Development loop (`train -> eval -> learn -> change -> repeat`):**
  The core engineering loop of this repo is **train → evaluate on
  `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1)
  ONLY → forensic learn (`.agents/skills/learn-from-northstar/SKILL.md`:
  eyeball worst vs best NorthStar categories `CDR`/`RWP`/`ALS`/`HWM`,
  expressive/structural axes, negative controls, run CPU ablations, diagnose
  root causes) → change (fix code/data/tests, commit & push) → repeat**.
  Never launch a new training run without completing the `learn-from-northstar`
  forensic loop first. *(`suite31_hw` was formally **DEPRECATED on 2026-12-13**
  in favor of `OMR-NorthStar v0.3` ONLY; historical `suite31_hw` numbers are
  kept strictly for provenance, and `tmp-train/mvd/eval_uni_suite31.py` is
  retained only as a helper module imported by `eval_uni_northstar_infer.py`.)*
- **Pre-launch training perf gate (MANDATORY):** Before committing to or
  launching ANY flagship `iter` training run (Local 4080 SUPER, Colab
  A100/H100/L4, or `>= 4k`-step GPU run), activate
  `.agents/skills/optimize-training-perf/SKILL.md` and pass the 20-step perf
  gate (`GPU util >= 85%`, `data-wait <= 15%`, Windows 4080S `VRAM <= 13.8 GB`)
  plus the numerical/gradient Parity Gate before launching.
- **Mandatory Async Process Sanity Monitoring:** Whenever you start ANY
  asynchronous / background process (training, post-SFT RLVR, head refresh,
  evaluation, data harvest, export, or build), you MUST actively monitor it
  early and periodically (via `NotificationTimeoutSeconds` or scheduled sanity
  checks — never "fire and forget" overnight) for: (a) **throughput / step
  speed** (catch pathological slowdowns like 120 s/step RLVR within the first
  few minutes, not 6 hours later), (b) **loss / reward / gradient-norm
  convergence** (catch NaN/Inf, flat/diverging loss, or saturated reward
  plateaus early), and (c) **errors, stalls, OOMs, or excessive autosave/I/O
  thrash**. Intervene immediately if any metric is unhealthy or plateaued.
- **Training data variance & 19c–21c era coverage (MANDATORY):** Every new
  training dataset, synthetic-HW batch, real-HW harvest, or printed re-render
  MUST satisfy [`VARIANCE.md`](VARIANCE.md) (**`VARIANCE.md v5`** 10D variance
  hypercube, `audit_hw_variance.py` strict `EXIT 0`: `18c–21c` era balance,
  real HW `<=18c <= 45%`, `19c >= 20%`, `20c–21c >= 35%` [combined
  `19c–21c >= 55%`, `era=unknown <= 5%`] / synth HW `50–65%` 20c–21c modern
  presets, 4 DPI buckets, `65/35` photo/clean parity, `Matrix C` `0.55..0.68`,
  JPEG quality `q < 70 <= 6%` & `q < 65 <= 3%`, anti-variance-collapse gates
  `variance_ratio ∈ [0.85, 1.25]` & `within_page_std_ratio >= 0.85`,
  layout/font/musical/Layer-3/`neg_control` quotas, commercial allowlist, and
  per-row surgical provenance) before training.
- **Mandatory HPO in Every Training Cycle:** Every training iteration
  (`iter32+`) MUST incorporate targeted HPO (`EXP-HPO-01..04`: post-hoc
  decode-guard/inference sweep + staged training HPO + outer-loop DoReMi bucket
  updates) and/or promoted differentiable parameterizations (`EXP-DIFF-01..04`)
  — never leave HPO unused.
- **Mandatory RLVR in Current Training Process:** Post-SFT `RLVR`
  (`--rlvr-grpo` on `rlvr_megacorp_unlabeled_10k.tar` + `OMR-NorthStar v0.3`
  gating) MUST be integrated as a standard stage of every flagship training
  cycle (`iter31` post-SFT / `iter32+`), not deferred indefinitely. For
  `iter33+`, `train_uni_v2.py` has **hardcoded in-process automatic post-SFT
  RLVR** (`--auto-post-sft-rlvr`, auto-enabled by default on `>= 4k`-step
  `v3_rebalanced_140m` runs and passed by `iter_recipe.py`'s `iter33`
  `s2_full`), so manual second-command chaining is no longer needed.
- **Strictly Standalone Single-Page Decoding (No Cross-Sheet `<prev_state>` Dependency):**
  Per explicit user decision (2026-12-14), a proper OMR solution MUST decode
  every single page completely standalone without relying on multiple sheets or
  prior-page `<prev_state>` carryover. Always use boundary-tolerant single-page
  decoding and `pseudo_consensus_filter.py` (`standalone_page_only=True`).
- **`20+`-Staff Native Support & Zero Resolution-Excuse Rule (MANDATORY):**
  Full orchestral/band conductor scores (`20–52` staves) are a first-class
  `[P0]` target. Input resolution and visual-token bandwidth are part of model
  capacity — NEVER treat downscaled single-pass resolution (e.g., `3.0 px/sp`)
  as an external ceiling or excuse for `20+`-staff errors. Enforce
  `hwsim_max_parts >= 24` (`52` orchestral target) and guarantee
  `effective_sp >= 10.0 px` via Gear-2 `Thumb (512×512) || B4p/B4l`
  (`band_tiler.py` Mode-A vertical staff-group slicing + Mode-B multi-system
  packing & bar-aligned stitching) for any page whose single-pass Gear-1 resize
  drops below `10.0 px` (`100%` of `20+`-staff pages). See
  `docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md`.
- **Calendar Compute Rule (Customer Decision — MANDATORY):**
  **December 2026: `0.00` Colab CU burn** — preserve all `301.79 CU` untouched.
  All December training, distillation, evaluation, and data harvests run on
  **Local RTX 4080 SUPER (`16 GB` WDDM, `$0 / 0 CU`)** and **free Kaggle
  (`30h/wk` `2×T4` + 30 CPU shards, `$0 / 0 CU`)**. **January 2027+:** Colab
  A100/H100 CU bursts unlocked.
- **Subagent-First Delegation (`Model="flash"`):** Keep the main PM thread
  lean for orchestration, synthesis, and verification. Fan out parallel
  implementation, codebase research, and blind audit tasks across disjoint
  `Model="flash"` subagents (`superpowers:subagent-driven-development`).
- **Strict Product & OCR Scope Boundary (One-Way OMR → OCR Handoff, Zero Route-Back Heuristics):**
  This repo builds strictly the on-device OMR + layout/OCR-flagging model
  (`ProseLayoutHead` 11-class `ocr_regions[]`), automatic multi-part PDF packet
  splitter (`splitAndStitchPacketPages`), browser/NPU ONNX+WASM runtime, and
  `.mscz`/MusicXML 3.1/`ScoreConversionResponse` outputs (`web/` is the
  testbench; no image-sliced bitmap reflow). External multilingual prose OCR
  models belong downstream in the customer library app (with an optional
  evaluation bridge in `tmp-train/mvd/ocr_bridge.py` for NorthStar grading).
  **Clean one-way boundary:** closed-set musical symbols (`dyn-*` dynamics like
  `f`/`mf`/`p`/`sfz`, hairpins, `nav-*` like `D.C.`/`D.S.`/`Fine`/`Coda`/`Segno`)
  resolve natively inside `bekern` and are **never** offloaded to OCR; conversely,
  once OMR offloads an open-vocabulary span/region to OCR, **never add
  deterministic wordlists or post-hoc heuristics to route it back to OMR** —
  there is no deterministic check better than the OMR/OCR boundary itself, so
  fix routing errors upstream in the model/boundary rather than layering
  route-back filters. **Lyrics-Free OMR (`Always-OCR`):** OMR NEVER trains on
  or outputs lyric words — it emits only closed-set musical symbols plus
  structural `<sys_lyr>` note-anchors (`v=N @k lyr-*`); lyrics are ALWAYS
  supplied by OCR, and if OCR finds nothing or fails alignment, the lyric span
  is cleanly omitted (retaining only structural anchors so `mscz-rs` emits zero
  `<lyric>` elements) rather than falling back to OMR lyric drafts.
  High-confidence literal printed rhythmic errata MUST be
  preserved verbatim inside isolated numbered `actual_beats` measures and
  flagged `"printed_meter_mismatch"` (never shifting downstream measure numbers
  or injecting visible rests into sibling staves).
- **TypeScript-First Frontend & ~100% FE Test Coverage (`web/AGENTS.md`):**
  All first-party `web/` frontend code lives in strict TypeScript (`web/src/*.ts`)
  and compiles via `npm --prefix web run build` (`tsc`) to zero-bundler ES modules
  (`web/*.js`). Never hand-edit emitted `web/*.js` files. All new/modified FE logic
  MUST have TypeScript tests in `web/tests/` (`npm --prefix web test` +
  `npm --prefix web run test:coverage`) targeting **~100% coverage** via fast
  pure-TS unit tests plus focused E2E integration tests. See `web/AGENTS.md`.
- **Git checkpoint before training:** Always run tests, commit, and push
  (using `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>`)
  after every set of code/doc changes **before** launching a new GPU
  training run, so every run maps cleanly to an exact pushed commit. Never
  stage untracked scratch/cache files via `git add -A`.
- **Full Autonomous Operation (MANDATORY):** Operate end-to-end without
  pausing to ask for confirmation on routine engineering or compute-allocation
  decisions — including running `iter29_s2` re-evals, training `UniOMR-144M`
  Two-Gear SFT+KD on Local RTX 4080S, dispatching Kaggle `2×T4` harvests,
  exporting/verifying Safari-safe W4A16 WebGPU & static NPU ONNX bundles,
  applying verified audit fixes, committing/pushing, and updating WebUI to
  strictly better checkpoints. Only pause for genuinely destructive/irreversible
  actions (deleting unarchived checkpoints/data), hard external blocks, or
  explicit product/goal-gate changes.

## Split-off companion repos

- The four sibling repos split off from this project are **OK to edit
  directly from within tasks in this repo** whenever engine fixes, new
  features, or optimizations belong upstream (never duplicate their engine
  code back into `sheet-music-converter`):
  - `C:\Users\grego\projects\mscz-rs` (`mscz-rs@ac51588` — Rust MusicXML/MSCX/MSCZ + `bekern` crate)
  - `C:\Users\grego\projects\hw-score-sim` (`hw-score-sim@a66d471` — Python handwritten score simulator)
  - `C:\Users\grego\projects\doc-photo-degrade` (`doc-photo-degrade@d49019e` — Rust phone-photo degradation engine)
  - `C:\Users\grego\projects\omr-northstar` (`omr-northstar@02a944c` — OMR-NorthStar v0.3 benchmark & evaluation harness)
- Run the companion repo's test suite before committing/pushing, and use
  git attribution `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>`.

## Session docs (read these first, keep them current)

- `goal.md` — **self-starting PM handoff charter** (`"start working on goal.md"`):
  immediate boot sequence, customer goals & locked product decisions, Phase 1–4
  release gates, and falsified dead ends.
- `docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md` —
  **converged Final v14 technical architecture spec** (Two-Gear `144M`,
  Safari/NPU ONNX contracts, 11-class `ProseLayoutHead`, packet splitter,
  two-mode stitcher, 5-layer verification & errata isolation).
- `docs/superpowers/specs/2026-12-18-20plus-staff-highres-architecture.md` —
  **`20–52` staff high-resolution architecture spec** (Adaptive Two-Gear
  `effective_sp >= 10.0 px`, Mode-A/B `band_tiler`, `max_dec_len=12288` +
  `NTK rope_base=100000`, lossless `beKern` compression, crop-first 4080S /
  Jan H100 `colab_h100_highres`, `VerticalSpatialLayoutHead`, `jit_orch_stacker.py`,
  `OP_MEASURE_REPEAT`, and 4-phase rollout).
- `docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md` —
  **task-by-task implementation plan (`Tasks 1–10`)** paired with `goal.md`.
- `todo.md` — the plan of record: verdicts, workstreams, experiment log.
- `progress.md` — the current measured state: what is done and verified
  on disk, what is queued, what is next. Numbers there are measured, not
  projected.
- `VARIANCE.md` — mandatory training-data variance & 19c–21c era-coverage
  standard (`v5` 10D hypercube, era floors, DPI/scale buckets, photo/clean &
  anti-collapse gates, commercial allowlist, `audit_hw_variance.py`).
- `docs/UNIOMR.md` — UniOMR neural OMR architecture, training, and eval reference.
- `.agents/skills/optimize-training-perf/SKILL.md` — mandatory pre-launch
  20-step training perf gate, 3-axis optimization checklist, empirical speed
  ledger, and numerical/gradient parity gate (activate before any flagship
  `iter` training run).
- `.agents/skills/running-an-experiment/SKILL.md` &
  `.agents/skills/experiment-finished/SKILL.md` — mandatory experiment
  directory lifecycle (`experiments/YYYY-MM-DDTHH-MM-<slug>/`) and
  post-run `OUTCOME.md` + verdict actions.
- `.agents/skills/learn-from-northstar/SKILL.md` — mandatory post-evaluation
  forensic learning loop for `OMR-NorthStar v0.3` (sole canonical benchmark;
  `.agents/skills/learn-from-suite31/SKILL.md` is **DEPRECATED as of
  2026-12-13**).
- `.agents/skills/hw-gold-harvest/SKILL.md` — mandatory real-HW GOLD matching &
  single-page promotion pipeline (visual canvas/staff-count gate → forced
  single-page `[m_start, m_end)` & `<sys>` alignment/slicing → eyeball QA;
  never merge unsliced/multi-page GOLD matches into training manifests).
- `.agents/skills/data-harvests/SKILL.md` — mandatory flat data-source registry
  playbook (`harvests/<source-slug>/` with 6 files + Outcome/Quality enums;
  check `harvests/` FIRST before probing any archive and update immediately on
  every probe, harvest, alignment, pseudo-label, promotion, or quarantine).
- Read `AGENTS.md`, `goal.md`, the Final v14 spec/plan, and the top sections of
  `todo.md` + `progress.md` at the start of any session or goal continuation
  before touching code. Update `progress.md` whenever a worker result is
  verified on disk (files changed, test counts, metric values, open gaps).
  Update `todo.md` when a workstream changes state. Never edit `goal.md` gates
  without an explicit user decision.

## External consultation

- Antigravity (`agy` CLI at `C:\Users\grego\AppData\Local\agy\bin\agy.exe`,
  v1.5.3, seen 2026-11-07): a stronger-model consultant the user offers
  for advice/ideas. Consultation only — never delegate implementation work
  to it. Usage: `agy -p "<self-contained question>"` (single
  non-interactive turn; add `--effort high` for hard calls). Rate-limited
  with ~5 h cooldown: spend calls on high-leverage verdicts (architecture
  decisions, design-doc review), not routine debugging; one focused
  evidence-packed question per call. Record every consultation in
  `progress.md` (question, verdict, effect on the decision).

## Current state / known gaps

- Stage crates do the real work; orchestrators only sequence. Because the repo
  root has no `Cargo.toml`, pass `--manifest-path <crate>/Cargo.toml` to
  `cargo test`: `cargo test --manifest-path data-gen/photo-degrade/Cargo.toml`
  covers determinism + bend-mode recording + warp-fit/rotation bounds +
  GPU-backend parity (21 main tests, 9 `gpu_backend` tests);
  `cargo test --manifest-path data-gen/score-render/Cargo.toml` covers
  fonts/style/combo/slug/job-file/stem-clearing/page-sizes (17 tests);
  `cargo test --manifest-path data-gen/pipeline-orchestrator/Cargo.toml` covers
  JPEG magic/dims + determinism; and
  `cargo test --manifest-path C:\Users\grego\projects\doc-photo-degrade\Cargo.toml -p degrade-gpu`
  covers the 7 WGPU kernels + light+CA and bend+perspective fusions + fused
  bench, plus three test-verified but not yet pipeline-wired modules: `chain.rs`
  (resident single-submit run of all 8 dense stages, bit-exact vs separate
  calls), `sparse.rs` (dense halves of ink/wear/capture with bounded CPU
  parity), `sepblur.rs` (separable two-pass blur, u8 diff ≤ 1 vs single-pass).
  28 passed + 3 ignored (2 benches + 1 timing probe). The noise uniform is 16
  floats (64 B `Nse` struct) — an 8-float buffer fails bind-group validation.
  `converter/.../from-degraded10.toml` runs the converter over the 10
  realistic degraded JPEGs. `data-gen/.../samples10.toml` is the small
  seeded demo config (placeholder pixels, not for training).
- MuseScore headless: NEVER set `QT_QPA_PLATFORM=offscreen` — the stock
  Windows install ships only `qwindows.dll`, and a missing platform plugin
  hangs the process on an invisible dialog (plus the zombie then swallows
  later invocations via single-instance forwarding). The native platform
  exports headlessly. Every score-render MuseScore invocation runs with a
  per-process TEMP/TMP shard (`score-render-ms-<pid>`) so parallel runs get
  separate single-instance sockets and a stale lock can't silently swallow a
  launch. Always verify no `MuseScore4` process lingers before re-running.
- score-render batch mode (`-j` job file, one MuseScore launch per style
  group, default on): `--musescore-dpi N` (default 300 ≈ final training size,
  ~16x fewer pixels than the 1200 dpi default; `-r` is NOT passed in job
  mode, so without the flag every page renders at 9924x14028). Before each
  export, previous outputs for that stem are deleted
  (`clear_stem_outputs`) — without this, re-renders into a dirty out dir are
  invisible to the path-diff and wrongly fall back to stub. Regression: all
  500 big500 scores render via `musescore-batch`, zero stubs.
- photo-degrade geometry never loses notation: perspective warp is fit per
  corner (inward motion kept whole, outward trimmed to a 0.4% bleed sliver;
  `warp_fit_scale`/`warp_out_px` recorded), barrel distortion is rescaled to
  the same sliver budget (`dist_fit_scale`), inward (pincushion) pull is
  folded outward at sample time, rotation is +/-10 deg with the
  canvas expanded to fit (dark desk fill, `rotation_deg` recorded). Photo
  framing (pre-rotation) samples an inset (desk pad 0.8–4.5% of min-dim
  per side, ~70% of pages) or a tight crop (frame cuts into the page,
  ~30%); tight cuts are clamped per edge to the measured quiet margin
  minus a safety buffer (>= 3 px), so notation never leaves the frame.
  `frame_mode`, `frame_pad_px`, `frame_cut_px`, `frame_notation_bbox`,
  `frame_quiet_px`, `frame_safe_px` are recorded. BG fill
  outside the page is paper tone. Crease lines (`fold_creases`), tape
  residue rects (`residue_rects`), and partial-span edge tape
  (`tape_edge/start/len_frac`, never full-width top band) are recorded in
  params. Params files carry the run suffix
  (`<stem>{suffix}_params.json`) so parallel passes never share them.
- `converter/.../out/`, `data-gen/.../out/`, `samples/`, and
  `test-musicxml.toml` are local run scaffolding from earlier verification,
  not fixtures — don't treat 1×1 PNGs or `.page` files as real data.
- Dev machine: Windows 11, Ryzen 7 7800X3D, 64 GB RAM, RTX 4080 SUPER 16 GB.
  Python is installed in `.venv\Scripts\python.exe` (Python 3.12 + PyTorch
  2.14.1 CUDA 12.6 on RTX 4080 SUPER) and used for neural OMR training/eval
  (`tmp-train/mvd/uni_omr.py`, `eval_uni_northstar_infer.py`; see
  `docs/UNIOMR.md` and `.agents/skills/learn-from-northstar/SKILL.md`). CPU
  inference is the default, GPU optional.
- **Windows + RTX 4080 SUPER GPU gotchas (do not regress):**
  - Keep **CUTLASS `EFFICIENT_ATTENTION`** for SDPA on variable `(mem, T)`
    batches — NEVER force `CUDNN_ATTENTION` (cuDNN 9.10 recompiles a CPU
    execution plan ~640 ms/shape, causing a 49× slowdown under dynamic routing
    + multi-scale + variable sequence lengths).
  - **NEVER combine `--channels-last` + `cudnn.enabled=True` on variable `(H, W)`
    multi-scale full-page batches on Windows cuDNN 9.10** — cuDNN 9.10 spends
    `~5.12 s` of CPU time per unseen `(H, W)` shape recompiling
    `convolution_backward` / `cudnn_convolution` plans (`5.20 s` vs `0.156 s`
    with `--no-cudnn` and NCHW = **33.3× slower**). Always pass `--no-cudnn`
    (and omit `--channels-last`) for multi-scale full-page runs on Windows.
  - NEVER call `.pin_memory()` inside `ThreadPoolExecutor` background threads
    on Windows WDDM (`cudaHostAlloc` takes a global CUDA driver lock and stalls
    the main GPU thread).
  - Always launch background GPU runs with `.\.venv\Scripts\python.exe -u`
    (unbuffered stdout), keep VRAM `< 14 GB` (Windows WDDM silently swaps to
    system RAM instead of throwing OOM), and use PowerShell `;` (never `&&`).
- **Active external `D:\tmp` data & checkpoint map (outside git — never delete):**
  - **Live WebUI Default (`web/app.js:72`):** `iter27_s2_6k` (`NS v0.3 = 59.88`, `24/24` NC PASS, `117.82 MB` `int4_sym_b64` WebGPU + OPFS store, `suite31_hw PR = 0.9428/0.9410`, `HW11v = 0.5792/0.4937`; `web/wasm/mscz_wasm.wasm` synced to `mscz-rs@ac51588`; root `web/models/manifest.json` pointer cleanup queued in Task 3).
  - **Latest SFT & All-Time HW Champion on Disk:** `D:\tmp\iter29-milestones\step_004000_ema.pt` (trained on `56,665`-row `D:\tmp\uni_fullpage_iter29.jsonl`: **`HW11v = 0.6425 / 0.5780`**, `HWM Q = 48.72`; scored `NS v0.3 = 57.32` *before* `f40ffea` `allow_percussion_tab=True`, `mscz-rs@ac51588`, and `Resume-1`; queued for Phase-1 Task 2 unlock to `NS >= 62.5` and Phase-4 `UniOMR-144M` structured-neuron warm-start + Gear-1 BF16 KD).
  - **Auxiliary / Unscored Checkpoints:** `exp-v3-03-milestones\step_003000_ema.pt` (unscored on `NS v0.3`), `iter27_s2 6k` / `iter29_s2 4k` soup candidates.
  - **Benchmark standard:** **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1) ONLY**; reports in `D:\tmp\northstar-eval-runs-v0.3\`. *(Both `NorthStar v0.2` and `suite31_hw` are **DEPRECATED** as of 2026-12-13; historical `suite31_hw` numbers in `D:\tmp\uni-omr-suite31-ood\` are kept for provenance only.)*
  - **Active `D:\tmp\` Datasets:**
    - `uni_fullpage_iter29.jsonl` (`56,665` rows)
    - `exp_d{25..30}_unpacked\` (`32,942` certified `v0.10.19+` `hw_sim` pages)
    - `exp_l8_pre_engraved_house_balanced.jsonl` (`23,436` vintage plates)
    - `v5wave_choir_unicode\` (`16,405` Unicode rows)
    - `hw-gold\` (`3,776` `onb_gold1` + `nifc_partbooks` pages unblocked by `134ab04`)
    - `rlvr_megacorp_unlabeled_10k.tar` (`10,000` music-only pure-HW pages, `12/12` eyeball QA, staged on HF)
    - Earlier verified clean real-HW GOLD/pseudo waves (`Near-GOLD +78/+31` at `D:\tmp\near_gold_eyeball_audit\`, `Wave 10` `317`, `Wave 11b` `71` multi-staff `real_hw_pseudo`, `Wave 12` `+26` `pre_engraved` GOLD) + 3 public HF datasets (`Open Sheet Music Archive`)
  - **Companion Repos Latest:** `mscz-rs@ac51588`, `hw-score-sim@a66d471`, `doc-photo-degrade@d49019e`, `omr-northstar@02a944c`.
  - Clean HW strips: `D:\tmp\real-hw-strips-iter7\` (`6,213` strips,
    `35.3%` real HW, `0` barline corruption, `0` `mozart-k458`).
  - Real HW sources: `D:\tmp\real-hw-train` (`36` Mozart SQ strips; exclude `hw-mozart-k458`),
    `D:\tmp\unlabeled-10k-real\rism_hw` (`5,707` unlabeled RISM pages).
  - **QUARANTINED (DO NOT USE FOR FULL-PAGE / COMMERCIAL TRAINING):**
    `D:\tmp\corpus10x-NC\cvc-muscima` (`CC-BY-NC`), `D:\tmp\debussy-omr` and
    `D:\tmp\real-hw-train-debussy` (BnF Gallica non-commercial ToS — internal eval-only unless replaced or
    licensed), `openewld` (EU life+70 territorial copyright risk — exclude
    from commercial-clean builds unless composer & lyricist death <= 1950),
    `D:\tmp\rism-pdm-hw-intl` (opening-staff incipits only, NOT full-page
    aligned), pre-`sim50_r4` Bug-B `EXP-D22..D24` waves, and the `80.8%` barline-corrupted strips in
    `D:\tmp\hw-sim-train-v03-clean\stage2_strips\`.
- photo-degrade `--gpu` (off by default) runs the dense stages
  (paper grain, page bend, defocus blur, perspective, rotation,
  lighting + chromatic aberration fused in one round-trip, noise) on the
  `degrade-gpu` WGPU backend with identical gates/fills/knobs; sparse
  ink-aware effects, paper aging, lens distortion, capture, wear, and
  downscale stay on CPU. Grain and sensor noise use GPU hash streams
  (distinct stream ids per stage, not ChaCha), so pixels differ from CPU
  runs at the same seed — deterministic per backend, recorded in the
  `backend` params field; same-seed cross-backend knob equality ends at
  stage 1 by design. One shared `GpuContext` serves all worker threads;
  `GpuContext::try_new()` (fallible) keeps `--gpu` from panicking on
  GPU-less machines. Release end-to-end (10 full-size pages): fused GPU
  4.3 s (4.3–5.0 s across runs) vs CPU 5.4–5.5 s vs pre-fusion GPU 5.9 s;
  single-submit light+CA and bend+perspective fusions are bit-identical
  to the separate calls. Wiring `blur_sep` into `--gpu` measured 6.1 s
  (own device + two round-trips) and was reverted; the resident-chain /
  sparse-stage pipeline integration is still open (needs shared-device
  submit + params/knob plumbing + end-to-end determinism proofs).
