# TODO — training data, model training, OMR comparison

## Goal

Three workstreams, in order: (A) produce one versioned training-data
warehouse from ALL existing score materials; (B) train our detector stack on
it, following the order in `converter/DETECTOR_DESIGN.md`; (C) benchmark the
result head-to-head against Oemer and Audiveris (homr optional).

## Success Criteria

- A: every usable `.mscx`/`.mscz` under `data-gen/score-corpus/` is rendered,
  degraded, labeled (MusicXML + reprojected geometry), and packed with a
  committed manifest and deterministic splits.
- B: staff-line model, then glyph detector (ONNX), then box-to-note mapper —
  each passing the acceptance gates in `converter/DETECTOR_DESIGN.md` §4 on
  held-out `degraded10/` before replacing classical defaults.
- C: a comparison report on one common held-out set (note precision/recall/F1,
  file-level success, seconds/page, fixes-per-page) covering our converter,
  Oemer, and Audiveris with pinned versions and recorded settings.

## Approach (key decisions)

- `.mscz` is a zip of `.mscx`: unzip for rendering. Ground truth always comes
  from our own render export (MusicXML + JSON), never from repo metadata.
- Canonical resolution is **2480-class full-res** end to end (see
  `tmp-train/bench-harness/runs/more-trainwidth.md`: the converter consumes
  native resolution; native-1024 washes out thin staff lines). Pack-time
  downscale only if a 1024-input model is later defined.
- Labels are reprojected, not hand-drawn: render-known geometry pushed through
  recorded degrade params (reprojection validated: median 0.17 px,
  `tmp-train/reproject/`); mask labels inside recorded occluders.
- Training order is fixed by `DETECTOR_DESIGN.md`: staff lines (cheapest
  labels, unlocks `staff_step`) → glyph detector → box-to-note mapper.
- Comparison happens at the **MusicXML level** on identical inputs; each
  system's own export is used (ours via `assembly-serialize`).
- Training stack is `.venv` Python (torch 2.14.1+cu126, CUDA present); Oemer
  is already installed there. Audiveris needs a JRE this box lacks.

## Steps

### A. Training data from all materials

- A1. Inventory: `big500/` (~500 scores, rendered: 2549 PNG + 500 MusicXML,
  degraded: 25,490 JPG + params), `mscx-5000/` (2514 files: Lieder 1462
  `.mscz` + 852 `.mscx`, plus StringQuartets + `composers-*.csv` +
  `files-sha256.csv`), 4 sample Lieder. Validate: cross-check counts/hashes
  against the CSVs; quarantine corrupt or unrenderable scores, never delete.
- A2. Render all via `score-render` musescore-batch (existing harness):
  clean PNG + per-score MusicXML + JSON per score.
  Validate: every score yields PNG(s) + MusicXML + JSON or a quarantine entry.
- A3. Vary + degrade N variants per page (fast path: `--gpu` chain, nvJPEG
  output), params JSON per file. Reuse `samples10.toml`-style seeded configs
  scaled up; per-unit RNG independence exact.
  Validate: 10-page pilot wall + per-stage sums vs `big10-nvjpeg.md`.
- A4. Reprojected labels: staff geometry via recorded params (harness exists);
  renderer symbol boxes for the 50-score pilot (open item from
  DETECTOR_DESIGN §5); mask occluders (sticky/tape/holes/wear).
  Validate: probe-grid reprojection error ≤ validated 0.17 px median before
  trusting labels.
- A5. `dataset-pack validate + split + pack` (0.8/0.1/0.1, seed pinned),
  commit manifest + card; warehouse per `docs/dataset-warehouse.md` + DVC.
  Validate: `pack` exits 0, splits deterministic across machines.

### B. Train our model (no model code exists yet — greenfield, torch)

- B1. Staff-line model: per-row binary task on crops + reprojected row labels;
  export ONNX; implement `StaffLineModel::predict_rows` + `--model` arm
  (`layout-staff` seam). Start simple (small CNN); complexity only on gate
  failure.
  Validate: row-level PR on held-out pages; complete-stave recall gate.
- B2. Glyph detector: crops + reprojected boxes; export ONNX; uncomment `ort`
  + `onnx` feature and implement `OnnxDetectorHook::load`/`detect`
  (`symbol-detect` seam, same `Glyph` records).
  Validate: box mAP on held-out; unknown rate ≤ 0.07.
- B3. Box-to-note mapper (glyphs + staff geometry → note list for
  `assembly-serialize`); end-to-end `.mscz` on `degraded10/`.
  Validate: end-to-end note F1 ≥ gate; `cargo test` in all three crates green
  (defaults pins updated only with a new training report).
- B4. Gates per DETECTOR_DESIGN §4 before replacing classical defaults:
  complete-stave recall ≥ 9.6/page, cross-variant CV ≪ 0.44, unknown ≤ 0.07,
  density correlation ≥ 0.45.

### C. Compare vs Oemer / Audiveris (+homr optional)

- C1. Baselines ready: prefetch Oemer checkpoints (auto-download, ~10 min);
  install Temurin JRE + Audiveris 5.x, pin versions; record exact flags.
  Validate: each baseline transcribes one probe page to MusicXML.
- C2. Common held-out set: `degraded10/` real-score pages + phone captures;
  same files for every system (note the domain caveat: Oemer trained on phone
  photos, Audiveris on scans — report per-subset splits, don't retune
  baselines to our distribution).
  Validate: all systems produce MusicXML for every page or a logged failure.
- C3. Metrics: note-level precision/recall/F1 (pitch+onset), file-level
  success rate, seconds/page, fixes-per-page (product gate, AGENTS.md).
  Oemer CLI: `oemer [-o OUT] [--use-tf] [--save-cache] [-d] img`
  (3–5 min/page on GPU — budget sample sizes). Audiveris:
  `Audiveris.bat -batch -export -output <dir> -- <input>`.
  Validate: report table + per-system failure list; rerunnable commands.
- C4 (optional). homr (improved Oemer fork) as third arm; scans-vs-photos
  split analysis if time permits.

## Validation Plan

- A: `dataset-pack pack` exit 0; manifest committed; pilot bench numbers filed
  next to `big10-nvjpeg.md`.
- B: per-stage held-out metrics + gates in §B4; all three crate suites green.
- C: comparison report with pinned versions, commands, and failure lists;
  anyone can rerun it.

## Risks / Open Questions

- mscx-5000 engraving quality varies (community scores) — quarantine, don't
  hand-fix; measure per-subset metrics if it dominates errors.
- Oemer throughput (3–5 min/page GPU) caps head-to-head sample size; subsample
  deterministically and say so.
- Audiveris is scan-oriented; the phone-photo subset will likely favor Oemer —
  report splits, not a single blended number.
- GPU training budget is one RTX 4080 SUPER; keep models small until gates
  demand otherwise.
- No issue tracker owns the DETECTOR_DESIGN follow-ups; they live here until
  one exists. Assumption: model architectures are implementer choice (start
  simple: UNet-lite rows, single-stage box detector).

## Sources

- https://raw.githubusercontent.com/BreezeWhite/oemer/main/README.md
  (Oemer CLI, checkpoints, GPU timing, homr fork note)
- https://codeberg.org/educode/audiveris/wiki/Launching
  (`Audiveris.bat -batch -export -output <dir> -- <input>`)
- https://adoptium.net/ (Eclipse Temurin: free prebuilt OpenJDK for the
  Audiveris JRE requirement)
- `converter/DETECTOR_DESIGN.md` (order, seams, gates, validated reprojection)
- `converter/TRAINING_BIG500.md` (corpus layout, 25k-pair convention)
- `data-gen/dataset-pack/README.md` (validate/split/pack, manifest)
- `converter/symbol-detect/README.md` (`onnx` hook wiring steps)
