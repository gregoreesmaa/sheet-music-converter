# Master Task Checklist — `todo.md`

Target: [goal.md](goal.md) | Measured State: [progress.md](progress.md)

Detailed task specifications are broken down by phase in the [`todo/`](todo/) folder so each task is self-contained, unambiguous, and verifiable with a single command.

---

## Mandatory Execution Rules for the Agent (Read Before Doing Anything)

1. **Strict Sequential Order:** Complete one `[ ]` task at a time in exact numerical order (`T0.1` → `T0.2` → `T0.3` → `T1.1` → ... → `T4.3`). Never start a later task before all earlier tasks are marked `[x]`.
2. **Read the Linked Spec First:** Before starting any task `TX.Y`, open its specification file in [`todo/`](todo/) and read the **Files to Read First**, **Exact Changes to Make**, **Verification Command**, and **Pass Criteria** sections.
3. **Verify Before Checking Off:** You may ONLY change `[ ]` to `[x]` in this file (`todo.md`) and its `todo/phase-*.md` file **after** running the task's exact **Verification Command** and confirming exit code `0` and all numeric assertions pass.
4. **Update `progress.md` & Commit After Every Task:** After each task passes verification:
   - Append the measured result (files changed, test counts, metric values) to [progress.md](progress.md).
   - Mark `[x]` in both `todo/phase-*.md` and `todo.md`.
   - Run `git add -A && git commit -m "Complete TX.Y: <short summary>"`.
5. **Hard Guardrails (Never Violate):**
   - **No Stubs or Faked Metrics:** Never write placeholder/stub `.bekern` files, never hardcode test return values, and never fabricate reference files.
   - **Never Train on Held-Out Data:** Never load any score or page listed in `data-gen/score-corpus/gate20/exclusion.json` (`do_not_train`) or `tmp-train/mvd-data/quarantine.txt` into training.
   - **Keep `gate20` Sealed:** Never modify existing files in `data-gen/score-corpus/gate20/` (`gate_manifest.json` SHA-256 must remain `68a0b070277bda6b2e8fd89565fa8dc3952ac1fb29e25e5403c3d78bc4ed18eb`), and never touch `test-8` pages until the final sealed `T4.3` run.
   - **Dead Lines Stay Frozen:** Do not tune `converter/boxnote-mapper` rules, do not use classical barline detection to guess training labels, and do not resume page-level training from `ckpt-13000.pt`.
   - **Python Interpreter:** Always use `.\.venv\Scripts\python.exe` (which has `torch 2.14.1+cu126` with CUDA active). Never use system `python`.

---

## Ordered Task List (`[ ]` = Pending, `[x]` = Verified & Committed)

### Phase 0: Repo Safety & Trainer Hardening
Spec file: **[`todo/phase-0-safety.md`](todo/phase-0-safety.md)**

- [x] **T0.1 — Initialize Git Repository and Commit Baseline** ([spec](todo/phase-0-safety.md#task-t01--initialize-git-repository-and-commit-baseline))
  - Create `.gitignore` (excluding `.venv/`, `target/`, `*.pt`, `*.onnx`, bulk renders), run `git init`, and commit clean baseline.
- [x] **T0.2 — Harden `tmp-train/mvd/train.py` (Single-Writer Lock, Atomic Saves, Config-Fingerprint Refusal)** ([spec](todo/phase-0-safety.md#task-t02--harden-tmp-trainmvdtrainpy-single-writer-lock-atomic-saves-config-fingerprint-refusal))
  - Add `<out>/.train.lock`, atomic `.tmp` + `os.fsync` + `os.replace` saves, full `meta.json` hyperparameter check on `--resume`, and `tmp-train/mvd/test_train_safety.py`.
- [x] **T0.3 — Add Standing Blank-Image & Shuffled-Image Grounding Probe to `tmp-train/mvd/train.py`** ([spec](todo/phase-0-safety.md#task-t03--add-standing-blank-image--shuffled-image-grounding-probe-to-tmp-trainmvdtrainpy))
  - Add `grounding_probe(net, eimgs, ref_ids)` + `eval_log.jsonl` logging (`ter`, `ter_blank`, `blank_diff`, `memd`) and unit test.

---

### Phase 1: Break the 0.00 Deadlock — Engraver-Exact System Dataset & Anisotropic `MvdNet` v2 (Gates 1 → 3)
Spec file: **[`todo/phase-1-system-decoder.md`](todo/phase-1-system-decoder.md)**

- [x] **T1.1 — Add System-Level `bekern --measures` and `system-breaks` to `converter/assembly-serialize`** ([spec](todo/phase-1-system-decoder.md#task-t11--add-system-level-bekern---measures-and-system-breaks-to-converterassembly-serialize))
  - Parse `<print new-system="yes">` + `<print new-page="yes">` in `musicxml_import.rs`, carry `staff_headers` to `start_measure`, add `--measures START..END` to `bekern` and `system-breaks` subcommand to `main.rs`, and pass `cargo test`.
- [x] **T1.2 — Build Engraver-Exact System-Crop + Degraded Dataset (`tmp-train/mvd/build_sys_data.py`)** ([spec](todo/phase-1-system-decoder.md#task-t12--build-engraver-exact-system-crop--degraded-dataset-tmp-trainmvdbuild_sys_datapy))
  - Pair `system-breaks` with `big500-symbox` / `rownet_v2` system boxes (strictly enforcing `len(visual_systems) == len(xml_spans)` and `0` `gate20` leakage), crop clean system strips, generate 3 `photo-degrade` variants per strip (`1 clean : 3 degraded`), and verify 100% `bekern-decode` validity (`max_tokens <= 512`).
- [x] **T1.3 — Build Held-Out `gate20` Dev System Reference Set (`data-gen/score-corpus/gate20/sys-dev/`)** ([spec](todo/phase-1-system-decoder.md#task-t13--build-held-out-gate20-dev-system-reference-set-data-genscore-corpusgate20sys-dev))
  - Extract clean + degraded system crops and ground-truth `.bekern` / `-ref-notes.json` for `gate20` `dev` pages (`test_pages_touched == 0`, `gate_manifest.json` SHA-256 unchanged).
- [x] **T1.4 — Upgrade `MvdNet` in `tmp-train/mvd/model.py` (Anisotropic Stride `8×16` + Apache-2.0 `timm` Pretrained Init)** ([spec](todo/phase-1-system-decoder.md#task-t14--upgrade-mvdnet-in-tmp-trainmvdmodelpy-anisotropic-stride-816--apache-20-timm-pretrained-init))
  - Change stage-3/4 vertical downsampling so spatial stride is `8× vertical × 16× horizontal` (`H=256` → `32` vertical feature rows), load pretrained Apache-2.0 `timm` ConvNeXt-Tiny weights, and pass unit tests in `test_model.py`.
- [x] **T1.5 — Update `train.py` for System-Strip Batching (`H=256`, `1:3` Degraded Mix) & Pass the 8-Strip Overfit Gate (`E6-sys-overfit`)** ([spec](todo/phase-1-system-decoder.md#task-t15--update-trainpy-for-system-strip-batching-h256-13-degraded-mix--pass-the-8-strip-overfit-gate-e6-sys-overfit))
  - Support padded mini-batches (`--batch-size`) + `_d*.jpg` degraded pairs in `train.py`, and pass the 500-step 8-strip overfit gate (`ter <= 0.05` on real strips, `ter_blank >= 0.85`).
- [ ] **T1.6 — Train System-Level `MvdNet` v2 on Full Corpus & Pass Gate 2 (`>0.22` F1) and Gate 3 (`>0.50` F1) (`E7-sys-train`)** ([spec](todo/phase-1-system-decoder.md#task-t16--train-system-level-mvdnet-v2-on-full-corpus--pass-gate-2-022-f1-and-gate-3-050-f1-e7-sys-train))
  - Train `MvdNet` v2 on the full `tmp-train/mvd-sysdata` corpus, build `tmp-train/mvd/eval_sys_gate.py`, and pass **Gate 2** (`SER < 0.48`, `strict-F1 > 0.22`) and **Gate 3** (`SER < 0.15`, `strict-F1 > 0.50`, full-page `proxy-fixes <= 50`).
  - Status 2026-11-07: 5 runs killed/crashed (flat free-run + zero sampling dividend). Rethink complete: drift hypothesis dead (GT-prefix probe), cause = <1-epoch underfit + weak bar learning. Revised plan (reviewer re-check in flight): C2 code test-first → Phase A clean-only ~9h → Phase B mixed ~4.5h Gate 2 shot. Detail in [phase-1-system-decoder.md](todo/phase-1-system-decoder.md) T1.6 status + [progress.md](progress.md) interims #8–#10.

---

### Phase 2: Canonical Staff Dewarping + `HeatNet` Keypoint Fusion + Measure Anchoring (Gate 4: `>0.90` F1)
Spec file: **[`todo/phase-2-hybrid-dewarp.md`](todo/phase-2-hybrid-dewarp.md)**

- [ ] **T2.1 — Build Canonical Staff-Line Rectifier (`tmp-train/mvd/rectify.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t21--build-canonical-staff-line-rectifier-tmp-trainmvdrectifypy))
  - Dewarp curved/tilted 5-line staves onto fixed horizontal pixel rows (`staff_space = 12.0 px` invariant) and pass `test_rectify.py` (`<= 0.5 px` row residual).
- [ ] **T2.2 — Fuse `HeatNet` 7-Channel Spatial Keypoints into `MvdNet` v2 (`tmp-train/mvd/model.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t22--fuse-heatnet-7-channel-spatial-keypoints-into-mvdnet-v2-tmp-trainmvdmodelpy))
  - Concatenate `HeatNet`'s 7-channel (`0.982` Note-F1) spatial heatmaps with the 3 image channels (`extra_chans=7`, zero-initialized extra stem weights) and pass unit tests.
- [ ] **T2.3 — Barline-Anchored Measure Decoding (`tmp-train/mvd/measure_decode.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t23--barline-anchored-measure-decoding-tmp-trainmvdmeasure_decodepy))
  - Enforce exact measure-duration conservation in `grammar.py` (`PrefixState(strict=True)`) and add per-measure fallback decoding so timing errors cannot cascade across barlines.
- [ ] **T2.4 — Train Hybrid Rectified `MvdNet` v2 & Pass Gate 4 (`strict-F1 > 0.90` on Degraded)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t24--train-hybrid-rectified-mvdnet-v2--pass-gate-4-strict-f1--090-on-degraded))
  - Train the rectified + `HeatNet`-conditioned `MvdNet` v2 and verify held-out `gate20` degraded system `strict-F1 > 0.90` and full-page `proxy-fixes/page <= 15`.

---

### Phase 3: Lossless `bekern+` Vocabulary & `mscx-5000` Scale (Gate 5: Beat Sheetly)
Spec file: **[`todo/phase-3-lossless-bekern-scale.md`](todo/phase-3-lossless-bekern-scale.md)**

- [ ] **T3.1 — Extend `bekern` to Lossless `bekern+` in `converter/assembly-serialize`** ([spec](todo/phase-3-lossless-bekern-scale.md#task-t31--extend-bekern-to-lossless-bekern-in-converterassembly-serialize))
  - Add lossless round-trip tokens for mid-system clef/key/time changes, grace notes, slurs, articulations, dynamics, and repeat barlines (`OMR-NED < 0.02` round-trip).
- [ ] **T3.2 — Scale System Dataset Across `mscx-5000` (~75,000 Systems, 6 Fonts, On-the-Fly GPU Augmentations)** ([spec](todo/phase-3-lossless-bekern-scale.md#task-t32--scale-system-dataset-across-mscx-5000-75000-systems-6-fonts-on-the-fly-gpu-augmentations))
  - Render `mscx-5000` across 6 engraving fonts, extract ≥25,000 clean systems (≥75,000 with degraded variants, `0` `gate20` leakage), and add on-the-fly GPU augmentations to `train.py`.
- [ ] **T3.3 — Train `bekern+` Hybrid Model at Scale & Pass Gate 5 (Beat Sheetly: `strict-F1 > 0.975`, `OMR-NED < 0.08`)** ([spec](todo/phase-3-lossless-bekern-scale.md#task-t33--train-bekern-hybrid-model-at-scale--pass-gate-5-beat-sheetly-strict-f1--0975-omr-ned--008))
  - Train on the full `mscx-5000` + `big500` system corpus and beat Sheetly on the 31-piece and `gate20` benchmarks (`strict-F1 > 0.975`, `OMR-NED < 0.08`).

---

### Phase 4: Closed-Loop Render-and-Diff Verifier, Measure Lattice UI & Rust Packaging (Gate 6: 10× Sheetly)
Spec file: **[`todo/phase-4-verifier-packaging.md`](todo/phase-4-verifier-packaging.md)**

- [ ] **T4.1 — Build Closed-Loop Visual Measure Verifier (`tmp-train/mvd/verify_measures.py`)** ([spec](todo/phase-4-verifier-packaging.md#task-t41--build-closed-loop-visual-measure-verifier-tmp-trainmvdverify_measurespy))
  - Cross-check predicted measure notes against rectified `HeatNet` notehead peaks at test time and re-decode discrepant measures with visual-prior `beam=5`.
- [ ] **T4.2 — Add Measure-Atomic Confidence & Top-2 Measure Lattice Sidecar to `converter/assembly-serialize`** ([spec](todo/phase-4-verifier-packaging.md#task-t42--add-measure-atomic-confidence--top-2-measure-lattice-sidecar-to-converterassembly-serialize))
  - Emit `<stem>_lattice.json` with per-measure confidence + top-2 measure alternatives and add measure-atomic gesture scoring to `eval-harness`.
- [ ] **T4.3 — Export ONNX Pipeline, Wire `converter/pipeline-orchestrator`, and Pass Gate 6 (10× Lower Error Rate Than Sheetly)** ([spec](todo/phase-4-verifier-packaging.md#task-t43--export-onnx-pipeline-wire-converterpipeline-orchestrator-and-pass-gate-6-10-lower-error-rate-than-sheetly))
  - Fix `layout-staff` ↔ `symbol-detect` JSON schema, replace `SplitMix64` placeholders in `converter/pipeline-orchestrator`, and pass **Gate 6** (`strict-F1 >= 0.995`, `OMR-NED < 0.02`, median `<= 2` fixes/page, `<= 2.0 s/page`).
