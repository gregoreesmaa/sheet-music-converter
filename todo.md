# Master Task Checklist — `todo.md`

Target: [goal.md](goal.md) | Measured State: [progress.md](progress.md)

Detailed task specifications are broken down by phase in the [`todo/`](todo/) folder so each task is **small, self-contained, unambiguous, and verifiable with a single command**—designed so any coding agent can execute one task at a time without guesswork.

---

## Mandatory Execution Rules for the Agent (Read Before Doing Anything)

1. **Strict Sequential Order:** Complete one `[ ]` task at a time in exact order (`T1.6a` → `T1.6b` → `T1.6c` → `T1.6d` → `T2.0` → `T2.1` → ... → `T4.3`). Never start a later task before all earlier tasks are marked `[x]`.
2. **Read the Linked Spec First:** Before starting any task `TX.Y`, open its specification file in [`todo/`](todo/) and read the **Files to Read First**, **Exact Changes to Make**, **Verification Command**, and **Pass Criteria** sections. Follow the spec verbatim.
3. **Verify Before Checking Off:** You may ONLY change `[ ]` to `[x]` in this file (`todo.md`) and its `todo/phase-*.md` file **after** running the task's exact **Verification Command** and confirming exit code `0` and all numeric assertions pass.
4. **Update `progress.md` & Commit Named Files After Every Task:** After each task passes verification:
   - Append the measured result (files changed, test counts, metric values) to [progress.md](progress.md).
   - Mark `[x]` in both `todo/phase-*.md` and `todo.md`.
   - Commit **only the named files** for that task (`git add <files> todo.md todo/phase-*.md progress.md && git commit -m "Complete TX.Y: <short summary>"`). Do NOT run `git add -A` while `tmp-train/hw-synth/.hf-cache/` deletions are unstaged.
5. **Hard Guardrails (Never Violate):**
   - **No Stubs or Faked Metrics:** Never write placeholder/stub `.bekern` files, never hardcode test return values, and never fabricate reference files.
   - **Never Train on Held-Out Data:** Never load any score or page listed in `data-gen/score-corpus/gate20/exclusion.json` (`do_not_train`) or `tmp-train/mvd-data/quarantine.txt` or `data-gen/score-corpus/suite31/` into training.
   - **Keep `gate20` Sealed:** Never modify existing files in `data-gen/score-corpus/gate20/` (`gate_manifest.json` SHA-256 must remain `68a0b070277bda6b2e8fd89565fa8dc3952ac1fb29e25e5403c3d78bc4ed18eb`), and never touch `test-8` pages until the final sealed `T4.3` run.
   - **No Unrectified 1D Column Collapse:** Do NOT replace `MvdNet.proj` with a static `Conv2d(768, d, (32, 1))` on unrectified strips (keep 2D `H/8=32` memory in Phase 1; vertical collapse is only valid after canonical slot rectification in Phase 2).
   - **Domain-Separated Metrics Only:** Never average `clean` and `degraded` accuracy together when evaluating checkpoints; always report `clean` and `degraded` separately.
   - **Python Interpreter:** Always use `.\.venv\Scripts\python.exe` (which has PyTorch + CUDA active). Never use system `python`.

---

## Ordered Task List (`[ ]` = Pending, `[x]` = Verified & Committed)

### Phase 0: Repo Safety & Trainer Hardening (COMPLETE)
Spec file: **[`todo/phase-0-safety.md`](todo/phase-0-safety.md)**

- [x] **T0.1 — Initialize Git Repository and Commit Baseline** ([spec](todo/phase-0-safety.md#task-t01--initialize-git-repository-and-commit-baseline))
- [x] **T0.2 — Harden `tmp-train/mvd/train.py` (Single-Writer Lock, Atomic Saves, Config-Fingerprint Refusal)** ([spec](todo/phase-0-safety.md#task-t02--harden-tmp-trainmvdtrainpy-single-writer-lock-atomic-saves-config-fingerprint-refusal))
- [x] **T0.3 — Add Standing Blank-Image & Shuffled-Image Grounding Probe to `tmp-train/mvd/train.py`** ([spec](todo/phase-0-safety.md#task-t03--add-standing-blank-image--shuffled-image-grounding-probe-to-tmp-trainmvdtrainpy))

---

### Phase 1: Break the Deadlock — Fix Pretrained ConvNeXt `LayerScale`, Eval Crop Parity & `MvdNet` v2.1 (Gates 1 → 3)
Spec file: **[`todo/phase-1-system-decoder.md`](todo/phase-1-system-decoder.md)**

- [x] **T1.1 — Add System-Level `bekern --measures` and `system-breaks` to `converter/assembly-serialize`** ([spec](todo/phase-1-system-decoder.md#task-t11--add-system-level-bekern---measures-and-system-breaks-to-converterassembly-serialize))
- [x] **T1.2 — Build Engraver-Exact System-Crop + Degraded Dataset (`tmp-train/mvd/build_sys_data.py`)** ([spec](todo/phase-1-system-decoder.md#task-t12--build-engraver-exact-system-crop--degraded-dataset-tmp-trainmvdbuild_sys_datapy))
- [x] **T1.3 — Build Held-Out `gate20` Dev System Reference Set (`data-gen/score-corpus/gate20/sys-dev/`)** ([spec](todo/phase-1-system-decoder.md#task-t13--build-held-out-gate20-dev-system-reference-set-data-genscore-corpusgate20sys-dev))
- [x] **T1.4 — Upgrade `MvdNet` in `tmp-train/mvd/model.py` (Anisotropic Stride `8×16` + Apache-2.0 `timm` Pretrained Init)** ([spec](todo/phase-1-system-decoder.md#task-t14--upgrade-mvdnet-in-tmp-trainmvdmodelpy-anisotropic-stride-816--apache-20-timm-pretrained-init))
- [x] **T1.5 — Update `train.py` for System-Strip Batching (`H=256`, `1:3` Degraded Mix) & Pass the 8-Strip Overfit Gate (`E6-sys-overfit`)** ([spec](todo/phase-1-system-decoder.md#task-t15--update-trainpy-for-system-strip-batching-h256-13-degraded-mix--pass-the-8-strip-overfit-gate-e6-sys-overfit))
- [x] **T1.6a — Fix Pretrained ConvNeXt `LayerScale` (`gamma` → `layer_scale`), Add Spatial `LayerNorm` + DC-Centering, and Add Content-Only `--tok-dropout` (`model.py` + `train.py`)** ([spec](todo/phase-1-system-decoder.md#task-t16a--fix-pretrained-convnext-layerscale-gamma--layer_scale-add-spatial-layernorm--dc-centering-and-add-content-only---tok-dropout-modelpy--trainpy))
  - Load all 18 `timm` `stages.{s}.blocks.{i}.gamma` vectors (`.view(-1, 1, 1)`) into `{2*s+1}.{i}.layer_scale` (`178/178` tensors loaded, `0` skipped; fixes the `1e-6` dead-trunk bug), add `self.mem_norm = nn.LayerNorm(d_model)` + spatial mean subtraction in `MvdNet.encode`, set `STRUCT_WEIGHT_IDS` to `('bar',)` only, add `--tok-dropout` on `CONTENT_IDS` only, and exclude 1D `norm`/`bias`/`layer_scale` from AdamW `weight_decay`.
- [x] **T1.6b — Fix `gate20/sys-dev` Tight-Crop Parity (`build_gate20_sys_dev.py`) & Commit Domain-Separated `probe_gate_acc.py`** ([spec](todo/phase-1-system-decoder.md#task-t16b--fix-gate20sys-dev-tight-crop-parity-build_gate20_sys_devpy--commit-domain-separated-probe_gate_accpy))
  - Fix `build_gate20_sys_dev.py` so `sys-dev` strips use tight `[y1 - 2.5*space, y2 + 2.5*space]` and `[x1 - 1.5*space, x2 + 1.5*space]` bounds (matching `build_sys_data.py` instead of pinning `s0` to `y=0` and `s_last` to `y=H_page`), commit `tmp-train/mvd/probe_gate_acc.py` reporting `clean` and `degraded` separately against `train.WHITE` and `swap_other_strip`, and record the re-evaluated `sys-v2f-A/ckpt-30000.pt` clean baseline.
- [x] **T1.6c — Add Non-Excluded 4-Staff String Quartet (`sq*`) Systems to Training Corpus (`tmp-train/mvd/build_sys_data.py`)** ([spec](todo/phase-1-system-decoder.md#task-t16c--add-non-excluded-4-staff-string-quartet-sq-systems-to-training-corpus-tmp-trainmvdbuild_sys_datapy))
  - Render/extract ≥1,000 clean + ≥3,000 degraded 4-staff string quartet system strips from `data-gen/score-corpus/mscx-5000/OpenScore-StringQuartets` (strictly excluding all `gate20/exclusion.json` and `mscx-5000-test-works.txt` stems) so training covers 4-staff systems and alto clef (`clef-C-3`), which make up 50% of `gate20/sys-dev`.
- [ ] **T1.6d — Train `MvdNet` v2.1 on Full Mixed Corpus (`sys-v2g`) & Pass Gate 2 (`>0.22` F1) and Gate 3 (`>0.50` F1)** ([spec](todo/phase-1-system-decoder.md#task-t16d--train-mvdnet-v21-on-full-mixed-corpus-sys-v2g--pass-gate-2-022-f1-and-gate-3-050-f1))
  - Gate 2 MISS at 45k (SER 0.633 vs 0.48; F1 0.524 passes) — committed `6022866`, agy verdict B, route T2 rectification. Stays open; revisit after S13. (T1.6a/b/c verified: `43d9e11` / `cfb367b` / `1db8175`.)
  - Train `MvdNet` v2.1 (`--pretrained --trunk-lr-mult 0.1 --tok-weight 3.0 --tok-dropout 0.20 --batch-size 4 --accum 2`) on the full `1:3` clean+degraded corpus and verify **Gate 2** (`SER < 0.48`, `strict-F1 > 0.22`) and **Gate 3** (`SER < 0.15`, `strict-F1 > 0.50`, full-page `proxy-fixes <= 50`).

---

### Phase 2: Canonical Multi-Staff Slot Dewarping + `HeatNet` Keypoint Fusion + Measure Anchoring (Gate 4: `>0.90` F1, Beat Audiveris)
Spec file: **[`todo/phase-2-hybrid-dewarp.md`](todo/phase-2-hybrid-dewarp.md)**

- [x] **T2.0 — Stage Permanent In-Tree Copy of the 31-Piece Sheetly Benchmark (`data-gen/score-corpus/suite31/`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t20--stage-permanent-in-tree-copy-of-the-31-piece-sheetly-benchmark-data-genscore-corpussuite31))
  - Copy the 31 clean PNGs, 31 photo PNGs/JPEGs, 31 page-1 GT MusicXML cuts, and `manifest.json` from `%TEMP%\ours`, `%TEMP%\oursph`, `%TEMP%\omrleg`, and `%TEMP%\sheetly\bundle\bundle` into `data-gen/score-corpus/suite31/` with SHA-256 verification so benchmark files cannot be lost on temp cleanup.
- [x] **T2.1 — Build Canonical 4-Slot Staff-Line Rectifier (`tmp-train/mvd/rectify.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t21--build-canonical-4-slot-staff-line-rectifier-tmp-trainmvdrectifypy))
  - Dewarp curved/tilted 5-line staves onto 4 fixed canonical staff slots on `H=256` (`target_sp = 10.0 px`, unused slots filled with paper white `255`, horizontal width scaled by `target_sp / measured_sp` so 3–4 staff widths are never crushed) and pass `test_rectify.py` (`<= 0.5 px` row residual).
- [x] **T2.2 — Fuse `HeatNet` 7-Channel Spatial Keypoints + Staff-Grid Channel into `MvdNet` (`tmp-train/mvd/heat_features.py` + `model.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t22--fuse-heatnet-7-channel-spatial-keypoints--staff-grid-channel-into-mvdnet-tmp-trainmvdheat_featurespy--modelpy))
  - Concatenate `HeatNet`'s 7-channel (`0.982` Note-F1) spatial heatmaps + 1 canonical staff-line reference channel with the 3 RGB image channels (`extra_chans=8`, zero-initialized extra stem weights) and pass unit tests.
- [x] **T2.3 — Barline-Anchored Measure Decoding & `S > 4` Staff Windowing (`tmp-train/mvd/measure_decode.py`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t23--barline-anchored-measure-decoding--s--4-staff-windowing-tmp-trainmvdmeasure_decodepy))
  - Enforce measure-duration conservation (`PrefixState(strict=True)`), add per-measure fallback decoding, and support `S > 4` staff systems (e.g., 5–7 staff `suite31` pieces) via 4-staff sliding windows merged by measure.
- [ ] **T2.4 — Train Hybrid Rectified `MvdNet` v2.2 & Pass Gate 4 (`strict-F1 > 0.90` on `gate20` Degraded, Beat Audiveris on `suite31`)** ([spec](todo/phase-2-hybrid-dewarp.md#task-t24--train-hybrid-rectified-mvdnet-v22--pass-gate-4-strict-f1--090-on-gate20-degraded-beat-audiveris-on-suite31))
  - Train the rectified + `HeatNet`-conditioned `MvdNet` v2.2 and verify held-out `gate20` degraded `strict-F1 > 0.90` (`proxy-fixes/page <= 15`) and `suite31` photo mean `strict-F1 > 0.88`.
  - Gate 4 MISS (v24: clean 0.71 / degraded 0.30; criterion-2 PASS). Stays open; revisit after S13.

---

### Phase 3: Lossless `bekern+` (Fixing the `0.8765` `suite31` Ceiling) & `mscx-5000` Multi-Font Scale (Gate 5: Beat Sheetly)
Spec file: **[`todo/phase-3-lossless-bekern-scale.md`](todo/phase-3-lossless-bekern-scale.md)**

- [x] **T3.1** — verified + committed `03463b1` (cargo 72, suite 139, oracle 31/31 F1 1.0)
  - Add tick-quantum tolerance (`<= 0.002` beats) in `duration_token` (fixing `cpebach-h186`, `schubert-lindenbaum`, `weber-concertino`), mid-stream `clef-*`/`key*`/`time-*-*` changes, pickup-bar duration handling, `grace` notes, slurs, articulations, dynamics, and repeats, and verify **`31/31` Sheetly GT pieces round-trip with mean `strict-F1 >= 0.995` and `OMR-NED < 0.02`**.
- [x] **T3.2** — dataset + 100k run complete, committed `71909fb` (renders 8/8, sidecars, 79k-pair 100k run, photo F1 0.352; on-the-fly augmentation covered by dropped S8, superseded by S10/S13)
  - Render `mscx-5000` (Lieder + StringQuartets + single-staff sub-extracts) across 6 engraving fonts, extract ≥25,000 clean systems (≥75,000 with degraded variants, `0` `gate20` or `suite31` leakage), and add on-the-fly GPU augmentations to `train.py`.
- [ ] **T3.3 — Train `bekern+` Hybrid Model at Scale & Pass Gate 5 (Beat Sheetly: `strict-F1 > 0.975`, `OMR-NED < 0.08` on `suite31`)** ([spec](todo/phase-3-lossless-bekern-scale.md#task-t33--train-bekern-hybrid-model-at-scale--pass-gate-5-beat-sheetly-strict-f1--0975-omr-ned--008-on-suite31))
  - Train on the full multi-font `bekern+` corpus and beat Sheetly (`0.974 / 0.973` Strict-F1, `0.185` OMR-NED) on the 31-piece benchmark (`suite31` clean & photo mean `strict-F1 > 0.975`, `OMR-NED < 0.08`) and `gate20`.
  - Gate 5 MISS at ckpt-100000 (photo 0.352 vs 0.975; degraded sys-F1 0.515, clean 0.794, fixes 144). Trajectory log-linear, no plateau. Retry only via S13 bundled retrain.

---

### Phase 4: Closed-Loop Render-and-Diff Verifier, Measure Lattice UI & Rust Packaging (Gate 6: 10× Lower Error Rate Than Sheetly)
Spec file: **[`todo/phase-4-verifier-packaging.md`](todo/phase-4-verifier-packaging.md)**

- [ ] **T4.1 — Build Closed-Loop Visual Measure Verifier (`tmp-train/mvd/verify_measures.py`)** ([spec](todo/phase-4-verifier-packaging.md#task-t41--build-closed-loop-visual-measure-verifier-tmp-trainmvdverify_measurespy))
  - Cross-check predicted measure notes against rectified `HeatNet` notehead peaks at test time and re-decode discrepant measures with visual-prior `beam=5`.
- [x] **T4.2 — Add Measure-Atomic Confidence & Top-2 Measure Lattice Sidecar to `converter/assembly-serialize`** ([spec](todo/phase-4-verifier-packaging.md#task-t42--add-measure-atomic-confidence--top-2-measure-lattice-sidecar-to-converterassembly-serialize))
  - DONE 2026-11-14: `--lattice-in` on `bekern2musicxml` + `pack`, `fixes-estimate` subcommand + report field; cargo 71+8 / 46 green; e2e total=1 per=[0,1] on disk.
- [ ] **T4.3 — Export ONNX Pipeline, Wire `converter/pipeline-orchestrator`, and Pass Gate 6 (`>=0.995` F1, `<0.02` OMR-NED)** ([spec](todo/phase-4-verifier-packaging.md#task-t43--export-onnx-pipeline-wire-converterpipeline-orchestrator-and-pass-gate-6-0995-f1-002-omr-ned))
  - Fix `layout-staff` ↔ `symbol-detect` JSON schema, replace `SplitMix64` placeholders in `converter/pipeline-orchestrator`, and pass **Gate 6** (`strict-F1 >= 0.995`, `OMR-NED < 0.02`, median `<= 2` fixes/page, `<= 2.0 s/page`).

---

### Spike backlog (bets farm → spikes, post-100k)
Sources: **[`bets.md`](bets.md)** (100 bets) → **[`spikes.md`](spikes.md)** (S1–S18).
Gate: solo GPU; one spike at a time; record PASS/DROP + evidence in
`progress.md`. Promote at most 2 winners to phase tasks. Specs live in
`spikes.md`; this list tracks state only.

- [x] **S1 — Unconsumed-ink EOS veto** → DROP (over-generation; photo 0.259 vs 0.352)
- [x] **S2 — ILME λ-sweep** → DROP (+0.014, bar +0.03)
- [x] **S3 — Sibling-margin contrastive fine-tune** → DROP (gaps 20 nats vs margin 1.0; run killed)
- [x] **S4 — MWER + CE mixed fine-tune** → DROP (photo 0.276 vs 0.352)
- [x] **S5 — Medusa atom-tuple heads** → DROP without build (joint-accept ~0.21, infeasible)
- [x] **S6 — MaxSAT confusion-lattice repair** → DROP (−4%, bar −25%)
- [x] **S7 — Fixes-per-page action loss** → DROP (sys-F1 +0.02 but photo −0.021, fixes +6%)
- [x] **S8 — Pitch-shear SpecAugment** → DROP (photo −0.012 vs baseline, fixes +10%)
- [x] **S9 — Test-time per-strip adapter** → DROP (photo +0.004, bar +0.02; 40× over time budget)
- [x] **S10 — Scribble/hand-ink data** → PASS (photo 0.356 vs 0.327, +0.029 over control; PROMOTED to training mix)
- [ ] **S11 — Staff-indexed gaze** (queued; weeks build, after S10)
- [ ] **S12 — RNN-T transducer** (queued; biggest build, last)
- [ ] **S13 — Full-corpus bundled retrain** (S13a stride-4x8 + S13b aux/dropout + S13c x-coord supervision DONE 2026-11-14 TDD: 9/9 + 258/258 green, 4 dose smokes; runbook aux-w 0.3/dropout 0/coord-w 1.0; bundle code-complete, from-scratch retrain waits on S16 captures)
- [ ] **S14 — Trunk capacity swap** (queued; after S13)
- [ ] **S15 — Piece-level priors rescore** (slice 1 DONE 2026-11-14: 26×top-4 lattices, byte-identical, all-diverse; slice 2 verdict DONE: no headroom +0.004, LM train NOT justified — parked behind S13)
- [ ] **S16 — Real print-and-shoot pairs** (print variant REJECTED 2026-11-14; S16b screen kit + aligner + simulator + simshots-wiring DONE; sim gate fine-tune t32sim10 RUNNING 2026-11-14 (S10-exact + --simshots, control = S10 photo 0.356); user one-phone captures still open as the real-capture arm)
- [ ] **S17 — Measure-local render-and-compare verifier** (slices 1+2 DONE 2026-11-14 TDD: scorer/beam-pick/spread, 273/273 green; 26-strip probes: resid r=-0.13, miss r=-0.29, spread r=+0.46 — no discriminating signal, errors are identity misreads; slice 3 re-decode queued behind S13 retrain)
- [ ] **S18 — Factored event-tuple heads** (parked; after S13–S17)

### Forward program (10× track, in order)
1. ~~S10 verdict~~ DONE PASS → S16 next.
2. S16 real-camera pairs (print/shoot/align 200–500 pages; feeds S13).
3. S13 bundled from-scratch retrain (weeks GPU) → T3.3 retry (Gate 5).
4. S17 measure verifier → T4.1/T4.2 inputs → T4.3 Gate 6 attempt.
5. S14 trunk swap (if S13 shows capacity saturation) → S11/S12/S15/S18 as scheduled.
6. Revisit T1.6d / T2.4 on the S13 trunk (gates defined on old arch; bars stand).
