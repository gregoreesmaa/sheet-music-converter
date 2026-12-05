# Master Task Checklist — `todo.md`

Target: [goal.md](goal.md) | Measured State: [progress.md](progress.md) | **48-Hour Master Execution Plan:** [PLAN_48H.md](PLAN_48H.md)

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
- [ ] **T3.3 — SUPERSEDED as standalone task (old Gate 5 retired 2026-11-15).** Old Gate 5 (`> 0.975`) is vanity: a 0.975 open-loop reader cannot be verified up to 10× (S6/S7/S15 falsified the family). Intent folds into Gate C (`F1 >= 0.990` open-loop). History kept: Gate 5 MISS at ckpt-100000 (photo 0.352 vs 0.975). Retry vehicle is S13-warm (Step 2 below), not cold S13.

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
- [x] **S13 — Full-corpus bundled retrain** (bundle code-complete 2026-11-14; ran from scratch `D:/tmp/t32s13` with stride 4x8 + aux-w 0.3 + coord-w 1.0 + handink, NO simshots (S16b DROP), synthetic-only. EXECUTED 20000 steps = 2500 updates (bs1/acc8 VRAM fallback matched S10's fine-tune update count — 1/10th of the 100k-step plan). Verdict FAIL at bar 2026-11-15: suite31 photo F1 0.0325 vs 0.356 (bar ≥0.456), gate `probe_report_hybrid_t32s13_20000.json`. Miss = step budget, NOT bundle (on-curve vs v2b-2500; all bundle signals live). Bundle verdict UNPROVEN — phase 2 (→100k via --init-from) or pivot, user decision pending.)
- [ ] **S14 — Trunk capacity swap** (CONDITIONAL on Gate C stall, after S18; agy: swap Tiny→Base at 4x8 only if photo plateaus 0.96–0.985)
- [ ] **S15 — Piece-level priors rescore** (slice 1 DONE 2026-11-14: 26×top-4 lattices, byte-identical, all-diverse; slice 2 verdict DONE: no headroom +0.004, LM train NOT justified — parked behind S13)
- [x] **S16 — Real print-and-shoot pairs** (DROPPED entirely 2026-11-14 per user decision: print variant rejected as too costly, sim gate failed +0.02 bar, no real captures taken. S13 proceeds synthetic-only.)
- [ ] **S17 — Measure-local render-and-compare verifier** (slices 1+2 DONE 2026-11-14 TDD: scorer/beam-pick/spread, 273/273 green; 26-strip probes: resid r=-0.13, miss r=-0.29, spread r=+0.46 — no discriminating signal, errors are identity misreads; slice 3 re-decode queued behind S13 retrain)
- [ ] **S18 — Factored event-tuple heads** (PROMOTED ahead of S14/S11/S12 per agy+persona-3: cascade-breaking is load-bearing for 0.9973; flat strings provably cannot reach it)

### Forward program (10×-Sheetly track, Gates A–D in order — supersedes the list below 2026-11-15)
0. **Step 0: coordinate-alignment patch + 2 h diagnostic (Gate A prerequisite, agy red-team).** `_sinusoidal_2d` uses raw grid indices so naive S10→4x8 transfer mis-addresses 2x in y AND 2x in x (4px/8px cells vs 8px/16px); patch scales ys AND xs x0.5 in the 4x8 path (strict refinement, verified against encode() grid math). A/B diagnostic (naive vs patched, zero-shot + 1k updates, gate20/sys-dev): PASS = patched arm >= S10's 0.548 degraded F1 by update 1k; FAIL = 4x8 trunk transfer falsified, train 4x8 only alongside S18, bundle verdict stays negative.
1. ~~S10 verdict~~ DONE PASS → ~~S16~~ DROPPED → S13 cold FAIL (step budget) → **Step 1: fix page stitching + 31/31 scoring (~4 h, zero training)** → Gate A.
2. **Step 2: S13-warm from S10** (`--init-from ckpt-8000`, 22000 fresh micro-steps = 30000 total, binding Gate A verdict photo `>= 0.55`, REQUIRES Step 0 pass) — NOT cold phase-2 (rejected: 3750 updates = 0.35 epochs). **VERDICT 2026-11-20: FAIL AT BAR** (`probe_gateA_final_22000.json`: suite31 photo F1 mean **0.3332** vs bar 0.55 — below even the S10 parent 0.356; clean mean 0.5709 vs 0.75 bar; 31/31 scored ✓; sys-dev degraded sys-F1 0.5168 vs S10 0.548; seal intact `test_pages_touched=0`). Warm bundle could not beat its parent on old data at this horizon. Route per program: Step 3 corpus (DONE — quota composed) → Step 4 S18 → corpus-trained next run; agy consulted on ordering.
3. **Step 3: corpus strata build, ranked (agy genre consult 2026-11-15; 0% model style vector — data + grammar only).** +16k clean / +48k total (1:2 clean : photo+handink sidecars), hard-boundary: NO drum-kit/slash-note staves until Gate D. (1) Solo-piano polyphony 25% (+0.16-0.20: collisions, dense chords, grace bursts — fixes FP4). (2) Mid-piece meter/key/retuning 15% (+0.08-0.11: time-5-8/7-8/11-8, clef swaps, key-change walls — fixes FP3 clock). (3) Regional folk/dance 15% (+0.06-0.08: anacrusis bars, repeat splits incl. light-heavy/double, beaming groups, folk ornaments; needs bar-repeat tokens). (4) 5-7 staff choral 15% (+0.05-0.07: S>4 windows, broken barlines, C-clefs, inter-staff lyrics). (5) Jazz lead sheets 10% (+0.03-0.05: syncopation chains, cross-barline ties, jazz articulations, chord symbols as clutter). Kill gate: 10k-probe clean F1 must reach >= 0.67 (from 0.55); gain < +0.05 freezes data-gen. Eval: tag every suite31 + gate20 piece with its primary stratum (solo-piano / lieder-vocal / chamber-quartet / folk-repeats-irregular / large-ensemble-5plus); per-stratum floors ride along Gates B/C/D. STATUS 2026-11-22: quota renders done (8000 bulk + 598×2 Leland/Emmentaler, spec-gate fails=0); stratum tagger v2 tagged 8000/8000 stems (`D:/tmp/tag_strata_v2.py` → `stratum_tags_v2.json`) — measured piano 0.309 / folk 0.327 / chamber 0.174 / jazz 0.081 / meter 0.051 / choral 0.058 (targets .25/.15/.20/.10/.15/.15; choral+meter need ~2.6–3x upsample, folk downsamples free); Leland-598 is 62% piano + 14.5% choral + 11.9% meter. Remaining: sampler build with upsample map + full 1,196-render strip-build (symbox-extract first: pilot showed 1 silent neural-path skip). STATUS 2026-11-22 (run-4): strip-build LANDED (25,925 clean strips from 23,165 systems via 128th table + bar-anchored column splits; 77,775 degraded; `gate20_leaked: 0`); S2 re-verify ALL PASS (G1 silent 0/dead 0, G3 12/562 unequal all loud-explained, G2 636 all-symmetric music-driven, G4/G5 pass). Remaining now: sampler/materialization refresh on run-4 strips (chunk-aware), chunk markers/tracks, sidecars; Route-A 10k probe queued on operator GPU word.
4. **Step 4: S18 factored event tuples** (measure-atomic decoding + zero-prefix visual readout head (no AR prefix — the comparator dissenter) + per-facet duration/diatonic_step/voice priors) → Gate B/C; S12 stays parked unless S18 misses its gate. BUILD ORDER 2026-11-22 (agy S4): beam-5 + decode-time voice/measure masking first (zero-train control) → frozen-encoder zero-prefix visual probe with KILL tripwires (inner-voice recall <0.75 @ P≥0.85, miss-IoU >0.60) → factored tuples + facet priors → measure-atomic LAST. Oracle-prefix injection gate decides encoder-vs-decoder first (drops persist ≥50% + diatonic errors ≥60% under clean prefixes = fix encoder, stop S18).
5. **Step 5: S14 trunk swap ONLY if Gate C stalls** below 0.990; T4.1 verifier + T4.2 lattice + T4.3 Rust → Gate D.
6. **Music-theory lean (new 2026-11-15, user proposal):** model leans toward diatonically-correct notes when glyphs are ambiguous — NOT via more-of-same-data (scaling falsified) but via (a) diatonic-spelling minimal pairs in training, (b) explicit key/mode conditioning + hard diatonic constraints in the lattice (S18-adjacent), (c) post-hoc corrector on (hyp, ref) pairs. First: quantify theory-recoverable share by mining diatonic violations from (hyp, ref) pairs (queued after warm diagnostic frees the GPU). KILLED 2026-11-22 (agy S5, user-delegated): zero misspellings in 87 strips (pitch F1 == spell F1 == 0.732; errors are diatonic seconds, never enharmonic) — spelling rides free with staff-line pitch + key signature. No spelling models, minimal-pair mining, or post-hoc correctors.
7. **Style-deviation back-off (new 2026-11-15, user proposal):** tunes that fit a style but systematically violate specific patterns must be RECOGNIZED, not normalized — model backs off to an autonomous fallback (literal glyph-level reading + constraint repair: diatonic spelling, bar-duration conservation, voice assignment by rule) instead of hallucinating conformity. NO HUMAN IN THE LOOP — the system ships final notation autonomously; the p95 time budget (<= 5.0 s/page) IS the auto-repair compute budget. Architecture: reader stays style-BLIND and pixel-grounded; a SEPARATE music-LLM prior is KILLED as specified (agy red-team 2026-11-15: a fluent-but-wrong note is by definition already fluent under P_LLM, so a text-only prior can only punish correct literal readings and love fluent hallucinations — comparator polarity inversion). INSTEAD, two mechanisms with conditionally INDEPENDENT errors: (1) INSIDE S18: a zero-prefix visual readout head (no AR prefix, HeatNet keypoints + render-and-diff ink residual) — the ONLY allowed dissenter from the AR decoder, because its errors are independent of AR cascade errors; per-facet S18 priors for duration / diatonic_step / voice (accidentals are glyph evidence, never priors). (2) INSIDE T4.1 (Gate D only): render-and-diff ink-residual flagging as the visual witness. Rationale unchanged: baked-in conditioning would override genuine deviations; the fix is architectural independence (zero-prefix visual readout), not a scalar weight. Falsifier: fluent-but-wrong mining — the AR-with-prefix vs visual-only-head comparator must auto-fix a majority with zero human review, else kill the anti-normalization path and fall back to literal readings + S18 factorization alone. Sits with verifier track (Gate D, verifier = repairer not flagger); the 100:1 pixel-beats-prior rule stands, enforced by architecture rather than by weight.
8. Revisit T1.6d / T2.4 only by supersession (unrectified trunk is dead-end scaffolding; close, don't retry).
9. **Ruler replacement rollout (notation-as-written, user decision 2026-11-21).** `notation-f1` built+TDD+committed (spelling-exact B#≠C, staff/voice/rest/tuplet/attachment/headers priced; strict ports frozen) + **2026-11-22 gaps CLOSED** (dynamics/hairpins P/R, measure-scoped mid-stream clef/key/time `measure_header_match_rate`, explicit `grace_f1` + LCS distinction; `eval-harness` 65/65, `assembly-serialize` 89/89) → rescore 87 strips + suite31 under both rulers → confirm re-based gate bars.
10. **Bar-reset decomposition + paired suite31 counterfactual (G1 gate, CPU-first).** Per-measure-pooled `drift_f1` vs full-identity `notation_f1` on ckpt-22000 (gap = barline/drift share); render suite31 GT clean + synth-degraded, score {real, synth, clean} × {global, drift} (branches A/B/C per agy S3).
11. **Fast training stack + compact sidecars LANDED (2026-11-23, ~2.75× faster, disk blocker cleared).** Legacy-default-tolerant `check_resume` DONE; single-pass shared `MvdNet.loss_shared` (1× encode + 1× decode for `CE+aux+coord`) + `fused=True` AdamW + `--bf16` + `--channels-last` + `--width-bucket` + `--prefetch 4` + `--batch-size 6` (`20.9 strips/s`, `11.9 GB` VRAM) + 16-stage physical & full-page off-center 3D geometric per-epoch GPU aug (`--epoch-aug-p 0.8`, clean floor untouched) wired as defaults in `train.py` + `scripts/run-train.ps1`. Compact `.hybrid.npz` (`compact_sidecar.py`: 321.9 GB → 25.0 GB PNG / 16.5 GB WebP, or 0 GB on-the-fly) validated in live 8-step GPU trial; 246.64 GB of legacy `.hybrid.pt` deleted. Route-A 10k probe only after G1/G2 preconditions. **First-GPU-use order (agy): (a) bar-reset decode-side eval ~15-30 min inference-only → (b) S18 zero-prefix falsifier (0.1-0.2 d, >3x bar) → (c) 10k probe.** Dual-ruler (c) gates — **ENFORCE RUTHLESSLY** — KILL at 10k: strict clean < 0.67 OR photo gain < +0.08 (photo < 0.413), notation clean < 0.49 OR photo gain < +0.06 (photo < 0.308); PLUS 2026-11-22 probe-hardening (agy S3): gate OOD-21 separately (photo >= 0.36, in-domain regression <= -0.02) + dropout-only control on old mix (multi-lever confound); 1k/2.5k plasticity tripwires (old-clean drop >0.08 = optimizer shock → LR warmup/freeze-decoder; new-strata TER >2.5x = lock-in → kill does NOT indict dataset → cold-start fallback); paired clean→photo gap must narrow-or-hold (Δ<=+0.02) + font-holdout stratum. PROMOTE: strict ≥ 0.72 / ≥ 0.50 AND notation ≥ 0.52 / ≥ 0.37.
12. **Neural-first lock, multi-engraver diversity & shipping discipline (2026-11-22/23, user decision).** Target locked: autonomous, permissive-licensed (MIT/BSD/Apache) phone-photo → `.mscz` neural Rust pipeline beating Sheetly. Audiveris fork / data-augmentation / neural-restorer→Audiveris paths are **CLOSED** (`X1` Docker black-box benchmark only). Binding sequence: **`Route-A` 10k probe (ruthless kill gate) → `I1` label-normalization audit → `S18` factored heads (`s18_factored.py`) → multi-engraver Verovio/LilyPond expansion (`multi_engrave.py`)**. Milestone & compute discipline: **beat Audiveris first** (Gate B: `> 88.43%` clean / `> 50.43%` photo) before chasing 10× Sheetly; validate Route-A + S18 on local RTX 4080 first, then rent burst H100s post-Gate-A/B; treat Gate C (`~0.98–0.99`) as a viable v1 shipping milestone ahead of Gate D (`0.9973`). GitHub clean `main` branch live at `https://github.com/gregoreesmaa/sheet-music-converter`.
Old order (retired): S10 → S16 → S13-cold → T3.3(Gate 5) → S17 → S14 → S11/S12/S15/S18 → T4.3(Gate 6).

### Companion tracks (parallel, CPU-only — do NOT block gate order; one item at a time within each track)
Sources: file-backed workflow findings (`D:/tmp/omr-trimmed/*.md`); public numbers from the Sheetly vendor benchmark (Nov 2026).

- [ ] **I1 — Label-normalization audit (workflow lever #1).** Audit our bekern target form for non-determinism (duplicate surface forms for identical notation); measure the normalization gap on the 87 strips. Biggest published single lever (Transcoda OMR-NED 18.71→82.51 without it). Queued immediately behind the Route-A 10k verdict (before full S18 training); zero-train, CPU-only, no architecture change.
- [ ] **I2 — Cheap-affine-augmentation gap check (workflow lever #8).** Test whether a Zeus-style affine/photometric stack closes any of our synth→photo gap on frozen ckpt-22000 before touching the photo-degrade recipe. Zero-train, CPU-only.
- [ ] **C1 — Lean-tree policy (ongoing).** Delete only on zero live references + proven regenerability; untracked user files never touched; last-5-commit protection. Suites green after every removal. (Landed 2026-11-22: `7669e93` + `55fe9bf` + `3eb7886`, ~1,930 files, 22 tests green.)
- [ ] **X1 — Docker black-box evals of oemer + Audiveris on suite31.** Run both engines as black-box containers over `suite31/clean` + `suite31/photo`, score with our `strict-f1` + `notation-f1` harness for directly comparable numbers. AGPL Audiveris stays container-black-box only — never linked, vendored, forked, or placed in the inference/training path (fork/augmentation/restorer-hybrid explicitly CLOSED 2026-11-22). Recorded public baselines: oemer 38.45/9.81, Audiveris 88.43/50.43.
- [x] **X2 — Write `bets+v2.md`.** Best-directions doc fusing the 10 workflow levers with spike evidence (S1–S10 DROP/PASS record): what to do, what to kill, and the named gaps that must be re-read before citing. DONE 2026-11-22 (`bets+v2.md`, 108 lines, content-checked).

---

### UniOMR Full-Page Track & Iter 7 Workstream (2026-11-24 / 2026-11-25)

#### Completed Milestones
- [x] **4-Repo Optimization Sweep & Pushes** — DONE 2026-11-24/25: `mscz-rs` (`ec51183`, 146/146 + WASM), `hw-score-sim` (`80708c0`, 111/111, `6.2–9.7×` faster `clean_paper=True`), `doc-photo-degrade` (`2305fd8` / `v0.3.0`, all 6 gates), `sheet-music-converter` (`staff_unet2d.py` OOM + `--sp-mode auto` fix, `score-render` European metric `--musescore-page-sizes`, 17/17 tests).
- [x] **Stage-1 Controlled 2×2 Ablation (`D:\tmp\ablation-stage1-2x2\summary.json`)** — DONE 2026-11-24: Arm C (`Printed + 1,153 Hero HW`, Unsup OFF) hit new best 2-stage Printed Clean `0.7482` (`+6.3%` vs base); Unsup EMA hurt `-4.7%` to `-8.0%`.
- [x] **UniOMR Iter 1 → Iter 6 (`D:\tmp\mvd-runs\uni-omr-iter6-clean\`)** — DONE 2026-11-25: Fixed inverted `InkTokenRouter` (`23.8% → 95.2%`), `128×` `_sinusoidal_pos2d` aliasing, dark-desk/perspective/1-bit aug, `24,577`-page balanced 1/2/3/4-staff manifest, `max_seq_len=2560`, `4×8` stride, `MixStyle2d`, `CASS`, `SWAD`, CUTLASS `EFFICIENT_ATTENTION` (`11.5–14.7×`), 6-thread async prefetcher. `suite31_hw` (`1280px`, `3072` tok, `FSA + MTP-4`, `447 tok/s`, `100%` printed DecOK): **Printed Clean `0.7014` (`+0.415`) | Printed Photo `0.7213` (`+0.681`, beats best 2-stage `0.6949`!)** | HW Clean `0.0101` | HW Photo `0.0023`.
- [x] **UniOMR Evaluator (`eval_uni_suite31.py`) & Post-Eval Forensic Skill (`.agents/skills/learn-from-suite31/SKILL.md`)** — DONE 2026-11-25: Standardized `suite31_hw` apples-to-apples Strict Note F1 eval + 9-scout forensic audit workflow.

#### Ranked Iter 7 Workstream (Post-Iter-6 9-Scout Audit — CLOSED / SUPERSEDED BY ITER 14–16a)
1. [x] **U7.1 — Fix `grammar.py` `CHORD` loop bug** (completed in Iter 7; `CHORD` & `grace` capped `<= 8`, `cycle_forbidden()` period `1..24`).
2. [x] **U7.2 — Upgrade `InkTokenRouter` (`0.50` cap + border-ring mask)** (completed in Iter 7; relative-contrast router + `max_keep_ratio=0.75`).
3. [x] **U7.3 — Calibration & Domain Generalization (`aug_prob=0.50` + domain-mixed `MixStyle`)** (completed in Iter 7; `aug_prob=0.75` confirmed via `ov-29` DISCARD).
4. [x] **U7.4 — Option D1 Vocab Expansion (`182 → 204` / `237` / `265`)** (completed; active `bekern+v2a` preset is 265-vocab).
5. [x] **U7.5 — Quarantine & Fix `hw-sim-v03` Barline Corruption (`80.8%` affected)** (completed; quarantined and replaced by bar-clean `hw-score-sim` v0.7/v0.8/v0.9).
6. [x] **U7.6 — Upsample Real Handwritten Data to `15–18%` of Training Steps** (completed in Iter 7–16a; `1,130` poisoned real-HW rows purged in `uni_fullpage_iter16.jsonl`).
7. [x] **U7.7 — Rebalance 5–7 Staff Systems & Rare Meters (`4/2`, `3/2`, `1/32`)** (completed; printed `suite31` now `0.940 / 0.937`).
8. [x] **U7.8 — Train & Evaluate UniOMR Iter 7 on `suite31_hw`** (completed; superseded by Iter 14 `v2a` / Iter 15 `pro200m` / Iter 16a).
9. [ ] **U7.9 — Future Browser Student (`~20M` / `edge85m` Distilled Model)** — **DEFERRED** (post-goal; see Parked Threads Register below).

---

### Fresh-Session Handoff, `D:\tmp` Map & Windows/GPU Gotchas (2026-11-25)

**Primary Goal (User-Specified):** **`UniOMR` Strict Note F1 `>= 0.90` across ALL scores** on the modified 45-piece `suite31_hw` benchmark (`printed_clean`, `printed_photo`, `hw_clean`, `hw_photo`).

**Already implemented & CPU-tested in working tree (uncommitted):**
- `tmp-train/mvd/data.py`: Option D1 vocab appended (`182 -> 237`, IDs `0..177` intact).
- `tmp-train/mvd/grammar.py`: `CHORD` & `grace` capped at `<= 8`, `BAR_REST` blocked on full/non-empty bar, `cycle_forbidden()` extended to period `1..24`.
- `tmp-train/mvd/eval_uni_suite31.py`: backward-compat `cfg.vocab_size`-aware special IDs (`182` & `237`), `cycle_forbidden()` enabled in both `strict=False` & `strict=True`, clean event-boundary trim on `max_len`.
- `tmp-train/mvd/uni_omr.py`: lossless tail-relocating `load_uni_weights_compat`, border-cliff-proof relative-contrast `InkTokenRouter` (`local_bg > 0.35`, `quantile(0.99)`), clean-page scale jitter + archival parchment/iron-gall/verso-bleed/colorbar/blank-staff aug, domain-mixed `MixStyle2d`.
- Verified: `test_uni_omr.py` (`21/21`), `test_uni_decode.py` (`11/11`), `test_grammar_splitbar.py` (`9/9`).

**Immediate Next Sequence (in order):**
1. **Approved Hybrid B+C Repo Restructure:** Root `Cargo.toml` (only the 4 active crates: `runtime/assembly-serialize`, `eval/eval-harness`, `datagen/score-render`, `datagen/photo-degrade`) + root `pyproject.toml`; shallow workflow slices `uniomr/`, `eval/`, `datagen/`, `runtime/`, `web/`, `benchmarks/` (frozen `suite31/` & `gate20/`), `docs/` (`UNIOMR.md`, `architecture/`, `runbooks/`, `phases/`, `archive/`), and `legacy/` (quarantined 2-stage MVD + 8 retired crates, read-only). Verify `cargo test --workspace` + Python tests green.
2. **Git commit & push** (per `AGENTS.md` rule: `Gregor Eesmaa <6941817+gregoreesmaa@users.noreply.github.com>`) BEFORE launching GPU training.
3. **5-second GPU preflight + Launch UniOMR Iter 7** warm-started from `D:\tmp\mvd-runs\uni-omr-iter6-clean\uni_omr_best.pt` using `D:\tmp\uni_fullpage_iter7.jsonl`, `--max-keep-ratio 0.45`, `--aug-prob 0.50`, `--fullpage-frac 0.65`, `--bf16`, `python -u`.
4. When Iter 7 finishes, `.agents/skills/learn-from-suite31/SKILL.md` triggers automatically (Step 0: run 45-piece `suite31_hw`!).

**Active `D:\tmp` Map (external to git — NEVER delete):**
- Latest best checkpoint: `D:\tmp\mvd-runs\uni-omr-iter6-clean\uni_omr_best.pt` (`0.7014` PR clean / `0.7213` PR photo Note F1)
- Suite31 OOD JSON reports: `D:\tmp\uni-omr-suite31-ood\`
- Iter-7 clean/balanced/real-HW manifest: `D:\tmp\uni_fullpage_iter7.jsonl` (`24,392` rows: `83.9%` printed w/ 5–7st & rare-meter upsampling, `15.3%` real HW incl. `84` uncomposed Debussy archival full pages + `180` landscape 4-staff real HW, `0.8%` bar-clean `hw-sim`; `0` OOV, `0` eval overlap)
- Iter-7 clean HW strip dir (`--hw-strip-dirs`): `D:\tmp\real-hw-strips-iter7\` (`6,213` strips: `35.3%` real HW + `4,021` bar-clean `hw-sim`, `0` corrupted, `0` `mozart-k458`)
- Real HW assets: `D:\tmp\real-hw-train` (36 Mozart SQ strips; exclude `hw-mozart-k458`), `D:\tmp\rism-pdm-hw-intl` (497 PDM-1.0 **opening-staff incipits only** — DO NOT use for full-page!), `D:\tmp\unlabeled-10k-real\rism_hw` (5,707 unlabeled RISM).
- **QUARANTINED (DO NOT USE):** `D:\tmp\corpus10x-NC\cvc-muscima` (CC-BY-NC), `D:\tmp\debussy-omr` / `D:\tmp\real-hw-train-debussy` (BnF Gallica non-commercial ToS — internal eval-only unless replaced or licensed), and the 80.8% barline-corrupted strips in `D:\tmp\hw-sim-train-v03-clean\stage2_strips\`.

**Windows + RTX 4080 SUPER (16 GB) Hard-Won Gotchas:**
- **SDPA:** Keep **CUTLASS `EFFICIENT_ATTENTION`** (NEVER `CUDNN_ATTENTION` on variable `(mem, T)` batches — cuDNN 9.10 recompiles a CPU plan ~640 ms/shape = 49× slower).
- **Prefetcher:** NEVER call `.pin_memory()` inside `ThreadPoolExecutor` background threads on Windows WDDM (global `cudaHostAlloc` lock stalls GPU).
- **VRAM / Logging:** Always run `.\.venv\Scripts\python.exe -u` (unbuffered), keep VRAM `< 14 GB` (Windows WDDM silently swaps instead of OOMing), and use PowerShell `;` (never `&&`).

---

### Queued 2027–2028 Frontier Trials (Post-Iter 10 / Post-v2)

Standing frontier prototypes built & CPU-verified ahead of schedule; queue on GPU **only after** Iter 10 / UniOMR v2 closes out (one solo-GPU trial at a time; promote only on strict `suite31_hw` GO pass).

1. [ ] **F1 — Render-and-Diff Visual RLVR (`tmp-train/mvd/trial_2027_render_diff_rlvr.py`)**
   - **Idea:** Closed-loop verifiable RL (GRPO / RLVR) combining `bekern` grammar validity + bar-duration conservation + fast render-and-diff ink-IoU reward against the input page so the decoder optimizes pixel-level notation fidelity directly on unlabeled / hard OOD pages.
   - **Ready-to-run commands:**
     - CPU unit test: `$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_trial_2027_render_diff_rlvr.py -v`
     - GPU trial (post-Iter 10): `.\.venv\Scripts\python.exe -u tmp-train/mvd/trial_2027_render_diff_rlvr.py --ckpt <best_uniomr_ckpt.pt> --out-dir D:\tmp\mvd-runs\trial-2027-rlvr`
   - **GO / NO-GO Criteria:**
     - **GO:** `suite31_hw` Strict Note F1 improves `>= +0.015` on `printed_photo` OR `hw_photo` with `<= -0.005` regression on any other split, `0` grammar/DecOK regressions, and VRAM `< 14 GB`.
     - **NO-GO (KILL):** Gain `< +0.010` after reward-convergence window, reward hacking (ink-IoU rises while Strict Note F1 drops), or wall-clock overhead `> 3×` supervised fine-tuning per update.

2. [ ] **F2 — Test-Time Training / Per-Page Adaptation (`tmp-train/mvd/trial_2028_ttt_adapt.py`)**
   - **Idea:** Lightweight test-time adaptation (TTT / LoRA or LayerNorm-only self-supervised entropy + masked-patch / render-consistency adaptation) for `1–5` gradient steps per hard OOD/manuscript page before decoding, resetting weights between pages.
   - **Ready-to-run commands:**
     - CPU unit test: `$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_trial_2028_ttt_adapt.py -v`
     - GPU trial (post-Iter 10): `.\.venv\Scripts\python.exe -u tmp-train/mvd/trial_2028_ttt_adapt.py --ckpt <best_uniomr_ckpt.pt> --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json`
   - **GO / NO-GO Criteria:**
     - **GO:** `suite31_hw` `hw_clean` or `hw_photo` Strict Note F1 improves `>= +0.020` (or `printed_photo` `>= +0.015`) with `<= -0.003` regression on clean printed pages AND added latency `<= +1.5 s/page` (staying inside the `<= 5.0 s/page` p95 autonomous repair budget).
     - **NO-GO (KILL):** Gain `< +0.010`, catastrophic drift on single-page adaptation, or latency `> 3.0 s/page` overhead.

3. [ ] **F3 — Masked Block-Diffusion Measure Refinement (`tmp-train/mvd/trial_2028_block_diffusion.py`)**
   - **Idea:** Lightweight bidirectional 4-layer Transformer denoiser (`BlockDiffusionMeasureRefiner`, `d_model=384`, `n_heads=6`, `5.69M` params, `< 6M` budget) trained with MDLM/LLaDA `1/t` weighted masked diffusion (`t ~ U(0.15, 0.85)`) over measure blocks (`L <= 128`) cross-attending to encoder `mem`, resolving low-confidence / duration-conflicting measures bidirectionally in `4` parallel confidence-guided passes instead of `~60` sequential AR steps.
   - **Ready-to-run commands:**
     - CPU unit test (verified `6/6` green): `$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_trial_2028_block_diff.py -v`
     - CPU smoke check: `$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe tmp-train/mvd/trial_2028_block_diffusion.py --smoke`
   - **GO / NO-GO Criteria:**
     - **GO:** On duration-conflicting / low-confidence `suite31_hw` measures, 4-step parallel block-diffusion refinement fixes `>= 30%` of flagged measure errors (net page Strict Note F1 `>= +0.010`), runs `>= 3×` faster than AR beam-5 measure re-decoding, and adds `< 6M` parameters.
     - **NO-GO (KILL):** Measure repair rate `< 15%`, introduces new bar-duration violations on already-valid measures, or fails to beat AR beam-5 at equal wall-clock latency.

---

### Pre-Iter 15 Wave-0 Architecture Proxies (2026-11-27)

- [x] **`i15-37` (`2026-11-27T10-30-i15-37-modegate-dualhead-text-and-chained-mtp`)** — `COMPLETED` → **`ITERATE`** (CONFOUNDED POSITIVE: `ema_val_ce 1.19205 vs 1.29243`, `val_ce 1.03970 vs 1.08365`, `spec_accept_len 1.1319 vs 0.8838` EMA / `1.3443 vs 1.1603` raw, `54.050 MB` INT4 w/ MTP, but Arm 1 fell back to `opt=adamw` via `"base."` prefix bug fixed in `95446af`/`b64fd64`).
- [x] **`i15-37b` (`2026-11-27T14-30-i15-37b-modegate-cmtp-muon-clean`)** — `COMPLETED` (see `experiments/2026-11-27T14-30-i15-37b-modegate-cmtp-muon-clean/OUTCOME.md`).
- [x] **`i15-40` (`2026-11-27T10-30-i15-40-pro200m-d768-capacity-proxy`)** — `COMPLETED` → **`ITERATE`** (`pro200m` `191.99M` / `119.156 MB` INT4 beat `edge85m_ctrl` by `-0.02690` `ema_val_ce`, `-0.02686` `int4_dequant_val_ce`, lossless `+0.00001` INT4 drop, `1.066×` `step_ms`, `10.677 GB` VRAM; inside `-0.02..-0.04` `ITERATE` band under `AdamW` `lr=3e-4` × `600` steps — needs `muon+adamw` + `lr=2e-4` × `1,200`-step follow-up `i15-40b` to clear `-0.04` `PROMOTE` gate).

---

## [RESOLVED / CLOSED 2026-11-30] PAUSED / STALLED BACKLOG (written 2026-11-28 10:41) - subagent quota 429

*(Historical record preserved: quota reset, Iter 15 64k finished & closed, `modelfree_slicer` v2.3 committed at `c1f5f3d`, `hw-score-sim` v0.8/v0.9 committed & benched, and Wave-20 scratch queue superseded on 2026-11-30.)*

**FOCUS RULE: until agent credits return, ONLY Iter 15 (iter15_pro200m, 64k, frozen 3478648) training matters. Everything below is parked; revise when credits reset.**

### Active (only thing being worked)
- Iter 15 status 2026-11-28 (machine-clock stamp, clock runs ~+2h fast: real 20:17 at next check) (supersedes step-145/503s notes): OLD Colab `iter15-a100` DIVERGED (loss negative, MTP -17..-34 @12.3k) — launcher + remote session KILLED by user order. NEW `iter15p-a100` (HF-seed warm start, `launch_iter15p.py`) HEALTHY @ step ~6910/64000, loss ~1.1 (CE ~0.63-0.77, MTP +0.77), 0.42 steps/s, HF synced through 6708. 8k milestone + scoring due in ~45 min; local 4080S held IDLE for scoring (no local training). Revise tripwires at 8k: printed < 0.50 or MTP negative or loss flat vs 5.6k → revise loss/LR, else continue.

### Killed by 429 (work NOT completed)
- Subagent 525afde4: modelfree_slicer v2.2 (2D 6-band pitch grid + Verovio barline x-sync; keep decoy gate z>=2.5/gap>=0.05). v2.1 (25/25 tests) is UNCOMMITTED; 0/48 GOLD accepted.
- Subagent 5e06613b: hw-score-sim v0.8 push + 200-page realism bench (v0.8 UNCOMMITTED, 154 passed); v0.7 baseline report in D:\tmp\hwsim-realism-bench-v07\report.json. v0.8 row of docs/SIM_REALISM_STRATEGY.md empty.

### Uncommitted / unpushed
- docs/SIM_REALISM_STRATEGY.md; tmp-train/mvd/modelfree_slicer.py + tests/test_modelfree_slicer.py (v2.1); hw-score-sim v0.8.

### Parked Iter 16 / follow-ups
- Wire bekern_canon into training labels; build bekern-full training data (Layer 3 text); 2-stage warm-start (gate HWM >= 24.83); scale model-free GOLD slicing to ~1,400 local real-HW pages; Tier-2/3 realism classifier (DINOv2/UniOMR encoder, system-strip, cross-archive CV).
- Mandatory learn-from-suite31 forensic loop after Iter 15 finishes, before any Iter 16 training; NorthStar eval of milestones.
- Overnight Colab queue (experiments/overnight_queue/run_queue_colab.py) paused: i14-08 failed, i14-09 stopped; resume only after Iter 15 is stable.
- Cleanup offer: C: temp dirs (~6.4 GB), later D:\tmp\iter15_local_data (~18 GB).
- Measure real A100/H100 steps/sec (estimates only: local 0.16, A100 ~0.55-0.85, H100 ~1.2-1.8).

### Iter 15 UNFROZEN (2026-11-28 13:33, user decision): cold full-page start too slow (0.25 steps/s; Iter 11 lesson). Local run stopped at step ~2370 (init copy D:\tmp\iter15_cold2370_init.pt). Stage 1 = 4k-step strip warmup (curriculum strip, bs8, muon-lr 1e-3, EMA 0.995/2, KD iter14) via D:\tmp\run_iter15_strip_stage1.ps1 -> D:\tmp\iter15_strip_stage1 (~1.6 steps/s, ~45 min). Stage 2 = resume full-page recipe (init-from stage-1 ema/latest, 1280px) then return to slow/full recipe. Colab race (task-6670) still pending 503s.

### Iter 15 CLOSED (2026-11-30): did NOT beat Iter 14
- Final: suite31_hw all45 0.7125/0.7150 (printed ~0.94, HW ~0.21); NS v0.2 31.35 (HWM 21.46) vs Iter14-final same-pack 35.75 (HWM 24.46). Details + lessons: `progress.md` "Iter 15 FINAL".
- [x] Harness honesty (Iter16 prep): truncation/no-EOS/rest-bar flags, decode_ok not blind to truncation, NC gate INCONCLUSIVE on missing predictions, reusable `tmp-train/mvd/watch_milestones.py` with rust/py-fallback counters.
- [ ] Iter 16: fix HW bag-to-sequence ordering (canonical labels `bekern_canon.py` not yet wired), EOS/length control, real-HW GOLD (modelfree_slicer 0/48 accepted), sim realism (staff spacing 12 vs 7 px). Never train before the learn step is complete.

### Iter 16a CLOSED (`ITERATE`, 2026-12-01) -> Iter 16b ACTIVE (`experiments/2026-12-01T00-20-iter16b-v091-structfix-24k/`)
- [x] Generic tooling + 38 tests: `iter_recipe.py`, `iter_gates.py`, `gpu_guard.py`, `hf_prune.py`, `hf_ckpt_sync.py`, `run_local_iter.py`, `run_colab_iter.py`, `colab_remote_train.py`, `iter_eval_hook.py`, `scripts/run-iter-local.ps1`; `--struct-token-loss-weight` in trainer; `watch_milestones.py` GPU guard + gates.
- [x] `iter16a` (`experiments/2026-11-30T18-10-iter16a-ordering-remix-24k/OUTCOME.md`): `iter16a_s2` stopped cleanly at 8k STOP gate (`printed_clean.decode_ok_rate=0.9677 < 0.99`, saved ~75 CU). 4k EMA: `suite31_hw` PR `0.9422 / 0.9474`, HW `0.2406 / 0.2203`, All-45 `0.7239 / 0.7212`; NS v0.2 `32.29` (`HWM 21.60`, `wFPP 67.5`). 8k EMA: PR `0.9349` / **`0.9536`** (record), HW `0.2410 / 0.2212`, All-45 `0.7190` / **`0.7257`** (record); NS v0.2 `32.23` (`HWM 22.30`, **`wFPP 50.5`**, `NMHR 0.0%` PASS). Local A/B `iter16a_kdhw` (`--kd-hw-scale 0.5`, 4k EMA): PR **`0.9530`** / `0.9423`, HW `0.2301 / 0.2066` (`-1.05 / -1.37 pp` vs `s2`) -> keep `--kd-hw-scale 0.0`.
- [x] Post-16a forensic fixes (`D:\tmp\learn16a_4k\` + `D:\tmp\learn16a_4k_ns\`): fixed `bar-rest` 2× upweighting bug + added `<staff>`/`voice-*` anchors + decode guards/dewarp (`76f5023`, `70 passed`); `mscz-rs` cutaway `7->3` & mid-piece clef fixes (`3bc7c90`, `195 passed`); NorthStar empty-beKern NC abstention (`439debb`, `22 passed`); `hw-score-sim` v0.9 + v0.9.1 (`5064b99`, `d203486`, `dfa2d5b`) `+4,599` verified HW pages merged into `D:\tmp\uni_fullpage_iter16b_ready.jsonl` (`59,715` rows, `0` OOV, `0` eval overlap); training perf wave (`8c94e4f`, `8f6dbf7`, `7148a51`, `f618a35`) + `gpu_guard` (`bf21d55`).
- [x] **`iter16b_s2` `4k` EMA & `iter16b_fastadapt_ab` `4k` EMA scored (2026-12-01):** `iter16b_s2` `4k` EMA set all-time HW records: `suite31_hw` **HW `0.2765 / 0.2538`** (`+3.55 / +3.26 pp` vs `16a 8k`, beats `14 v2a` `0.265 / 0.245`), PR `0.9329 / 0.9270` (`0.9551 / 0.9498` ex-`aloha-oe`), All-45 `0.7287 / 0.7176`; **NorthStar v0.2 `NS 34.42`, `HWM 25.01`** (new record, T4 SQs `+3.58 / +6.11`, first-ever positive-utility T4 `schubert-d810` `33.02 / 31.56`, `4/4` non-vacuous NC PASS `NMHR=0.0%`). `iter16b_fastadapt_ab` `4k` EMA: **`0.7330`** All-45 clean record, PR `0.9457 / 0.9471` (`100%` DecOK), HW `0.2620 / 0.2277`.
- [x] Post-`16b 4k` opt-in runaway loop breaker (`decode_flags.py`): added `--max-sys-overrun` & `--max-staves-per-measure` (default-off, bit-identical when disabled) wired into `eval_uni_suite31.py` and `eval_uni_northstar_infer.py` (`22 passed` on CPU).
- [x] **Monitor `iter16b_s2` (`24k`, Colab) & `iter16b_s3_1536_struct3`:** `iter16b_s2` completed full `24k` and closed as `ITERATE -> iter17a_s2` (`experiments/2026-12-01T00-20-iter16b-v091-structfix-24k/OUTCOME.md`).
- [ ] **Active Flagship Runs (`Iter 19`, `Iter 20`, RLVR & Data/GOLD Pipelines — see [PLAN_48H.md](PLAN_48H.md) for 48h Gantt, Kill Criteria, Speed Multipliers & `VARIANCE.md` Gates):**
  - [x] **`iter17a_s2`** (`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/OUTCOME.md`, `ITERATE -> iter18_s2`): Peaked at `2k` (`NS=38.56`) / `4k + P0` (`NS=38.47`, `HWM=28.95`, `HW=0.3301/0.2862`, `all45=0.7572`, `100%/100%` DecOK); `8k` regressed on HW (`0.2904/0.2640`, `HWM=26.93`, `NS=37.81`) under `v5` mix + `3072` token cap -> stopped early at ~8.5k (saved ~7.5k steps Colab CU).
  - [x] **`exp-hw01-nokd-wsd8k`** (`experiments/2026-12-02T05-35-exp-hw01-nokd-wsd8k/OUTCOME.md`, **`ITERATE -> iter19`**): Completed full `8k` WSD. `2k`: `PR 0.9580/0.9571`, `HW11_valid 0.3946/0.3706`, **`NS = NS_nc = 44.66`** (`4/4` NC PASS, **`CDR 90.02`**, **`RWP 90.26`**); `4k`: `HW11_valid 0.4049/0.3385`, `NS 42.88` (`NS_nc 40.20`, `1` FP NC); `8k`: **all-time record `HW11_valid clean 0.4285`** (`HW14 0.3556`, `All45 0.7662`), drifted on `NS 37.98` / `HWM CFR 70%` / `NMHR 50%` (`1,418` FP). Promoted `no-KD` + `--tok-dropout 0.12` (`9bb7a30`) and hardened `v7_hw85_full` (`neg_control 2.0%`, `real_hw_pseudo 6.0%`, `synth_hw 47.5%`).
  - [ ] **`iter18_s2`** (`experiments/2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k/`): `2k` `NS 42.00`; **`4k` new record `NS 47.32`** (`HWM 31.31`, `CFR 40%`, `3/4` NC `53` FP, `HW11_valid 0.3960/0.3305`); `6.32k` `NS 43.54` (`4/4` NC PASS, `HW11_valid 0.4084/0.3205`, `PR_clean 0.9335` due to `aloha-oe` collapse `0.2093`).
  - [ ] **`iter19` (`experiments/2026-12-02T14-00-iter19-bekern-full-s1-s2/`, LIVE on Colab Slot 1):** Stage 1 (`iter19_s1`, `2k` frozen-core `265 -> 746` `bekern-full` + Layer-3 text warmup) **RUNNING** from `EXP-HW-01` `8k` EMA on unified `49,647`-row manifest (`9ccb69b`); Stage 2 (`iter19_s2`, `16k`) hardened with anti-drift `v7_hw85_full` (`83.5% HW` incl. `6.0%` `real_hw_pseudo` + `14.5% PR` + `2.0% NC`).
  - [x] **`EXP-D5` (`experiments/2026-12-02T07-26-exp-d5-v01010-expressive-4500/OUTCOME.md`, `PROMOTE`):** `3,887 / 4,500` `hw-score-sim` `v0.10.10` (`75baf97`) expressive pages (`92.77%` expressive, `0` OOV, `0` eval overlap, `2,336.22 MB` on HF `datasets/iter19/exp_d5_hwsim_v01010/`).
  - [ ] **`EXP-D6` (`experiments/2026-12-02T13-30-exp-d6-hwsim-v01012-full/`, RUNNING on Kaggle CPU):** `4,500` native `bekern --full` pages on `hw-score-sim@c6d7f06` (visual-to-MusicXML parity) + `mscz-rs@944aee5+` (`0` GPU burn -> HF `datasets/iter19/exp_d6_hwsim_v01012_full/`).
  - [x] **Real-HW GOLD Expansion v2 (`51a75fd`):** Targeted RISM IIIF GOLD harvester + native `bekern --full` promoter (`harvest_gold_v2.py`); `146` local Gold + `5+` Kaggle T4 real-HW chunks ready for `real_hw_pseudo: 0.060` in `iter19` Stage 2.
- [ ] **Wave 21 Warm-Start Iter 17 Queue (`experiments/overnight_queue/queue.json`, Modal Dec-1 `$30/mo` ACTIVE + Kaggle `30.00h/wk` 2× T4 ACTIVE):**
  1. [x] **`EXP-ARCH-02`** (`2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k`, **P0**, `PROMOTE`): Step `7,253` EMA set **HW `0.3406 / 0.2798`** (`100%` HW clean DecOK), **All-45 `0.7445 / 0.7409`**, NorthStar `RWP 87.235` → promoted into `iter17a_s2` & `iter18_s2`.
  2. [ ] **`EXP-L1`** (`2026-12-01T08-10-exp-l1-rlvr-grpo-ordering`, **P0**, Modal A100 / Colab A100): Sequence-level verifiable-reward GRPO directly optimizing `TokLCS + BarNoteF1 + sys_completeness - RBE - staff_drop`.
  3. [x] **`EXP-ARCH-03`** (`2026-12-01T08-10-exp-arch03-sysy-bandgate`, **P1**, `PROMOTE`): Finished `8,000 / 8,000` steps on Colab Slot 2; `8k` EMA scored **PR `0.9561 / 0.9481`** (new PR clean record), **HW `0.3151 / 0.2515`** (`100%` HW clean DecOK), **All-45 `0.7567 / 0.7314`** (new All-45 clean record) → promoted into `iter17a_s2` & `iter18_s2` (`OUTCOME.md`).
  4. [ ] **`EXP-D1`** (`2026-12-01T08-10-exp-d1-multicanvas-iiif-gold`, **P0**, Kaggle CPU/GPU or Local CPU): Multi-canvas IIIF GOLD `c02..c25` model-free Verovio DP across commercial-allowlist RISM/IIIF PDM-1.0/CC0 archives (`208 → 800–1,200` real-HW archival pages; **no** quarantined BnF Gallica/`debussy-omr` harvesting).
  5. [ ] **`EXP-D2`** (`2026-12-01T08-10-exp-d2-hwsim-failure-clusters`, **P0**, Kaggle CPU or Local CPU): `+4,500` targeted `hw-score-sim` v0.9.5+ failure-cluster synthesis (sparse 3–4st Debussy + mixed-key + extreme sepia/bleed & bordered SQs).
  6. [ ] **`EXP-INF-03`** (`2026-12-01T08-10-exp-inf03-multicontrast-mbr`, **P1**, Kaggle 2× T4 FP16 or Local 4080S): Confidence-gated 5-view multi-contrast × multi-scale structural-MBR reranking (`fsa_logprob_mbr_struct`).

### Unlabeled HW Learning DAG Queue (`EXP-U01 .. EXP-U12`) (2026-12-04)

Formalized from the 10-scout unlabeled HW ideation sprint (`ad24f75`); scheduled as a dependency DAG (CPU / 10-min diagnostic gates launch immediately; GPU runs fire as soon as `iter23_s2` milestones land).

| ID | Tier | Slug / Plan Path | Provider | Dependencies | Status | Proxy / Kill Gate | Expected Impact |
|---|---|---|---|---|---|---|---|
| **`EXP-U01`** | T1 (0% noise) | [`exp-u01-interior-gold-book-propagate`](experiments/2026-12-04T03-45-exp-u01-interior-gold-book-propagate/PLAN.md) | 100% Local CPU / Kaggle CPU | `mega_corpus_200gb` (`15 GB` digital + `185 GB` HW) | **`ACTIVE (PILOT PASSED: 286 hits / 117 >=15v,15σ, promoting + Book-Propagate)`** | Hough `>15σ` + `>=98%` 50-page eyeball QA, `0` eval overlap | `1,500–3,000+` real-HW GOLD pages (`+6–12 pp` HW F1) |
| **`EXP-U02`** | T1 (0% noise) | [`exp-u02-real-substrate-transplanting`](experiments/2026-12-04T03-45-exp-u02-real-substrate-transplanting/PLAN.md) | Local CPU (`25m` bank) + 4080S / A100 | `rism_hw` + `hw-score-sim@v0.10.19` | **`DONE-BANK (1,000 PDM-1.0 substrates, 12bea30)`** | `<1.5%` residual ink, SNR `>=3.5`, `<2 ms/pg`; `HW11 >= +1.5 pp` | 0% label noise Beer–Lambert substrates (`+6–10 pp` HW F1) |
| **`EXP-U03`** | T1 (0% noise) | [`exp-u03-cp-header-consensus-scribe-ttt`](experiments/2026-12-04T03-45-exp-u03-cp-header-consensus-scribe-ttt/PLAN.md) | Local RTX 4080S / Colab A100 | Frozen `EXP-L1 400` or `iter23_s2 2k` | `READY` | `HWM >= +2.0 Q` or `4→3` drops `-50%`, `0` NC regressions | Kills `4→3` staff drops (`+6–10 pp` multi-page HW F1) |
| **`EXP-U04`** | T1 (0% noise) | [`exp-u04-cmaes-hwsim-fbd-calibration`](experiments/2026-12-04T03-45-exp-u04-cmaes-hwsim-fbd-calibration/PLAN.md) | Local CPU + RTX 4080S (`~6h` pilot) | `hw-score-sim@v0.10.19` + frozen `UniOMR` | `READY` | RF AUC `0.922 -> <=0.72`, `FBD -35%`, ink-SNR `>=3.5` | Calibrated `K=16` scribe presets (`+6–12 pp` in `iter24+`) |
| **`EXP-U05`** | T2 (Safe PL) | [`exp-u05-mplm-and-reverse-kl-lock`](experiments/2026-12-04T03-45-exp-u05-mplm-and-reverse-kl-lock/PLAN.md) | Colab A100 / Local 4080S | `iter23_s2` SFT + `EXP-L2b`/`L3` RLVR | `QUEUED` | `>=92%` measure QA; `HW11 >= +3.0 pp`, `CFR_HWM <= +1%` | Cross-paradigm M-PLM + RevKL lock (`+8–14 pp` HW F1) |
| **`EXP-U06`** | T2 (Safe PL) | [`exp-u06-rass-kd-strip-to-page`](experiments/2026-12-04T03-45-exp-u06-rass-kd-strip-to-page/PLAN.md) | Kaggle `2×T4` (mine) + Colab A100 | `iter23_s2 2k` EMA | `QUEUED` | `1280px` strip teacher beats full-page `>= +5 pp`; student `>= +2.5 pp` | Resolution-asymmetric strip→page KD (`+5–10 pp` HW F1) |
| **`EXP-U07`** | T2 (Safe PL) | [`exp-u07-online-w2s-jsd-masked-denoise`](experiments/2026-12-04T03-45-exp-u07-online-w2s-jsd-masked-denoise/PLAN.md) | Colab A100 (BF16) | `iter23_s2 2k` EMA | `QUEUED` | `HW11 photo >= +2.5 pp` or clean→photo gap `-35%`, `100%` NC | Cuts HW clean→photo gap ~50% (`+3–6 pp` HW photo F1) |
| **`EXP-U08`** | T3 (RLVR) | [`exp-u08-sa-abs-rasterizer-dtw-rlvr`](experiments/2026-12-04T03-45-exp-u08-sa-abs-rasterizer-dtw-rlvr/OUTCOME.md) | CPU/4080S (`10m` gate) -> Colab H100/A100 | Phase 0: `DONE`; Phase 1: `CANCELLED` | **`DISCARD (Phase-0 ρ=+0.16)`** | **FAILED:** `ρ=+0.1636 < 0.70`, `dtw_sim=-0.0061`, rerank `-6.14 pp` (`a1c28d6`) | Saved `80–90` Colab CU; pivot to `EXP-U05`/`EXP-L3`/`EXP-U09` |
| **`EXP-U09`** | T3 (RLVR) | [`exp-u09-coordkey-visalign-mv-restem`](experiments/2026-12-04T03-45-exp-u09-coordkey-visalign-mv-restem/PLAN.md) | 4080S (`10m` gate) -> Colab H100/A100 | Phase 0: `READY`; Phase 1: `iter23_s2 2k` | `READY` (10m gate) | **HARD:** 10m Pearson `r >= 0.60`, `0` extra fwd pass before GPU | Zero-cost `CoordKey` + MV ReST^EM (`+8–15 pp` HW F1) |
| **`EXP-U10`** | T4 (Safe SSL) | [`exp-u10-kv-locked-mae-and-jsft-jepa`](experiments/2026-12-04T03-45-exp-u10-kv-locked-mae-and-jsft-jepa/PLAN.md) | Colab A100 (`25m` proof + `3.5h` SFT) | `EXP-L1 400` (P0) / `iter23_s2 2k` (P1) | `QUEUED` | **HARD:** 25m zero-shot `KV-Locked MAE` `NS >= 52.0` before SFT | Solves `EXP-SSL-01` $O(d)$ rotation (`+4–7 pp` HW F1) |
| **`EXP-U11`** | T4 (Safe SSL) | [`exp-u11-ink-sinkhorn-uda-and-cut-refiner`](experiments/2026-12-04T03-45-exp-u11-ink-sinkhorn-uda-and-cut-refiner/PLAN.md) | Local RTX 4080S / Colab A100 | `iter23_s2 2k` EMA | `QUEUED` | P1: `HW11 >= +2.0 pp`; P2: `<=0.75 px` & `<=2%` edit-dist drift | Ink-routed Sinkhorn OT + locked refiner (`+4–8 pp` HW F1) |
| **`EXP-U12`** | T4 (Struct Aux) | [`exp-u12-dp-radon-struct-aux-hard-neg`](experiments/2026-12-04T03-45-exp-u12-dp-radon-struct-aux-hard-neg/PLAN.md) | Local CPU (`1.5h` extract) + `<3%` train | Phase 0: `READY`; Phase 1: `iter23_s2 2k` | `READY` (CPU extract) | `>=95%` staff-band recall, `4→3` drops `-40–60%`, `24/24` NC | Cuts `4→3` drops `40–60%`, locks `NMHR = 0.0%` |

## Architectural HW-Boost Experiment DAG Queue (EXP-A01 .. EXP-A12 & EXP-Z0)

> [!IMPORTANT]
> **Meta-Audit + `EXP-A01+A12` Empirical Pivot (2026-12-04):** Joint proxy `EXP-A01+A12` (`step_002000_ema.pt`) **FAILED** (`NS v0.3 47.85` vs `49.03` 4k control / `52.47` 2k base; `HW11_valid 0.4757/0.4067` vs `0.5023/0.4186`; `+20%` slower). Per 10-agent Meta-Audit, **`EXP-A02..A11` micro-head stacking is PAUSED/DROPPED**, and **`EXP-Z0`** (3-arm Zero-Heuristic Pure-CE vs Kitchen-Sink vs Pretrained Dynamic-Res `Qwen2.5-VL-3B` ablation) is now the **Tier-0 architectural fork**.

| ID | Priority Tier | Architecture Upgrade & Plan | +Params | Provider & Proxy Cost | Dependencies | Status | Go/No-Go Gate (NS v0.3 + Suite31) | Projected HW Lift |
|---|---|---|---|---|---|---|---|---|
| **`EXP-Z0`** | **Tier 0 (Closed)** | [`3-Arm Zero-Heuristic Pure-CE vs Kitchen-Sink vs SigLIP2-SO400M-NaFlex`](experiments/2026-12-04T15-50-exp-z0-zero-heuristic-ablation/OUTCOME.md) | `0M` / `400M` (Apache-2.0) | Colab H100/A100 (`2k`) | `datasets/iter24/` + `f0247e4` | **`CLOSED (Arm A WINS; Arm B & C DISCARD)`** | Arm A `50.78` beat Arm B (`44.68`, `-6.10`) & Arm C (`PR 0.4085`, `-52.4 pp`, triage-stopped) | Retain `pro200m` + `8×16` + `InkTokenRouter` + aux heads (`iter25_s2 2k` hit `Tier-W 62.88`!) |
| **`EXP-A12`** | Wave A (Closed) | [`Vertical-Profile StructureVerifyHead` + `EosProgressGate`](experiments/2026-12-04T09-46-exp-a01-a12-arch-hw-proxy/OUTCOME.md) | `+0.55M` | Colab A100 `35 min` | `iter23_s2 2k` EMA | **`DISCARD`** | **FAILED (joint `EXP-A01+A12`):** `NS v0.3 47.85 < 49.03`, `HWM 36.96 (35% CFR)`, `HW11v 0.4757/0.4067`, `+20%` slower | Keep default OFF (`42c1f6a`) |
| **`EXP-A01`** | Wave A (Closed) | [`ColumnarStaffRectifier`](experiments/2026-12-04T09-46-exp-a01-a12-arch-hw-proxy/OUTCOME.md) | `+0.08M` | Colab A100 `40 min` | `iter23_s2 2k` EMA | **`DISCARD`** | **FAILED (joint `EXP-A01+A12`):** `NS v0.3 47.85 < 49.03`, `HW11v 0.4757/0.4067`, `+20%` slower | Keep default OFF (`42c1f6a`) |
| **`EXP-A08`** | Wave A (Paused) | [`BD3-MeasureRepair` + `HeaderVerifyHead`](experiments/2026-12-04T09-15-exp-a08-bd3-measure-repair-header-verify/PLAN.md) | `+2.1M` | Colab A100 `25 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +2.5 pp & CFR_HWM -5%` | Deferred pending `EXP-Z0` |
| **`EXP-A06`** | Wave A (Paused) | [`StaffRel-CoordKey` + `StateQuery-FiLM`](experiments/2026-12-04T09-15-exp-a06-staffrel-coordkey-statequery-film/PLAN.md) | `+0.51M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +2.5 pp & HWM >= +3.0` | Deferred pending `EXP-Z0` |
| **`EXP-A10`** | Wave B (Paused) | [`DomainRoutedFFN` Parallel HW-LoRA SwiGLU Experts](experiments/2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts/PLAN.md) | `+6.0M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +2.0 pp & PR >= 0.978` | Deferred pending `EXP-Z0` |
| **`EXP-A02`** | Wave B (Paused) | [`InkBleedFrontend` + Bleed-Aware Router Gate](experiments/2026-12-04T09-15-exp-a02-ink-bleed-frontend-router-gate/PLAN.md) | `+0.18M` | Colab A100 `40 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11_photo >= +2.0 pp` | Deferred pending `EXP-Z0` |
| **`EXP-A11`** | Wave B (Paused) | [`TextBandROIBridge` Stride-4/8 OCR Head](experiments/2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge/PLAN.md) | `+2.8M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `NS v0.3 s_expr_text_nonempty >= 0.35` | Deferred pending `EXP-Z0` |
| **`EXP-A03`** | Wave B (Paused) | [`/4+/8+/16` Multi-Scale Context Pyramid + `PatchMerger1x2`](experiments/2026-12-04T09-15-exp-a03-multiscale-pyramid-patchmerger1x2/PLAN.md) | `+0.52M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +1.5 pp` | Deferred pending `EXP-Z0` |
| **`EXP-A04`** | Wave C (Paused) | [`SystemLayoutDetector` + `SysSlotEmbedder` + Vertical Band Bias](experiments/2026-12-04T09-15-exp-a04-system-layout-detector-cursor-band/PLAN.md) | `+2.1M` | Colab A100 `50 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +2.5 pp & orch CFs -30%` | Deferred pending `EXP-Z0` |
| **`EXP-A05`** | Wave C (Paused) | [`SysZoomROI` Differentiable `P2/P3` High-Res System-Zoom](experiments/2026-12-04T09-15-exp-a05-syszoom-roi-align/PLAN.md) | `+4.2M` | Colab A100 `1h` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11_photo >= +3.0 pp & HWM >= +4.0` | Deferred pending `EXP-Z0` |
| **`EXP-A07`** | Wave C (Paused) | [`Scribe-VICM` Zero-Grad Scribe In-Context Memory](experiments/2026-12-04T09-15-exp-a07-scribe-vicm-incontext-memory/PLAN.md) | `+1.21M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `>= +2.0 pp HW11 w/ sibling ref` | Deferred pending `EXP-Z0` |
| **`EXP-A09`** | Wave C (Paused) | [`Skel2Measure` Skeleton-First Parallel System Decode](experiments/2026-12-04T09-15-exp-a09-skel2measure-parallel-system-decode/PLAN.md) | `+0.02M` | Colab A100 `45 min` | `EXP-Z0` verdict | `PAUSED (Meta-Audit)` | `HW11 >= +1.5 pp & >=1.5× speed` | Deferred pending `EXP-Z0` |

> **Standing Rule (Architecture Proxies):** All architectural proxies evaluate on **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY** (NorthStar v0.2 is retired).
> Every upgrade MUST preserve **zero-init warm-start parity** from `iter23_s2` / `iter24` (identical step-0 logits & loss before fine-tuning) so each proxy isolates its architectural delta cleanly.

---

## 21-Agent 7-Experiment Post-Mortem Roadmap (2026-12-05)

### Permanently Retired `TRUE DEAD ENDS` (Spend `0 CU` — Do Not Reopen)

| Failed Exp | Verdict | Proven Root Cause |
|---|---|---|
| **`EXP-Z0` Arm C** (`SigLIP2-SO400M-NaFlex`) | **TRUE DEAD END** | Hard Nyquist ceiling: `1536` `16×16` patches caps pages at `736×512` (`0.225×` area of `pro200m` `8×16`) → `-52.4 pp` PR. |
| **`EXP-A01+A12`** (Wave-A micro-heads) | **TRUE DEAD END** | `ColumnarStaffRectifier` blurred `p2_unshuffled` phase; `EosProgressGate` dead at inference; `+20–30%` permanent slowdown. |
| **`EXP-U08` / `EXP-U08b`** (Pixel & Neural-Encoder 1D-DTW `AbS`) | **TRUE DEAD END** | Both pixel DTW (`ρ=-0.0061`, rerank `-6.14 pp`) AND frozen UniOMR encoder DTW (`EXP-U08b` `0 CU` CPU gate: within-page `ρ=+0.3151 < 0.60`, global `ρ=+0.2270 < 0.45`, rerank `0.3249` = `-4.30 pp` vs `0.3679`) failed all kill-gates. **ALL render-and-compare RLVR permanently closed.** |
| **`EXP-SSL-01`** (Post-SFT Gram-only SSL) | **TRUE DEAD END** | Gram anchoring is invariant to $O(d)$ orthogonal rotations, rotating encoder features out of frozen decoder `K/V` subspace (`NS 51.98 -> 2.19`). |
| **`EXP-INF03`** (Eval-only multi-contrast MBR) | **TRUE DEAD END** | Every OOD pixel-jitter view regressed (`-0.97` to `-2.03 pp`), 5-view oracle capped at `+1.41 pp`, majority-collapse bias. |
| **`EXP-L2b`** (Flat-LR `800->1400` RLVR) | **TRUE DEAD END (as-is)** | 4/4 RLVR runs (`L1`, `L2`, `L2b`, `L3`) peaked at **`step 400`** and regressed by `step 800`. **Standing Rule: Lock default RLVR cap at `400` steps.** |
| **`EXP-RM-01` / `EXP-RM-02` / `EXP-RM-03`** (Vision-free symbolic LM, Discriminative RM, & Vertical Dissonance) | **TRUE DEAD END (RLVR)** | Even after fixing LM simplicity bias (`EXP-RM-02`: `val_pair_acc 96.81%`, `partial_rho +0.2221 p=3.1e-6`), `within_page_rho = +0.1635 < 0.40` & Tier-3 LOPO `-6.77 pp` vs `struct_only`; `EXP-RM-03` (`480` HWM `.musicxml` pairs, `2.43s` CPU) confirmed all `16/16` beat-aligned vertical dissonance/spike features have negative `partial_rho = -0.001..-0.484` and hurt `20c_21c` (`-0.86..-7.10 pp`). **Permanently retire vision-free symbolic/music-theory RMs for RLVR.** |

### Deduplicated, Ranked Follow-Up Experiments (21 Proposals → 11 Formalized Experiment Folders)

> [!TIP]
> **New `iter26` RLVR, GOLD, HF Public & Code Assets Verified (2026-12-05):**
> - **Full 250k Mega-Corpus Music-Only Prune (`D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl`):** Scanned `250,314` pages -> **`210,222` (`83.98%`) verified music pages** kept (`0` raw files deleted, `0` Vault-60/eval overlap) + **`44,496` `pre_engraved` music pages** (`megacorp_archival_prints_music_only.jsonl`).
> - **Next-Iter RLVR Unlabeled Pack (`rlvr_megacorp_unlabeled_10k.tar`, `2.702 GiB`, STAGED on HF Private Hub):** **`10,000`** music-only pure-HW pages (`3,381` unique works, `47% 20c_21c / 33% 19c / 20% <=18c`, `88.61%` `3+` staves, `12/12` eyeball QA PASS, `0` eval overlap).
> - **Project-Wide 598-Candidate Near-GOLD Visual Eyeball + Surgical-Fix Audit:** **`+78` spotless `real_hw_gold`** (`100%` Rust compile + post-edit Verovio 1-to-1 eyeball QA, `0` eval overlap) + **`+31` spotless `pre_engraved`** (`D:\tmp\near_gold_eyeball_audit\manifest_neargold_*.jsonl`).
> - **Data & Harvest Waves:** **`Wave 12` (`7090337`)** `+26` spotless `pre_engraved` GOLD (`26/26` blind eyeball QA PASS, `88.5%` 19c–20c); **`Wave 11b` (`3a04d12`)** `71` `100%` multi-staff `real_hw_pseudo` (`9/9` eyeball QA PASS); **`Wave 13`** (`4,300` pure-HW `19c–21c`) running on Kaggle `2× T4`; **`EXP-D15` (`4,490`) & `EXP-D16` (`4,487`)** repaired (`*_photo.jpg`, re-canonicalized, `0` copyright `<dir>`); **`EXP-D17`** (`79e646e`, strict v4 runner) running on Kaggle CPU.
> - **`Open Sheet Music Archive` Public HF Datasets (`20,000` pages, Parquet + native `Image()`):** `archival-handwritten-music-10k`, `vintage-engraved-music-5k`, `synthetic-handwritten-music-5k` all live & public (`private=False`).
> - **Code, Forensics & 5-Repo Audit Complete:** **`Learn25`** 6-scout forensics (`mscz-rs@9f307b8` `U+26A0` strip, damper `<pedal>`, rebuilt `assembly-serialize.exe` + `sheet-music-converter@bdac136` `safe_sys_ceil_overrun`); **`RLVR-Next` Code Complete (`75/75` pytest PASS)** (`EXP-L6-DAPO` `0f8519f`, `EXP-L6-DensePRM` `5370d45`, `EXP-L6-MVSC` `aa5a7d1`, `Rev-SMC-2` `70c63ce`); **5-Repo 25-Agent Review & Implementation (`1,170+` tests, `0` failures)** (`sheet-music-converter@242accc`, `mscz-rs@323dbf5`, `hw-score-sim@461f8b5`, `doc-photo-degrade@435b102`, `omr-northstar@07b61f5`).

| Rank | ID / Plan Path | Status | Provider & Cost | Trigger / Dependency | Exact Mechanism & Hard Kill-Gate |
|---|---|---|---|---|---|
| **#1** | **`EXP-Z1`** ([`experiments/2026-12-05T10-00-exp-z1-purece-keep-router/OUTCOME.md`](experiments/2026-12-05T10-00-exp-z1-purece-keep-router/OUTCOME.md)) | **`PROMOTE -> iter26_s2 -PureCE (LAUNCHING Slot 2)`** | Colab A100 (`~12 CU`, `2k`) | Closed `2026-12-05` | Beat `iter25_s2 2k` on EVERY `suite31_hw` slice (`PR 0.9428/0.9350 [+0.73/+0.28 pp]`, **`HW11_valid 0.5184/0.4711 [+0.61/+4.41 pp]`**, `All42_valid 0.8317/0.8135`, **`90/90 = 100.0% DecOK`**) while keeping `InkTokenRouterV2` + `EXP-U05 KL-Lock (0.25)`. Locked into **`iter26_s2 -PureCE`** (`43,722` strict v4 rows). |
| **#2** | **`EXP-L6-Unified`** ([`experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/EXPERIMENT.md`](experiments/2026-12-05T16-45-exp-l6-rlvr-next-10k/EXPERIMENT.md)) | **`LIVE (Slot 1 A100, 8653761)`** | Colab A100 (`400`-step cap) | Launched on `iter25_s2 4k` EMA | Unified `RLVR-Next` stack: **`DAPO` (`0f8519f`) + `DensePRM` (`5370d45`) + `MVSC` (`aa5a7d1`) + `--expr-preserve-weight 0.25` (`cd62547`)** on `rlvr_megacorp_unlabeled_10k.tar` + `>=10%` NC lock (`400`-step cap, milestones `200/400`). Reusable for `iter26_s2 4k` EMA. |
| **#2d** | **`EXP-RM-01` / `EXP-RM-02`** ([`EXP-RM-01/OUTCOME.md`](experiments/2026-12-05T16-28-exp-rm01-symbolic-music-lm/OUTCOME.md) / [`EXP-RM-02/OUTCOME.md`](experiments/2026-12-05T18-38-exp-rm02-discriminative-music-rm/OUTCOME.md)) | **`DISCARD (PERMANENT RETIREMENT OF VISION-FREE SYMBOLIC RMs FOR RLVR, 0 CU)`** | Local 4080S + CPU (`0 CU`) | Closed `2026-12-05` | `EXP-RM-01` (`val_ppl=1.499`) failed Tier-1/2 (simplicity bias); warm-started discriminative `EXP-RM-02` (`val_pair_acc=96.81%`, `wrong_accidental 0.987`, `wrong_clef_omr 0.987`, `simplify_drop 0.982`, `0/576` NC FP) fixed simplicity bias (`partial_rho +0.2221 p=3.1e-6`) but STILL FAILED Tier-2 (`within_page_rho +0.1635 < 0.40`) & Tier-3 LOPO (`0.4043` vs `struct_only 0.4720` = `-6.77 pp`; `min_bar_logit +0.05 pp` flat). Permanently retired vision-free symbolic RMs for RLVR. |
| **#2e** | **`EXP-L-REST01`** ([`experiments/2026-12-05T10-40-exp-l-rest01-outer-loop-distill/`](experiments/2026-12-05T10-40-exp-l-rest01-outer-loop-distill/PLAN.md)) | `QUEUED` | Colab A100 (`~20–35 CU`) | After `EXP-L6-Unified` / `iter26_s2` peak | Outer-loop `ReST^EM` RLVR→SFT distillation folding verified high-reward rollouts back into SFT weights to break the `step-400` RLVR ceiling. |
| **#2f** | **`EXP-L6b`** ([`experiments/2026-12-05T10-45-exp-l6b-v24b-clean-controlled/`](experiments/2026-12-05T10-45-exp-l6b-v24b-clean-controlled/PLAN.md)) | `QUEUED (conditional)` | Colab A100 (`~18 CU`, `400` st) | Conditional ONLY if `v23` RLVR plateaus | Fix 4 exact `EXP-L4` verifier bugs with mandatory `0 CU` 20-page anti-hack pytest pre-gate. |
| **#3** | **`EXP-A13`** ([`experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/`](experiments/2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate/PLAN.md)) | **`DISCARD (TRUE DEAD END, b0aecbe)`** | Local 4080S (`0 CU`, 10 min) | Closed `2026-12-05` | `1.5×` horizontal acuity failed (`dS_expr_text +0.0123`, `dHWM +1.66`, `CFR_HWM +5.0 pp`). **LOCKED: standard `(16, 8)` anisotropic patch merger.** |
| **#4a** | **`EXP-U08b`** ([`experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/OUTCOME.md`](experiments/2026-12-05T10-10-exp-u08b-neural-abs-enc-dtw-phase0/OUTCOME.md)) | **`DISCARD (TRUE DEAD END, 76cb61e)`** | Local CPU (`0 CU`, 18 min) | Closed `2026-12-05` | **FAILED 0/3 kill-gates:** within-page `ρ=+0.3151 < 0.60`, global `ρ=+0.2270 < 0.45`, Top-1 rerank `0.3249` (`-4.30 pp` vs `0.3679`). Permanently closed all render-and-compare RLVR tracks. |
| **#4b** | **`EXP-INF-04`** ([`experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/`](experiments/2026-12-05T10-15-exp-inf04-selective-bon4-verifier/PLAN.md)) | `READY (FIXED b42fd10, QUEUED)` | Local 4080S (`0 CU`, 15 min) | After `EXP-RM-01` | Selective same-image BoN-4 (`T=0.7`, `bekern-full` parser + grammar/text-span constrained) + Rust compile/meter/staff rerank ONLY on hard failures. |
| **#5** | **`EXP-SSL-03`** ([`experiments/2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k/`](experiments/2026-12-05T10-50-exp-ssl03-jsft-w2s-ema-250k/PLAN.md)) | `DEFERRED` | Colab A100 (`~4 CU` canary / `<=22 CU` full) | **DEFERRED** until `Wave 11` GOLD / `iter26` plateau | `80%` labeled SFT + `20%` unlabeled HW tail with direct cosine EMA feature matching (breaks $O(d)$ rotation) + `InkTokenRouter` W2S saliency KL + `0.10` L2 anchor. |

### Finished-experiment conclusions 2026-11-30 / 2026-12-05
| experiment | verdict | note |
|---|---|---|
| exp-z1-purece-keep-router | PROMOTE (`-> iter26_s2 -PureCE`) | De-confounded Pure-CE keeping `InkTokenRouterV2` + `EXP-U05 KL-Lock (0.25)` (`step_002000_ema.pt`): beat `iter25_s2 2k` on EVERY `suite31_hw` slice (`PR 0.9428/0.9350 [+0.73/+0.28 pp]`, **`HW11_valid 0.5184/0.4711 [+0.61/+4.41 pp]`**, `All42_valid 0.8317/0.8135`, **`90/90 = 100.0% DecOK`**). |
| exp-a13-horiz-stride8-acuity-gate | DISCARD (`TRUE DEAD END`, `b0aecbe`) | `1.5×` horizontal acuity failed (`dS_expr_text +0.0123`, `dHWM +1.66`, `CFR_HWM +5.0 pp`). Locked standard `(16, 8)` patch merger. |
| exp-l5b-grpo-v23-iter25-6k | **PROMOTE (`200` ALL-TIME `24/24`-NC champ; `400` 9 records)** | `v23` Dr. GRPO on `iter25_s2 6k` (`OUTCOME.md`): **`step 200`:** **`NS v0.3 = 55.06 (+4.24 vs base)`**, **ALL-TIME `M_geom = 69.91`**, `Tier-W = 65.10`, **`24/24` NC PASS (`0.0% NMHR`)**, `CDR = 79.95`, `HWM = 41.99 (25.0% CFR, -10.0 pp)`, `HW11_valid = 0.5252/0.4658 (100%/100% DecOK)` (WebUI default stays `EXP-L3 400` at `55.77`). **`step 400`:** `NS = 53.24`, **9 NEW ALL-TIME RECORDS** (`Tier-W 66.31`, `ALS 90.20 / 0.00% CFR`, `RWP 79.82 / 12.66% CFR`, `S_note 0.8628`, `S_struct 0.9031`, `S_expr_music 0.8085`, `med_wFPP 16.0`, `mean_NTSR 0.7528`, `dropped_sys 5.5%`, `19c 85.45`, `20c_21c 65.63`, `24/24 NC PASS`), `PR 0.9342/0.9293 (100% DecOK)`, `HW11_valid 0.5034/0.4537`. |
| exp-l5-grpo-v23-iter24-6k | CLOSED (capped @ `400` -> Slot 1 pivoted to `EXP-Z1`) | `v23` Dr. GRPO on `iter24_s2 6k`: `step_000200` `NS = 51.28 (+5.93 vs EXP-L4)`, `Tier-W = 60.26 (+4.78)`, `24/24 NC PASS`, `ALS = 89.34 (0.00% CFR)`; `step_000400` `suite31_hw` `PR 0.9385/0.9363`, `HW11_valid 0.5170/0.4330`, `All42_valid 0.8281/0.8045`. |
| exp-u08b-neural-abs-enc-dtw-phase0 | DISCARD (`TRUE DEAD END`, `76cb61e`, `0 CU` CPU) | `0/3` kill-gates passed, Top-1 rerank `-4.30 pp` — permanently closed all render-and-compare RLVR. |
| iter25-s2-v4-font10x | PROMOTE (`4k` SFT peak + `6k` RLVR base -> `EXP-L5b`) | Strict `VARIANCE.md v4` + `62` music × `115` text font corpus (`25,453` rows, `+51` GOLD, `BugFix-B1..B5`) held **`24/24 NC PASS`** across `2k/4k/6k`. **`4k` SFT peak:** **`NS 54.18`**, `Tier-W 64.88`, `M_geom 68.89`, **`ALS 0.00% CFR`**, `RWP 10.13% CFR`, `HWM 41.01 (25% CFR)`, **`NUPR 8.86%`**, **ALL-TIME `HW11_valid_clean 0.5425`** (`photo 0.4570`, `HW14 0.4463/0.3790`). **`6k` post-WSD peak:** **ALL-TIME `Tier-W 65.51`**, **`CDR 79.64`**, **`RWP 79.20`**, **`S_note 0.8529`**, **`S_struct 0.9022`**, **`S_expr_music 0.8032`**, **`med_wFPP 16.50`**, **`mean_NTSR 0.7511`**, **`19c 85.30`**, **`20c_21c 64.45`**, `NS 50.82` (`HWM 39.74/35% CFR`), `HW11v 0.5219/0.4572`. **`EXP-L5b`** (`v23` RLVR on `6k`) live on Colab Slot 2. |
| exp-z0-zero-heuristic-ablation | ARM A WINS (`Arm B & C DISCARD`) | Arm A (`pro200m` + `8×16` + `InkTokenRouter` + aux heads, `NS 50.78`, `HW11v 0.5091/0.4412`, `24/24 NC`) decisively beat Arm B Pure-CE (`NS 44.68`, `-6.10`, `CFR_HWM 45%`, `HW11v 0.4560/0.3664`) & Arm C `SigLIP2-SO400M-NaFlex` `1536` (`PR 0.4085/0.4083`, `-52.4/-53.3 pp`, triage-stopped at 17/31p). Validated immediately by **`iter25_s2 2k`** all-time records: **`Tier-W 62.88`**, **`M_geom 68.72`**, **`CDR 77.93`**, **`RWP 78.70`**, **`ALS 89.94`**, **`S_struct 0.9011`**, **`19c 83.92`**, **`20c_21c 62.70`**, **`24/24 NC PASS`**. |
| exp-l4-clean-rlvr-v24 | DISCARD (pivot -> `EXP-L5`) | `step 50` on `iter24_s2 6k` regressed `NS v0.3 51.26 -> 45.35 (-5.91)`, `CFR_HWM 30%->45%`, `ALS CFR 2.33%->11.63%`, `structural_collapse 12.2%->17.3%`, `mean_NTSR 0.722->0.601`, `HW11_valid 0.5116/0.4380 -> 0.4858/0.4270` (`24/24 NC` preserved) — stripping `v23` anti-collapse/syntax guards caused structural-collapse reward hacking. Pivoted Slot 1 to `EXP-L5` (proven `v23` verifier on `iter24_s2 6k`). |
| exp-d14-hwsim-v01019-4500 | PROMOTE (`4e8cd3f`) | `4,500/4,500` pure `hw-score-sim@v0.10.19+` pages (`9/9` eyeball PASS); `EXP-D15` (`4,490`) & `EXP-D16` (`4,487`) repaired (`*_photo.jpg`, `0` copyright `<dir>`); `EXP-D17` (`79e646e`) running on Kaggle CPU. |
| exp-l3-grpo-v23-iter23-2k | PROMOTE (`400` WebUI champ) + ITERATE (`EXP-L4`) | `step 400` is All-Time NorthStar v0.3 & WebUI Champion (`NS = 55.77`, `Tier-W = 57.71`, `HWM = 42.27 / 15.0% CFR_HWM`, `PR 0.9739/0.9477`, `HW11_valid 0.5212/0.4368`); `step 600` hit `NS = 54.42`, **`ALS = 90.10` (first `>90`)**, **`PR_clean = 0.9821` record**, confirming 4-point peak at step `400` (`54.80 -> 55.77 -> 54.42 -> 53.02`); `step 800` hit ALL-TIME `Tier-W 59.35 (+1.64)`, `S_play 0.7868`, `19c 81.22`, `HW11_valid_photo 0.4723 (+3.55 pp)`, `HW14_photo 0.3903` (`NS 53.02` as `CFR_HWM` rose `15%->25%`). |
| iter24-s2-v10-clean-full | PROMOTE (SFT base -> `EXP-L4`) | `6k` EMA (`NS v0.3 = 51.26`, `M_geom 67.42`, `Tier-W 55.48`, **`24/24` v0.3 NC PASS `0.0% NMHR`**) set ALL-TIME BESTS on `CDR 77.40 (18.95% CFR)`, `RWP 76.39 (15.19% CFR)`, `ALS 89.73 (2.33% CFR)`, `20c_21c 61.47`, `S_note 0.8391`, `S_struct 0.8879`, `S_expr 0.5793 (text 0.3186)`, `mean_NTSR 0.722`, `NUPR 11.8%`, with zero `2k->6k` HW drift (`HW11_valid 0.5116/0.4380`, `HW14 0.4229/0.3628`, `HWM 38.96/30.0% CFR`) -> promoted as `EXP-L4` RLVR SFT base (WebUI default remains `EXP-L3 400` `NS 55.77`; `iter24_s2_6k` in dropdown). Paired with `VarAudit`/`VarImpl` `VARIANCE.md v4` rollout (`sheet-music-converter@1825a81`/`f78d925`, `doc-photo-degrade@99db20b`, `hw-score-sim@6b6a4cd`), **`Font10x`** (`d7b0362`, `hw-score-sim@e0d1210`, `353` OFL/permissive fonts), **`FontWave-Render-01..03`** (`899p`, `60/60` music × `102/102` text, `0` P0) + **Option A `FontWave-Overnight-7k`** (`7,000p` running), and **`V4Wave-01..04`** (`1,195` cleaned rows -> `24,472` combined **PASS** on strict `VARIANCE.md v4` with `0` P0 blockers & `3 -> 0` zero-cell blind spots). |
| exp-hw01-nokd-wsd8k | ITERATE | `2k` set `CDR 90.02`, `RWP 90.26`, `NS_nc 44.66` (`4/4` NC PASS), `HW11_valid 0.3946/0.3706`; `8k` hit all-time `HW11_valid clean 0.4285` & `All45 clean 0.7662`, but drifted on `NS 37.98` / `HWM CFR 70%` / `NMHR 50%` (`1,418` FP) -> promoted `no-KD` + `tok-dropout 0.12` & hardened `v7_hw85_full` (`NC 2.0%`, `real_hw_pseudo 6.0%`) for `iter19` |
| exp-d5-v01010-expressive-4500 | PROMOTE | `3,887 / 4,500` `hw-score-sim` `v0.10.10` expressive pages (`92.77%` expressive, `0` OOV, `0` eval overlap, `2,336.22 MB` on HF) -> merged into `iter19` manifest |
| iter17a-aniso1x2-sysy-16k | ITERATE | Peaked at `2k` (`NS 38.56`) & `4k + P0` (`NS 38.47`, `HWM 28.95`, `HW 0.3301/0.2862`, `all45 0.7572`, `100%/100%` DecOK); `8k` printed-overfit / HW-forgot (`HW 0.2904/0.2640`, `HWM 26.93`, `NS 37.81`) under `v5` mix + `3072` token cap -> stopped early at ~8.5k (saved ~7.5k steps CU) -> successor `iter18_s2` (`NS 47.32` @ 4k) & `exp-hw01-nokd-wsd8k` |
| exp-arch03-sysy-bandgate | PROMOTE | `8k` EMA on `/16` baseline set new `suite31_hw` PR clean (`0.9561`) & All-45 clean (`0.7567`, `100%` DecOK) records, HW `0.3151 / 0.2515` (`+0.65/+0.69 pp` vs `4k`), 0% inference overhead; already promoted into `iter17a_s2` & `iter18_s2` |
| exp-arch02-aniso-patchmerger1x2-8k | PROMOTE | `7.25k` EMA shattered HW ceiling (`0.3406 / 0.2798`, `100%` HW clean DecOK, `all45 0.7445 / 0.7409`, NS `RWP 87.235`); promoted into `iter17a_s2` & `iter18_s2` |
| iter16b-v091-structfix-24k | ITERATE | Full `24k` completed (`PR 0.9537 / 0.9519`, `HW 0.2918` peak at `8k`, NS `38.09 / HWM 26.95`, `wFPP 48.5`); hit `/16` HW ceiling -> successor `iter17a_s2` |
| iter16a-ordering-remix-24k | ITERATE | Stopped at 8k STOP gate (saved ~75 CU); new PR/All-45 photo records (`0.9536 / 0.7257`), `wFPP 50.5`, `HWM 22.30`; `--kd-hw-scale 0.0` won A/B (`+1.05/+1.37 pp` HW); fixed `bar-rest` 2× bug (`76f5023`) + `+4,599` v0.9/v0.9.1 HW pages -> successor `iter16b` |
| iter15-pro200m-64k | ITERATE | NS same-pack 31.35 < Iter14 35.75; HW 0.21 < 0.25; ordering + 353x HW recycling; successor Iter 16a |
| i15-05 spx13 tiling/HW-LoRA | DISCARD | -0.27 printed; wrong fallback ckpt |
| i14-08 / i14-09 | DISCARD (failed) | script/Colab errors, untested |
| i15-09 data mix | PROMOTE@800 steps, ITERATE@64k | needs rep-cap + canonical labels |
Full summary: `experiments/*/OUTCOME.md`, `D:\tmp\muse-review\experiments_conclusions.md`.

---

## Closed / Dropped / Parked Threads Register (2026-11-30)

### CLOSED / DROPPED (Do Not Reopen)
- **`D1-05b` (`beach-prayer` render overlap in `suite31/`):** **CLOSED/DROPPED** — `suite31/` is a SHA-256 frozen benchmark; keep immutable and document as known `~0.006` printed-mean ceiling artifact.
- **`D1-09` (Iter-15 cold label-smoothing retrospective A/B):** **CLOSED/DROPPED** — `fe55174` (`v1_mask_btv` active-class label smoothing) is landed and unit-tested; zero value in spending GPU hours on a retrospective cold A/B.
- **`D1-10a` (Legacy 2-stage MVD tasks `T1.6d`, `T2.4`, `T4.1`, `S11–S18`):** **CLOSED/DROPPED** — retired 2-stage `MvdNet` / `Route-A` track superseded by single-stage `UniOMR v2`.
- **`D2-09` (Retired Track-1 Rust crates `layout-staff`, `symbol-detect`, `ingest-cleanup`):** **CLOSED/DROPPED** — hit `0.10–0.21` F1 architectural ceiling; frozen/retired (keep `assembly-serialize` and `eval-harness` active).
- **`D2-10` (`data-gen/pipeline-orchestrator` placeholders & deleted `data-gen/notation-vary`):** **CLOSED/DROPPED** — `notation-vary` removed (`a646119`) and cleaned from `AGENTS.md`; `data-gen/pipeline-orchestrator` archived as placeholder scaffolding.
- **`D2-11` (`data-gen/hand-ink`):** **CLOSED/DROPPED** — legacy pixel-wobble Rust port superseded by procedural `hw-score-sim`.
- **Wave-20 scratch `small_45m` / v1 proxies (`ov-26`, `ov-23`, `ov-28`, `i13-30`, `ov-27`, `i13-29`, `ov-30`, `i13-28`, `i14-13`, `i14-10`, `i14-11`, `i15-07`) + `i14-09`, `praig`, `legato`:** **CLOSED/SUPERSEDED** in `experiments/overnight_queue/queue.json` (`ov-26` Colab session stopped, `run_queue_colab.py` killed); future ablations must warm-start from Iter 15/16.
- **`doc-photo-degrade` flatbed-scan preset (`learn16a_4k/d1_data_sim2real.md`):** **CLOSED/DROPPED (2026-12-01)** — low ROI vs `/goal`: NorthStar `ALS` is already `86.64` (`CDR → ALS` drop halved to `-1.23 Q`, `+44.5 Q` over `homr`), whereas `/goal` is bottlenecked on HW (`0.277 → 0.85`) and HWM (`25.0 → 80`).

### ACTIVE FOR `iter19` (Unlocked by User Decision 2026-12-02)
- [ ] **`D1-01` (`bekern-full` 747-vocab + Layer 3 text):** **ACTIVE FOR `iter19`/`iter20`** (promoted from `DEFERRED` per user decision 2026-12-02) — full 4-layer `bekern-full` (`vocab_size=747`: `<part_name>` + mid-bar `<transpose>` landed in `mscz-rs@c980f2a` & `bekern_full.py@c9cbe4d`, extending `iter19` `746`-vocab; `text_mode_gate`, Layer 3 UTF-8 text spans, `aniso_patch_merger=True`) warm-started via 2-stage freeze/unfreeze with `n_with_text >= 2,000` vocal/choral/lead-sheet pages; ONNX/WebUI exporter parity verified (`TestBekernFullAnisoExport`).
- [ ] **`D1-08` (`mscz-rs` `--full` corpus round-trip oracle + WASM lenient fallback):** **ACTIVE FOR `iter19`** (promoted from `DEFERRED` per user decision 2026-12-02) — run `--full` corpus round-trip oracle (`>= 0.995` F1) to generate verified `iter19` `bekern-full` training data; rebuild `web/wasm/mscz_wasm.wasm` with lenient fallback + `<schema:full>` test when promoting browser runtime.

### DEFERRED WITH EXPLICIT TRIGGER (Parked — Do Not Touch Until Trigger Fires)
- **Mixed-key transposing scores (`weber-concertino` `75.9%` key-signature bleed, `learn16a_4k_ns/s1`):** **DEFERRED (2026-12-01)** — minor printed outlier (`79.28/78.56` non-CFR; printed ex-`aloha-oe` already `0.9551`); unlock when chasing printed `0.96 → 0.99` after `HW F1 >= 0.85`.
- **`omr-northstar` Bucket D v0.3 backlog (`learn16a_4k_ns/s4,s5`):** **DEFERRED (2026-12-01)** — must NOT mutate frozen `v0.2` scorer mid-benchmark; fix when cutting `v0.3`: (1) `cer.py` ignore `print-object="no"` spacing rests + `±1/8` onset tolerance for `<offset>` dynamics (`-12.8 pp` `dyn` F1), (2) `scoring.py` `compute_negative_control_metrics` check `p.parseable` so missing NC files never report vacuous `nc_pass=True`.
- **`D1-06` / `D1-07` (WebGPU fp16 real-GPU proof & WASM release):** **DEFERRED** — `text_mode_gate` ONNX lowering + `bekern_full` + `aniso_patch_merger` WebGPU/NPU/CPU parity landed (`TestBekernFullAnisoExport`, 2026-12-02); WebGPU fp16 real-GPU proof & WASM release unlock post-goal when promoting distilled `edge85m` (`< 55 MB`) for browser/NPU release (or on explicit user browser-demo request).
- **`D2-05` (`realism_bench_t2.py` Tier-2/3 bench + frozen UniOMR encoder):** **DEFERRED** — unlock after `hw-score-sim` v0.9 scale/SNR fix brings Tier-1 `patch_binary AUC < 0.85`.
- **`D2-08` / `D2-12` / `D2-13` (`converter/pipeline-orchestrator` native ONNX wiring, `score-render` LilyPond `musicxml2ly` hook, `data-gen/dataset-pack` release template):** **DEFERRED** — unlock post-goal for desktop/CLI shipping, multi-engraver `CDR/ALS >= 90` bottleneck, or public dataset release.
