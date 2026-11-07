# Subtasks 7 + 8: conditional CPU fast path + neural-degradation spike

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Scope: `todo.md` §7 (u8-native CPU fast path, conditional) and §8
(distilled neural degradation, research spike only). No pixel code touched;
no new modules added. Deliverable is this report.

## Verdicts (up front)

- **Subtask 7 — SKIP.** The GPU path is available, wired, tested, and faster
  on this machine. Per `todo.md:124` ("Explicitly skip while the GPU path is
  primary") no `cpu_fast` module was created. Revival trigger documented below.
- **Subtask 8 — KILL (defer).** Analytic spike, no training run: a distilled
  emulator cannot beat the procedural path on the fidelity gate where it
  matters, cannot remove the codec time floor, and breaks three standing
  contracts (determinism, offline farm builds, permissive/light deps).
  Revisit only after subtasks 2/4/5, with the revival criteria below.

## 7. Why the CPU fast path is skipped (with inspected evidence)

The condition for doing subtask 7 is "GPU path unavailable". It is available:

- `data-gen/degrade-gpu/` exists with 7 WGPU kernels + light+CA and
  bend+perspective fusions; `cargo test -p degrade-gpu` passes on this box
  (bend/blur/chromatic/lighting/grain parity tests ok — see
  `tmp-train/gputest.log`).
- The `--gpu` path is wired, not a stub:
  `data-gen/photo-degrade/src/gpu_backend.rs` (`Gpu::chain` → single-submit
  `chain_full`, one shared `GpuContext` for all worker threads),
  `src/main.rs:91` (`gpu: bool` flag), `:231` (`Gpu::new`, fallible, no
  panic on GPU-less machines), `:437` (per-file `gpu: Option<&Gpu>`).
- Measured walls (canonical 10 full-size pages): fused GPU 4.3–5.0 s vs CPU
  5.4–5.5 s. GPU is the primary fast path and still has headroom (subtask 4:
  resident single-submit chain integration, not yet wired).
- The CPU optimization is real but parked: the working buffer is
  `Vec<f32>` (`main.rs:493-494`, 0..=255 floats, RGB interleaved, ~104 MB
  per full-res page) with per-warp `buf.clone()` (`:604`, `:699`). A u8
  port + zero-copy chaining + SIMD top loops would cut memory traffic ~4x
  on the dense stages — but those same dense stages already run on the GPU,
  so the CPU work would optimize a fallback path, not the primary.

**Revival trigger:** if farm workers ship without usable GPUs (or the
uniform-backend-per-version rule forces a CPU-only dataset version at a
wall that threatens the pages/day target), revive as: u8 buffer, in-place
stage chaining (remove the per-warp clones), SIMD the grain/noise/blur top
loops, parity test vs f32 path (u8 diff ≤ 1 convention per `sepblur.rs`),
deterministic per `(seed, stage, key)`. Until then: skipped, not started.

## 8. Neural-degradation spike (analytic — no training run, by design)

`todo.md:131` says "Do not put on the critical path", and Python is not
installed on this machine (per AGENTS.md), so training was never an option
here. The spike is answered analytically from inspected bench evidence.

### 8.1 What the emulator would have to reproduce (fidelity numbers)

Inspected source: `tmp-train/bench-harness/runs/big10-reduced.md`
(subtask-1 ablation; isolated Otsu probes + in-situ same-stream parity):

| effect | ink-F1 vs clean/binary | status |
|---|---|---|
| grain σ2/+speckle | 0.9979–0.9997 | erased → already skipped (`--reduced`) |
| sensor noise σ6/σ10 | 0.9930–0.9981 | erased → already skipped |
| chromatic ~0.4–1px | 0.9814–0.9900 | erased → already skipped |
| gentle lighting | 0.9951–0.9996 | erased → kept (cheap) |
| paper mottle ±8 | 0.9935–0.9982 | erased → coarsened |
| JPEG q65 | 0.9925–0.9971 | erased-ish → kept (cheap, phone look) |
| uniform fade 40% | 0.9958–0.9986 | erased → coarsened |
| blur σ0.7 (pipeline avg) | **0.9507** | SURVIVES → must emulate |
| 6px shift (geometric control) | **0.76–0.79** | survives → must emulate |
| in-situ skip-chromatic / coarsen-aging / coarsen-ink / full-custom | 0.9970 / 0.9951 / 0.9778 / 0.9746, recall ~1.0 | parity bar |

Reading: everything a tiny emulator learns easily (stochastic texture:
grain, noise, toner, gentle light) carries ~zero downstream signal — the
converter binarizes it away — and `--reduced` already banked that saving
(1.67x, parity proven, recall ≈ 1.0, nothing deleted). What the emulator
must reproduce to pass the gate is exactly the hard part: per-pixel
geometric displacement fields (bend/perspective/rotation), stroke-merging
defocus blur (F1 0.95), and sparse structured damage (dropout, gaps, tears,
folds, tape, wear). The fidelity bar is binarized ink-F1 ≥ ~0.97 with
recall ~1.0 against the procedural output — tightest precisely where a
small feed-forward net is weakest (high-frequency spatial deformation +
rare discrete events).

### 8.2 Diversity-collapse analysis (the kill argument)

A params record (e.g. `runs/big10-full/ds0001-1_degraded_params.json`,
inspected) carries dozens of continuous per-file knobs — grain sigma,
speckle prob, curl side/px/shade, bend spine/ripple (5 knobs), perspective
corners (8 values), plus ink/wear/capture/lighting draws. That entropy is
the training diversity: with fan-out (subtask 1 result: D=10 variants per
render) the pipeline mints exact, seed-addressable diversity on demand.

An emulator trained with a reconstruction loss on I/O pairs learns the
conditional mean: stochastic texture washes out (harmless — it's erased
downstream anyway) and, fatally, **rare damage mode-collapses** — tears,
coffee, folds, and heavy ink loss are sparse by design (a few % of pages),
so a small net under-generates exactly the tail the detector must learn.
Carrying the entropy requires an explicit noise input (conditional GAN /
diffusion), i.e. the highest-risk, least-deterministic architecture, whose
training instability and seed-handling fight the `(seed, stage, key)`
determinism contract (bit-identical reruns, order-independent sharding —
proven 100/100 identical in the farm pilot). Verdict on diversity: the
procedural pipeline's diversity is exact and addressable; the emulator's
is approximate and collapses where it counts.

### 8.3 Cost arithmetic (the headroom argument)

- Procedural GPU path today: ~0.43–0.50 s/page full-res, with subtasks 2
  (train-res, ~4–6x) and 4 (resident chain, ~2x) still ahead of it.
- Hard floor no emulator removes: PNG decode + JPEG encode ≈ 100–200 ms
  serial CPU per page (`todo.md` problem statement). Even free inference
  caps emulator upside at ~2–3x — the same ceiling as the parked CPU path.
- A tiny convnet forward at 2481x3508 (8.7 Mpx) is memory-bound: tens of
  f32 feature maps × 26 MB each per layer means GBs of traffic per page —
  comparable to the procedural chain it replaces, before adding
  pre/post-processing and Rust-runtime overhead.

### 8.4 Integration costs (three broken contracts)

- **No Rust NN runtime in tree.** `converter/symbol-detect/Cargo.toml` has
  the `ort` dependency commented out ("Left unwired so the default build
  stays lightweight and offline-friendly"); `photo-degrade/Cargo.toml`
  deps are `image, rand, rand_chacha, clap, serde, serde_json,
  degrade-gpu, pollster`. Adding onnxruntime ships a ~100 MB native lib.
- **Offline farm builds.** Render-farm workers build std-only
  orchestrators offline; an emulator that needs a downloaded runtime or
  weights breaks warehousing/farm!! scale-out (subtask 6, the only unbounded
  lever — must not be jeopardized for a bounded one).
- **Determinism + backend-uniformity.** GPU hash streams already differ
  from CPU by design (recorded in params `backend`); a third NN backend
  triples the parity matrix. NN nondeterminism (threading, fp16 kernels)
  fights bit-identical `(seed, stage, key)` outputs.
- **The gate is currently unmeasurable as specified.** No trainable
  detector exists in-repo (prior subtask-1 gap, confirmed: `symbol-detect`
  is a classical stub + unwired ONNX hook), so "downstream F1 parity" can
  only mean the Otsu-agreement proxy — which the procedural pipeline
  satisfies by construction (recall ~1.0). An emulator would be gated on a
  proxy it is structurally disadvantaged at, to replace a pipeline that
  passes it exactly.

### 8.5 Verdict: KILL (defer, with revival criteria)

Pursue would require all of: (a) subtasks 2/4/5 done and procedural wall
at train-res still dominant; (b) a trainable detector in-repo so F1 parity
is a real detector-F1, not the Otsu proxy; (c) an accepted lightweight
Rust NN runtime with offline builds + a seeded sampling story preserving
bit-identity; (d) a diversity metric (rare-damage recall, not mean F1)
the emulator must pass. None hold today. The emulator's easy wins are
already banked by `--reduced`; its hard targets are the worst case for
tiny nets; its ceiling is the codec floor. Kill the spike, keep the
procedural path.

## Suites / verification

No source files changed (report file only), so no suite rerun was required.
Standing suite state (unchanged): photo-degrade 33 passed; degrade-gpu 28
passed + 3 ignored. All numbers cited above are inspected from
`tmp-train/bench-harness/runs/big10-reduced.md`, `tmp-train/gputest.log`,
the listed source lines, and prior workflow results 1–3 (used as
bench-data pointers, re-grounded by the file reads above).
