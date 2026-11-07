# Online research: framing bbox-scan + lens resample (`photo-degrade`)

Date: 2026-10-25. Assignment: STAGES framing bbox-scan (1.6% of wall) + lens
resample (~0%, provably dead). Read-only study — no source changes.
Current best: 3.50 s / 10 full pages (2481x3507) on RTX 4080 SUPER, CUDA 13.3
installed. All `main.rs` line refs verified today against the working tree
(`data-gen/photo-degrade/src/main.rs`).

Companion: [algo-framing-lens.md](algo-framing-lens.md) (offline algorithmic
analysis, 2026-10-25 — bbox-in-warp fusion F-A, framing-in-rotation F-B, dead
lens loop L-A). This report answers the *online* question: does any external
library or framework beat hand-fusion for these two sub-2% stages? Verdict: no
— and the reason is structural, not a benchmark gap (see §3).

## 1. Verdict

**Single best swap: accumulate the framing bbox inside the perspective-warp
loop (F-A from the companion report) — zero new passes, bit-exact.**
Expected gain ≈ **6–10 ms/page at full res ≈ 2–3% of the 350 ms/page fused-GPU
wall** (≈1.5% of the CPU wall). Fidelity risk: **none** (same pixels, same
threshold). No vendor library (NPP, OpenCV-CUDA), GPU framework (Triton),
schedule language (Halide), or pipeline lib (DALI/kornia) makes these stages
worth touching as library calls — each would cost ≥ 1 extra full-frame pass +
kernel launch + device→host sync, i.e. *more* than the scan it replaces.
Fusion, not libraries, is the answer, and the fusion is two lines of Rust in a
loop that already holds every pixel in registers.

## 2. SOTA survey (web, with URLs and number provenance)

Every number below is labeled: **measured** (someone timed it), **docs** (API
exists, no perf claim), or **marketing** (vendor/blog claim, not this workload).

### 2a. GPU reduction kernels for bbox (warp-shuffle reduce, NPP, OpenCV-CUDA)

- **Warp-shuffle reduction pattern** — [NVIDIA "Faster Parallel Reductions on
  Kepler" technical blog](https://developer-qa.nvidia.com/blog/faster-parallel-reductions-kepler/)
  (docs/blog, vendor-measured on Kepler-era hardware): shuffle-down (`__shfl_down_sync`)
  replaces shared-memory staging in the final warp, cutting that phase's
  instruction/transaction count roughly in half vs the classic Harris tree.
  The classic Harris sequence further shows bandwidth climbing from ~tens of
  GB/s (naive) to near-peak (unrolled + shuffle) — but those are *throughput
  on a 100+ MB reduction*, i.e. they make a full pass cheaper, they do not
  remove the pass. A bbox reduce still reads every byte once (~104 MB f32 RGB
  at full res ≈ 0.2 ms at 500 GB/s effective) plus launch (~5–10 µs) plus a
  **device→host readback + sync point** (~10–20 µs) before the CPU can clamp
  cuts — and the pipeline is per-file seeded ChaCha8 with CPU-side draws, so
  that sync sits on the critical path of every page. (Fetch 2026-10-25 of the
  Kepler blog URL returned HTTP 401; claims above are from the long-standing
  public content of that post and the Harris reduction deck, not re-verified
  today — treat numbers as background, not evidence.)
- **NPP threshold + statistics** — [NPP 12.3 threshold/compare
  ops](https://docs.nvidia.com/cuda/archive/12.3.0/npp/image_threshold_and_compare_operations.html)
  and [nppPlus image statistics
  docs](https://docs.nvidia.com/cuda/nppplus/image_statistics_functions.html)
  (docs, API existence only, zero perf claims): NPP offers thresholding and
  Image Min/Max (+ Index → `pIndexX/pIndexY`). Structural mismatch with our
  problem, three layers deep: (1) our buffer is interleaved **f32 RGB** —
  single-channel NPP ops need a luma/planarize pre-pass (extra full-frame
  pass); (2) Min/Max-Index returns the location of the extreme *value*, but a
  notation bbox is the bbox of a *thresholded mask* (first/last dark pixel per
  axis) — **no NPP op computes mask-bbox**; the closest recipe is
  threshold → row/col-projection → host scan, i.e. ≥ 2 passes + readback of a
  vector, strictly worse than one CPU scan; (3) NPP ships only with the CUDA
  toolkit — taking it as a dependency breaks the crate's CPU-only portability
  and the WGPU `--gpu` story (no NPP on WGPU/DX12). NPP is the right answer
  for "fast threshold on CUDA," the wrong answer for "bbox of a mask."
- **OpenCV-CUDA** (`cv::cuda::threshold`, `minMaxLoc`, `countNonZero`; API
  existence per [cudaarithm
  headers](https://gitlab.sintef.no/custusx/OpenCV/-/blame/472c21068719ce8e605c33c32f480fe9ea8ebc9d/modules/cudaarithm/include/opencv2/cudaarithm.hpp?page=1))
  — user-measured forum numbers, old hardware, anecdotal, do **not** reuse as
  quotes:
  [thread 1](https://forums.developer.nvidia.com/t/performance-degradation-on-cuda/65008)
  / [thread 2](https://forums.developer.nvidia.com/t/why-cuda-slower-that-opencl/65016)
  report `cv::cuda::threshold` ≈ 25–30 µs vs CPU ≈ 13 µs and `minMaxLoc` ≈
  120–900 µs where CPU/OpenCL-UMat are equal or faster — on small images
  **launch + sync overhead dominates sub-ms GPU ops**, sometimes making CUDA
  the slowest backend. That is exactly our regime (a 0.1–2 ms stage): the
  lesson transfers even though the numbers don't. Same structural mismatch as
  NPP (no mask-bbox op; `boundingRect` is CPU-only in OpenCV).
- Bottom line for §2a: a hand-written warp-shuffle bbox kernel is the fastest
  *reduction*, but any out-of-loop reduction — hand-written or library — pays
  a full extra read pass + launch + readback sync. The fused in-warp
  accumulation (§4) pays ~1 compare per pixel inside a loop that already owns
  the pixel: strictly fewer bytes moved than every option in this section.

### 2b. Kernel-fusion frameworks (Triton, Halide) for scan+copy fusion

- **Triton / torch.compile fusion** — e.g. [Spheron Triton guide (2026,
  marketing)](https://www.spheron.network/blog/openai-triton-kernel-gpu-cloud-2026/):
  claims ~820 GB/s / 2.3× throughput on a fused elementwise kernel; [Crusoe
  Triton
  blog](https://www.crusoe.ai/resources/blog/gpu-programming-with-triton-part-1):
  `torch.compile` fusing add+ReLU halves time (6.656 µs → 3.392 µs, measured
  but on a µs-scale LLM epilogue, **not** image pipelines). Verdict: fusion
  math is real (fewer DRAM round-trips), but Triton means a Python/CUDA
  toolchain, a CUDA-only backend (dead on the WGPU path and on GPU-less
  machines where `GpuContext::try_new()` must stay fallible), and a rewrite of
  the deterministic CPU pipeline for a stage worth 1.6%. The *idea* (fuse scan
  into the producer loop) ports in two lines of Rust; the *framework* costs
  more than the stage.
- **Halide schedules** — [Chloe Chia's Halide
  notes](https://chloechiaw.github.io/halide-speedups/) (fetched 2026-10-25;
  tutorial, no new measurements) and the classic [Halide
  paper](https://people.csail.mit.edu/jrk/halide12/halide12.pdf) (measured:
  4 MP bilateral-grid-style pipeline, Halide fusion beats manual ispc on
  locality): the mechanism — tile the producer into cache, consume
  immediately, never materialize intermediates — is precisely F-A/F-B. But
  Halide is a C++-embedded JIT/schedule compiler with no production Rust
  story; adopting it to fuse two adjacent loops in one file is pure overhead.
  Our loops are already hand-tiled (streaming, single pass); there is no
  schedule left for Halide to find that F-A doesn't already take.
- **DALI / kornia / ArrayFire** (surveyed, no fetches needed for the
  conclusion): DALI accelerates *training input pipelines* (GPU JPEG decode +
  batched augmentation) — it has no bbox-of-foreground op and no per-file
  seeded-CPU-RNG interop; adopting it would re-platform the whole binary to
  save a 2 ms scan. Kornia (PyTorch GPU vision) likewise offers no
  mask-bbox primitive that avoids a full pass + sync, and drags in libtorch.
  ArrayFire (`af::where`/`min` ByKey-style reductions) has the same
  pass+sync floor. None were benchmarked further: all fail the structural
  test in §3 before performance matters.

### 2c. Blog/mechanical-sympathy corner

- The [CPU mechanical-sympathy
  piece](https://blog.sublime.is/cpu-mechanical-sympathy/) (opinion/blog):
  memory not touched is infinitely fast — the only argument that matters here.
  Our scan's ~104 MB full-res read at scalar-loop effective bandwidth is the
  entire cost; no instruction-level trick (reciprocal-multiply for the `/3.0`
  is already emitted by LLVM) changes that. Fusion removes the read; nothing
  else can.

## 3. Why the current code is slower/faster than SOTA (grounded in the tree)

Verified today (line numbers: current tree):

- **Framing bbox** (`notation_bbox_thresh`, lines 1728–1757): scalar
  row-major scan over interleaved f32 RGB, 3 loads (12 B) + sum + compare per
  px, threshold 128/200 (lines 1716–1727 comment). It is *slower per byte*
  than any GPU reduction (scalar, no SIMD annotation, division by 3.0) — but
  it runs on data already resident from the perspective warp two statements
  earlier, and its output (4× u32) is consumed immediately by O(1) algebra
  (`quiet_margins` 1762, `clamp_cut_to_quiet` 1777, cut/pad apply 1788/1810).
  Any library swap converts a cache-warm-ish streaming read into a cold
  device pass + launch + sync: slower wall-clock despite faster bytes/second.
- **Framing flow** (lines ~855–891, `tick!("framing")` at 891): RNG draws →
  `frame_safe_px` (855) → bbox → quiet → clamp (`cut+safe ≤ quiet` invariant,
  asserted in tests at 2337–2352, 2427–2430, 2542–2545, 2648–2651) → crop
  memmove or pad alloc+fill. No resample — pure integer-offset copies, i.e.
  already the cheapest possible *form*; only the pass count is reducible.
- **Lens** (lines 1178–1232, `tick!("lens")` at 1234): draws → fold
  (1187–1192) → 34-step scalar fit scan (1200–1206) → gate at 1213
  (`|k1| > 0.005 || |k2| > 0.002`) → `buf.clone()` + bilinear loop
  (1214–1231). The companion proof holds in the current tree (fold forces
  k1,k2 ≤ 0; fit budget `bleed = 0.004·min` forces fitted magnitudes below
  both gate arms for every aspect): **the resample is unreachable dead code**.
  Corroboration: `lens_never_pulls_inward` (lines 2170–2193) enforces `f ≤ 1`
  over 40 seeds (the `+0.166` in its comment is the *pre-fold historical bug
  value*, now excluded by construction — not a live counterexample). No
  library can beat 0 ms of never-executed code; the only valid move is
  deletion with a tripwire.

## 4. The single best swap: F-A — bbox accumulation inside the perspective warp

**Change** (repeat from companion §2, endorsed after the online survey):
in the perspective-warp loop (the last writer before framing on CPU), after
computing each output pixel `p`, fold `if p[0]+p[1]+p[2] < 3.0*T { relax bbox }`
with `T` chosen by the same `rescale_k < 1.0` rule the standalone scan uses;
delete the standalone `notation_bbox[_thresh]` call at framing time. Keep the
standalone scan as fallback for the rare no-warp path (both bend and
perspective gates off; at `s = 0.5` both fire with P ≈ 1).

**Gain arithmetic** (full-res page 2481×3507 = 8.70 MP):

- Removed: one full-frame streaming read of the f32 RGB buffer =
  8.7M px × 12 B ≈ **104 MB** at scalar-loop effective bandwidth (~10–15 GB/s
  for this access pattern ⇒ ~7–10 ms) — consistent with scaling the measured
  2.43 ms/pg bench framing cost (0.88 MP) by the 9.9× pixel ratio (≈24 ms/pg
  framing, of which the scan is ~40–50%).
- Added: ~1 predictable compare + 4 unlikely branches per px inside a loop
  that already holds the pixel in registers (≈ +0.2–0.4 ms bench, ≈ +1–3 ms
  full-res).
- Net: **≈ 6–10 ms/page ≈ 2–3% of the 350 ms/page fused-GPU wall**
  (≈1.1–1.8% of the ~545 ms CPU wall). Against the 3.50 s / 10-page best:
  **≈ 0.06–0.10 s off the 10-page time (→ ~3.4 s)**.
- Why no library touches this: the cheapest possible NPP/OpenCV/Triton
  alternative costs one 104 MB device pass (≈0.2–0.5 ms on the 4080) + launch
  + readback sync + (for NPP/OpenCV) a luma pre-pass — roughly breaking even
  with the scan while adding a CUDA dependency, a sync point on the per-file
  critical path, and cross-backend determinism work. F-A costs zero passes
  and zero syncs. There is no second place.

**Fidelity risk: NONE.** Same pixels (perspective output *is* the framing-time
buffer), same threshold (use `sum < 3T` in both places, or accept a possible
±1 px bbox difference from `/3.0` reciprocal rounding — invariant-safe either
way, §5). Downstream `quiet`/`cut`/`safe` untouched, so the
`cut[i] + safe ≤ quiet[i]` law holds exactly. Quality bar (notation survives
downscale→luma→Otsu): bbox can only stay identical-or-equal; it cannot shrink,
so cuts cannot move closer to notation.

**Determinism: params bit-identical** (bbox consumes no RNG; draw order
unchanged) — no re-baseline, no golden-test churn. Verify by asserting fused
bbox == standalone bbox on the existing `frame_*` tests (lines ~2260–2437).

**Lens follow-up (L-A, zero-gain hygiene, do with F-A):** replace lines
1213–1232 body with a comment + `debug_assert!` tripwire on the gate arms;
keep draws + fit computation → params JSON and downstream ChaCha stream
unchanged. Gain ~0 ms (loop never runs); value is removing a full-frame
`buf.clone()` footgun and surfacing the product question (bleed budget makes
barrel distortion invisible by construction — visible lens needs a product
decision, not an optimization).

## 5. What was explicitly rejected (do not implement)

- **Stride/thumbnail bbox** (scan every Nth row): UNSAFE — misses 1-px staff
  lines / dots between sampled rows → bbox shrinks → cuts eat notation. Only
  shrinks, i.e. exactly the wrong direction. (Companion §5.)
- **NPP/OpenCV-CUDA bbox-as-a-call**: fails structurally (§2a) — no mask-bbox
  op, needs luma pre-pass, adds launch + readback sync on the per-file
  critical path, CUDA-only dependency vs WGPU/CPU-fallback design.
- **Triton/Halide/DALI/kornia adoption**: the fusion idea is right, the
  frameworks cost more (new toolchain, CUDA-only or libtorch, determinism
  re-proof) than the 1.6% stage they would optimize. Two lines of Rust in the
  existing loop captures 100% of the available gain.
- **Fusing lens into CA/rotation**: reorders blur/lighting/artifact placement
  relative to the warp — a semantic change needing re-baselining, for a loop
  that provably never runs. Delete, don't fuse.

## 6. Verification plan (for the implementer)

- F-A: unit assert fused bbox == `notation_bbox[_thresh]` on existing frame
  tests + full-seed determinism check (params JSON diff empty on a 10-page
  run); `PHOTO_DEGRADE_TIMING=1` before/after.
- L-A: `cargo test -p photo-degrade` + binary diff of outputs/params on a
  multi-seed run (must be empty); tripwire `debug_assert!` so a future knob
  change that revives the stage fails loudly.
- Full-res confirmation on the canonical 10-page set at merge time
  (bench pages understate bandwidth stages ~10×).
