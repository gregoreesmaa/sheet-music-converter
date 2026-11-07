# STAGES lighting fields + capture: fastest path at phone-photo quality

Assignment: `lighting fields + capture (motion blur gather, exposure/banding/noise
sweeps, ~9.4%)`. Current: CPU loops, banked lighting field. Current best:
3.50 s / 10 full pages (2481x3507) on RTX 4080 SUPER, CUDA 13.3 installed.
Quality bar: notation must survive downscale -> luma -> Otsu. Deterministic
`(seed, stage, key)` outputs required.

Date: 2026-10-25. Author: speed-research child agent (web-first, grounded in repo).

## 1. What the repo does today (read from source)

### 1.1 Stage 5 lighting — `data-gen/photo-degrade/src/main.rs:1277-1336`

Per-pixel loop over the full-res `f32` RGB buffer (`w*h*3`, row-major):

- glare: one `sqrt` per pixel (distance to glare center), quadratic falloff
  `add = glare_alpha * 255 * g^2`
- shadow: linear gradient projection (cheap: mul/add only)
- vignette: second `sqrt` per pixel (distance to frame center), `m = shadow*vig`
- apply: `buf = buf*m + add` per channel

Banked path (`--fast-banks`, CPU only, `src/banks.rs:156-205`):
`precompute_lighting()` builds per-pixel `(mult, add)` tables with the
formula-identical math, then `apply_lighting_field()` streams
`px[c] = px[c]*m + a`. Bit-exact vs the inline loop by construction; converts
2 `sqrt`/pixel into 2 table loads/pixel (8.7M px -> 2 x 8.7M x 4 B = ~70 MB
of field traffic). Mechanical-sympathy note: the precompute pass itself still
pays the 2 sqrt/px once, and the apply pass adds a full extra buffer sweep
plus 70 MB of field reads — it removes ALU, not traffic.

### 1.2 Stage 5b chromatic aberration — `main.rs:1338-1358`

Separate full sweep, only if `ca_px > 0.05`: per pixel, two bilinear samples
(R pulled inward, B pushed outward) + clone of the whole buffer. ~2x gather
traffic + 1 full clone (104 MB at full res).

### 1.3 Stage 5c capture — `src/degrade_capture.rs:67-145`

Order inside `apply()`: exposure sweep -> banding sweep -> motion blur gather
-> fingerprint/tape/residue/hole/sticky (small, margin-local, negligible).

- exposure (`degrade_capture.rs:116-118`): 1 full RW sweep,
  `v = (v-128)*compress + 128 + lift`. Pure pointwise.
- banding (`119-126`): 1 full RW sweep; one `sin()` per ROW (cheap), add per
  channel. Pure pointwise given the row offset.
- motion blur (`128-145`): `buf.to_vec()` clone (104 MB copy at 2481x3507),
  then directional box gather along the seeded angle: `(2r+1)` taps per pixel
  with per-tap `round()`, `clamp`, 3-channel gather, accumulate, divide.
  `motion_radius = 1 + rng*2*s*px`, i.e. r in 1..=3 at full strength
  (3-7 taps). This is a GATHER kernel: traffic ~ `(2r+1) x 104 MB` reads +
  104 MB write + 104 MB clone = 0.5-0.95 GB per page.

### 1.4 GPU path today — `src/gpu_backend.rs`, `data-gen/degrade-gpu/src/chain.rs`

The `--gpu` path already fuses lighting + chromatic (`light_ca`: one
round-trip instead of two) and runs blur/lighting/CA/noise resident in
`chain_full` (one submit, `chain.rs:685-830`). So the GPU backend has proven
the pattern: fusion is bit-identical to separate calls there. The capture
stage (exposure/banding/motion) is NOT in the GPU chain — it always runs on
CPU after chain2. That is the gap this report targets.

### 1.5 Traffic accounting (full page 2481x3507 = 8.70M px; f32 RGB = 104.4 MB)

| sweep (CPU path) | traffic |
|---|---|
| lighting apply (+70 MB field if banked) | ~209 MB RW |
| CA (clone + 2 bilinear gathers + write) | ~420 MB |
| exposure | ~209 MB RW |
| banding | ~209 MB RW |
| motion clone | ~209 MB R+W |
| motion gather (3-7 taps) + write | ~420-835 MB |
| TOTAL lighting->motion | ~1.7-2.1 GB/page |

At the measured 9.4% of 3.50 s / 10 pages = ~33 ms/page, and Ryzen 7800X3D
effective streaming ~40-60 GB/s on these patterns, the stage is
bandwidth-bound with ALU (sqrt/sin/round) as second-order cost. Everything
below follows from that: the win is in deleting sweeps, not in cheaper math.

## 2. State of the art (web, measured vs marketing labeled)

### 2.1 Pointwise fusion (the exposure/banding/lightingobservation) — MEASURED

- torch inductor pointwise fusion collapses `mul+add+sigmoid` (3 kernels,
  8 memory ops) into 1 kernel; intermediates stay in registers.
  Source: [Why Is PyTorch Compile So Fast: Kernel Fusion](https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/)
  (vendor blog; the mechanism description is accurate, the "up to 10x"
  headline is MARKETING — depends on chain length).
- Measured anchor: PyTorch 2.1 inductor path gives 3.25x geometric-mean
  speedup on CNN fp32 workloads (vendor benchmark, MEASURED but on their
  harness): [PyTorch 2.1 performance features](https://docs.pytorch.org/blog/new-features-for-ai/).
- Textbook rule for memory-bound chains: fusing N pointwise sweeps into 1
  gives ~Nx (one worked derivation: 4-op chain, 48 MB vs 144 MB moved,
  3x wall-clock): [Compilation and Kernel Optimization](https://scalablebook.icsgen-ai.org/part-5-distributed-inference/module-22-per-node-inference-efficiency/section-22.8.html)
  (teaching material; arithmetic is sound for bandwidth-bound cases).
- The Fused Kernel Library paper (PEER-REVIEWED arXiv, MEASURED):
  fused vertical/horizontal fusion beats the OpenCV-CUDA baseline by up to
  185x on long Mul+Add chains (N up to ~20k ops) and ~2x on short chains;
  NPP's batched resize (one kernel for a batch) is cited as the positive
  vendor example: [arXiv 2508.07071](https://arxiv.org/html/2508.07071v1)
  ([PDF](https://arxiv.org/pdf/2508.07071)). Honest reading: the 185x needs
  an absurdly long chain; for OUR chain (lighting mult+add, exposure
  lift+compress, banding add, noise add = ~4 pointwise ops over the same
  buffer) the paper's short-chain regime (~2-4x on those sweeps) is the
  applicable number.

### 2.2 Motion blur: separable / O(1) / IIR — TECHNIQUE + MEASURED instances

- Arbitrary-angle small-radius box blur (our case: r <= 3, 3-7 taps) does NOT
  need a 2D kernel. Options ranked:
  1. Keep the gather, fuse neighbors (Section 3). Taps are few; gather IS the
     floor for exact box semantics.
  2. Sliding-window moving average: O(1)/pixel regardless of radius by
     running-sum along the blur direction, parallelized across perpendicular
     lines: [Intel investigation of fast GPU blur algorithms](https://software.intel.com/content/www/us/en/develop/blogs/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html)
     (MEASURED technique piece; also summarized with pseudocode:
     [CodeProject](https://www.codeproject.com/Articles/867738/An-investigation-of-fast-real-time-GPU-based-image)).
     Only pays off for r >> 3; at r <= 3 the running-sum bookkeeping roughly
     ties the 7-tap gather. REJECT for this radius regime.
  3. IIR Deriche / Van Vliet (Blender realtime compositor uses 4th-order IIR
     for large radius, direct separable convolution for small radius):
     [Blender PR #120431](https://projects.blender.org/blender/blender/pulls/120431)
     (production code, MEASURED choice). IIR changes filter semantics
     (exponential, not box) — breaks bit-parity with the recorded
     `motion_radius` knob. REJECT on fidelity/contract grounds.
  4. `nppiFilterRow` / `nppiFilterColumn` (NPP 1D row/col convolution):
     [nppPlus image filtering docs](https://docs.nvidia.com/cuda/archive/12.3.2/nppplus/image_filtering_functions.html)
     ([PDF reference](https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf)).
     Axis-aligned ONLY — an arbitrary-angle blur needs a shear decomposition
     (3-pass: x-shear / y / x-shear), which is approximate for a box and
     costs 3 sweeps anyway. REJECT for motion blur (see also 2.4).
- kornia has GPU motion-blur operators (`kornia/filters/motion.py`, see
  [image filtering overview](https://deepwiki.com/kornia/kornia/2.3-image-filtering),
  [kornia paper](https://arxiv.org/pdf/1910.02190)): PyTorch-bound, no
  deterministic-seed contract, Python required (not installed on dev machine
  per AGENTS.md). REJECT as a dependency; its implementation (line-kernel
  gather) corroborates that small-radius motion blur = gather, no SOTA
  shortcut exists.

### 2.3 Batch/stream-ordering many small images — MEASURED, not our bottleneck

- DALI GPU pipelines: 3.7x vs torchvision throughput (third-party MEASURED:
  [DALI performance analysis](https://deepwiki.com/yaysummeriscoming/DALI_pytorch_demo/2-performance-analysis));
  vendor marketing claims 2-5x ETL uplift
  ([runpod survey](https://www.runpod.io/articles/guides/turbocharge-your-data-pipeline-accelerating-ai-etl-and-data-augmentation),
  MARKETING). Mechanism (fused kernels + overlapped H2D/compute, zero CPU
  sync) is real: [Diving into DALI](https://medium.com/data-science/diving-into-dali-1c30c28731c0).
- NPP `nppiAdd`/`nppiMul` exist ([nppPlus arithmetic docs](https://docs.nvidia.com/cuda/archive/12.3.2/nppplus/image_arithmetic_and_logical_operations.html),
  [NPP arithmetic PDF](https://docs.nvidia.com/cuda/archive/8.0/pdf/NPP_Library_Image_Arithmetic_And_Logic.pdf))
  but are one-kernel-per-op: chaining them reintroduces exactly the
  multi-sweep traffic fusion removes. The fused-kernel paper (2.1) shows
  fused custom kernels beating NPP/OpenCV-CUDA chains by 2x even for short
  chains.
- Relevance to us: our pages are FEW and HUGE (10 x 8.7M px), not many-small.
  Launch overhead (~5-10 us) is noise vs 33 ms/page. Batch/stream tricks buy
  nothing here; the already-landed resident `chain_full` single-submit
  covers the overhead axis. No action.

### 2.4 Mechanical sympathy (why the CPU path looks the way it does)

- The banked path (`BANK_TILE = 256`, 256 KiB, L2-resident tiling) is textbook
  cache blocking: [Data-Oriented Design / CPU cache](https://www.srdata.dev/en/escritos/diseno-orientado-a-datos-cache-cpu-vs-poo-2024.html),
  [CPU Mechanical Sympathy](https://blog.sublime.is/cpu-mechanical-sympathy/).
  It is the right CPU optimization for RNG-heavy stages (grain/noise) but for
  lighting it only removed ALU while ADDING field traffic — a fused streaming
  pass (recompute mult/add per pixel, no tables) moves LESS data on CPUs with
  fast sqrt (Zen 4 `vsqrtps` ~ 4-6 cycles throughput): recompute = 209 MB RW
  vs banked = 209 MB RW + 70 MB field reads + precompute pass. On GPU the
  field tables are pure loss (bandwidth is the currency, ALU is free).

## 3. Proposal (single best swap)

**Fuse lighting-mult/add + CA + exposure + banding + motion-blur gather into
ONE kernel, with exposure/banding/lighting as per-tap prologue math
(torch-inductor-style pointwise epilogue/prologue fusion around the single
surviving gather).**

Concretely:

- GPU (`--gpu`, primary): extend the resident chain with a `capture` kernel
  that, per output pixel, loops over the `(2r+1)` taps along `(dx,dy)` and
  for each tap evaluates analytically: lighting `m,a` (no field buffers —
  delete the `LightingField` upload path on GPU), CA bilinear pair
  (already fused as `light_ca`; fold it inside the tap loop), exposure
  lift/compress, banding row offset — then accumulates and divides. One
  dispatch replaces: lighting sweep, CA sweep, exposure sweep, banding
  sweep, motion clone, motion gather = 6 passes -> 1 kernel with
  `(2r+1) x 2` bilinear taps of compute-per-tap.
- CPU: same fusion as a single streaming pass (recompute lighting/CA math
  per tap; keep the `(seed,stage,key)` knob sampling order IDENTICAL — sample
  all knobs from the shared ChaCha stream first, then run the fused loop, so
  stream positions never shift).

Why this shape and not the alternatives:

- Exposure + banding are pure pointwise ops chained onto the motion gather's
  input AND the gather's output is pointwise-final: fusion deletes 2 full
  sweeps + the 104 MB clone with ZERO semantic change except float
  reassociation order (see risk).
- Lighting mult/add is also pointwise: folding it in as per-tap prologue
  deletes the lighting sweep AND the 70 MB field buffers (GPU) / precompute
  pass (CPU). The recompute cost is ~2 sqrt + ~10 flops per tap — ALU is
  free on both Zen 4 and RTX 4080 SUPER; bandwidth is not.
- Motion gather itself is already optimal for r <= 3 (Section 2.2): no
  separable/IIR/SAT scheme beats a 7-tap gather once the surrounding sweeps
  are gone. Do not touch its semantics.
- NPP/DALI/kornia/Halide/ArrayFire all REJECTED as dependencies: NPP has no
  arbitrary-angle primitive and one-kernel-per-op chaining; DALI/batch tricks
  target many-small-images throughput; kornia needs Python+torch; Halide
  (whose scheduling/fusion model — [Halide paper](https://people.csail.mit.edu/jrk/halide12/halide12.pdf) —
  matches hand-tuned CUDA within ~2x) would be a whole-compiler dependency
  for one kernel. A ~150-line WGSL kernel in the existing `degrade-gpu`
  chain is strictly smaller and keeps the WGPU/no-CUDA portability story
  (CUDA 13.3 present, but nothing in the pipeline requires it today).

### Expected gain arithmetic (per 10 full pages)

Stage today: 9.4% of 3.50 s = ~329 ms / 10 pages (~33 ms/page), moving
~1.7-2.1 GB/page (Section 1.5).

- CPU path: fused pass moves `(2r+1) x 104 MB` tap reads (avg r~2 -> ~520 MB)
  + 104 MB write = ~0.6 GB/page vs ~1.9 GB/page today -> ~65% of stage traffic
  gone. Expected stage: 33 ms -> ~12-15 ms/page; end-to-end
  3.50 s -> ~3.28-3.32 s (**~0.2 s, ~6% end-to-end**).
- GPU path: 6 dispatches + clone + field/buffer traffic -> 1 dispatch;
  at 736 GB/s the fused kernel is ~1-2 ms/page; stage drops to ~2-3% of
  runtime. Combined with the already-fused chain, lighting->capture becomes
  noise. Expected end-to-end --gpu: 3.50 s -> ~3.2 s (stage nearly erased;
  remainder is fingerprint/tape margin-local work, already tiny).
- Cross-check vs literature: 4 chained pointwise sweeps -> 1 is the textbook
  ~3x on those sweeps (Section 2.1); we claim less (~2.2x) because the motion
  gather's tap reads are irreducible. Claim is conservative relative to the
  fused-kernel paper's short-chain 2-4x.

### Fidelity risk: LOW, with one verification obligation

- Float reassociation: per-tap prologue evaluates `(((tap*m+a)-128)*c+128+l)+off`
  vs today's staged rounding (lighting rounds, THEN exposure rounds, ...).
  Differences are <= 2-3 LSB on f32 (values in 0..=255, epsilon ~0.00006 at
  magnitude 128 — actually sub-LSB; the real delta comes from operation
  ORDER, bounded by ~1-2 LSB worst case). Otsu on downscaled luma is
  threshold-robust to single-LSB jitter: banding itself injects +/-1.5-4.0
  gray levels of structured noise by design. No notation loss mechanism.
- Determinism: knobs still drawn from the shared ChaCha stream in the same
  order (sample-first-then-run); GPU hash streams keep their distinct stream
  ids; `backend` params field records producer as today. Cross-backend
  bit-equality is ALREADY waived by design (gpu_backend.rs docs) — the fused
  kernel only needs per-backend determinism, which single-dispatch execution
  strengthens (fewer round-trips = fewer sync points).
- OBLIGATION before landing: run the existing Otsu-margin gate
  (downscale->luma->Otsu over the 10 `degraded10` JPEGs /
  `from-degraded10.toml` converter config) on fused vs unfused outputs and
  confirm zero staff-line pixel flips beyond the banding floor; assert
  per-backend `same_seed_same_bytes` (the `degrade_capture` test pattern)
  for the fused kernel.

## 4. URL ledger (all sources consulted)

1. https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/ — inductor pointwise/vertical fusion mechanism (vendor blog; "10x" = marketing)
2. https://docs.pytorch.org/blog/new-features-for-ai/ — 3.25x inductor geomean, CNN fp32 (vendor measured)
3. https://scalablebook.icsgen-ai.org/part-5-distributed-inference/module-22-per-node-inference-efficiency/section-22.8.html — 4-op fusion 3x memory-bound arithmetic (teaching)
4. https://arxiv.org/html/2508.07071v1 and https://arxiv.org/pdf/2508.07071 — fused-kernel library vs OpenCV-CUDA/NPP, up to 185x long-chain / ~2x short-chain (peer-reviewed, measured)
5. https://software.intel.com/content/www/us/en/develop/blogs/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html and https://www.codeproject.com/Articles/867738/An-investigation-of-fast-real-time-GPU-based-image — separable/moving-average O(1) blur (measured technique)
6. http://lisyarus.github.io/blog/posts/compute-blur.html — separable blur direction-uniform pattern (teaching)
7. https://projects.blender.org/blender/blender/pulls/120431 — IIR Deriche/Van Vliet for large radius, separable direct for small (production)
8. https://docs.nvidia.com/cuda/archive/12.3.2/nppplus/image_filtering_functions.html and https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf — nppiFilterRow/Column exist, axis-aligned only
9. https://docs.nvidia.com/cuda/archive/12.3.2/nppplus/image_arithmetic_and_logical_operations.html and https://docs.nvidia.com/cuda/archive/8.0/pdf/NPP_Library_Image_Arithmetic_And_Logic.pdf — nppiAdd/nppiMul one-kernel-per-op
10. https://deepwiki.com/kornia/kornia/2.3-image-filtering and https://arxiv.org/pdf/1910.02190 — kornia motion operators (torch-bound, no seed contract)
11. https://medium.com/data-science/diving-into-dali-1c30c28731c0 and https://deepwiki.com/yaysummeriscoming/DALI_pytorch_demo/2-performance-analysis (3.7x measured) and https://www.runpod.io/articles/guides/turbocharge-your-data-pipeline-accelerating-ai-etl-and-data-augmentation (2-5x marketing) — DALI batch throughput
12. https://people.csail.mit.edu/jrk/halide12/halide12.pdf — Halide fusion/scheduling model
13. https://arrayfire.com/blog/computer-vision-arrayfire-part-1/ — ArrayFire 2-4x vs OpenCV-CUDA on detectors (vendor measured; not directly applicable)
14. https://www.srdata.dev/en/escritos/diseno-orientado-a-datos-cache-cpu-vs-poo-2024.html and https://blog.sublime.is/cpu-mechanical-sympathy/ — cache blocking / mechanical sympathy (background)
15. https://cur.at/19CDRMJ?m=web — separable Gaussian halves ops 81->18 for 9px (teaching, corroborates separable math)

## 5. Bottom line

Single best swap: one fused kernel (lighting mult/add + CA + exposure +
banding as per-tap prologue around the existing motion-blur gather),
implemented as a new stage in the resident `degrade-gpu` chain (GPU) with a
matching single-pass CPU loop. Deletes 5 sweeps + 1 full-buffer clone +
70 MB of lighting-field traffic per page. Expected: stage 9.4% -> ~3-4%,
end-to-end 3.50 s -> ~3.28-3.32 s per 10 pages (~6%). Fidelity risk LOW
(sub-LSB reassociation, Otsu-robust); verify with Otsu-margin gate +
same-seed determinism test before landing. Explicitly NOT recommended: NPP
row/col shear decomposition, IIR blur, DALI/kornia/Halide dependencies,
many-small-image batch tricks.
