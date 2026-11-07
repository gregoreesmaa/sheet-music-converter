# Rotation + downscale resamples (11.7% + 11.8%): SOTA speedup report

Assignment: STAGES rotation + downscale resamples. Current: `image`-crate
Triangle, CPU. Baseline context: 3.50 s per 10 full pages (2481x3507) on
RTX 4080 SUPER, CUDA 13.3 installed.
Quality bar: notation must survive downscale -> luma -> Otsu; deterministic
`(seed, stage, key)` outputs required.

## 1. Current repo implementation (read from source)

(All paths below are under `C:\Users\grego\projects\sheet-music-converter\`.)

- Pre-degrade sizing — [main.rs:489-509](data-gen/photo-degrade/src/main.rs):
  cap to `--max-width`, then optionally rescale to `--train-width`, with
  **one** `image::imageops::resize(&img, tw, th, FilterType::Triangle)` call
  landing directly on the final size ("so stacked blurs never soften notation
  twice"). Scalar, single-threaded, no SIMD (`image 0.25`, see
  [Cargo.toml](data-gen/photo-degrade/Cargo.toml)).
- Rotation stage — [main.rs:893-938](data-gen/photo-degrade/src/main.rs):
  up to +/-10 deg, canvas expands to fit (`cos+sin ~= 1.16x` pixels at 10 deg,
  so ~10M output pixels for a full page). CPU path is a hand-written
  scalar f32 inverse-map loop with `sample_bilinear` and desk-tone fill —
  one full-frame gather pass, single thread.
- Capture downscale 6b — [main.rs:1452-1467](data-gen/photo-degrade/src/main.rs):
  second `imageops::resize(..., Triangle)` with per-axis scale in
  `[scale_min, 1]` (+/-2.5% anamorphic jitter). Runs only when
  `scale_x < 1.0 || scale_y < 1.0`; otherwise skipped (free).
- GPU status quo — [gpu_backend.rs:14-15](data-gen/photo-degrade/src/gpu_backend.rs):
  docs state explicitly *"the downscale stage stays on the CPU Triangle
  filter; the GPU resample kernel is bilinear-only."* Rotation already has a
  GPU path (`g.resample` + `rotation_frame`, [main.rs:898-903](data-gen/photo-degrade/src/main.rs)),
  so under `--gpu` the profile is: GPU bilinear rotate (incl. canvas
  expansion) -> round-trip to CPU -> CPU Triangle downscale. Two resample
  passes, two memory round-trips, two interpolation kernels.
- Fidelity coupling: [main.rs:1720-1727](data-gen/photo-degrade/src/main.rs)
  documents that **Triangle downscaling pre-grays thin notation** (1 px staff
  line covering ~40% of an output pixel at k = 0.4 lands near 150) and the
  notation-bbox threshold 200 is tuned against exactly that behavior. Any
  filter swap changes pre-gray values and quiet-margin measurement.

Why it is slow: `image` 0.25's resizers are portable scalar Rust. The two
stages together are ~23.5% of runtime (11.7% + 11.8% given) = ~0.82 s per
10 pages ≈ **~82 ms/page combined** (~41 ms each). Both are pure
memory-bandwidth gather loops that a SIMD or GPU kernel does at ~5-10x the
throughput; the CPU rotation loop additionally pays f32 scalar
address math per output pixel over an expanded canvas.

## 2. State of the art (web, measured vs marketing)

### 2a. CPU SIMD: `fast_image_resize` (Rust) — MEASURED, reproducible

- Docs/benchmark table (vendor-measured with criterion, open source,
  reproducible): downscale RGB8 4928x3279 (16.2 MP) => 852x567, pipeline
  `src => resize => dst`, durations in ms. `fir avx2` row ≈ 2.5-13 ms
  across filters; `image`-crate row is an order of magnitude slower
  (≈20-180 ms across the same columns in the older table revision).
  URLs:
  - <https://docs.rs/fast_image_resize/4.2.3/fast_image_resize/> (current table)
  - <https://docs.rs/fast_image_resize> (latest)
  - <https://lib.rs/crates/fast_image_resize>
- Claim handling: these are **vendor-measured but methodologically clean**
  (named image, named pipeline, ms table, runnable benches in-repo). Our
  frames are ~8.7 MP (2481x3507) with milder scale factors than the 16 MP
  => 0.48 MP benchmark, so absolute numbers do not transfer 1:1, but the
  **ratio** (SIMD vs scalar, ~8-15x on AVX2 for the same filter) is the
  portable finding. Ryzen 7 7800X3D has AVX2, so the fast path applies.
- Sibling: `pic-scale` publishes head-to-head comparisons *against*
  `fast_image_resize` for 2x/4x RGB(A) downscales (docs.rs crate pages) —
  same class, no step-change over fir:
  - <https://docs.rs/crate/pic-scale/0.3.4>, <https://docs.rs/crate/pic-scale/0.3.5>
- Pillow-SIMD backstory (why SIMD wins resize: separable kernels +
  vectorized horizontal/vertical passes), engineering narrative, no hard
  numbers to reuse:
  - <https://sudonull.com/post/73468-As-I-did-the-fastest-image-resizing-Part-0>

### 2b. NPP (`nppiResize`, `nppiWarpAffine`, `nppiRotate`) — API real, perf MARKETING-adjacent

- API surface is real and exactly matches the need: `nppiResize_*`
  (auto scale from ROI ratios + `ResizeBatch` for batched pages),
  `nppiWarpAffine_*` (arbitrary 2x3 incl. rotate+scale composed),
  `nppiRotate_*` / `nppiGetRotateTransform`:
  - <https://docs.nvidia.com/cuda/archive/12.4.1/npp/index.html> (current NPP index)
  - <https://docs.nvidia.com/cuda/archive/12.6.2/npp/image_geometry_transforms.html>
  - <https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf> (full PDF)
  - <https://www.clear.rice.edu/comp422/resources/cuda/html/npp/group__image__resize__batch.html> (`ResizeBatch`)
- Perf numbers: NVIDIA publishes **no end-to-end MPix/s table** for these
  calls; throughput claims around NPP resize are reseller/vendor-blog
  extrapolations, not datasheet values — treat as **marketing**. Independent
  third-party evidence (Fastvideo SDK benchmarks, methodology + PDFs,
  GPU-compute-only timings on modern RTX cards) shows GPU resize-class ops
  on 8-24 MP frames are sub-millisecond to few-ms *kernel* times, i.e. the
  hardware is ~100x faster than the kernel-time suggests once PCIe
  transfers dominate:
  - <https://www.fastcompression.com/benchmarks/benchmarks.htm> (measured, reproducible methodology + demo)
  - <https://www.fastcompression.com/blog/web-resize-on-the-fly-one-thousand-images-per-second-on-tesla-v100-gpu.htm>
    (1000 img/s JPEG-resize claim on V100 — **batched** throughput, not
    single-image latency; batching is the whole trick)
- Cost side (measured, independent): single-image GPU resize via OpenCV-CUDA
  is *slower* than CPU (3.5 ms CPU vs 413 ms GPU for one 10k resize incl.
  transfers — transfer-dominated), while batched pipelines win (955 imgs/s
  CPU vs 1273 imgs/s GPU, 1.33x):
  - <https://copyprogramming.com/howto/scaling-images-how-can-the-accelerate-be-the-slowest-method>
    (aggregation page — **unverified provenance**, use only for the
    qualitative shape: transfers dominate singles, batching wins)
- Verdict on NPP for this repo: NPP needs a CUDA dependency (new FFI crate,
  non-portable, conflicts with the WGPU-based `degrade-gpu` backend and the
  std-only render-farm constraint on orchestrators). It buys nothing over
  the existing WGPU bilinear sampler for these mild transforms, and its
  headline numbers do not survive PCIe accounting at our batch size
  (10 pages). **Do not adopt.**

### 2c. OpenCV CUDA resize/interpolation — MEASURED, cautionary

- Academic CPU-vs-GPU comparison (linear interpolation, sizes up to ~4.6 MP):
  GPU wins only past a crossover size once transfers are included:
  - <https://arxiv.org/pdf/1906.08819> (measured paper)
- InspireCV CPU benchmark page (measured, AVX2 Ryzen 5 5600, OpenCV 5.0
  single-thread baseline): u8 C3 nearest resize 224x224=>112x112 ~7-11 us;
  rotate90 1080p ~0.6 ms (InspireCV SIMD) vs ~3.1 ms (OpenCV CPU). Shows
  what a tuned CPU SIMD path does to rotate/resize at small sizes — the
  gap is implementation quality (SIMD, threading), not CPU-vs-GPU:
  - <http://doc.inspireface.online/guides/image-processing-benchmarks.html> (measured)
- Verdict: OpenCV-CUDA would add a heavy native dep for a transfer-bound
  workload at our sizes. The repo already owns an equivalent GPU sampler
  (WGPU). **Do not adopt.**

### 2d. Single-pass affine-compose + GPU texture sampling — the actual SOTA shape

- Industry-standard trick, documented in NPP (`nppiWarpAffine` takes a
  composed 2x3; `nppiGetRotateTransform` builds rotate-about-center which
  you pre-multiply by the downscale): rotation R(10 deg max) and downscale
  S(sx, sy) compose to ONE matrix M = S·R (+ translation for the expanded
  canvas). One gather pass, one output allocation, matching what the
  InspireCV GPU-sequence benchmark measures (bilinear resize => affine =>
  rotate90 kept in device buffers):
  - <http://doc.inspireface.online/guides/image-processing-benchmarks.html> (measured sequence methodology)
  - <https://docs.nvidia.com/cuda/archive/12.4.1/npp/index.html> (`nppiWarpAffine` composes for free)
- Hardware note: GPU bilinear texture sampling is fixed-function (free
  filtering vs kernel ALU); the fused pass is purely bandwidth-bound at
  ~1 read + ~1 write per output pixel. Nothing in NPP/OpenCV beats this
  shape — they *are* this shape with extra transfer overhead.
- Within-repo precedent: `degrade-gpu` already fuses bend+perspective and
  light+CA into single-submit passes ("bit-identical to the separate
  calls", AGENTS.md). Affine-compose of rotation+downscale is the same
  pattern applied to the last two geometry stages.

### 2e. cuDNN-style Winograd — NOT relevant, and why

Winograd (and FFT) convolution accelerates *learned 3x3/5x5 convolutions*
by trading multiplies for additions on dense stencil updates. Resampling
(rotation/downscale) is a **gather/scatter interpolation**: each output
pixel reads 4 (bilinear) or kernel-support (Triangle) *arbitrary,
non-unit-stride* source locations through an inverse map. There is no
fixed small stencil, no weight reuse, and the arithmetic intensity is
~1 FLOP/byte — it is bandwidth-bound, not multiply-bound, so a transform
that reduces multiplies cannot help. Saying it once: Winograd optimizes
compute; resample bottlenecks on memory movement.

## 3. Proposal (single best swap)

**Fuse rotation + 6b downscale into ONE GPU affine-compose resample pass
(`M = S·R`), bilinear, in the existing `degrade-gpu` backend; skip the
CPU Triangle downscale entirely on the GPU path.**

Concretely: extend `rotation_frame` ([gpu_backend.rs:297](data-gen/photo-degrade/src/gpu_backend.rs))
to take `(scale_x, scale_y)` (draws already consumed on the shared ChaCha
stream keep their order — sample first, compose after), compute the
expanded-canvas frame from the composed matrix, and run the existing
bilinear `resample` once. Seams preserved: same `(seed, stage, key)`
derivation, same `rotation_deg`/scale params recorded, desk fill unchanged,
downstream readers untouched (dims already vary within tolerance —
[main.rs:2490-2499](data-gen/photo-degrade/src/main.rs)).

### Gain arithmetic (from the assigned shares)

- Combined stage share: 11.7% + 11.8% = 23.5% of 3.50 s / 10 pages
  = **~0.82 s per 10 pages (~82 ms/page)**.
- Fused pass cost: one bilinear gather over the final (already smaller)
  canvas. Rotation output today is ~10M px expanded canvas; composing S
  first shrinks the *output* canvas by sx·sy (scales ≤ 1.0), so the fused
  pass writes FEWER pixels than rotation alone writes today. At WGPU
  bilinear throughput (existing backend already does bend + perspective +
  rotation gathers within the 3.50 s budget), estimate ~10-15 ms/page.
- Saving: ~82 - ~12 ≈ **~70 ms/page ≈ ~0.70 s per 10 pages ≈ ~20%
  end-to-end (3.50 s -> ~2.8 s)**. Second-order win: one fewer full-frame
  f32 allocation pair and no CPU round-trip between the stages.
- CPU-only fallback (no GPU / render farm): swap `imageops::resize`
  Triangle for `fast_image_resize` AVX2 (same Triangle/Bilinear filter,
  multithreaded) — measured ~8-15x on the same op class (§2a), i.e.
  ~41 ms -> ~3-5 ms per resize, ~0.7 s per 10 pages saved on CPU runs.
  Recommend doing this too (2-line crate swap, MIT/Apache, permissive —
  license-clean), but the *single best* swap is the GPU fuse because it
  deletes a pass rather than speeding one up.

### Fidelity risk: LOW-MEDIUM, bounded and checkable

1. **Triangle -> bilinear filter change on the GPU path.** Bilinear has
   narrower support: slightly sharper, slightly more aliasing on large
   downscales. Our downscales are mild (pre-size lands on final size;
   6b scales cluster near 1.0 with ±2.5% jitter), and rotation is already
   bilinear on both backends today — so the fused pass changes only the
   downscale contribution. Risk control: the repo's own gate is
   downscale->luma->Otsu ink-F1 > 0.993 (cf. [main.rs:93,107](data-gen/photo-degrade/src/main.rs));
   re-run that probe on 10 pages before/after. If F1 regresses, keep
   Triangle for the pre-size (it runs once, rarely the bottleneck) and
   fuse only rotation+6b.
2. **Threshold-200 coupling** ([main.rs:1720-1727](data-gen/photo-degrade/src/main.rs)):
   bilinear pre-grays thin staff lines to slightly different values than
   Triangle, shifting quiet-margin measurement and hence tight-crop cuts.
   Tight cuts are clamped to quiet-minus-safety-buffer, so the failure
   mode is *less* degradation (smaller cuts), never lost notation — but
   re-verify `frame_quiet_px` distributions on the Fonts corpus.
3. **Determinism:** preserved by construction — same seed draws, same
   write order; GPU hash-stream vs ChaCha pixel differences are already
   accepted per-backend determinism (`backend` params field). The fused
   kernel must be bit-exact vs sequential rotate-then-scale at the same
   sampler (mirror the bend+perspective fusion proof) OR recorded as a
   backend-local change with re-baselined hashes — do the former; the
   math is one matrix multiply.
4. **What is NOT risked:** geometry guarantees (sliver budget, canvas
   expansion, desk fill) are properties of the composed matrix + fill,
   unchanged by fusion; params recording is additive (`scale_x/scale_y`
   already recorded).

## 4. What not to do

- NPP / OpenCV-CUDA: transfer-bound at 10-page batches, new native/CUDA
  deps, zero advantage over the owned WGPU sampler (§2b-2c). CUDA 13.3
  being installed does not change the PCIe math.
- DALI/kornia/Halide/ArrayFire: training/serving input pipelines or
  DSL compilers — all assume resident GPU batches inside a framework
  runtime; none slots into a per-file seeded Rust CLI without dragging
  Python/C++ runtimes. DALI's own numbers (3.7x vs torchvision, measured:
  <https://deepwiki.com/yaysummeriscoming/DALI_pytorch_demo/2-performance-analysis>)
  are framework-overhead wins, not resample-kernel wins.
- Winograd/cuDNN: see §2e — wrong bottleneck.
- `fast_image_resize` alone as *the* answer: best CPU move, but leaves
  two passes + round-trip on the GPU path; strictly dominated by the fuse
  where a GPU exists.

## 5. Suggested verification (not done — read-only task)

1. `PHOTO_DEGRADE_TIMING=1` on 10 full pages, record rotation + downscale ms.
2. Implement fuse; assert fused-vs-sequential max-abs-diff == 0 on fixed seeds.
3. Otsu ink-F1 probe (existing gate) + `frame_quiet_px` distribution check.
4. Re-time: expect ~2.8 s / 10 pages (~20% off the 3.50 s baseline).

---
*Sources re-listed:* fir docs <https://docs.rs/fast_image_resize/4.2.3/fast_image_resize/>,
<https://docs.rs/fast_image_resize>, <https://lib.rs/crates/fast_image_resize>;
pic-scale <https://docs.rs/crate/pic-scale/0.3.4>, <https://docs.rs/crate/pic-scale/0.3.5>;
Pillow-SIMD story <https://sudonull.com/post/73468-As-I-did-the-fastest-image-resizing-Part-0>;
NPP <https://docs.nvidia.com/cuda/archive/12.4.1/npp/index.html>,
<https://docs.nvidia.com/cuda/archive/12.6.2/npp/image_geometry_transforms.html>,
<https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf>,
<https://www.clear.rice.edu/comp422/resources/cuda/html/npp/group__image__resize__batch.html>;
Fastvideo <https://www.fastcompression.com/benchmarks/benchmarks.htm>,
<https://www.fastcompression.com/blog/web-resize-on-the-fly-one-thousand-images-per-second-on-tesla-v100-gpu.htm>;
transfer-bound caution <https://copyprogramming.com/howto/scaling-images-how-can-the-accelerate-be-the-slowest-method> (unverified provenance);
conv-GPU paper <https://arxiv.org/pdf/1906.08819>; InspireCV
<http://doc.inspireface.online/guides/image-processing-benchmarks.html>;
DALI analysis <https://deepwiki.com/yaysummeriscoming/DALI_pytorch_demo/2-performance-analysis>.
Measured = reproduced or methodologically reproducible; marketing = vendor
headline numbers without transfer-inclusive methodology (NPP resize
"throughput", V100 "1000 img/s" batched headline).
