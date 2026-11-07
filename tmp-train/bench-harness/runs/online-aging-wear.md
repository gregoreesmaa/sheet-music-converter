# Online research: fastest paper-aging + wear at phone-photo quality

Date: 2026-10-25. Assignment: stages paper-aging (`degrade_paper.rs`) + wear
(`degrade_wear.rs`), currently 9.5% + 6.4% ≈ 16% of the 3.50 s / 10-page best
(`runs/big10-nvjpeg.md`: `--gpu` + nvJPEG, run 2, 3501.7 ms on 2481×3507 px
≈ 8.7 MP/page, RTX 4080 SUPER, CUDA 13.3). Current code: per-pixel sin/exp on
CPU; coarse-grid GPU proposals pending. Quality bar: notation must survive
downscale→luma→Otsu; deterministic `(seed, stage, key)` outputs required.

## 1. State of the art (web, with URLs; measured vs marketing flagged)

### A. Texture-space procedural paper: coarse noise + hardware bilinear/mipmap

The fastest way to make smooth low-frequency paper fields (mottle, blotch,
cockling, edge bands) is to **evaluate noise at low resolution and let the
texture sampler do the upsampling for free**. Two primary sources:

- Fabian Giesen's "Fast blurs" series
  ([fast-blurs-1](https://fgiesen.wordpress.com/2012/07/30/fast-blurs-1/)):
  a 2D box filter factors into two separable 1D passes (O(n) → O(1) per pixel
  with the moving-averages trick), BUT he stresses the high fixed cost — the
  O(1) variant only pays off for very large kernels. **Verdict for us: do not
  implement moving-averages; implement separable/downsampled blur instead**
  (our fields are smooth over 100–600 px, i.e. exactly the "very large
  kernel" regime where coarse-evaluate wins, and separability is the mechanism).
- Intel's "investigation of fast real-time GPU-based image blur algorithms"
  ([intel.com](https://www.intel.com/content/www/us/en/developer/articles/technical/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html),
  same content on
  [CodeProject](https://www.codeproject.com/Articles/867738/An-investigation-of-fast-real-time-GPU-based-image)):
  benchmarks Kawase, Gauss and moving-average box on modern GPUs; moving
  averages only reach Gauss/Kawase parity at very large radii. Supports the
  same conclusion: for smooth fields, **fewer texels + bilinear upscale beats
  full-res convolution**.
- The mipmap-of-noise trick (sample a small noise texture with LOD bias =
  free large-kernel low-pass): described at
  ([demofox, Oct 2017](http://blog.demofox.org/2017/10/) — "uses the mip map
  of a noise texture to get the low frequency content"; measured shadertoy
  experiments, not vendor claims). This is the texture-space version of our
  coarse grid: a 310×438 field texture sampled with linear filtering IS a
  hardware mipmap lookup.
- Textbook backing: OpenGL Programming Guide, ch. 8
  ([oreilly](https://www.oreilly.com/library/view/opengl-programming-guide/9780134495514/ch08.html)):
  precompute multi-octave noise into texture maps ("portable noise") rather
  than evaluating trig per pixel — the standard real-time practice.

Claimed numbers: all above are algorithmic (bandwidth math), not
magical — credible. A full-res 8.7 MP smooth-field composite is ~1–2 ms on a
4080-class GPU when resident; a 136k-texel coarse eval is <0.1 ms.

### B. Coarse-field GPU kernels (evaluate smooth fields at stride 8–16)

This is the same idea as (A) stated as a kernel design, and it matches the
repo's own pending proposal (`runs/algo-aging-wear.md` Swap 1: stride-8 grid
= 136k evals vs 8.7M, ~5–8× on the stage, stream-preserving). No vendor
library beats this on merit: the arithmetic simply disappears (64× fewer
transcendentals) and the upsample is free in the sampler. SOTA confirmation
is the absence of counter-evidence — nobody runs full-res sin fields in a
real-time pipeline; game/health-bar paper shaders all use low-res LUTs.

### C. Sparse-damage stamp atlases (GPU texture arrays / instanced quads)

Foxing (≤900 discs of r ≈ 0.6–2.4 px), toner flakes (≤1500 discs r ≤ 5 px),
stains, eraser smudges are sparse: <1% of pixels. SOTA is decal/stamp
rendering, not per-pixel branching:

- Instanced quads: one static quad + one small instance record per splat.
  ([spryte architecture](https://debuff.jp/research/spryte-architecture):
  52-byte instance — matrix + UV rect + color; measured design, not a
  benchmark.) Concept transfers directly: one instance per foxing spot /
  flake / stain, UV into a stamp atlas.
- GPU texture arrays (`texture_2d_array` in WGSL/wgpu) hold the stamp
  templates (disc falloffs at quantized radii, stain rims, smudge sprites)
  with zero bind-group churn — one bind group, index per stamp.
- Repo precedent already proves the pattern on CPU: `CoffeeStamp`
  (`banks.rs`) precomputes disc weights and stamps blends instead of
  per-spot sqrt/pow — the GPU version just moves the stamp loop into a
  compute shader over the stamp list.

No credible vendor claims a faster sparse path than stamping; the alternative
(full-frame per-pixel `if in_disc`) is the current slow code.

### D. NPP `nppiFilterBox_8u` for mottle — NOT recommended as the swap

- API exists and is current:
  [NPP image filtering docs](https://docs.nvidia.com/cuda/archive/12.3.1/nppplus/image_filtering_functions.html)
  (`nppiFilterBox_8u_C1R/C3R`, mask + anchor params),
  [NPP 13.1 PDF](https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf)
  (stream-context `..._Ctx` variants for async overlap).
- **Measured counter-evidence** (community, transfer-bound):
  [NVIDIA forums](https://forums.developer.nvidia.com/t/npp-filter-threshold-adaptive-box-border/157987) —
  box filter on GPU 0.25 s vs CPU 0.05 s when data movement dominates. NPP
  publishes no end-to-end MP/s numbers; treat any "GPU-accelerated filter"
  framing as marketing until transfer + launch overhead is included.
- Technical mismatch: NPP box smooths, it does not *generate* the
  sin/exp fields — the transcendentals (the actual cost) would remain, and
  each NPP call adds H2D/D2H round-trips (~17 MB/page traffic) plus launch
  latency. Our repo already learned this lesson: wiring `blur_sep` into
  `--gpu` measured 6.1 s (own device + two round-trips) and was reverted
  (AGENTS.md). NPP would repeat that mistake.

### E. Frameworks (DALI / kornia / OpenCV-CUDA / Halide / ArrayFire) — NOT the swap

- DALI/kornia throughputs look strong but do not transfer: median ~5,000 /
  4,679 small-images/s on shared recipes
  ([arXiv 2609.06635](https://arxiv.org/html/2609.06635),
  [DALI demo analysis](https://deepwiki.com/yaysummeriscoming/DALI_pytorch_demo/2-performance-analysis)
  3,910 vs 1,056 torchvision = 3.7× — community-measured, but at ~224 px
  scales). At 8.7 MP/page the pipeline is memory-bandwidth bound, where every
  framework converges to the same bytes/sec; Python/framework launch overhead
  only adds cost. Disqualifying independently: no ChaCha8
  `(seed, stage, key)` determinism contract, no seeded per-file streams.
- OpenCV-CUDA boxFilter perf threads report multi-second times at 720p for
  large kernels
  ([forum](https://forum.opencv.org/t/blur-is-not-a-member-of-cv-cuda/5228?page=2))
  — a reminder that launch + transfer dominate small/full-res single ops.
- Mechanical-sympathy background (why layout/locality dominate once ALU is
  removed):
  [CPU Mechanical Sympathy](https://blog.sublime.is/cpu-mechanical-sympathy/),
  [CodingConfessions](https://blog.codingconfessions.com/p/hardware-aware-coding)
  (cache-line grouping ≈ 20–30% wins; essay/measured mix — take the
  principle, not the percentages).

## 2. Current repo implementation (read, not summarized from elsewhere)

`data-gen/photo-degrade/src/degrade_paper.rs` (`apply_with`, lines 48–211):

- Full-frame loop (lines 109–152): per row 4 hoisted `sin`; **per pixel 3
  `sin`** (blotch `fx*18.85`, `fx*43.98`, cockle `fx*12.57`), ~30 flops;
  water branch (35% of pages) adds per-pixel `sqrt` + tide-rim `exp`.
  Common case ≈ 26M `sin`/page. Measured: 2221.5 ms thread-time / 10 pages
  on the `--gpu` run (stage still CPU-resident per AGENTS.md).
- Foxing (164–191): ≤900 discs × ~5–20 px with `sqrt` + `powi(2)` — small.
  Fibers: trivial. `coarse=true` already skips the tint loop (training
  reduced path) but is a fidelity change, not an optimization.
- Why slow: ALU-bound full-res transcendentals + a full read-write pass over
  105 MB (8.7M px × 3 × f32) that touches every byte to change most of them
  only slightly.

`data-gen/photo-degrade/src/degrade_wear.rs` (`apply`, lines 51–311):

- Heavy-loss zones (100–117): full-frame pass, 3 `exp` per dark pixel
  (~10–20% of page → 3–5M `exp`/page). Fields are Gaussians with
  σ = 0.08–0.25 normalized — smooth, coarse-eligible.
- Toner columns (162–178): **1–2 extra full-frame passes** where ~85% of the
  work is `m == 1.0` no-ops outside a 6–20% width band — pure waste.
- Eraser (199–255): **up to 5 full-buffer `to_vec()` clones** (105 MB each,
  ~0.5 GB memcpy/page) + 3×3 box inside a ≤240² bbox.
- Stains (258–308): bbox-local but per-pixel `atan2` + 2 `sin` + rim `exp`.
- Measured: 1463.1 ms thread-time / 10 pages on the `--gpu` run.
- Why slower than SOTA: (a) transcendentals evaluated at full res for
  smooth fields; (b) full-frame passes for sparse effects; (c) full-buffer
  clones for bbox-local work; (d) stages run on CPU while the `--gpu` path
  already pays H2D/D2H transfers around them.

## 3. Proposed single best swap

**GPU-resident coarse-field textures + sampler-bilinear upsample + stamp-atlas
sparse damage, fused into the existing resident-chain single-submit pass.**

Concretely:

1. Evaluate all smooth fields (aging blotch/mottle/edge/cockle/water-interior,
   wear heavy-loss) at stride 8 into ~310×438 field textures (136k texels vs
   8.7M: 64× fewer transcendentals; derivable from already-sampled knobs, so
   zero RNG-stream change). Upload once (~0.5 MB) or compute in a trivial
   kernel.
2. Composite with hardware bilinear sampling of those textures inside the
   already-resident fused GPU pass (`degrade-gpu/src/chain.rs` single-submit
   precedent — bit-exact vs separate calls). Upsample cost: one extra texture
   fetch per pixel, ~1 ms/page, memory-bound.
3. Replace every sparse effect (foxing discs, toner flakes, stain rims, eraser
   smudges, streaks) with stamps from a precomputed texture-array atlas
   (disc falloffs at 0.25 px radius quanta, stain edge profiles as 1-D LUTs —
   the `CoffeeStamp` precedent in `banks.rs:367-380`, moved to WGSL), applied
   by one compute kernel iterating the per-page stamp list (few thousand
   entries). Restrict toner/misreg loops to their x-bbox (bit-exact, cf.
   `algo-aging-wear.md` Swap 2). Snapshot eraser bboxes only, not full buffers.

### Expected gain arithmetic (10 pages, 87 MP total, wall best 3501.7 ms)

| term | now | after swap |
|---|---|---|
| aging + wear wall share (15.9%) | ~557 ms | — |
| smooth fields (26M sin + 3–5M exp per page) | ~350 ms of it | coarse eval <0.5 ms/page + 1 ms composite ≈ 15 ms/10 pp |
| sparse stamps + bbox toner/misreg + bbox snapshots | ~200 ms of it | one stamp kernel ≈ 1–2 ms/page ≈ 20 ms/10 pp |
| total aging + wear | ~557 ms | ~35–50 ms |
| **new wall** | **3.50 s** | **≈ 3.00 s (−14%, ~0.5 s)** |

Bounds: transfer-neutral (field textures 0.5 MB vs 105 MB buffers; stamps
stay resident — no new round-trips, avoiding the reverted `blur_sep` 6.1 s
trap and the NPP forum 5× slowdown). ALU: 64× fewer transcendentals; memory:
sparse passes touch <2% of bytes they touch today.

### Fidelity risk: LOW

- Bilinear error on 2–8-cycle fields at stride 8 is <0.5 gray level
  analytically; edge band spans ~19 cells, monotone ramp stays monotone —
  no ringing. Stays far inside the Otsu margin (low-frequency bias shifts
  both ink and paper together; binarization threshold follows).
- Acceptance (repo-standard): max-abs-vs-direct parity test (<1.0 LSB,
  `banks.rs` lighting <1e-3 precedent), end-to-end determinism rerun
  bit-identical, converter ingest-cleanup gate 10/10 (the
  `big10-banks.md` gate), timing-log delta on the same 10-page bench.
- Determinism: stream-preserving — fields derive from sampled knobs, no RNG
  draws added/removed; GPU-hash divergence is already the recorded `backend`
  params behavior, so no new contract break. Keep the CPU path untouched
  behind the existing flag plumbing for bit-identical fallback.

### Why not the alternatives

- CPU-only coarse grid (prior Swap 1, ~9–10% wall): keeps full-res memory
  passes and CPU/GPU transfers; roughly half the gain of the fused version
  for the same fidelity argument. Do it only as a fallback if GPU wiring
  stalls.
- NPP FilterBox: removes no transcendentals, adds round-trips; measured
  community data shows transfer-bound NPP losing 5× to CPU.
- DALI/kornia/OpenCV-CUDA: no determinism contract, overhead-dominated at
  8.7 MP, framework import for a memory-bound problem.
