# Online research: INK + ARTIFACTS stages — fastest known paths at phone-photo quality

Date: 2026-10-25. Assignment: stages **ink** (dropout/gaps, ghost box-blur ≈60% of
stage) + **artifacts** (creases/stamps). Repo: `C:\Users\grego\projects\sheet-music-converter`.
Current best (brief): **3.50 s per 10 full pages (2481×3507)**, RTX 4080 SUPER, CUDA 13.3.
Quality bar: notation must survive downscale → luma → Otsu; deterministic `(seed,stage,key)` outputs.
Read-only agent — no source edits; this file is the deliverable.

Reference bench (measured, repo's own logs, CPU column, sums over 10 pages, release,
Ryzen 7 7800X3D): `runs/big10-baseline.md` + `runs/big10-cpu-timing.log`:

| stage | sum/10 pages | ≈ per page (single-thread-equiv) |
|---|---|---|
| ink | 2952.6 ms | ~295 ms |
| artifacts | 390.2 ms | ~39 ms |

(Wall 4803.5 ms CPU in that log; sums exceed wall because files thread in parallel.
Current best 3.50 s postdates that log. All gains below are computed in
single-thread-equivalent ms/page and then converted to wall on the 10-page bench.)

## 1. SOTA survey (web-first, measured vs marketing split out)

### 1a. Box blur: separable moving-average / integral image — the core trick

| # | Source | Claim | Measured or marketing? | URL |
|---|---|---|---|---|
| 1 | Fabian Giesen "Fast blurs 1" via Intel technical article: box filter = 2 separable 1D passes, each pass via **moving averages** for **O(1) per pixel** (radius-independent) | O(N·r) → O(N); moving-average pass ≈ 1 add + 1 sub per pixel | Measured technique write-up (industry reference, Intel republished) | [Intel article](https://www.intel.com/content/www/us/en/developer/articles/technical/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html) (cites [Fast blurs 1](http://fgiesen.wordpress.com/2012/07/30/fast-blurs-1/)) |
| 2 | FreeDictionary "Box blur" (standard theory): separable 1D passes, or summed-area table; complexity O(N·r) → O(N) | Theory, matches Giesen | Textbook, uncontroversial | [Box blur](https://encyclopedia.thefreedictionary.com/Box+blur) |
| 3 | awxkee/libblur (pure-Rust SIMD): `box_blur` O(1), radius-independent; **3000×4000 RGB, r=77: 14.08 ms multithreaded vs OpenCV 96.41 ms (~6.8×)**; NEON 3.71 ms vs OpenCV baseline; single-thread 57.47 ms vs OpenCV 92.66 ms | **Measured** (maintainer benches, versioned: 0.10.8/0.13.8/0.14.4) | Measured, but vendor-adjacent (lib author) — treat ~6.8× as upper bound, ~2–4× as portable | [docs.rs 0.13.8](https://docs.rs/crate/libblur/0.13.8) · [algorithms](https://deepwiki.com/awxkee/libblur/4-blur-algorithms) · [benchmarks](https://deepwiki.com/awxkee/libblur/10.3-performance-benchmarks) |
| 4 | octu0/blurry: Box blur 43.9× vs bild, 8.5× vs imaging, 3.6× vs libyuv | **Measured** (repo `_benchmark/`, Go libs — weak baselines, so discount the 43.9×; the 3.6× vs libyuv is the serious number) | Measured, weak-baseline caveat | [comparisons](https://deepwiki.com/octu0/blurry/7.2-performance-comparisons) |
| 5 | Halide paper (Ragan-Kelley et al.): scheduled blur **0.29 ms/megapixel** on 2012-era CPU | **Measured** (academic, peer-reviewed) — implies a full 8.7 MP blur ≈ 2.5 ms even with 2012 hardware/schedules | Measured,_old-hardware (modern AVX2/AVX-512 does better) | [Halide paper PDF](https://dl.acm.org/doi/pdf/10.1145/3150211) |
| 6 | "Efficient and Accurate Gaussian Image Filtering Using Running Sums" (1-D integral images / running sums along rows+columns) | O(1) Gaussian via running sums, accurate | Measured (paper) | [ar5iv](https://ar5iv.labs.arxiv.org/html/1107.4958) |
| 7 | NVIDIA NPP `nppiFilterBoxBorder_*` (GPU box filter, border-controlled) | Vendor primitive, no public ms numbers found | **Marketing-adjacent: API exists, no claimed numbers** — do not quote a speedup | [NPP filters PDF](https://docs.nvidia.com/cuda/archive/8.0/pdf/NPP_Library_Image_Filters.pdf) |
| 8 | OpenCV CUDA `gpu::boxFilter` / `gpu::blur` + `gpu::integral` | Vendor primitives, no claimed numbers | Same: API exists, no numbers | [OpenCV GPU filtering](https://docs.opencv.org/2.4/modules/gpu/doc/image_filtering.html) · [integral](https://docs.huihoo.com/opencv/2.4-documentation/modules/gpu/doc/image_processing.html) |
| 9 | OpenCV CPU-vs-GPU measurement paper (1906.08819): GPU functions win, **gap grows with image size** | **Measured** (academic) — directionally supports GPU for 8.7 MP frames, but per-op numbers are old/synthetic | Measured, weak transfer (old GPUs, toy kernels) | [arXiv PDF](https://arxiv.org/pdf/1906.08819) |
| 10 | NVIDIA DALI FAQ: nvJPEG decode **up to 2.5× vs OpenCV on A100** | Measured-vendor (decode only — **not** blur/degrade; listed only to warn it off: irrelevant to ink/artifacts) | Measured but out of scope | [DALI FAQ](https://docs.nvidia.com/deeplearning/dali/archives/dali_1_37_1/user-guide/FAQ.html) |

Net SOTA picture for **small-radius box blur on CPU**: nobody beats streaming separable
moving-average by more than low-single-digit multiples, and libblur's versioned,
reproduced numbers (≈14 ms for 12 MP RGB at r=77 MT, i.e. ≈1.2 ms/MP/channel-pass
territory) say a single-channel r≤2 blur of 8.7 MP should cost **< 2 ms single-thread**,
i.e. two orders of magnitude below what the repo pays (see §2). No GPU needed: at
< 2 ms CPU, a GPU round-trip (upload + launch + download, cf. the repo's own
lighting-stage GPU slowdown 682 → 3726 ms in the baseline log) cannot win.

### 1b. Distance transform (dropout/gap placement) and stamp batching

| # | Source | Claim | Measured/marketing | URL |
|---|---|---|---|---|
| 11 | VLFeat: Felzenszwalb/Huttenlocher DT, **linear time in pixels** | Reference C/Matlab implementation of the O(N) algorithm | Established library | [VLFeat imdisttf](https://www.vlfeat.org/overview/imdisttf.html) |
| 12 | Mapbox tiny-sdf: Felzenszwalb/Huttenlocher DT in JS for glyph SDFs | Shows the algorithm is the standard choice for "distance-to-ink" fields | Production library | [tiny-sdf](https://www.npmjs.com/package/l7-tiny-sdf?activeTab=code) |

No credible source claims a DT beats rejection sampling for placing ≤6000 sparse
defects (see §2: dropout/gaps are already cheap) — DT is listed here to **close**
that line of inquiry: do not adopt.

## 2. Current repo implementation (read, not guessed)

### 2a. Ink ghost — `data-gen/photo-degrade/src/degrade_ink.rs:162-182`

Per-pixel loop over all 8.7 M px (`buf.chunks_exact_mut(3)`), unconditional per pixel:

```rust
for oy in -gr..=gr { for ox in -gr..=gr {
    acc += snap[yy * wsz + sx]; n += 1;   // (2gr+1)^2 taps, gr ∈ {1,2} → 9–25
}}
```

Cost model per page (2481×3507 = 8.70 M px): 8.7 M × 9–25 f32 adds + clamped index
math ≈ **78–217 M ALU ops**, scalar, plus a data-dependent `gd > 0.01` branch and
the surrounding fade field (3×`exp` per dark pixel, dark-only). The accumulation
runs on **every** pixel including blank paper — no early-out. This is the assigned
"60% of stage" ≈ 0.6 × 295 ≈ **177 ms/page ST**. Why slower than SOTA: naive
O(r²) gather vs O(1) streaming; strided vertical gathers (`snap[yy*wsz+sx]`)
miss cache every row; scalar indexing overhead per tap.

### 2b. Dropout + gaps — `degrade_ink.rs:197-242` (already sparse, already fine)

≤6000 disc stamps (r≈1–2.2 px → ~13–20 px each, bbox-clipped, center-inside test) +
≤~100 gap proposals each scanning `len` (≤14) luma reads before stamping. Total
bounded ≈ 6000×20 + 100×14 ≈ 0.12 M px touches — **< 0.5 ms**. The "sliding-window
proposals pending" idea must **not** target these: there is nothing to win, and
routing proposals through `ink_grid` would perturb the sampled stream (different
images for the same seed — legal but churny for zero gain).

### 2c. Artifacts — `data-gen/photo-degrade/src/main.rs:944-1162` + `banks.rs`

- `ink_grid` (`main.rs:1868-1886`): one full-frame pass, trivial ALU (mean<128) —
  ~8.7 M × 3 reads, keep.
- Coffee/notch stamps: **already** precompute-then-stamp (`banks::precompute_coffee`,
  `stamp_coffee`, `precompute_notch`/`carve_notch_stamp`, behind `toggles.fast_banks`,
  parity-tested bit-exact). Stamp-atlas batching has **already been done** here —
  further "batching" research should not re-target these.
- **Creases** (`main.rs:1129-1161`): up to 2 full-frame `for y { for x }` passes with
  per-pixel `d = cx*nx + cy*ny - off`, `abs`, 3-way branch — 8.7–17.4 M iterations
  of branchy float math per page, of which only the band `|d| < shade_w`
  (shade_w ≈ 37–87 px of 2481–3507 → roughly 5–15% of pixels) does work. The
  in-code NOTE records that the `CreaseField` two-buffer variant regressed
  artifacts 419.6 → 662.7 ms summed/10 — because it added **two full-frame f32
  buffers (70 MB traffic) + a second pass** to a sparse problem. Lesson: the fix
  must *visit fewer pixels*, not reorganize full-frame passes.

## 3. Proposal

### TOP SWAP: ghost box-blur → separable sliding-window (moving-average) on the luma snapshot

Replace `degrade_ink.rs:164-175` with: horizontal running-sum pass over `snap`
into a 1-row-buffered temp (or in-place two-pass with a single `Vec<f32>` row),
then vertical running-sum pass, then the existing per-pixel ghost-apply loop
unchanged. Per pixel per pass: 1 add + 1 sub + edge-clamp handling (clamp via
border replication exactly as today: today out-of-range reads clamp to edge —
a running sum with clamped window ends reproduces this exactly up to fp
reassociation). Radius-independent: same code for gr=1 and gr=2.

Gain arithmetic (per full page, ST-equiv):
- Today: 78–217 M tap-ops + index math ≈ 177 ms (60% of 295 ms ink).
- After: 2 passes × 8.7 M × ~2 ops ≈ 35 M cheap streaming ops + unchanged apply
  loop (≈ the remaining 40%: fade/apply/dropout/gaps ≈ 118 ms). Blur portion
  falls to ~3–5 ms (memory-bound single streaming pass; cf. libblur ≈1.2 ms/MP
  and Halide 0.29 ms/MP — budget 5 ms to be conservative).
- Ink stage: 295 → ~123 ms/page (**−172 ms/page ST, −58% of the stage**).
- Wall on the 10-page bench (16 threads): ≈ 0.58 × 2952 ms / 16 ≈ **−105 ms wall**;
  at 500-score scale: ≈ 500 × 172 ms / 16 ≈ **−5.4 s wall** per full-corpus pass.
- Why not GPU prefix-sum / NPP / OpenCV-CUDA: fixed transfer+launch floor
  (repo's own GPU lighting regression is the cautionary tale) vs < 5 ms CPU —
  GPU cannot win; also keeps the stage backend-agnostic (CPU==GPU pixel equality
  debate sidestepped: no second implementation to parity-test).

Fidelity risk: **≈ zero**. Same box mean, same clamp semantics, same alpha model;
only fp summation order changes (error ≲ a few ulps ≈ 10⁻³ gray levels —
**Otsu on downscaled luma cannot see it**; threshold bins are ~1 gray level wide
at minimum). Determinism: RNG stream untouched (ghost sampling draws no RNG in
the loop), same `(seed,stage,key)` → same params + same pixels every run.
Bit-exact-vs-old-code is *not* preserved (fp reassociation) — record as a
one-time golden-refresh, not a risk. No new deps (hand-rolled ~30 lines; do NOT
pull libblur/OpenCV — dependency + FFI cost dwarfs a 30-line loop).

### Runner-up (artifacts): analytic band-bbox sparse crease

Per crease, compute the affected row range from the line equation, then per row
the x-interval from `d(x)` linearity (d advances by `nx` per x — no multiply,
no `abs`, no 3-way branch outside the band). Visits ~5–15% of pixels:
crease cost ÷≈5–8×. Absolute: creases average < 0.5 occurrences/page at s=0.5,
saving ≈ 10–25 ms/page ST when present (≈ 5–10 ms/page averaged) — real but
~10× smaller than the ghost swap, and it preserves the direct-loop structure
the NOTE already validated (no extra buffers). Do this second.

### Explicit non-proposals

- Integral image (SAT) for ghost: 35–70 MB u64 table + two passes — heavier than
  moving-average at r≤2; SAT wins only at large radii. Rejected with numbers.
- Felzenszwalb DT for dropout/gap placement: placement already costs < 0.5 ms;
  a full-frame O(N) DT + its buffers would be slower than the status quo. Rejected.
- DALI/kornia/OpenCV-CUDA for these stages: upload/download floor exceeds the
  < 5 ms CPU target; DALI's measured 2.5× is decode-only and out of scope. Rejected.
- libblur crate dependency: matches the algorithm but a dep + API churn for a
  30-line loop with r≤2 is negative value. Rejected (technique adopted, crate not).

## 4. Suggested acceptance check

`PHOTO_DEGRADE_TIMING=1` 10-page run: ink tick sum ≤ ~1300 ms (vs 2952 ms),
pixel diff vs old goldens ≤ 1 gray level everywhere, Otsu-thresholded
downscaled-luma diff = 0 components changed (notation-survival gate), determinism
test (`determinism_same_seed_identical`) green.
