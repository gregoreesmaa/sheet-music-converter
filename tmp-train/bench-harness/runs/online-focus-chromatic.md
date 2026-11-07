# Online research: defocus blur + chromatic aberration — fastest known way at phone-photo quality

Assignment: STAGES defocus blur + chromatic aberration. CPU today: 3 stacked
box blurs + 24-tap CA. GPU today: fused chain2 (custom WGSL single-pass
Gaussian; `sepblur` rejected for own-device overhead). Baseline: **3.50 s /
10 full pages (2481x3507) on RTX 4080 SUPER, CUDA 13.3** (`runs/big10-nvjpeg.md`:
`big10-nvjpeg-gpu2` 3501.7 ms). Quality bar: notation must survive
downscale→luma→Otsu; deterministic `(seed,stage,key)` outputs required.
Read-only note; no source touched.

Prior sibling note `algo-focus-chromatic.md` (verified, reuses its inspected
evidence below) already covers repo cost shares: small-page CPU shares
focus 5.6%, chromatic 9.1% (BENCH.md run B). This note adds the assigned
online SOTA pass (FFT cutover, IIR, Gather-CA, NPP) and names one swap.

## 1. What the repo does today (verified by direct read, 2026-10-25)

- CPU focus (`data-gen/photo-degrade/src/main.rs:1239-1273`): `focus_mode`
  uniform/tilt 50/50; `tilt_sigma = s·[1.0,3.0)·k`, `blur_sigma =
  s·[0.5,2.4)·k`. Uniform: `vec_to_image` (f32→u8, truncating) →
  `image::imageops::blur` (NOT a 2-D kernel: `gaussian_blur_indirect` →
  `boxes_for_gauss(σ,3)` → **3 stacked separable sliding-window box blurs**,
  O(1)/px, single-threaded) → collect back to `Vec<f32>`. Tilt adds a second
  full blurred buffer `bb` + a full-buffer smoothstep blend sweep. Box widths
  at our sigmas are tiny (`w ≈ √(4σ²+1)`: σ=0.5→{1,3}, σ=2.4→{3,5}).
- CPU CA (`main.rs:1341-1358`): one full-buffer `buf.clone()` (~94 MB f32 at
  full page) + per pixel **two** `sample_bilinear` calls that each
  interpolate **all 3 channels** (4 taps × 3 ch), keeping R from the inward
  sample and B from the outward sample. 24 channel-taps computed, 8 needed
  (4 for R + 4 for B): 3× wasted work, exact same float ops on kept channels.
- GPU (`data-gen/degrade-gpu/src/gpu.rs:1445` `BLUR_SHADER`,
  `gpu.rs:1570` `CA_SHADER`, `chain.rs:223` `CHAIN_BLUR`,
  `gpu.rs:742/877` `chain_full`): single-pass (2r+1)² WGSL Gaussian
  (`r=ceil(3σ)`, clamped edges), CA = one pass (R inward + B outward
  bilinear, G passthrough), all executed post-framing as
  rot/blur/light/CA/noise in **one submit** on the shared device
  (`photo-degrade/src/gpu_backend.rs:105-120`). `sepblur.rs` (separable H+V,
  u8 diff ≤ 1 proven) uses its own device + 2 round-trips and measured
  **slower end-to-end (6.1 s vs 4.3 s)** — correctly rejected as wired;
  the resident-chain variant is still open (AGENTS.md).
- Tap table (single-pass (2r+1)² vs separable 2(2r+1), r=ceil(3σ)):
  σ=0.5→25/10, 1.2→81/18 (4.5×), 2.4→289/34 (8.5×), 3.0 tilt-max→361/38.
  Direct probe (release, 800×1100, warmed): single-pass `blur` 2.7 ms vs
  `blur_sep` 5.1–5.2 ms **flat across σ** → transfer-bound at bench size.

## 2. SOTA web findings (measured vs marketing labeled)

### 2.1 Separable direct is the optimum for small-σ Gaussian — FFT never wins here
- General guidance (consensus/tutorial, no hard numbers — treat as
  direction, not a benchmark):
  `https://copyprogramming.com/howto/applying-a-2d-convolution-using-2d-fft` —
  "for separable filters (Gaussian, rectangular PSF, exponential),
  sequential 1D convolutions reduce complexity to O(N²K), making direct
  convolution preferable even for large kernels"; "Prefer FFT for N>1000;
  direct [for separable]". I.e. the FFT cutover analysis for a *separable*
  Gaussian resolves to **no cutover**: FFT pays forward+inverse O(N log N)
  over the whole 8.7 MP frame, zero-padded complex buffers, and extra
  transfers, while direct separable costs 2(2r+1) ≤ 38 MACs/px at our
  σ ≤ 3.0. fbfft/cuFFT literature agrees FFT only pays for large
  *non-separable* kernels
  (`https://ar5iv.labs.arxiv.org/html/1412.7580` — fbfft GPU eval; FFT wins
  grow with kernel size/problem size, cuDNN/direct wins small — measured,
  but for convnet kernels, not separable blur; transferable conclusion only).
- Measured vendor-adjacent: NVIDIA cuFFTDx `convolution_performance`
  example compares fused single-kernel vs 3-kernel cuFFT paths
  (`https://docs.nvidia.com/cuda/cufftdx/1.6.0/examples.html`) — no blur
  numbers; cited only to note even NVIDIA frames FFT convolution as a
  multi-kernel-launch cost problem. Verdict: FFT is out, with evidence.

### 2.2 IIR / exponential (Deriche, Young–van Vliet / Young–Triggs): O(1) exact-ish Gaussian — wins only at large σ
- Measured (ITK Insight Journal YVV report, CPU+GPU tables):
  `https://github.gohj99.site/InsightSoftwareConsortium/ITKSmoothingRecursiveYvvGaussian/raw/50e329117f74663b373764adafa7a9f3e3808655/doc/InsightJournal_YVV.pdf` —
  1024×1024, σ=12: CPU discrete 200.2 ms vs CPU YVV 9.8 ms (**~20×**);
  GPU discrete 17.2 ms vs GPU YVV 8.1 ms (**~2×**). 1024×1024×32 volume,
  σ=12: GPU discrete 1.97 s vs GPU YVV 0.083 s (~24×).
- Measured error (MDPI Appl. Sci. 2024 SIMD comparison, FP error column):
  `https://www.mdpi.com/2808632` — Deriche 1st order 6+/8× per px, err
  1.39e-5; Deriche 2nd order 14+/16×, err 1.8e-7. Young–van Vliet similar
  class. Survey of error-vs-σ curves:
  `https://www.researchgate.net/publication/272643636_A_Survey_of_Gaussian_Convolution_Algorithms`.
- Why it loses *here*: IIR's per-pixel constant (6–16 mults + forward/backward
  sequential dependency along each row/column, which serializes GPU threads
  within a scanline and forces transposed passes) beats sliding-window boxes
  only when the box widths get large (σ ≳ 8–12 in the measured tables). At
  our σ ∈ [0.5, 3.0] the stacked-box kernel is already O(1)/px with widths
  1–5 and a tiny constant — IIR would be *more* arithmetic, *less* parallel,
  and only approximate (breaks the GPU uniform-mode bit-exactness claim).
  Verdict: researched, rejected with numbers.

### 2.3 Downsample–blur–upsample / Dual Kawase (the Acerola-style mechanical-sympathy answer to "large blur")
- `https://aras-p.info/blog/2026/10/01/Fast-blur-with-animated-radius/` (Aras
  Pranckevičius, Oct 2026, measured with animated radius 5→1000): "downsample,
  blur, upsample" with details to get near-Gaussian shape; Dual Kawase as the
  cheaper game-industry basis. Corroborated by technique catalogs:
  `https://deepwiki.com/pmndrs/postprocessing/4-blur-passes-and-techniques`
  (mipmap blur "extremely efficient for large radii"; tilt-shift = modified
  Kawase with gradient mask — directly our tilt case) and
  `https://deepwiki.com/4v3ngR/kwin-effects-glass/2.2-dual-kawase-blur-algorithm`.
- Why it loses *here*: pyramid methods amortize *large* radii (bloom
  r≈100s). Our max radius is 9 px (tilt σ=3.0); a 2-level pyramid's
  down+up passes cost more than the 361-tap kernel they replace, and the
  result is only *near*-Gaussian (breaks determinism-vs-baseline bytes and
  the bit-exact chain proof for zero wall-clock gain in a transfer-bound
  stage). Verdict: researched, rejected; only revisit if tilt σ ever
  exceeds ~15 px.

### 2.4 Fixed-function sampling (the one free SOTA lunch, Intel, measured-ish/dated)
- `https://www.intel.com/content/www/us/en/developer/articles/technical/an-investigation-of-fast-real-time-gpu-based-image-blur-algorithms.html`
  (also `https://www.codeproject.com/Articles/867738/...` mirror): separable
  7×7 Gaussian where each pass folds adjacent taps into hardware bilinear
  samples ("better separable implementation using GPU fixed-function
  sampling"), roughly halving texture fetches. Claim context is 720p-era
  iGPUs (dated, fps-level claims — treat tap-halving as real, absolute
  numbers as stale).
- Relevance: our WGSL blur already samples with hardware filtering
  (`sample_at` bilinear in CA; blur uses explicit taps). The actionable
  residue is §3, not a new backend.

### 2.5 NPP / OpenCV-CUDA / kornia / DALI (vendor libs)
- NPP docs: `nppiFilterGaussAdvancedBorder_*`
  (`https://docs.nvidia.com/cuda/archive/12.3.1/nppplus/image_filtering_functions.html`;
  signatures `https://docs.nvidia.com/cuda/archive/13.1.1/pdf/NPP_Library.pdf`):
  separable Gaussian, 8U/C1R–C4R, replicate/mirror borders only — and the
  explicit vendor caveat "**performance of these functions can drop
  significantly for filter kernels with a very large number of taps**".
  **No public per-MP throughput numbers found** for NPP Gauss (unresolved —
  not cited as a gain). Structural note: NPP is CUDA-only (breaks the
  WGPU cross-vendor backend), needs its own device/stream plumbing (the
  exact `sepblur` own-device lesson), and can't express the tilt smoothstep
  blend or the fused chain2 submit. Verdict: importing NPP buys API surface
  for no modeled gain.
- OpenCV-CUDA: only anecdote-grade numbers found, and they cut *against*
  GPU-offload optimism for this shape — `https://forum.opencv.org/t/regarding-the-speed-issue-of-gaussian-blur/15840`
  (measured anecdote: CPU 9.8 ms vs GPU 171 ms on a single image, upload
  dominated). Supports the repo's measured transfer-bound finding, not a swap.
- kornia/DALI/Halide/ArrayFire: **no published per-op Gaussian-blur
  ms/MP numbers found** (searched; DALI/kornia numbers exist only as
  end-to-end pipeline throughput, e.g. `https://arxiv.org/html/2609.06635`,
  not attributable to blur). Marked unresolved; no claim made.
- Albumentations benchmark page (`https://albumentations.ai/docs/benchmarks/`)
  measures full augmentation pipelines, same caveat.

### 2.6 CA as a single shader with texture Gather
- Standard real-time CA is already minimal: 3 radial taps
  (`https://halisavakis.com/my-take-on-shaders-chromatic-aberration-introduction-to-image-effects-part-iv/`,
  `https://maximmcnair.com/p/webgl-chromatic-aberration`). Our GPU CA is
  **below** that: 2 bilinear taps + G passthrough (`gpu.rs:1570`) — at or
  under SOTA tap count. A `textureGather` rewrite (1 gather = 4 unfiltered
  texels = 1 hand-rolled bilinear) replaces 2 hardware-filtered fetches with
  2 gathers + manual filter ALU; hardware bilinear is already the fast path
  on NVIDIA, so expected gain ≈ 0 ± noise with added shader complexity.
  CPU-side, the Gather analogue is single-channel resampling (§3 runner-up),
  which is exact. Verdict: no Gather swap; CA is already optimal per-tap.

## 3. Proposal

### TOP PROPOSAL — GPU blur: resident-chain separable H+V inside `chain_full`'s single submit
- What changes: re-implement the chain2 blur as two dispatches (H then V)
  over the resident ping-pong buffers in the existing single submit
  (`gpu.rs:877` `dispatch(&self.chain_blur_pipeline, "c-blur", …)` region),
  tilt blend fused into the V pass (center sharp tap already resident). This
  is explicitly NOT `sepblur.rs` as-is (own device + 2 round-trips, measured
  slower) — same math, resident plumbing.
- Gain arithmetic: per-pixel MACs (2r+1)² → 2(2r+1): 81→18 @ typical
  σ=1.2 (**4.5×**), 289→34 @ σ=2.4 (**8.5×**), 361→38 @ tilt max
  (**9.5×**). Zero extra transfers. BUT the stage is transfer-bound
  (2.7 ms probe flat across σ at 0.88 MP), so end-to-end gain is **~0–1%
  (~0–35 ms off 3.50 s) at bench sizes**, growing only if full-page runs
  prove compute-bound in the tilt branch. Honest headline: removes the σ²
  scaling of chain2's dominant kernel; buys headroom, not wall-clock.
- Fidelity risk: LOW. `sepblur_matches_current_gpu_blur` already proves
  u8 diff ≤ 1 vs single-pass; Otsu erases sub-LSB differences (ablation
  precedent: full-CA removal passes F1 ≥ 0.95 gate). Requires relaxing the
  chain triple-proof from bit-exact to ≤1 LSB for the blur pass.
- Determinism: preserved per-backend (pure function of input + drawn σ;
  GPU hash streams untouched; no new draws).
- Effort: moderate — the known-open shared-device params/knob plumbing.

### Runner-up (do first — exact, CPU path): single-channel CA resample
Sample only kept channels (R inward 4 taps, B outward 4 taps, G copied),
drop the `clone` into a streaming write: 24→8 channel-taps/px (−67%),
stage −60…−70% ≈ **−6% of CPU-path wall** (0.65 × 9.1% share).
Bit-exact output, zero fidelity risk, ~20 lines. (Matters for the 4.77 s
CPU fallback, not the 3.50 s GPU best.)

### Explicitly rejected with numbers
FFT (cutover never: separable O(2k) ≤ 38 MACs/px beats O(N log N) + complex
buffers + transfers — §2.1); IIR/Deriche/YVV (wins only σ ≳ 8–12 per ITK
tables; ours ≤ 3.0 — §2.2); Dual-Kawase/pyramid (pays at r≈100s, ours ≤ 9
— §2.3); NPP (no published numbers + CUDA-only + can't fuse — §2.5);
Gather-CA (already ≤ SOTA taps — §2.6); `sepblur.rs` as-wired (measured
6.1 s vs 4.3 s).

## 4. Validation protocol
1. Full-page `run-bench.sh` canonical 10 (2481×3507): exact vs swap, same
   seed — determinism (two runs bit-identical per backend) + wall delta.
2. `examples/ablate.rs` downscale→luma→Otsu ink-F1 on both outputs; gate
   swap F1 ≥ 0.95 absolute AND ΔF1 < 0.005 (precedent floor > 0.993).
3. Extend `sepblur` parity test to in-chain H+V (gradient + seeded
   textures, σ ∈ {0.8, 1.5, 2.5}, u8 ≤ 1).

## 5. Unresolved (looked, not found — no claim made)
NPP `nppiFilterGauss` MP/s numbers; kornia/DALI per-op blur ms; any vendor
Gaussian-blur throughput citable against the 3.50 s baseline. None needed:
all three lose structurally (fusion/device) before numbers matter.
