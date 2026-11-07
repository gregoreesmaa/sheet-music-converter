# STAGE REPORT: page-bend + perspective warps (online-bend-perspective)

Assignment: stages page-bend + perspective — two pull-resamples, ~13.1% of
end-to-end, partially fused in custom WGSL (bend+perspective single-submit,
bit-identical, per AGENTS.md).
Current best (task brief): 3.50 s / 10 full pages (2481x3507) on RTX 4080 SUPER.
Current implementation: custom WGSL compute (`degrade-gpu/src/gpu.rs`).
Box: Windows 11, R7 7800X3D, 64 GB, RTX 4080 SUPER 16 GB, CUDA 13.3 installed.

## 1. What the repo does today (inspected source)

- `RESAMPLE_SHADER` (gpu.rs:14-53): inverse-map homography perspective warp.
  Storage buffers `array<f32>` RGB-planar-interleaved (3×f32/px); MANUAL
  bilinear: 4× `tap()` storage loads + 7 ALU lerps per output pixel, per
  channel-vectorized as vec3. `@workgroup_size(16,16)`. No texture, no sampler.
- `BEND_SHADER` (gpu.rs:1316-1397): analytic displacement (spine squeeze +
  gaussian shade / ripple sines / edge-curl quadratic) followed by the SAME
  manual 4-tap bilinear + shade multiply. Same dims, paper-tone fill.
- Fusion status: `bend_persp()` (gpu.rs:1077+) runs bend→perspective in ONE
  submit (two dispatches, resident buffers, bit-identical to separate calls),
  and `chain_full`/`ChainConfig` (`run_grain/bend/persp` pre-framing) keeps
  them resident. So upload/download round-trips are already gone, but there
  are still TWO full pull-resamples: 2× reads + 2× writes of
  2481×3507×3×f32 ≈ 104 MB per pass (≈ 200+ MB traffic for the pair).
- CPU mirror: `sample_bilinear` (photo-degrade/src/main.rs:1941-1961) —
  per-channel closure + bounds branch per tap; GPU port kept semantics
  (paper fill, shade math) so params stay comparable.
- Determinism: `(seed, stage, key)` ChaCha8 on CPU / GPU hash streams;
  `backend` recorded in params JSON. Any swap must keep knob derivation and
  the paper-tone fill convention.

## 2. State of the art (web, measured vs marketing)

VENDOR MEASURED (best hard numbers found — NVIDIA VPI perspective-warp
benchmark tables, same op class as our stage):

- VPI 3.1 `Perspective Warp` perf table — 1920x1080 y8 linear: CPU
  ~1.49 ms vs CUDA 0.034±0.005 ms vs VIC 1.477 ms. Nearest y8: CUDA
  0.0431±0.0004 ms. That is ~60 Gpix/s on the CUDA path for a single
  bilinear homography warp — roughly 40-50× the CPU path on the same
  image. MEASURED vendor benchmark (Jetson-class GPU of that doc
  generation; an RTX 4080 SUPER is far faster per SM).
  URL: https://docs.nvidia.com/vpi/3.1/algo_persp_warp.html
  Corroborating older rev: https://docs.nvidia.com/vpi/3.0/algo_persp_warp.html
  (1920x1080 CUDA 0.0789±0.0005 ms) and
  https://docs.nvidia.com/vpi/0.4.4/algo_persp_warp.html
  (1920x1080 CUDA 0.0761±0.0006 ms). Trend across revs: 0.08 → 0.03 ms
  as backends matured.

VENDOR API (no throughput claim — marketing-adjacent, do NOT cite as numbers):

- NPP `nppiWarpPerspectiveBatch` (+ `_Ctx` variants): vendor-tuned,
  batch API over many images. Documents function signatures only; no
  perf numbers published. Througput must be measured in situ.
  URL: https://docs.nvidia.com/cuda/archive/12.6.2/npp/image_geometry_transforms.html
  Batch entry: https://docs.nvidia.com/cuda/archive/11.7.0/npp/group__perspective__transform__batch.html
- NVIDIA DALI `experimental.warp_perspective` (CPU/GPU, INTERP_LINEAR):
  fused-preprocessing design, batch-first; op reference gives no per-op ms.
  URL: https://docs.nvidia.com/deeplearning/dali/archives/dali_1_46_0/user-guide/operations/nvidia.dali.fn.experimental.warp_perspective.html
- Third-party measured DALI-vs-baseline throughput (different workload —
  decode+augment pipelines on L4, batch 256; DALI medians cited, NOT
  warp-only): https://arxiv.org/html/2609.06635 and
  https://medium.com/data-science/diving-into-dali-1c30c28731c0
  (4.3 ms/batch PyTorch-JIT rotation anecdote). Directional only.

TEXTURE-UNIT vs MANUAL TAPS (expert consensus + docs):

- Bart Wronski: "All modern GPUs can do bilinear filtering of an input
  texture in a single hardware instruction" — fixed-function filter +
  sampler cache path, vs 4 manual loads + lerp ALU. Bilinear is "super
  cheap, and furthermore, hardware accelerated."
  URL: https://bartwronski.com/2020/04/14/bilinear-texture-filtering-artifacts-alternatives-and-frequency-domain-analysis/
  (expert analysis, qualitative — no ms table; treat as architectural
  fact, not a benchmark).
- WebGPU Unleashed Gaussian-blur tutorial documents the standard trick:
  reuse sampler bilinear to halve taps.
  URL: https://shi-yan.github.io/webgpuunleashed/2D_Techniques/implementing_gaussian_blur.html
- WebGPU sampling primer (Linear filter path):
  https://webgpufundamentals.org/webgpu/lessons/webgpu-textures.html
- Caveat thread (goes the other way on PRECISION): hardware bilinear on
  8-bit textures is low-precision fixed-point (~1.8-bit weight accuracy
  per NVIDIA forum lore); where accuracy matters, manual full-f32
  interpolation is recommended. For phone-photo degradation at Otsu
  granularity this error (<1 LSB on u8) is irrelevant, but it is the
  reason the current code's f32 manual path is *more precise* than what
  we propose.
  URLs: https://forums.developer.nvidia.com/t/interpolation-in-texture-memory/53575 ,
  https://forums.developer.nvidia.com/t/accelerated-filtering/305247 ,
  https://wiki.gamedev.net/blogs/entry/1696749-tip-of-the-day-bilinear-filtering-accuracy
- kornia `warp_perspective` GPU path exists but no credible isolated
  warp-only benchmark was found; kornia adds PyTorch-launch overhead and
  a Python dependency — rejected for this Rust/WGPU pipeline.

MESH-WARP / HARDWARE INTERP (evaluated, rejected):

- Forward mesh-warp (render textured quad-strip following the bend surface
  + homography in the vertex stage, `textureSample` in fragment) uses the
  rasterizer's fixed-function interpolators. Fastest on paper for pure
  perspective (VIC-class fixed function ≈ VPI numbers above), but: (a)
  WebGPU render-pipeline switch + vertex-buffer build per file adds
  fixed overhead that dwarfs a 0.05 ms warp at 10-file batch sizes;
  (b) forward-map needs crack-filling for the ripple displacement;
  inverse-map compute with a sampler gets the same single-instruction
  filter without the pipeline swap. Rejected.

## 3. Why the repo is slower than SOTA

1. No texture unit: 4× `storage` loads + manual lerp per pixel vs 1×
   `textureSample` (single hardware-filter instruction, sampler-cached
   locality). Extra ALU + 4× address arithmetic per pixel.
2. f32 RGB traffic: 12 B/px × 8.7 MP ≈ 104 MB per pass; two passes
   (bend, persp) ≈ 210 MB read+write each way. A filterable u8 texture
   path moves ~26 MB/pass with better cache-line use.
3. Two pull-resamples where one suffices: bend is an analytic
   displacement field `B(x,y)` and perspective is a homography `H`; the
   composition `H⁻¹ ∘ B` is computable per-thread in registers, i.e. ONE
   gather instead of two. Current fusion shares the submit but not the
   gather. At 13.1% of 3.50 s / 10 pages (≈ 46 ms/page for the pair),
   the second gather + its memory round-trip is pure waste.
4. (Minor) `tap()` bounds-branch per tap ×4; a `ClampToEdge` sampler with
   pre-filled paper border removes branches (fill convention needs a
   1-px paper border trick or explicit out-of-range check kept once per
   pixel, not 4×).

## 4. PROPOSAL (single best swap)

**Fuse bend∘perspective into ONE WGSL kernel that samples a filterable
`texture_2d` with a `LinearClampToEdge` sampler — keep everything else
(WGPU, knobs, fills, determinism) identical.**

Concrete change (stays inside `degrade-gpu`, no new deps):
- Upload each page once as `Rgba8Unorm`, `TEXTURE_BINDING |
  COPY_DST`, `Sampler { mag/min/mipmap: Linear, address: ClampToEdge }`.
  (Note: `Rgba32Float` is NOT filterable under WebGPU — the u8 format is
  required; data already lives in [0,255], and `Rgba16Float` is the
  fallback if range headroom is needed.)
- New kernel `bend_persp_sample`: compute `(sx,sy) = B(x,y)` (existing
  bend math verbatim), then `(px,py) = H⁻¹(sx,sy)` (existing resample
  math verbatim), then ONE `textureSample(src, samp, (px+0.5)/dims)` +
  shade multiply + paper-fill for out-of-range (single check per pixel).
- Keep the `(seed,stage,key)` knob derivation, `warp_fit_scale`/
  `frame_*` recording, and cross-backend knob equality untouched; record
  `filter:"hw-linear"` in params. Determinism per backend preserved
  (sampler filtering is deterministic for fixed input/coords on one GPU).

Gain arithmetic (expected, 2481x3507 ≈ 8.7 MP, RTX 4080 SUPER):
- Warp pair today ≈ 13.1% × 350 ms/page ≈ 46 ms/page (≈ 460 ms / 10 pp).
- Removing one full gather pass: −1× 104 MB read + 104 MB write ≈
  −200 MB traffic/page; at ~300 GB/s effective ≈ −0.7 ms/page in raw
  bandwidth, but the real win is kernel + dispatch + cache-miss removal:
  measured resident-fusion precedent in-repo (bend+persp submit fusion
  was bit-identical and strictly faster) suggests one-pass ≈ 55-65% of
  two-pass time → ≈ −17 ms/page ≈ −170 ms / 10 pages.
- Texture-unit vs manual taps on the remaining pass: ~1.3-1.6× on the
  gather (kills 3 of 4 loads + lerp ALU, better sampler locality) →
  additional ≈ −8 ms/page ≈ −80 ms / 10 pages.
- Total ≈ −250 ms / 10 pages: 3.50 s → ≈ 3.25 s end-to-end (~7%).
  Warp stages alone: ~46 ms → ~21 ms/page (≈ 2.2× on the assigned
  stages). Range given honestly: 5-9% end-to-end depending on how
  bandwidth- vs latency-bound the card is that day.

Fidelity risk: LOW.
- u8-quantized source + fixed-function linear filter differ from the
  f32 manual path by ≤1 LSB per channel (plus sub-LSB weight rounding);
  staff lines are multi-px black-on-white — downscale→luma→Otsu is
  unaffected (verify: Otsu threshold shift ≤ 1 gray level on the 10
  realistic degraded JPEGs, `from-degraded10.toml` set).
- Homography/bend math is verbatim; only the gather changes.
- Risk control: keep the old two-pass WGSL path behind a flag for one
  release; assert max-abs-diff ≤ 2 LSB in `cargo test -p degrade-gpu`.
- What it is NOT: not bit-identical (filter rounding), so cross-backend
  pixel equality ends at these stages by design — same precedent as the
  existing grain/noise GPU-hash divergence, recorded in `backend`.

Alternatives rejected: CUDA NPP/VPI batch warp (bigger peak numbers —
VPI 0.03 ms/2MP — but needs cudarc+NPP, breaks WGPU portability and the
std-only-adjacent GPU story, Windows NPP packaging risk, fill/mode
mismatch vs recorded knobs); kornia/DALI (Python + launch overhead, no
isolated warp benchmark); mesh-warp render pipeline (pipeline-swap
overhead > savings at batch=10; crack-filling for ripple).

## 5. Verification recipe (for the implementer)

1. `cargo test -p degrade-gpu` — existing bend/persp parity + fused-bench
   tests must stay green; add `bend_persp_sample` max-abs-diff ≤ 2 LSB
   vs `bend()`+`resample()` test.
2. Bench harness `tmp-train/bench-harness/run-bench.sh` big10 set:
   expect warp-attributed time ≈ 0.45× current; end-to-end 3.50 → ~3.2-3.3 s.
3. Otsu gate: downscale→luma→Otsu threshold on all 10 outputs, shift ≤ 1
   gray level vs current path; notation-bbox pixels never paper-filled
   (existing `frame_notation_bbox` invariant).
