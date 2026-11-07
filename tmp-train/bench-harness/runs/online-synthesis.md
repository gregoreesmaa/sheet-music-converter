# Online-SOTA synthesis: is 3.5 s / 10 pages real, and what beats it

Date: 2026-10-25. Ten research agents (9 stages + 1 reframing), web-first with
measured-vs-marketing split, all grounded in the repo tree. Full reports:
`runs/online-{grain-noise,aging-wear,ink-artifacts,bend-perspective,
rotation-downscale,framing-lens,focus-chromatic,lighting-capture,jpeg-load,
reframing}.md`. Companion internal-algorithm round: `runs/algo-*.md`,
ranked in `runs/algo-synthesis-100x.md`.

## Verdict on "it can't be that slow"

Half right. The pipeline is honestly shaped (resident GPU chain, banks,
nvJPEG) but the agents found real implementation fat — manual bilinear
instead of texture units, O(r²) ghost blur vs O(1) sliding window, full-frame
passes for sparse effects, `%` modulos in hot tiling, scalar Triangle
resamples. Fixing all of it is worth **~2–2.5x on the GPU path** (3.5 s →
~1.4–1.8 s / 10 pages full-res), not 100x. The remaining wall is memory
bandwidth (104 MB frames, ~10 touches), which no algorithm removes — the
vendor literature confirms every framework converges to bytes/sec at
8.7 MP. The other way to "similar goals" is reframing, below.

## Ranked program (GPU path, absolute ms per 10 pages)

| # | Swap (report) | Saves | Risk |
|---|---|---|---|
| 1 | Rotate+downscale fused affine GPU pass (`online-rotation-downscale`) | ~700 ms (~−20%) | low-medium, Otsu-gated |
| 2 | Grain+noise: Irwin-Hall-4 over PCG hash in WGSL (`online-grain-noise`) | ~400–550 ms (~−12–16%) | low-medium, KS + ingest gates |
| 3 | Aging+wear: GPU coarse-field textures + stamp atlas in resident chain (`online-aging-wear`) | ~500 ms (~−14%) | low, analytic bound |
| 4 | Bend∘persp single-pass HW-bilinear texture sample (`online-bend-perspective`) | ~250 ms (~−7%) | low (≤1 LSB) |
| 5 | Lighting+capture 6-pass→1 fused kernel (`online-lighting-capture`) | ~200 ms (~−6%) | low (sub-LSB) |
| 6 | Ink ghost sliding-window (`online-ink-artifacts` §3) | ~170 ms (~−5%) | ~zero (reassoc only) |
| 7 | CPU SIMD resizes (`fast_image_resize`) + ink/crease/toner/snapshot bit-exacts | ~100–150 ms combined CPU path | zero |
| 8 | Framing F-A/F-B fusion + lens dead-code delete (`online-framing-lens`) | ~60–100 ms (~−2–3%) | none |
| 9 | Decode-once fanout cache + persistent nvJPEG buffers (`online-jpeg-load`) | ~35 ms (~−1%) | zero |

Stack (independent stages, roughly additive): ≈ −2.4 s → **~1.1–1.8 s /
10 pages full-res (~2–2.5x)**. Then multiply by the already-proven
train-width axis (~5x, `big10-train1024.md`) — the two multiply because
they attack different terms (bytes vs bytes/sec).

## What the web killed (do not revisit)

- NPP/OpenCV-CUDA/DALI/kornia/Halide/ArrayFire **as stage swaps**: every
  one fails structurally before benchmarks matter — transfer-bound at
  batch=10, no mask-bbox/no-seed-contract primitives, Python/CUDA deps
  against a WGPU+Rust pipeline. DALI's 3.7x is a framework-overhead win at
  224 px, not a kernel win at 8.7 MP.
- cuRAND full port (framework swap for ≤0.3 s), FFT blur (never wins for
  separable σ≤3), IIR/pyramid blur (wins only at r≫ours), Gather-CA
  (already at/below SOTA taps), sepblur-as-wired (measured 6.1 s).
- Neural upscaler reframing: 3–9x SLOWER per page than the whole pipeline
  + hallucinates the exact pixels Otsu checks. Rejected with numbers.
- Online DALI/kornia augmentation (deletes the pipeline): blocked on four
  preconditions, zero of which hold (Python stack absent, determinism
  contract, offline builds, custom sparse-effect ops, single-GPU training
  contention). Revisit only past ~50x corpus variant demand.

## CORRECTION 2026-10-25 (more-trainwidth.md overturns point 1 below)

The converter consumes **native 2480-class resolution end to end** (ingest,
layout, symbol-detect, tuned gates all full-res; 1024 exists only as an
opt-in flag and an unattached assertion). Native-1024 does NOT clear the
Nyquist wash (line ink halves, complete staves 44→14) and needs gate
re-tunes + accepted recall loss. Do NOT make `--train-width 1024` canonical.
Instead: **Wiring A — full-res degrade, downscale to 1024 at pack/store
time** (control recipe keeps ~2x more line ink; storage win without the
fidelity loss). Also: warehouse base is **12.67 GB measured**, not 6.8 GB.

## The actual "another way" (reframing report's recommendation)

1. **Pack-time 1024 (Wiring A), warehouse once** (measured 5.29x degrade-only;
   2.5 h → 39 min one-time, 6.8 GB → 1.7 GB). Biggest single lever in the
   entire program, already implemented — confirm the converter's true
   model-input width and make it canonical.
2. **Turn up `notation-vary`** (content diversity is the axis pixels can't
   buy; nearly free at the XML level).
3. Land the table above for the full-res path (~2x), which also speeds
   every farm shard and the CPU fallback.

## Key sources (measured, reused from the ten reports)

- PCG-over-Wang hash Pareto frontier: https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/
- cuRAND Philox ceiling + device entry points: https://docs.nvidia.com/cuda/archive/13.3.0/pdf/CURAND_Library.pdf
- IH4 indistinguishability: https://johndcook.com/blog/?p=1491
- VPI warp 0.03 ms/2MP (texture-unit shape): https://docs.nvidia.com/vpi/3.1/algo_persp_warp.html
- Wronski on free hardware bilinear: https://bartwronski.com/2020/04/14/bilinear-texture-filtering-analternatives-and-frequency-domain-analysis/
- fast_image_resize AVX2 tables: https://docs.rs/fast_image_resize/4.2.3/fast_image_resize/
- libblur 14 ms/12 MP box blur: https://docs.rs/crate/libblur/0.13.8
- Irwin-Hall / running-sum Gaussian: https://ar5iv.labs.arxiv.org/html/1107.4958
- Fused-kernel short-chain 2–4x: https://arxiv.org/html/2508.07071v1
- DALI-vs-torchvision regime caveat: https://arxiv.org/html/2609.06635
- Blend2D on PNG's serial DEFLATE (why no GPU PNG): https://blend2d.com/blog/png-image-codec.html
- nvImageCodec (no Rust story): https://github.com/NVIDIA/nvImageCodec
