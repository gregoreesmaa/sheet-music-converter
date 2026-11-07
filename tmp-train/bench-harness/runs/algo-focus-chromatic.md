# Focus + chromatic aberration: faster-algorithm options

Algo-research note (read-only; no source touched). Scope: defocus blur
(large-kernel convolution) + chromatic aberration (3-channel resample) in
`photo-degrade`, CPU path heavy / GPU path fused in chain2.

Sources: [photo-degrade `main.rs`](../../../../data-gen/photo-degrade/src/main.rs),
[`gpu.rs`](../../../../data-gen/degrade-gpu/src/gpu.rs),
[`chain.rs`](../../../../data-gen/degrade-gpu/src/chain.rs),
[`sepblur.rs`](../../../../data-gen/degrade-gpu/src/sepblur.rs),
[`gpu_backend.rs`](../../../../data-gen/photo-degrade/src/gpu_backend.rs),
[bench-harness `BENCH.md`](../../BENCH.md), `examples/ablate.rs`.

## 1. What the code actually does

### 1.1 CPU focus (`main.rs:1236-1273`)

- Knobs: `focus_mode ∈ {uniform, tilt}` (50/50), `tilt_sigma =
  s·[1.0,3.0)·k`, `blur_sigma = s·[0.5,2.4)·k` (`s` = strength,
  `k` = `rescale_k`). Gate: skip if sigma ≤ 0.05.
- Uniform: `vec_to_image` (f32 buf → u8 `RgbImage`, **truncating**
  `as u8`, `main.rs:1576-1578`) → `image::imageops::blur(tmp, sigma)` →
  collect back to `Vec<f32>`.
- Tilt: same blur with `tilt_sigma`, then a full-buffer smoothstep blend
  loop (`main.rs:1255-1265`) plus a second full-buffer alloc (`bb`).
- **Key fact:** `image` 0.25.10 `blur()` is NOT a 2-D kernel. It is
  `gaussian_blur_indirect` → `boxes_for_gauss(sigma, n=3)` → **3 stacked
  separable sliding-window box blurs** (O(1)/px, single-threaded,
  `fast_blur.rs`). Box widths are tiny at our sigmas:
  `w ≈ √(4σ²+1)` → σ=0.5: boxes {1,3}; σ=1.2: {1,3}; σ=2.4: {3,5}.
  The kernel math is already cheap; stage cost is conversions + allocs +
  single-threaded sweeps (see §2).

### 1.2 CPU chromatic (`main.rs:1338-1358`)

Per pixel: **two** `sample_bilinear` calls (`main.rs:1941`), each
interpolating **all 3 channels** (4 taps × 3 ch = 12 channel-taps), then
keeping R from the inward sample and B from the outward sample and
discarding the other 4 values. Plus one full-buffer `buf.clone()`
(94 MB at 7.8 MP f32). `ca_px = s·[0,1.5)·k`, gate `> 0.05`.
Effective waste: 24 channel-taps/px computed, 8 needed (4 for R + 4
for B); the two wasted channel-interpolations are pure overhead.

### 1.3 GPU path (both stages fused in chain2)

- Blur: single-pass (2r+1)² WGSL Gaussian, `r = ceil(3σ)`, clamped edges
  (`BLUR_SHADER`, `gpu.rs:1445`; tilt-capable copy `CHAIN_BLUR`,
  `chain.rs:223`). Uniform mode bit-exact vs `blur()`.
- CA: one pass, R sampled inward + B outward (bilinear `sample_at` × 2),
  G passthrough (`CA_SHADER`, `gpu.rs:1570`).
- Execution: `Gpu::chain` → `chain_full` runs post-framing
  `rot/blur/light/ca/noise` in **one submit** on the shared device
  (`gpu_backend.rs:105-120`, `main.rs:1383-1436`). The `tick!("focus")`
  / `tick!("chromatic")` lines on the GPU path measure only RNG draws +
  dispatch setup (~0% / small); the real work lands in the tick logged
  as **"noise"** — 11.2 ms covers blur+lighting+CA+noise for 3 bench
  pages (BENCH.md run B). "Ticks ~0%" is tick misattribution, not zero
  cost — but the fused cost is already tiny.
- `sepblur.rs` (separable two-pass, u8 diff ≤ 1 proven) is own-device +
  2 round-trips → measured **slower** end-to-end (6.1 s vs 4.3 s,
  `sepblur.rs:18-22`, `gpu_backend.rs:188-192`). Wiring it as-is is a
  known dead end; §3.4 is the resident variant.

## 2. Cost model (all numbers from BENCH.md run B, 3× 800×1100 = 0.88 MP)

| stage (CPU) | ms / 3 pp | share of stage-sum¹ | ms/MP |
|---|---|---|---|
| focus | 51.8 | 5.6% | 19.6 |
| chromatic | 83.8 | 9.1% (matches `--skip-chromatic` help "~9%") | 31.7 |
| noise (ref.) | 140.2 | 15.2% | — |

¹ Stage sums overlap across worker threads (wall 414 ms < sum 921 ms);
shares are the repo-consistent unit — use them, not linear MP
extrapolation (see §5).

GPU blur tap counts, single `(2r+1)²` vs separable `2(2r+1)`, `r=ceil(3σ)`:

| σ | 0.5 | 0.9 | 1.2 | 1.5 | 2.4 | 3.0 (tilt max) |
|---|---|---|---|---|---|---|
| r | 2 | 3 | 4 | 5 | 8 | 9 |
| single | 25 | 49 | 81 | 121 | 289 | 361 |
| sep | 10 | 14 | 18 | 22 | 34 | 38 |
| ratio | 2.5× | 3.5× | 4.5× | 5.5× | 8.5× | 9.5× |

Direct probe (release, 800×1100, warmed): single-pass `blur` 2.7 ms vs
`blur_sep` 5.1–5.2 ms per call, **flat across σ** → transfer-bound at
bench size; tap savings pay only in compute-bound regimes (large σ /
full pages).

## 3. Proposed swaps

### Swap 1 — CPU CA: single-channel resample (exact, do first)

Sample only what is kept: R at the inward coord (4 taps), B at the
outward coord (4 taps), G copied. Same float ops for kept channels →
**bit-identical output**.
- Arithmetic: 24 → 8 channel-taps/px (−67%); float reads 24 → 8/px
  (−67%). Loop overhead + `clone()` remain → stage −60…−70%.
- Gain: ≈ −6% of total CPU (0.65 × 9.1% share).
- Fidelity: zero risk (bit-exact). F1 gate passes by construction.
- Determinism: unchanged — same knobs, same draws, pure function.
- Effort: ~20 lines in the `ca_px > 0.05` block.

### Swap 2 — CPU CA: fuse fringing into the capture downscale (biggest CA win)

Stage 6b (`main.rs:1452-1467`) already resamples the whole image with a
Triangle filter at `scale ∈ [scale_min·0.975, 1]`. Compose the radial
R/B offsets into that grid (3 sampling grids, one pass) instead of a
full-res CA pass + a downscale pass.
- Arithmetic: −100% of the CA pass whenever downscale runs (P ≈ 1;
  `scale == 1.0` exactly is measure-zero; fall back to Swap 1 there).
- Gain: ≈ −9% of total CPU (the whole CA share).
- Fidelity: LOW risk, not zero — bytes change (Triangle+shift ≠
  bilinear-then-Triangle). But the repo's own ablation already shows
  **full CA removal** is erased by Otsu (`--skip-chromatic` help), so a
  slightly re-filtered CA survives the F1 ≥ 0.95 gate with large margin.
  Confirm with `ablate.rs` (exact-CA vs fused-CA, expect ΔF1 < 0.001).
- Determinism: stream-preserving — scales already drawn; no new draws,
  pure function of `(buf, ca_px, scale_x, scale_y)`.
- Effort: moderate — hand-rolled Triangle resample with per-channel
  shifted grids (can't reuse `imageops::resize`); params unchanged.

### Swap 3 — CPU focus: native f32 multi-threaded box blur, drop u8 round-trip

Replace `vec_to_image → imageops::blur → collect` (+ tilt `bb` alloc and
blend sweep) with an in-place f32 implementation: replicate
`boxes_for_gauss(σ, 3)` widths exactly, 3× (H+V) sliding-window passes
over two ping-pong f32 buffers, tilt smoothstep fused into the final
write-back sweep, row/column bands via the existing `thread::scope`.
- Arithmetic: removes 2 full-buffer cvt sweeps + transient/​`bb` allocs
  (~100 MB traffic each at full page) and parallelises the 6 sweeps over
  8+C cores. Memory traffic/MP falls from ~300 MB to ~72 MB (6 f32
  sweeps); measured stage throughput today is ~2 GB/s vs attainable
  >20 GB/s on this box. → stage −60…−80%.
- Gain: ≈ −3.5…−4.5% of total CPU (0.7 × 5.6% share). Flat in σ (box
  cost is O(1)/px) — unlike GPU blur, no large-σ blowup to fix.
- Fidelity: IMPROVES precision (removes the systematic −0.5 LSB u8
  truncation bias pre-blur). Optional ladder, each rung gated by the
  F1 ≥ 0.95 ablation: n=3→2 (−33% kernel, triangular approx), n=2→1
  (−67% kernel; single box = flat-top **bokeh-box**, the closest cheap
  disc profile — stroke-merging preserved by construction within
  radius w/2, only the soft rolloff changes). Ladder matters only at
  σ > 1.5; at typical σ ≤ 1 boxes are ≤3 px and the kernel is already ~free.
- Determinism: preserved — same `tilt/blur_sigma` draws, widths derived
  deterministically (replicate the odd-rounding in `boxes_for_gauss`),
  disjoint bands ⇒ thread-count-independent bytes. New baseline bytes
  (u8-quant removal) — re-baseline golden outputs once.
- Effort: moderate (~150 lines, std-only, no new deps — orchestrator
  rule unaffected since this is a stage crate).

### Swap 4 — GPU blur: resident-chain separable pass (shared device, in-submit)

Re-implement H+V as **two dispatches inside `chain_full`'s single
submit** over the resident ping-pong buffers (not `sepblur.rs`'s
own-device + 2 round-trips — that path is proven slower). Tilt blend
stays in the V pass (center sharp tap already resident).
- Arithmetic: per-pixel MACs (2r+1)² → 2(2r+1): 4.5× @ σ=1.2
  (typical s=1), 8.5× @ σ=2.4, 9.5× @ tilt max. Zero extra transfers.
- Gain: end-to-end ≈ nil at bench size (transfer-bound, 2.7 ms flat) —
  this buys headroom in the compute-bound regime (full pages, s≈1,
  tilt branch) and shrinks chain2's dominant kernel. Do not expect a
  10-page wall-clock move; do expect the blur dispatch to stop scaling
  with σ².
- Fidelity: u8 diff ≤ 1 vs single-pass already proven
  (`sepblur_matches_current_gpu_blur`); F1 ≥ 0.95 survival certain.
  Requires relaxing the chain triple-proof from bit-exact to ≤1 LSB
  for the blur pass (uniform-mode bit-exactness claim moves to the
  H+V composition within 1 ulp).
- Determinism: unchanged per-backend determinism (pure function of
  input + σ; GPU hash streams untouched).
- Effort: moderate — needs shared-device plumbing + params/knob wiring
  (the known open item in AGENTS.md).

GPU CA needs no swap: already one pass, 2×4 taps; transfer-bound.

## 4. Validation protocol (per swap, before merge)

1. `cargo run --release -p photo-degrade` over the canonical 10-page
   set, exact vs swap, same seed: assert determinism (two runs
   bit-identical) + record `PHOTO_DEGRADE_TIMING=1` stage deltas.
2. `examples/ablate.rs` (downscale → luma → Otsu, ink-F1 vs clean) on
   both outputs. Gate: **swap ink-F1 ≥ 0.95 absolute AND ΔF1 vs exact
   < 0.005**. Precedent floor: existing ablations hold >0.993.
3. Stroke-merge check for Swap 3 ladder rungs: staff-line gap histogram
   before/after — merging radius must match within 1 px at the rung's
   box width.
4. Swap 4: extend `sepblur` parity test to the in-chain H+V
   (gradient + seeded textures, σ ∈ {0.8, 1.5, 2.5}, u8 ≤ 1) + rerun
   `bench-harness/run-bench.sh` for the transfer-bound confirmation.

Recommended order: Swap 1 (exact, trivial) → Swap 3 (largest CPU
absolute) → Swap 2 (largest CA, subsumes Swap 1 when downscale runs) →
Swap 4 (headroom, no wall-clock promise at bench size).

## 5. Open measurement (do not assume)

Linear MP extrapolation of BENCH.md rates (31.7 CA / 19.6 focus ms/MP)
to 7.8 MP pages predicts ~400 ms/page for CA+focus alone, against the
repo's 5.4 s / 10 full pages (~540 ms/page total). One of the two
anchors is off-config (train-width? preset? thread overlap?). All gains
above are therefore stated in **stage-share %**, which is config-local
and trustworthy; convert to wall-clock only after a full-size
`run-bench.sh` on the canonical set.
