# Algo research: faster bend + perspective warps

Date: 2026-10-25. Scope: stage-2 page bend (edge/spine/ripple) + stage-3
perspective warp in `data-gen/photo-degrade/src/main.rs`, their fused GPU
form (chain1: `ChainConfig{run_bend, run_persp}` via
`gpu_backend.rs:112` `chain()` on the shared device, kernels in
`data-gen/degrade-gpu/src/chain.rs`), and the bend-field notes in
`data-gen/photo-degrade/src/banks.rs:265-360`. Read-only research; no
source edits. All paths below are relative to the repo root.

## 1. Baseline cost model (measured + code-anatomy)

What the two stages do today (CPU path, `main.rs:603-760`):

- Bend (`main.rs:603-695`): one of three pull-warps sampled per file seed
  (`bend_roll`, `curl_side`, `curl_px = s*w*U(0.02..0.08)` at `main.rs:614`,
  gate `bend_active = curl_px > 0.25` at `main.rs:621`). Edge mode is a
  quadratic shift (no transcendentals; one `sin` per row for `along_wave`);
  spine mode evaluates `spine_map` (`main.rs:1706`, 1 `exp`/px) + shade;
  ripple mode evaluates 3 trig/px (`sin(p1)` twice for `ox` and `shade`,
  `cos(p2)` for `oy`) at full res. Each mode ends with one
  `sample_bilinear` (`main.rs:1941`, paper-tone BG `[246,243,236]`) +
  shade multiply + a full-frame `clamp_buf`.
- Perspective (`main.rs:697-760`): jittered-corner homography
  (`perspective_max_frac = s*0.07`, `main.rs:698`), closed-form 8x8 solve
  (`solve_homography`, `main.rs:1964`) + `invert_3x3` (`main.rs:2002`),
  shrink-to-fit clamp loop (`bleed = 0.004*min(w,h)`, `warp_fit_scale`,
  `warp_out_px`, `main.rs:717-737`), then a second full-frame pull-resample
  through `apply_h` (`main.rs:2023`, 9 mul + 1 div/px) + `sample_bilinear`
  + `clamp_buf`. Gate `persp_hinv.is_some()` (`main.rs:740-748`).
- So every file pays **two full-frame resamples**: `buf.clone()` (one
  66 MB memcpy at 5.5 Mpx working res), 2x bilinear (4 taps x 3 ch each),
  2x `clamp_buf`, i.e. ~4 full-frame read/write round-trips plus map math.
  Double bilinear also double-softens the page (unintended ~1 px blur).

Measured CPU anchor (`runs/big10-banks-fast.timing.log`, `tick!` at
`main.rs:521-529`, working res 1958x2835 = 5.55 Mpx from the run's params):

| stage | thread-sum /10 pages | per page | per px |
|---|---|---|---|
| bend | 2828 ms | ~283 ms | ~51 ns/px |
| perspective | 2373 ms | ~237 ms | ~43 ns/px |
| **joint** | **5201 ms** | **~520 ms** | **~94 ns/px, 17.7% of summed stage time** |

GPU anchor: delegated figure is **13.1% of wall jointly incl. fused GPU
chain1** (10 full pages, fused GPU 4.3-5.0 s end-to-end). Chain1 today is
*not* one warp: it is two dispatches in one submit (`chain.rs:750-767`,
`c-bend` = `CHAIN_BEND` at `chain.rs:140`, `c-persp` = `CHAIN_RESAMPLE`
at `chain.rs:58`) over resident ping-pong buffers, i.e. the round-trips
are gone but both full-frame resamples remain. Same is true of the legacy
`bend_persp` (`gpu.rs:1077`, bend->`mid`->persp, proven by
`bend_persp_matches_sequential`, `gpu.rs:2364`).

Related prior art in-tree: `BendField` (`banks.rs:265-360`,
`precompute_bend` at `banks.rs:282`, `apply_bend_field` at `banks.rs:339`,
parity test `bend_field_matches_direct_all_modes` at `banks.rs:578`) is
formula-identical to the stage-2 CPU loop but **not pipeline-wired** (same
tested-but-unwired status as `chain.rs`/`sparse.rs`/`sepblur.rs`). The
spine continuity test (`main.rs:2144`) pins the no-tear/no-fold-over
property any reimplementation must keep.

Hard constraints every proposal below respects:

- **Notation never leaves frame**: keep the `warp_fit_scale` clamp loop,
  the `bleed` sliver budget, and the paper-tone BG fill verbatim; keep the
  downstream frame-cut quiet-margin clamping (`frame_mode`/`frame_cut_px`
  law) untouched.
- **Determinism contract**: both warps consume **zero RNG draws during
  resampling** (all knobs pre-sampled from the shared ChaCha8 stream), so
  reworking the sampler changes no downstream draws. Pixel values will
  change (goldens regen); no new params flag is needed unless the shared
  draw sequence changes (none of P1-P3 do). Cross-backend bit-equality
  already ends at stage 1 by design, so GPU-only numeric shifts are
  contract-clean (recorded under the existing `backend` params field).

## 2. Proposals (ranked)

### P1 (top pick): single-pass analytic composition - one bilinear instead of two

What: both stages are pull-warps, so their composition is a pull-warp with
no inversion needed. For each dst pixel: `(u,v) = Hinv(x,y)`, then
`(sx,sy,shade) = BendMap(u,v)` evaluated at the *fractional* `(u,v)`
(the bend formulas are analytic and smooth, so fractional eval is exact),
one `sample_bilinear`, multiply shade, done. Shade must be evaluated at
the intermediate `(u,v)`, not `(x,y)` - that preserves today's draw order
(bend shading in bend space, then perspective resamples the shaded page).
CPU: replace the two loops (`main.rs:653-694`, `main.rs:747-760`) with one
loop + one `clamp_buf`, no `buf.clone()`. GPU: merge `CHAIN_BEND` +
`CHAIN_RESAMPLE` into one kernel (bend math, then `persp_inv` applied to
the bent coords... careful, order is bend-first: composed sample coord is
`BendMap(Hinv(x,y))`, i.e. apply `persp_inv` first, feed the result into
the bend block, keep the paper-tone `tap`).

- Expected gain: today joint = 2M + 2B where M = map math, B =
  bilinear + frame traffic + clamp of one pass. Composed = (M_bend +
  M_persp) + 1B, i.e. roughly **one pass eliminated**. CPU: joint
  ~520 ms/page -> ~300-330 ms/page (**~35-40% off the joint budget**,
  ~6-7% of summed stage time), from killing one clone memcpy, one
  bilinear (~40% of each pass), one clamp pass. GPU chain1: 2 dispatches
  -> 1, resident traffic 2x133 MB -> 1x133 MB per file at 5.5 Mpx
  (104 MB/frame x 2 at 8.7 Mpx full-res); chain1 time **-30-40%**,
  wall **-4-5%** on top of the current fused baseline. Bonus: output is
  *sharper* (single bilinear) - removes unintended double-softening.
- Fidelity risk: **low, and directionally positive**. Same inverse map
  (same gates, same sliver, same BG), so notation containment is
  unchanged by construction. Pixel diffs concentrate on high-contrast
  edges (staff lines get crisper - closer to the source render);
  bound: removing one bilinear pass changes edge pixels by up to a few
  LSB, flat areas bit-near-identical. Labels stay valid (geometry
  unchanged; only the resampling kernel count changes).
- Determinism: **clean**. No RNG draws added/removed; same knobs in,
  bit-identical across reruns on each backend. Goldens regen once.
  Parity tests to add: composed-vs-sequential CPU (mirror
  `bend_field_matches_direct_all_modes`), and GPU composed vs
  `chain(run_bend, run_persp)` bit-exact (mirror `chained_is_bit_exact`).
- Work: ~60 lines CPU + one merged WGSL kernel with the same 16-float
  `prm` packing convention; keep `CHAIN_BEND`/`CHAIN_RESAMPLE` for the
  `run_bend`-only / `run_persp`-only gate cases (skip-composition when
  only one gate fires - zero behavior change there).

### P2: coarse-mesh bend field (stride-8 map eval + bilinear field upsample) - CPU

What: the bend displacement `(sx, sy, shade)` is smooth in all three
modes, so evaluate the analytic map on a coarse grid (stride 8) and
bilinearly interpolate the field to full res, then one bilinear image
sample per pixel. This is the runtime version of the already-parity-tested
`BendField` idea (`banks.rs:265`): `precompute_bend` on a
`(w/8+1)x(h/8+1)` grid (~87k nodes at 5.5 Mpx vs 5.5M evals, **64x fewer
transcendentals**) + cheap per-px field lerp (~12 flops). Stacks with P1:
mesh only the bend part of the composed map (perspective `apply_h` is
9 MADs + div - keep it exact, it is already cheap). Freebie in the same
edit: ripple mode computes `sin(p1)` twice per px (for `ox` and `shade`,
`main.rs:663-666`) - hoist to one (saves 1 trig/px even without meshing).

- Expected gain: transcendentals dominate spine (1 `exp`/px) and ripple
  (3 trig/px) passes; at ~25-40 cycles each vs ~150 cycles/px measured,
  meshing removes ~80-90% of map-math cost while image sampling is
  untouched. Bend stage **-40-60%** (~283 -> ~115-170 ms/page; edge mode
  gains least - it has no per-px transcendentals, ~-15% from field-lerp
  vs direct quad eval). Standalone: joint **-20-30%**. With P1 (mesh the
  composed map): joint ~520 -> ~180-220 ms/page, **~60% off joint**,
  ~10% of summed stage time.
- Fidelity risk: **low, bounded analytically**. Interpolation error <=
  h^2/8 * max|f''|: worst case is spine at narrowest `spine_w = 0.03W`
  (~60-75 px sigma): f'' ~ 0.006 px/px^2 -> stride-8 error **<= ~0.05 px**;
  ripple (wavelength >= W/2.5 ~ 800 px) and edge (quadratic) are ~0.001 px.
  Staff lines are ~3-5 px wide at full res; the sliver budget is ~10 px.
  Monotonicity (no tear/fold-over, `main.rs:2144`) holds because the grid
  resolves the field curvature (stride 8 << sigma 60 px); re-assert with a
  stride-8 variant of the continuity test.
- Determinism: **clean** (pure function of already-sampled knobs; no
  stream change). Values shift by gradient x <=0.05 px - small but
  nonzero, so goldens regen; assert a max-abs-diff bound vs direct in the
  parity test instead of bit-equality (same pattern as the statistical
  bank tests, but here the bound is analytic, not statistical).
- Work: ~50 lines (grid precompute + lerp apply) + parity/bound test all
  three modes. Stride 8 is the sweet spot; stride 16 pushes spine error
  toward ~0.2 px - too close to thin staff strokes, do not go there.

### P3: GPU fragment-shader map + hardware bilinear fetch (follow-up, GPU-only)

What: keep the per-pixel inverse-map evaluation at full fp32 precision in
a fragment/compute shader (i.e. P1's composed map), but replace the
manual 4-tap bilinear (`tap`+lerp in `CHAIN_BEND`/`CHAIN_RESAMPLE`) with a
single hardware-filtered texture fetch. Concretely: upload the frame once
as RGBA8 (or RGBA16F if the f32 headroom is needed for the blur-stage
sharing), evaluate `BendMap(Hinv(x,y))` per pixel in fp32, one
`textureSample`. What NOT to do: the vertex-shader/interpolator variant
(evaluating the map at tessellated-grid vertices and letting the
rasterizer interpolate) - interpolator precision and curvature across
128-px quads near the spine gutter reintroduce P2-style error without
P2'sCPU-side bound control, and float-filterable texture support
(R32F is *not* filterable under WebGPU; RGBA16F/8 norm are) forces a
format change anyway. The fragment-eval + hw-fetch form keeps fp32 coords
and only swaps the tap math.

- Expected gain: removes ~30 flops/px of manual tap+lerp ALU and halves
  upload bandwidth with RGBA8 (26 MB vs 104 MB/frame at 8.7 Mpx).
  Chain1 **-30-50%**, wall **-4-6%** - but this is on top of P1-GPU, and
  P1-GPU already takes half the prize with a two-line shader concat, so
  P3 is strictly a follow-up.
- Fidelity risk: **medium**. RGBA8 photography quantizes taps to 1/255
  (+/-0.5 LSB vs the f32 path) - invisible to training but breaks
  bit-exact CPU parity tests for the warp stages; needs border-color =
  paper tone or a kept bounds-check branch for the BG fill. Notation
  containment unchanged (identical map + gates).
- Determinism: **contract-clean but weaker in practice**. Same-seed
  cross-backend equality already ends at stage 1 by design, and texture
  filtering is deterministic per device/driver - but it can differ
  across GPU vendors where compute-shader math does not. The resident
  `chain.rs` bit-exactness proofs (`chained_is_bit_exact`) would need a
  per-format tolerance tier for this path. Prefer RGBA16F if the two
  extra bytes/px are affordable - keeps rounding at ~1e-3 LSB.
- Work: new texture-upload path + render/compute-texture pipeline beside
  `GpuContext::chain_full` (`gpu.rs:742`); device-capability gate with
  CPU-chain fallback. Only worth it if chain1 is still visible in
  profiles after P1-GPU.

### P4 (considered, do NOT pursue): forward splatting

What: scatter each source pixel forward through `BendMap`/`H` into the
dst canvas, then fill holes. Rejected - pull-composition (P1) strictly
dominates it:

- No work saved: same N map evaluations plus a hole-fill pass plus
  atomic/scatter overhead on GPU; the two-pass cost P1 removes is
  replaced by scatter + fill cost of the same order.
- Determinism-killer: spine squeeze creates overlaps (accumulation order
  matters) and edge-curl stretch creates sub-pixel gaps; deterministic
  accumulation needs atomics with nondeterministic thread order on GPU -
  directly violates the bit-identical-per-backend contract, with no
  compensating win.
- Fidelity anti-win: hole-fill interpolation lands exactly on stretched
  staff lines - the one place blur is unacceptable - while today's pull
  model with paper-tone BG is provably notation-safe. The
  shrink-to-fit/sliver gate machinery (`main.rs:717-737`) is written for
  pull sampling and would need re-derivation.

## 3. Recommended order + verification

1. P1 CPU (one loop, no clone) with composed-vs-sequential parity test;
   rename/keep stage ticks (`bend`, `perspective`) so `*.timing.log`
   history stays comparable - or emit both sub-timings under one tick.
2. P1 GPU (merged kernel, same `prm` packing, both single-gate
   fallbacks intact); extend the `chained_is_bit_exact` proof.
3. P2 CPU mesh on the composed bend term + stride-8 continuity test;
   analytic error bound in the test comment.
4. P3 only if profiles still show chain1 after 1-3.

Every step re-runs: `cargo test -p photo-degrade` (bend/persp/warp-fit
tests at `main.rs:2073,2236,2446`), `cargo test -p degrade-gpu`
(bit-exactness + fusions), one `big10` rerun comparing
`warp_fit_scale`/`warp_out_px`/`frame_*` params (must be identical -
gates untouched) and pixel diffs (expect: P1 confined to edges,
<= few LSB; P2 <= analytic bound), plus the converter ingest gate
(`from-degraded10.toml`, PASS 10/10) to confirm training-label safety.
