# Algo research: faster rotation + downscale in photo-degrade

Date: 2026-10-25. Scope: stages 3a (rotation, `main.rs:893-942`) and 6b
(capture downscale, `main.rs:1452-1469`) on the `--train-width 1024` path.
Read-only study; no source touched. All line refs vs current
`data-gen/photo-degrade/src/main.rs` (2693 lines) / `gpu_backend.rs`.

## 1. What the code does today (train path, defaults)

- Pre-degrade: one Triangle `imageops::resize` 2480x3505 -> 1024x~1447
  (`main.rs:493-509`). k = 0.4129.
- Rotation: uniform deg in [-10, 10] x strength; skip if |deg| <= 0.05.
  Canvas expands with ceil (`w2 = w.cs + h.sn`, `main.rs:905-910`); per-pixel
  inverse-map + `sample_bilinear` (4 taps x 3 ch, per-channel closure,
  branchy OOB check, `main.rs:1941-1961`), DESK fill `[25,25,30]`.
  Fresh `rot` alloc + `mem::take` of source.
- Downscale 6b (defaults `scale_min = 0.5`, `main.rs:75-76`): uniform base in
  [0.5, 1] (mean 0.75) +/-2.5% per axis, then **f32 -> u8 -> Triangle ->
  f32 round-trip** (`vec_to_image`, `main.rs:1462-1466`): clamp+cast pass +
  u8 alloc, `imageops::resize` Triangle (already separable two-pass in
  image 0.25), `flat_map` back to f32. ~4 full-image passes, 2 scratch allocs.
- RNG: rotation consumes 1 draw (`rotation_deg`), 6b consumes 3
  (base, x-var, y-var). Pixel loops themselves draw nothing here.
- GPU (`--gpu`): rotation via `g.resample` bilinear (`rotation_frame`
  inverse matrix, `gpu_backend.rs:297-317`); **downscale stays CPU Triangle
  by design** (`gpu_backend.rs:14-15`).

## 2. Cost baseline (measured, `runs/big10-train1024.md` table)

10 pages, per-stage CPU sums: rotation 397.7 ms, downscale 385.4 ms =>
**~39.8 + ~38.5 = ~78 ms/file**, ~12% of summed stage time (6435 ms).
Wall 924 ms via ~7x file-level threading (`available_parallelism` chunking,
`main.rs:229-241`).

Geometry at train res (1024x1447 in, mean |deg| = 5 deg): rotated canvas
~1146x1530 ~= 1.75M px (+18% over input; +36% worst-case at 10 deg,
1261x1603 = 2.02M px). Fused-6b output at mean scale 0.75 is ~0.98M px.
Current two-stage writes 1.75M bilinear px + 0.98M Triangle px = ~2.73M
filtered px per file, plus the u8 round-trip passes.

Throughput caveat: file threads already saturate the 8C/16T box, so only
**total-work reduction** moves wall. Latency-hiding tricks (intra-file
`thread::scope`, rayon) change nothing at 10-file throughput. Ranked below
by work removed.

## 3. Proposal A (recommend): fuse rotation + 6b downscale into one affine resample — ~72% off the two stages, ~8.7% wall

Compose the inverse maps once per file: `M_inv = R_inv . S_inv` (existing
`rotation_frame()` gives `R_inv`; append divide-by-scale). Output dims are
exactly what the pipeline computes today (ceil-expanded canvas, then
`scale_x/y` truncation) — computable without rendering the intermediate,
so `rotation_deg/scale_x/scale_y` params and their draw order are unchanged.
Render `(nw, nh)` directly with one bilinear tap per output px into the
**pre-rotation** buffer.

Arithmetic (mean case): today 1.75M px x 12 ch-taps (bilinear) + 0.98M px x
~22 ch-taps (Triangle, support ~2/0.75 per pass, two passes) ~= ~42.5M
tap-ops. Fused: 0.98M px x 12 = ~11.8M tap-ops (**~3.6x fewer**), and the two
big allocs + `vec_to_image`/`flat_map` passes disappear. 783 ms sum ->
~220 ms; **wall -8.7%** (563/6435). Worst-case angle (10 deg) gains more
(+36% canvas never materializes).

- Fidelity (wash constraint): single bilinear is *sharper* than the current
  bilinear-then-Triangle stack — one interpolation instead of two, so thin
  staff lines keep more contrast. Directionally helps the documented wash
  (center-crop ink 1.9% train vs 3.7% downscaled-full control): expect ink%
  to rise slightly toward control, never the reverse. Residual risk is mild
  extra aliasing (no Triangle prefilter); at <=10 deg + 0.5-1.0x scale this
  is sub-LSB shimmer, verifiable.
- Determinism: pure function of the same 4 draws in the same order; ChaCha
  stream bit-identical downstream. Pixel values change (one-time golden-SHA
  re-baseline). Keep `|deg|<=0.05` skip, DESK fill, ceil math untouched.
- Validation: `cmpbin` Otsu ink-F1 >= 0.98 vs current train outputs, center
  ink% >= 1.9%, converter gate (zero-pages = 0, staff_space ~4.1 px),
  `framing_never_cuts_notation_at_train_res` + GPU-parity tests green.

## 4. Proposal B (recommend, alone or under A): f32-direct separable Triangle for 6b — ~40-50% off downscale, ~3% wall

`imageops::resize` is already separable; the waste is the **u8 detour**.
Hand-roll the same two-pass Triangle weights directly on the f32 working
buffer (weights are public filter math; ~60 lines, test vs `imageops` on a
ramp image to <=1 LSB). Kills the clamp+cast pass, the u8 alloc, and the
`flat_map` pass: downscale 38.5 -> ~20 ms/file (**wall ~-2.9%**). If A lands
first, B's remaining target is only the pre-degrade resample (8.4 ms/file,
~-0.5% wall) — still worth it as cleanup since the helper is shared.

- Fidelity: strictly *more* accurate (no 8-bit quantization between
  rotation and downscale; sub-LSB ink survives). Wash-neutral to slightly
  positive. Zero filter-shape change by construction.
- Determinism: LSB-level pixel change vs u8 path (re-baseline); RNG
  untouched — resize draws nothing. Keep weight normalization exact
  (rows sum to 1.0 in f32) so DC gain is bit-stable across widths.

## 5. Proposal C (follow-up, `--gpu` only): fused rotate+downscale on texture units — rot+ds to ~25% of CPU cost under `--gpu`

Extend the existing `g.resample` bilinear kernel with the composed matrix
from A (same shared helper): one dispatch, output directly at `(nw, nh)`.
Small-input probe (`BENCH.md`): rotation GPU 11.6 vs CPU 50.7 ms (**4.4x**);
fused additionally saves a full round-trip of the 1.75M-px intermediate
(1.75M x 3 x 4 B = 21 MB each way, ~2 ms @10 GB/s each). Train-res estimate:
rot+ds -> ~25% of CPU cost; **wall under `--gpu` -6-7%**. Removes the
documented wart that downscale stays CPU even with `--gpu`.

- Fidelity: GPU bilinear already LSB-differs from CPU (documented,
  `backend` param records it); fused-single-sample is sharper, same wash
  argument as A. No new fidelity class.
- Determinism: deterministic per backend (fixed workgroup math); cross-backend
  differs by design (hash-stream grain already guarantees that). Reuse
  `rotation_frame_matches_cpu_stage_formula`-style tests for the composed
  matrix (identity at deg=0/scale=1, corner-containment at extremes).
- Sequencing: do A first on CPU, then port the identical matrix to C. C
  alone helps nobody on the default CPU path.

## 6. Proposal D (negative result — do NOT do): direct-to-target-size decode — ceiling ~1.3%, corpus-incompatible

`load+maxwidth` is 83.8 ms sum (**1.3%** of stage time, 8.4 ms/file): even a
zero-cost decoder saves <=1.3% wall. Worse, it cannot work here: all 10
bench10 inputs are PNG, and PNG filtering mandates full decode (no
scaled-decode exists); JPEG DCT-scale (1/2, 1/4, 1/8) exists only in
libjpeg-turbo, not in the `zune-jpeg` dep, and k = 0.41 matches no DCT
fraction (1/2-decode + 0.83x upscale = a second resample at worse quality).
Adding a dep + JPEG-only fast path for <=1.3% is negative value. The
equivalent cheap win is already shipped (single pre-resample, `main.rs:507`).

## 7. Recommendation order

1. **A** (fused affine, CPU): biggest wall cut, helps wash, RNG-clean.
2. **B** (f32 separable Triangle helper): small, strict-accuracy win;
   prerequisite-free, reusable for the pre-resample.
3. **C** (GPU fused port): only after A, reusing its matrix + tests.
4. **D**: rejected with arithmetic above; revisit only if inputs go JPEG
   AND `load+maxwidth` ever exceeds ~5% of profile.

Total realistic: A+B remove ~640 ms of 6435 ms stage-sum => **wall
~-10%** on the train path (~924 -> ~830 ms for 10 pages), CPU default path,
no new deps, `(seed, stage, key)` contract intact.
