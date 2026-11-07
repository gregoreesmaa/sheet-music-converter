# bench-harness: photo-degrade CPU vs `--gpu` baseline

Reproducible wall-clock methodology for the release `photo-degrade`
binary on small inputs. Rerun any time with:

```bash
bash tmp-train/bench-harness/run-bench.sh
```

`SEED` (default 7) and `BENCH_FORMAT` (default `jpeg`) are overridable.

## Methodology

- **Release binary only** (`cargo build --release -p photo-degrade`;
  pixel loops are 10–50x slower in debug).
- **Fixed inputs, flags, seed**: `inputs/*.png`, `--seed 7`,
  `--format jpeg`, default strength/scale knobs. Per-file seeds derive
  from the master seed, so outputs are bit-identical run to run
  (verified: two `--seed 7` runs of `page-a.png` give the same SHA-256,
  `720DD36C…01EAB`) regardless of thread count.
- **`PHOTO_DEGRADE_TIMING=1`** captures per-stage ms on stderr
  (`tick!` lines, one row per file per stage); the script sums each
  stage across the 3 pages with awk.
- **One untimed warmup per backend, then one timed measured run.**
  The warmup covers GPU pipeline compile + page cache. The `--gpu`
  binary additionally warms the separable-blur device in `run()` before
  the per-file ticks (see `Gpu::blur` call site), so the first file's
  focus tick measures steady state. Wall time comes from `date +%s%N`
  around the binary invocation (build excluded).
- **Inputs are small seeded equivalents, not the canonical set.**
  `seeds/*.musicxml` are three hand-written 2–3-measure scores
  (C major / D major / Bb bass-clef, mixed note values, a chord, a rest);
  `inputs/*.png` are 800x1100 renders via the repo's own tool:
  `score-render --renderer stub --width 800 --height 1100`.
  The canonical full-size 10-page set (`tmp-train/bench10/`) belongs to
  sibling work and was not touched; the final comparison against the
  known best (fused GPU 4.3 s vs CPU 5.4–5.5 s on the canonical set)
  happens at merge time.

## Machine

AMD Ryzen 7 7800X3D (8C/16T), NVIDIA GeForce RTX 4080 SUPER,
2026-10-25. Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`.

## Baseline (3 pages, 800x1100, seed 7, jpeg)

| run | cpu wall | gpu wall |
|-----|----------|----------|
| A (wired sepblur, no in-process warmup) | 431.4 ms | 746.9 ms |
| B (with in-process blur warmup) | 414.5 ms | 757.9 ms |

Per-stage sums across the 3 pages (ms), run B:

| stage | cpu | gpu |
|-------|-----|-----|
| load+maxwidth | 10.7 | 10.3 |
| paper-grain | 132.2 | 31.1 |
| paper-aging | 59.3 | 59.0 |
| ink | 64.9 | 66.2 |
| bend | 79.7 | 0.3 |
| perspective | 59.7 | 10.0 |
| framing | 7.3 | 9.7 |
| rotation | 50.7 | 11.6 |
| artifacts | 9.3 | 9.3 |
| wear | 25.5 | 24.0 |
| lens | 0.3 | 0.3 |
| focus | 51.8 | 27.4 |
| lighting | 15.6 | 17.4 |
| chromatic | 83.8 | 0.2 |
| capture | 53.9 | 53.7 |
| noise | 140.2 | 11.2 |
| downscale | 52.2 | 44.9 |
| jpeg | 39.0 | 29.0 |

Run A differed only in `focus/gpu` (567.1 ms: one-time separable-blur
device + pipeline init landing inside the first files' ticks); the
warmup moves that ~170 ms of fixed init out of the timed region.

### Reading the numbers

- GPU wins every dense stage it ports (bend 0.3 vs 79.7, noise 11.2 vs
  140.2, grain 31.1 vs 132.2, chromatic 0.2 vs 83.8, focus 27.4 vs 51.8)
  and ties the CPU-resident stages (ink, capture, wear, aging) as designed.
- GPU still loses **wall clock** (758 vs 415 ms) at this input size:
  fixed per-process GPU init (two devices + 11 pipeline compiles,
  untimed, outside the stage sums) dominates 3 small pages. The GPU
  advantage appears at training size; the merge-time check on the
  canonical 10-page set decides against the known best.
- Direct probe (release, 800x1100 seeded texture, warmed):
  single-pass `blur` 2.7 ms vs separable `blur_sep` 5.1–5.2 ms per call
  at σ = 0.8/1.5. Both are transfer-bound at these radii
  (2.7 ms flat across σ), so the extra host round-trip costs ~2.4 ms;
  the 2(2r+1)-vs-(2r+1)² tap saving only pays off in compute-bound
  regimes (large σ / full pages).

## Layout

- `run-bench.sh` — the harness (build, warmup + measured cpu/gpu passes, sums).
- `seeds/` — the three hand-written `.musicxml` inputs.
- `inputs/` — stub-rendered PNGs (+ score-render JSON sidecars).
- `runs/cpu-local/`, `runs/gpu-local/` — latest measured outputs
  (JPEGs + `*_params.json`) and `runs/{cpu,gpu}-timing.log` stage logs.
