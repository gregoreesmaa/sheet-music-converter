# big10 baseline: photo-degrade CPU vs `--gpu` on 10 full-size pages

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(`cargo build --release --manifest-path data-gen/photo-degrade/Cargo.toml`).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG
(`ds0001-1..3`, `ds0002-1..7`). Flags: `--format jpeg`, defaults otherwise
(seed 0, strength 0.5, suffix `_degraded`). Same flags as the 10:43
`bench10/bigcpu` + `bench10/biggpu` runs, so outputs are directly comparable.

## Exact commands (from repo root, `cmd /c` so stderr lands clean)

```bat
set PHOTO_DEGRADE_TIMING=1 && data-gen\photo-degrade\target\release\photo-degrade.exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg [--gpu] > NUL 2> <warmup.log>
```

untimed warmup (GPU pipeline compile + page cache), then the timed run:

```bat
set PHOTO_DEGRADE_TIMING=1 && data-gen\photo-degrade\target\release\photo-degrade.exe --input tmp-train/bench10/biginput --out-dir tmp-train/bench-harness/runs/big10-cpu --format jpeg > NUL 2> tmp-train/bench-harness/runs/big10-cpu-timing.log
set PHOTO_DEGRADE_TIMING=1 && data-gen\photo-degrade\target\release\photo-degrade.exe --input tmp-train/bench10/biginput --out-dir tmp-train/bench-harness/runs/big10-gpu --format jpeg --gpu > NUL 2> tmp-train/bench-harness/runs/big10-gpu-timing.log
```

Wall clock: .NET `Stopwatch` around the measured invocation (build excluded).
Per-stage sums: `stage <name>: <ms> ms` ticks from the timing log, summed
across the 10 files (each stage n=10; 180 tick lines per log).

## Result

| backend | wall | out dir | timing log |
|---------|------|---------|------------|
| cpu | 4803.5 ms | `runs/big10-cpu/` (10 jpg + 10 params json) | `runs/big10-cpu-timing.log` |
| `--gpu` | 4527.4 ms | `runs/big10-gpu/` (10 jpg + 10 params json) | `runs/big10-gpu-timing.log` |

Per-stage sums across the 10 pages (ms):

| stage | cpu | gpu |
|-------|-----|-----|
| load+maxwidth | 513.1 | 523.0 |
| paper-grain | 4823.7 | 3790.1 |
| paper-aging | 2327.2 | 2221.5 |
| ink | 2952.6 | 2168.0 |
| bend | 2698.4 | 1.1 |
| perspective | 2371.2 | 3058.8 |
| framing | 455.4 | 553.9 |
| rotation | 2621.3 | 4130.4 |
| artifacts | 390.2 | 479.9 |
| wear | 1592.4 | 1463.1 |
| lens | 1.0 | 1.0 |
| focus | 2858.4 | 3671.5 |
| lighting | 682.1 | 3725.7 |
| chromatic | 3612.1 | 1.1 |
| capture | 2201.2 | 2123.5 |
| noise | 5447.0 | 2658.3 |
| downscale | 2844.2 | 2845.4 |
| jpeg | 1285.3 | 1030.1 |

GPU fuses bend and chromatic (`bend`/`chromatic` ticks ~1 ms, matching the
existing `bench10/fusedgpu-timing.log` pattern); the remaining GPU-resident
stage ticks report full stage time including host transfer/sync. Wall wins
by ~276 ms (5.7%) at this size — same direction as the known best
(fused GPU 4.3 s vs CPU 5.4–5.5 s).

## Determinism

Fresh `big10-cpu/ds0001-1_degraded.jpg` SHA-256
`F71376235D31C550FD39EC82BB6D4037E05B72E0369E5B8B18B8828EB7DAE58A`
matches the 10:43 `bench10/bigcpu` run bit-for-bit (same seed 0).

## Suites (same day, same tree)

- `cargo test -p degrade-gpu -- --test-threads=1` (debug): 28 passed,
  0 failed, 3 ignored — log `runs/degrade-gpu-tests.log`.
- `cargo test --release -p photo-degrade -- --test-threads=1`: 30 passed,
  0 failed, 0 ignored — log `runs/photo-degrade-tests.log`.
