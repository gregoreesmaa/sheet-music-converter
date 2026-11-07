# big10-fused-gpu2: GPU slowdown fix verification on 10 full pages

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER,
driver 610.88, CUDA 13.3. Binary:
`data-gen/photo-degrade/target/release/photo-degrade.exe`
(fresh release build from this tree, this session; one pre-existing `tick!`
unused-assignment warning only).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG
(`ds0001-1..3`, `ds0002-1..7`). Flags: `--format jpeg`, defaults
(seed 0, strength 0.5, suffix `_degraded`) — same as all prior baselines,
outputs directly comparable.

## Exact commands (from repo root, PowerShell)

```powershell
$env:Path += ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64'
$env:PHOTO_DEGRADE_TIMING = '1'
$exe = 'data-gen/photo-degrade/target/release/photo-degrade.exe'
& $exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg --gpu > $null 2> <warmup.log>
$m = Measure-Command { & $exe --input tmp-train/bench10/biginput --out-dir runs/big10-fused-gpu2 --format jpeg --gpu 2> runs/big10-fused-gpu2-timing.log }
```

Untimed warmup per backend, then one timed measured run. Wall clock:
`Measure-Command` (build excluded). Per-stage sums: `stage <name>: <ms>`
ticks summed over the 10 files (each stage n=10, except `load+maxwidth`
n=11 — the known extra-tick anomaly, unchanged).

## Root cause (one systematic pathology, as suspected)

All four slow stages were exactly the four live GPU round-trips per file
(`grain`, `chain1` under `perspective`, `chain2` under `noise`, `affine`
under `downscale`); the fused-idle stages stayed ~0. Micro-bench on a
2481x3507 buffer (temporary `degrade-gpu` example, since removed):

| case | wall |
|------|------|
| grain single-thread | ~64 ms steady (~304 ms first call: one-time pipeline compile) |
| chain bend+persp single-thread | ~75 ms |
| chain blur+light+ca+noise single-thread | ~71 ms |
| affine single-thread | ~83 ms |
| grain, 10 threads, shared `GpuContext` | 4.73 s (zero speedup: fully serialized AND inflated) |
| mixed grain+chain1+chain2+affine x10 threads, shared | **30.88 s** (reproduces the 32.9 s production wall) |
| same mixed x10 threads with a `Mutex` around each GPU call | **2.33 s** |

So: single calls were always fast (~70 ms); concurrent
submit + `map_async` + `device.poll(wait_indefinitely)` from 10 worker
threads on the one shared wgpu Device (Vulkan, RTX 4080 SUPER) convoyed
catastrophically — every call inflated ~10x, and the convoy worsened as
threads piled on (production grain ticks ramped 1.7 s -> 6.2 s across
files). Not 4 independent slowdowns, not kernel math: one sharing
pathology. The new kernels (affine fuse, IH4+PCG grain/noise, resident
chain) are innocent — their math is untouched by this fix.

## Fix (wiring only, no algorithm change)

- `data-gen/photo-degrade/src/gpu_backend.rs`: `Gpu` now holds
  `Mutex<GpuContext>`; every device-touching method (`grain`, `chain`,
  `blur`, `affine`, plus the test-only single-call entries) goes through
  a `lock()` guard, serializing whole round-trips across threads. CPU
  stages still run in parallel; pixels are untouched (per-file seeds), so
  outputs are bit-identical to uncontended execution — only wait time
  changes. Single-file service time after fix: grain 86 ms,
  perspective/chain1 79 ms, noise/chain2 74 ms, downscale/affine 53 ms
  (~292 ms GPU per file, matching the micro-bench).
- `data-gen/photo-degrade/src/main.rs` warmup: one tiny dispatch per
  `--gpu` entry point (`grain`, full `chain` with all stages on,
  `affine`) so the timed region measures steady state — wgpu compiles
  each pipeline lazily on first use, and the old `blur`-only warmup left
  11 pipelines to compile inside the timed region, serialized on the
  gate. (`Gpu::blur` is now test-only like the other single-call entries;
  release build is back to the one pre-existing `tick!` warning.)

## Result — VERDICT: GPU path unblocked (3.69 s vs 3.50 s best, +5%)

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| `--gpu`, fixed build (this run) | 3694.6 | `runs/big10-fused-gpu2/` (10 jpg + 10 json) | `runs/big10-fused-gpu2-timing.log` |
| `--gpu` best (pre-builder, nvjpeg-gpu2) | 3501.7 | `runs/big10-nvjpeg-gpu2/` | `runs/big10-nvjpeg-gpu2-timing.log` |
| `--gpu`, fused build before fix | 32908.2 | `runs/big10-fused-gpu/` | `runs/big10-fused-gpu-timing.log` |

Per-stage thread-time sums over the 10 pages, fixed `--gpu` vs best (ms):

| stage | fixed `--gpu` | best `--gpu` |
|-------|---------------|--------------|
| load+maxwidth | 830.5 | 575.5 |
| paper-grain | 3845.0 | 3636.3 |
| paper-aging | 2750.8 | 2300.6 |
| ink | 1627.9 | 2299.9 |
| bend | 1.0 | 0.9 |
| perspective | 4011.8 | 3176.6 |
| framing | 110.0 | 391.8 |
| rotation | 375.4 | 2843.9 |
| artifacts | 385.6 | 470.2 |
| wear | 1132.3 | 1555.9 |
| lens | 1.0 | 1.2 |
| focus | 0.6 | 0.8 |
| lighting | 1.6 | 0.9 |
| chromatic | 0.5 | 0.5 |
| capture | 2522.6 | 2275.1 |
| noise | 4772.4 | 2129.1 |
| downscale | 4280.6 | 2861.2 |
| jpeg | 630.2 | 758.9 |

Reading: GPU-stage sums now include mutex queue time (thread-time, not
service time), so they read higher than best even though service is at
hardware speed — wall is the honest comparator: 3.69 s vs 3.50 s. The
+193 ms residual sits inside the known CPU-side overhead the fused build
added on the CPU path too (+554 ms wall, F-A warp-loop/BBoxAcc/presize —
CPU-crew item, shared code, not GPU). `jpeg` is back to normal (630 ms;
nvJPEG-on-CUDA was also a contention victim before).

## Suites (same tree, same day)

- `cargo test --release -p degrade-gpu --lib -- --test-threads=2`
  (run as `cargo test --release --lib` in `data-gen/degrade-gpu`;
  no workspace root): **43 passed, 0 failed, 3 ignored — green.**
  No test added, none extended.
- `cargo test --release` in `data-gen/photo-degrade` (`--test-threads=1`,
  CUDA `bin\x64` on PATH or the binary aborts with
  `STATUS_DLL_NOT_FOUND`): **63 passed, 0 failed, 1 ignored — green**
  (was 62 passed / 1 failed / 1 ignored).
- Correctness: `ds0001-1_degraded.jpg` inspected — crisp notation,
  realistic grain/warp/lighting/tape/crease, every staff/notehead/lyric
  readable; no `*.tmp` leftovers. Params: `backend: "gpu"`,
  `rot_scale_fused: true`, `codec: "nvjpeg"`.

## The `chain_path_stays_within_dims_and_cut_law` failure (fixed, CPU-crew note)

Root cause is **not** in GPU dims handling — the affine/canvas math is
proven by `rotscale_frame_dims_match_legacy_truncation`, and a
single-file `--gpu` run reproduces bits deterministically. The old
assertion (cross-backend exact dims without downscale) was
over-contracted: knob streams diverge at stage 1 by design (CPU ChaCha vs
GPU hash), so framing pads/cuts and rotation legitimately differ (seed 1:
CPU 69x68 vs GPU 74x74, both arithmetically correct from their own
knobs). During this session the test was concurrently redesigned to a
per-backend dims law (`expected_test_dims` recomputes framed dims +
rotation canvas + truncating downscale from each run's own records);
that redesign arrived with the `#[test]` attribute stranded on the
helper (which takes args — test-profile compile error) and missing on
the real test. Repair: moved the attribute onto
`chain_path_stays_within_dims_and_cut_law`, left the new law and helper
intact. Test now passes. No GPU-dims change was needed or made.
