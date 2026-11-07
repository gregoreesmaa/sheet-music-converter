# big10-fused: verify built speedups (CPU + `--gpu`) on 10 full pages

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER,
driver 610.88, CUDA 13.3. Binary:
`data-gen/photo-degrade/target/release/photo-degrade.exe`
(`cargo build --release --manifest-path data-gen/photo-degrade/Cargo.toml`,
fresh from this tree, `photo-degrade 0.1.0`; one pre-existing
`tick!` unused-assignment warning only).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG
(`ds0001-1..3`, `ds0002-1..7`). Flags: `--format jpeg`, defaults otherwise
(seed 0, strength 0.5, suffix `_degraded`) — same as all prior baselines,
outputs directly comparable.

## Exact commands (from repo root, PowerShell)

```powershell
$env:Path += ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64'
$env:PHOTO_DEGRADE_TIMING = '1'
$exe = 'D:\projects\sheet-music-converter\data-gen\photo-degrade\target\release\photo-degrade.exe'
& $exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg [--gpu] > $null 2> <warmup.log>
$m = Measure-Command { & $exe --input tmp-train/bench10/biginput --out-dir runs/big10-fused[--gpu] --format jpeg [--gpu] 2> runs/big10-fused[-gpu]-timing.log }
```

Untimed warmup per backend (GPU pipeline compile + page cache), then one timed
measured run. Wall clock: `Measure-Command` around the invocation (build
excluded). Per-stage sums: `stage <name>: <ms> ms` ticks summed over the
10 files (each stage n=10, except `load+maxwidth` n=11 — see anomaly note).

## Result — VERDICT: DO NOT SHIP the GPU path; CPU path slower than baseline

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu, fused build (this run) | 5357.9 | `runs/big10-fused/` | `runs/big10-fused-timing.log` |
| cpu baseline (pre-builder, subtask 0) | 4803.5 | `runs/big10-cpu/` | `runs/big10-cpu-timing.log` |
| `--gpu`, fused build, run 1 | 35393.6 | `runs/big10-fused-gpu/` (overwritten by run 2) | overwritten |
| `--gpu`, fused build, run 2 | 32908.2 | `runs/big10-fused-gpu/` (10 jpg + 10 json) | `runs/big10-fused-gpu-timing.log` |
| `--gpu` best (pre-builder, nvjpeg-gpu2) | 3501.7 | `runs/big10-nvjpeg-gpu2/` | `runs/big10-nvjpeg-gpu2-timing.log` |

CPU is **+11.5% vs its baseline** (5357.9 vs 4803.5 ms — far outside the
~40 ms run-to-run band). The GPU path is **~9.4x slower than the 3.50 s best**
(32.9 s vs 3.50 s), reproduced across two timed runs (35.4 s, 32.9 s) with no
other GPU compute process active. Nothing was reverted — both items go to a
follow-up as instructed.

Per-stage thread-time sums over the 10 pages (ms):

| stage | fused cpu | fused `--gpu` | base cpu | best `--gpu` |
|-------|-----------|---------------|----------|--------------|
| load+maxwidth | 856.2 | 824.0 | 513.1 | 575.5 |
| paper-grain | 6429.8 | 47545.1 | 4823.7 | 3636.3 |
| paper-aging | 3396.5 | 1944.8 | 2327.2 | 2300.6 |
| ink | 1721.8 | 1001.8 | 2952.6 | 2299.9 |
| bend | 3702.1 | 0.8 | 2698.4 | 0.9 |
| perspective | 3094.6 | 83855.5 | 2371.2 | 3176.6 |
| framing | 0.9 | 67.1 | 455.4 | 391.8 |
| rotation | 4231.1 | 253.0 | 2621.3 | 2843.9 |
| artifacts | 441.9 | 298.9 | 390.2 | 470.2 |
| wear | 1702.3 | 687.7 | 1592.4 | 1555.9 |
| lens | 1.1 | 0.9 | 1.0 | 1.2 |
| focus | 4311.1 | 0.2 | 2858.4 | 0.8 |
| lighting | 1015.2 | 0.4 | 682.1 | 0.9 |
| chromatic | 5481.8 | 0.1 | 3612.1 | 0.5 |
| capture | 3636.0 | 1593.5 | 2201.2 | 2275.1 |
| noise | 6879.7 | 98854.7 | 5447.0 | 2129.1 |
| downscale | 1279.7 | 70501.6 | 2844.2 | 2861.2 |
| jpeg | 587.7 | 3879.0 | 1285.3 | 758.9 |

Reading:

- Fusion itself is intact on the GPU path: `bend`/`chromatic`/`focus`/
  `lighting` ticks stay ~0 ms and `rotation` is fast (253 ms, fused affine).
  The blowup is exactly the other GPU-resident + transfer stages: `noise`
  98.9 s (46x best), `perspective` 83.9 s (26x), `downscale` 70.5 s (25x),
  `paper-grain` 47.5 s (13x), `jpeg` 3.9 s (5x). Per-file slow-stage times
  range 1.7–11.5 s, average 7.5 s — systematic across all 10 files, not one
  straggler. Sparse CPU-resident stages (`ink`, `wear`, `capture`, `aging`)
  are actually *faster* in the GPU run (smaller working image, see dims).
  Suspect for follow-up: per-dispatch device/context creation or per-call
  shader compilation/sync in the newly wired GPU paths (ih4 noise gen,
  bend+persp sample, light+CA/motion) — rotation/affine proves the shared
  fast path works, so the regression is localized, not architectural.
- CPU vs baseline: wins in `framing` (0.9 vs 455 ms — F-B eager framing
  moved the work into `bend`), `downscale` (FIR presize, 2.2x),
  `jpeg` (nvJPEG, 2.2x), `ink` (ghost-separable/toner LUT, 1.7x). Losses in
  `rotation`, `focus`, `chromatic`, `noise`, `grain`, `bend`, `capture`,
  `lighting`, `aging` (each 1.3–1.6x up) swamp the wins: net +554 ms wall.
  Follow-up should profile the F-A warp-loop / BBoxAcc / presize overhead
  before keeping these on the default CPU path.
- Anomaly (minor, both logs): `load+maxwidth` ticks n=11 for 10 files
  (total lines 186 vs the usual 180). One extra load tick — possibly a
  decode-cache retry. Harmless but unexplained; follow-up can account it.

## Suites (same tree, same day)

- `cargo test --release -p photo-degrade -- --test-threads=1`:
  **62 passed, 1 failed, 1 ignored.** The failure is
  `tests::chain_path_stays_within_dims_and_cut_law`
  (`src/main.rs:3074`: "seed 1: dims must agree exactly without downscale",
  left `(69, 68)` vs right `(74, 74)`) — the F-B framed-dims path
  disagrees with the legacy truncation path. Reported, not fixed.
- `cargo test -p degrade-gpu --lib -- --test-threads=2`:
  **43 passed, 0 failed, 3 ignored — green.**
- Environment gotcha: the release test binary links nvJPEG, so the suite
  aborts with `STATUS_DLL_NOT_FOUND` unless CUDA `bin\x64` is on PATH
  (`$env:Path += ';C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\x64'`).
  Default parallel test threads stall on GPU contention; `--test-threads=2`
  completes in ~10 s.

## Correctness / fidelity (PASS on legibility, one pre-existing caveat)

- Visual: `big10-fused/ds0001-1_degraded.jpg` (CPU) and
  `big10-fused-gpu/ds0001-1_degraded.jpg` inspected — crisp notation,
  realistic phone-photo grain/warp/lighting/tape/crease; every staff,
  notehead, and lyric readable on both. No `*.tmp` leftovers.
- Params tags confirmed: CPU run `backend: "cpu"`, `rot_scale_fused: false`;
  GPU run `backend: "gpu"`, `rot_scale_fused: true`; both `codec: "nvjpeg"`.
- Caveat (pre-existing, not new): CPU and GPU output geometry differ
  substantially for the same seed (CPU 2456x3189 vs GPU 1580x2196 on
  `ds0001-1`; older runs show the same pattern: `bench10/newcpu` 2456x3189
  vs `bench10/fusedgpu` 1698x2412). The fused-GPU frame is also somewhat
  tighter than the older fused-GPU run (1580x2196 vs 1698x2412). Same-seed
  cross-backend pixel equality was never claimed (hash-stream divergence by
  design); the bar is visual + downstream Otsu, and legibility passes.

## Honest verdict and follow-ups (nothing reverted)

1. **GPU path: BLOCKED — ~9.4x regression (32.9 s vs 3.50 s best).**
   Do not wire further stages onto it until the per-dispatch overhead in
   grain/perspective/noise/downscale is found. Fusion entries that stayed
   fast (bend/chromatic/focus/lighting/rotation) prove the design; the
   newly wired stages need the same shared-device-submit treatment.
2. **CPU path: ~11% slower than baseline.** Wins (framing restructure,
   FIR downscale, nvJPEG, ink LUTs) are real but outweighed by 1.3–1.6x
   losses in rotation/focus/chromatic/noise/grain/bend/capture. Profile
   before merging to default.
3. **One release-test failure:** `chain_path_stays_within_dims_and_cut_law`
   dims mismatch (69,68 vs 74,74) — looks like the same F-B dims law the
   GPU geometry shift trips over. Fix the law or the path, then re-bench.
4. Unexplained extra `load+maxwidth` tick (n=11, both backends).
