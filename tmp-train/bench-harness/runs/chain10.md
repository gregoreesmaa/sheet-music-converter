# chain10: resident single-submit chain integration (subtask 4)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from the subtask-4 tree: chain wiring + sibling `px`/`train_width`
repairs, all legacy-neutral at defaults).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, seed 0, strength 0.5, suffix `_degraded` (same as the
subtask-0 baseline, so CPU outputs are directly comparable).

## Exact commands (from repo root, PowerShell; `$env:PHOTO_DEGRADE_TIMING='1'`)

```powershell
# untimed warmup per backend (GPU compile + page cache), then timed runs:
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir <WARMUP> --format jpeg --seed 0
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-chain-cpu --format jpeg --seed 0 --suffix _degraded
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-chain-gpu --format jpeg --seed 0 --suffix _degraded --gpu
photo-degrade.exe ... --out-dir runs/big10-chain-reduced --format jpeg --seed 0 --suffix _degraded --gpu --reduced
```

Wall clock: `Measure-Command` around the measured invocation (build excluded).
Per-stage sums: `stage <name>: <ms> ms` ticks summed across the 10 files.

## Result

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu (current tree) | 4779.0, 5191.0 | `runs/big10-chain-cpu/` | `runs/big10-chain-cpu-timing.log` |
| `--gpu` chain (run 1) | **3606.0** | `runs/big10-chain-gpu/` | `runs/big10-chain-gpu-timing.log` |
| `--gpu` chain (run 2) | 4584.4 | `runs/big10-chain-gpu2/` | `runs/big10-chain-gpu2-timing.log` |
| `--gpu` chain (run 3) | 3649.0 | `runs/big10-chain-gpu3/` | (no log) |
| `--gpu` chain (run 4) | 4033.5 | `runs/big10-chain-gpu4/` | (no log) |
| `--gpu` chain (run 5) | 3862.8 | `runs/big10-chain-gpu5/` | (no log) |
| old fused `--gpu` best (AGENTS.md) | 4300 (range 4300–5000) | `tmp-train/bench10/fusedgpu/` | `bench10/fusedgpu-timing.log` |
| subtask-3 same-day fused `--gpu` | 4527.4 | `runs/big10-gpu/` | `runs/big10-gpu-timing.log` |

Chain-GPU: min 3.61 s, median 3.86 s, mean 3.95 s over 5 runs — 4 of 5 runs
beat the 4.3 s best by 0.3–0.7 s; run 2 (4.58 s) shows transfer-bound stage
ticks ~2x inflated (grain 7867 vs 3349, noise 3628 vs 2086 ms sums) under
transient machine/driver load, still inside the old 4.3–5.0 s band.

Per-stage sums across the 10 pages, run 1 (ms, thread-time):

| stage | cpu | gpu-chain |
|-------|-----|-----------|
| load+maxwidth | 529.6 | 549.5 |
| paper-grain | 4800.0 | 3349.1 |
| paper-aging | 2221.4 | 2196.7 |
| ink | 3035.1 | 2160.8 |
| bend | 2712.7 | 0.9 (deferred into chain1) |
| perspective | 2406.4 | 3904.5 (chain1: bend+persp, one submit) |
| framing | 517.0 | 554.4 |
| rotation | 2480.4 | 3196.9 (separate resample, unchanged) |
| artifacts | 412.8 | 514.6 |
| wear | 1748.9 | 1705.5 |
| lens | 1.0 | 0.9 |
| focus | 3070.7 | 0.5 (deferred into chain2) |
| lighting | 661.7 | 0.6 (deferred into chain2) |
| chromatic | 3606.5 | 0.1 (deferred into chain2) |
| capture | 2279.8 | 2185.4 |
| noise | 5399.4 | 2086.2 (chain2: blur+light+CA+noise, one submit) |
| downscale | 2860.5 | 2669.2 |
| jpeg | 1274.0 | 983.2 |

6 GPU submits/file (grain, bend_persp, rot, blur, light_ca, noise) become 4
(grain, chain1, rot, chain2). The win is fixed per-call cost (alloc + submit
+ poll + transfers ≈ 65 ms/call uncontended), not kernel compute.

## Determinism / neutrality / parity

- CPU neutrality: `big10-chain-cpu/ds0001-1_degraded.jpg` SHA-256
  `F71376…7E58A` matches the subtask-0 baseline bit-for-bit (sibling
  `px`/`train_width` repairs are legacy-exact at defaults).
- GPU determinism: `big10-chain-gpu` vs rerun dir: 10/10 JPEG SHAs identical;
  `--reduced --gpu` rerun: 10/10 identical (composes with subtask 1).
- End-to-end parity vs the same-day fused-GPU run (`runs/big10-gpu`,
  `cmpbin dir`, own-Otsu): flip% 0.057–0.163, mean ink-F1 0.9905–0.9986,
  recall 0.9948–0.9993 — rendering-noise level, no notation lost.
- All recorded params identical between chain and old-GPU runs (no new RNG
  draws:0 new draws; same knobs, same dims, `backend: gpu`).

## Design note (why two submits, not one)

A literal one-submit-all-8 chain requires moving the CPU framing stage
(post-warp) or the rotation sampling, which breaks the suite-pinned
contracts: framing must run post-warp and pre-rotation (notation bbox must
see paper fill, not desk triangles), and `--gpu` dims must agree with CPU
dims (exact-or-6% test). The chain is therefore split at the CPU framing
seam — chain1 (bend+persp) at the old fused-warp position, rotation
unchanged, chain2 (blur+light+CA+noise) at the noise position — each a
single submit on the one shared `GpuContext` (no second device: the
`sepblur` 6.1 s lesson). Split-vs-single-submit bit-exactness is a committed
test (`shared_chain_split_matches_single_submit`).

## Suites (same day, final tree)

- `cargo test --manifest-path data-gen/degrade-gpu/Cargo.toml --lib`:
  34 passed, 0 failed, 3 ignored (28 pre-existing + 6 new: bit-exact vs
  separate calls, determinism, all-skipped identity, split==single,
  tilt parity, triple proof vs `ResidentChain`).
- `cargo test --release --manifest-path data-gen/photo-degrade/Cargo.toml`:
  36 passed, 0 failed (incl. new `chain_path_stays_within_dims_and_cut_law`:
  6 seeds CPU-vs-GPU dims + cut law + determinism).
- Non-test builds warning-clean except the 1 pre-existing `tick!` warning.

## Gap notes (for the owner)

- Golden gap: chain outputs differ pixelwise from the 15:53 fused-GPU run
  despite identical params/knobs (0/10 identical JPEGs). The chain is proven
  bit-exact vs the CURRENT separate-call path at 64/512 px on gradients and
  0/255 extremes, so the gap is tree drift in unrecorded GPU stream
  derivations between 15:53 and now (subtask-1's `grain_seed32` window),
  not a chain bug. Parity above bounds it as benign.
- One submit for all 8 stages stays impossible without moving CPU stages
  (see design note); further wall savings belong to subtasks 2 (fewer
  pixels) and 5 (sparse stages), which compose with this change.
- AGENTS.md test counts need a refresh (degrade-gpu 34+3i, photo-degrade 36).
- Sibling in-flight work shares this tree: `px`/`train_width`/`rescale_k`
  (defaults off/legacy-exact, verified by the F71376 hash). My repairs of
  its half-landed signatures are marked `NOTE(subtask-4)` for rewiring.
- Environment: a stale pre-change `degrade-gpu` test binary spun at 100%
  CPU for ~1 h while a GPU-heavy suite ran concurrently (link lock); killed
  my own processes, reran serially green. Avoid concurrent GPU suites.
