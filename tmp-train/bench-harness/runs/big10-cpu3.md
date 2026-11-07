# big10-cpu3: CPU residual chase — clamp fusion tried, reverted; residual is load noise

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from this tree, `photo-degrade 0.1.0`; one pre-existing `tick!`
unused-assignment warning only). CUDA on PATH (without it the exe dies at
startup with `STATUS_DLL_NOT_FOUND` — first bench attempt scored ~19 ms
per run before this was caught).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, defaults (seed 0, strength 0.5, suffix `_degraded`).
Same commands/protocol as `big10-fused.md` (untimed warmup, then timed
`Measure-Command` runs, `PHOTO_DEGRADE_TIMING=1` per-stage sums), except
best-of-3 timed runs instead of one.

## Result — VERDICT: ship nothing; the residual is machine load, all winners kept

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu, final tree, quiet-window best-of-3 best | **4386.0** (4663.7 / 4386.0 / 4421.6) | `runs/big10-cpu3a/b/c/` | `runs/big10-cpu3{a,b,c}-timing.log` |
| cpu, final tree, loaded best-of-3 best | **5144.2** (5263.9 / 5144.2 / 5452.6) | `runs/big10-cpu3-1/2/3/` | `runs/big10-cpu3-{1,2,3}-timing.log` |
| cpu baseline (pre-builder) | 4803.5 | `runs/big10-cpu/` | `runs/big10-cpu-timing.log` |
| cpu, fixed build (cpu2 session) | 4926.3 (best of 4910.7–4983.0) | `runs/big10-fused-cpu2/` | `runs/big10-fused-cpu2-timing.log` |
| clamp-fusion candidate, interleaved | best 5213.4, mean 5318.4 (5 runs) | `runs/big10-ab-n1..n5/` | `runs/big10-ab-n{1..5}.log` |
| pre-fusion control, interleaved (same session) | best 5144.3, mean 5231.3 (5 runs) | `runs/big10-ab-o1..o5/` + `runs/big10-cpu3ctl/` | `runs/big10-ab-o{1..5}.log` |

Quiet-window best **4386.0 ms is −8.7% vs the 4803.5 baseline** on the
unchanged tree. Under load the same tree scores 5144.2 (+7.1%) — the same
machine-variance band the cpu2 report proved (+17.8% same-code spread:
5657.4 control vs 4803.5 baseline). `llama-server` burned CPU through the
whole session (CPU clock 40 s at session start → 2343 s+ and climbing),
and every timed series in this session drifts upward run-over-run.
No code change ships from this task: the one candidate fix was reverted
after a 5-pair interleaved A/B failed to show a win (below).

Per-stage thread-time sums over the 10 pages (ms):

| stage | final F2 (5144) | quiet B (4386) | fixed cpu2 | base cpu |
|-------|-----------------|----------------|------------|----------|
| load+maxwidth | 840.8 | 767.2 | 876.4 | 513.1 |
| paper-grain | 6955.6 | 5492.4 | 6495.8 | 4823.7 |
| paper-aging | 3714.4 | 2821.0 | 3379.2 | 2327.2 |
| ink | 1760.2 | 1521.2 | 1924.3 | 2952.6 |
| bend | 3155.0 | 2971.7 | 3516.0 | 2698.4 |
| perspective | 2934.2 | 2444.6 | 2725.5 | 2371.2 |
| framing | 4.1 | 0.3 | 9.8 | 455.4 |
| rotation | 2347.3 | 2137.2 | 2561.9 | 2621.3 |
| artifacts | 676.1 | 487.7 | 457.0 | 390.2 |
| wear | 1848.8 | 1652.2 | 1708.6 | 1592.4 |
| lens | 23.4 | 5.7 | 1.2 | 1.0 |
| focus | 4148.4 | 4383.7 | 3859.7 | 2858.4 |
| lighting | 1148.8 | 849.3 | 1142.3 | 682.1 |
| chromatic | 5072.3 | 4103.1 | 4694.0 | 3612.1 |
| capture | 1593.9 | 1441.2 | 1706.4 | 2201.2 |
| noise | 7488.7 | 6318.1 | 7273.5 | 5447.0 |
| downscale | 1221.7 | 1190.8 | 1164.4 | 2844.2 |
| jpeg | 661.8 | 621.1 | 595.4 | 1285.3 |

All four winners read as kept in both windows: framing ~0–4 ms (was 455),
ink ~1.5–1.8 s (was 2.95), downscale ~1.2 s (was 2.84), jpeg ~0.6–0.7 s
(was 1.29), rotation/capture at or below baseline. The elevated stages
(grain/aging/focus/chromatic/noise) are the known load-noise set — they
move ±10–35% between adjacent same-code runs (cpu2 §3) and are untouched.

## Candidate fix: post-loop `clamp_buf` fusion — tried, bit-exact, reverted

Four full-frame `clamp_buf` passes fused into their producer loops
(grain-inline, bend-inline, perspective-inline, noise-direct; GPU/banked
branches kept their explicit clamp). Rationale: each removed pass is
~26M floats × 2× R+W DRAM traffic, and fusion is bit-exact by
construction (per-element `clamp`, no reads between write and the old
post-pass; `warp_acc.fold` keeps the unclamped sums exactly as before).

- Bit-exactness proven: fused binary output is byte-identical to the
  pre-change reference — 0/20 mismatches (10 JPG + 10 params JSON vs
  `runs/big10-cpu3b/`), then 0/30 more across the final best-of-3.
- Not a measured win: 5-pair interleaved A/B (O,N,O,N + N,O,N,O) under
  current load — old best 5144.3 / mean 5231.3 vs new best 5213.4 / mean
  5318.4; all 5 pairs favor old (+2…+201 ms, mean +96). Fused-stage sums
  show no systematic drop (grain/noise means sit inside the old code's
  own run-to-run span of ~±400 ms). Expected gain (~50 ms wall) is
  unresolvable under the load σ, and the sign is wrong — so the fusion
  was fully reverted. Final tree = pre-change code; final binary rebuilt
  from it (forced rebuild, `Finished in 39.96s`).

## Suspect disposition (all others: examined, left alone, why)

- F-A/F-B bookkeeping: framing tick 0.3–4.1 ms total; the per-pixel
  `fold` is one compare + rare min/max inside loops already dominated by
  bilinear fetches. Nothing to beat.
- Framing fallback path: CPU path never takes it (`warp_acc` always
  feeds the bbox; the standalone scan only fires on the GPU path). Dead
  on this backend.
- FIR helper edges / `Resizer::new()` per call: construction is field
  init (ns); and the feared nested-parallelism is absent — FIR's `rayon`
  feature is off (`cargo tree -e features` shows only `default,std`;
  `threading.rs` compiled out), so FIR resizes are single-threaded
  inside the file-level worker pool. No oversubscription.
- jpeg-nv per-call cudaMalloc: already persistent (`device_scratch`
  thread-local in `data-gen/jpeg-nv/src/lib.rs`, grown on demand,
  reuse asserted by `device_buffer_persists_across_encodes`). jpeg tick
  0.6–0.7 s incl. one transient nvJPEG contention spike (2.09 s in run
  E — same transient class as the 16.8 s spike in the cpu2 report).
- `resize_rgb_fir` copy: by-value since cpu2 (no clone). The 2481→2480
  1 px maxwidth FIR resize is legacy bit-exact behavior — removing it
  would change bytes vs every baseline, so it stays.
- Load path: zune decoders + decode-once cache already in place (10
  distinct files ⇒ no hits by construction; cache only helps repeated
  paths). PNG decode + float conversion is inherent work.

## Suites (same tree, CUDA on PATH, per-protocol threads)

- `cargo test --release -p photo-degrade -- --test-threads=1`:
  **63 passed, 0 failed, 1 ignored**.
- `cargo test --release -p degrade-gpu --lib -- --test-threads=2`:
  **43 passed, 0 failed, 3 ignored — green** (untouched by this work).

## Correctness / fidelity

- Byte-identity: final best-of-3 outputs 30/30 JPG match vs the
  pre-change reference (`big10-cpu3b/`); control binary (pre-change
  source, separate `target-ctl/` build — `target/release` was briefly
  file-locked) reproduces the reference 10/10 JPG. No `*.tmp`
  leftovers (0 found). Scratch binaries and `target-ctl/` removed.
- Visual: `big10-cpu3-2/ds0001-1_degraded.jpg` inspected — crisp
  notation, realistic phone-photo grain/warp/lighting/tape/crease; every
  staff, notehead, and lyric readable. (The green block bottom-right
  renders identically on the baseline `big10-cpu` image — viewer chrome,
  not file content.)
- Params tags: `backend: "cpu"`, `codec: "nvjpeg"` (run-E spike aside,
  codec holds on every file).
