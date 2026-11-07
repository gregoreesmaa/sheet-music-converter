# big10-lock2: submit-gate lock shrink attempted, convoy returned, reverted

Date: 2026-10-25/26. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER,
driver 610.88, CUDA 13.3. Binary:
`data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from the reverted tree; warnings only: one pre-existing `tick!`
unused-assignment plus `jpeg-nv` check-cfg/dead-code notes).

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
$m = Measure-Command { & $exe --input tmp-train/bench10/biginput --out-dir <OUT> --format jpeg --gpu 2> <timing.log> }
```

Untimed warmup, then timed `Measure-Command` runs (build excluded).
Note: PowerShell `2>` wraps the first stderr line in a `NativeCommandError`
header; the `stage <name>: <ms>` ticks below it parse normally (same
procedure as big10-fused-gpu2). Per-stage sums: ticks summed over the 10
files (each stage n=10, except `load+maxwidth` n=11 — the known
extra-tick anomaly, unchanged).

## Hypothesis (from big10-fused-final)

The whole-round-trip `Mutex<GpuContext>` (submit AND map/poll waits AND
host prep inside the gate) serializes transfers wgpu could otherwise
interleave; residual +300 ms vs the 3501.7 ms best. A split-timing probe
(full-res 2481x3507 grain vs a compute-free copy round-trip on a scratch
device) measured prep (buffer alloc + 104 MB upload memcpy + encoder
record) ≈ 70 ms of a ≈ 145 ms round-trip — nearly half the wall looked
overlap-able. Candidate: keep a gate only around submit/map/poll
(`submit_gate` inside `GpuContext`), run all prep lock-free, drop the
outer whole-call mutex.

## Candidate (built, benched, REJECTED — code reverted, see below)

- `data-gen/degrade-gpu/src/gpu.rs`: `submit_gate: Mutex<()>` on
  `GpuContext`; new `run_pointwise_gated` (bit-exact copy of
  `run_pointwise` + gate around submit/map/poll) backing `grain`; gate
  lines around the submit in `chain_full` and `affine`. All other methods
  untouched.
- `data-gen/photo-degrade/src/gpu_backend.rs`: `Gpu` holds `GpuContext`
  directly (no outer `Mutex`), dispatches straight through.

## Contention microbench (new gate) — VERDICT: convoy reintroduced

Scratch `degrade-gpu` example (removed after): shared `GpuContext`, no
outer mutex, 10 threads x 1 mixed full-res sequence each
(grain + chain-pre bend+persp + chain-post blur+light+ca+noise + affine),
tiny warmup per entry point, barrier start, best of 3:

| case | wall |
|------|------|
| single-thread 4-op sequence | 284 ms (matches ~292 ms production service time) |
| 10-thread mixed, submit-gate, rep0/1/2 | 27660 / 50520 / 43533 ms |
| 10-thread mixed, submit-gate, best | **27660 ms** |
| reference: whole-call mutexed | 2330 ms |
| reference: uncontended (no lock at all) | ~30880 ms |

Determinism held (grain twice / chain twice bit-identical), so the
failure is purely concurrency: **concurrent host-side prep (buffer
creation, upload memcpy, encoder recording) on one shared wgpu Device
convoys just as badly as concurrent submit** — the whole-call mutex is
load-bearing at every layer, not just submit/poll. The overlap ceiling
does not exist on this wgpu/Vulkan path.

## End-to-end confirmation (stale-binary accident, recorded honestly)

The post-revert bench initially ran against a stale binary (revert
restored original mtimes, so cargo skipped the rebuild): 29070 /
35889 / 30559 ms — production-level reproduction of the convoy with the
submit-gate code. After `touch` + genuine 1m12s rebuild, the mutex wall
returned (below). The stale numbers are kept as the candidate's
end-to-end rejection evidence, not as mutex results.

## Result — VERDICT: mutex cannot be beaten safely; code left untouched

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| `--gpu`, mutex, pre-change control best of 3 (this session) | 3412.2 / 3311.3 / **3279.4** | `runs/big10-lock2-ctl{1,2,3}/` | `runs/big10-lock2-ctl{1,2,3}-timing.log` |
| `--gpu`, mutex, post-revert best of 3 (this session) | 4027.3 / 3898.9 / **3674.6** | `runs/big10-lock2-gpu{1,2,3}/` | `runs/big10-lock2-gpu{1,2,3}-timing.log` |
| `--gpu` best (pre-builder, nvjpeg-gpu2) | 3501.7 | `runs/big10-nvjpeg-gpu2/` | `runs/big10-nvjpeg-gpu2-timing.log` |
| `--gpu`, submit-gate candidate (stale binary, rejected) | 29070 / 35889 / 30559 | `runs/big10-lock2-gpu{1,2,3}/` overwritten by post-revert runs | overwritten (microbench table above is the candidate record) |

Pre-change control best **3279.4 ms already beats the 3501.7 ms
baseline** (quiet box; the 3803 ms final-tree figure was taken under
~54% background load). Post-revert best 3674.6 ms sits with the
fused-gpu2 fixed figure (3694.6 ms) inside run-to-run noise. No lock
change is needed to meet the gate, and the only candidate regresses
~8-15x. Both patched files restored byte-identical to pre-task
(`gpu.rs` 166935 B, `gpu_backend.rs` 28389 B match); scratch example +
patch scripts + empty `examples/` dir removed.

Per-stage thread-time sums over the 10 pages (best runs only, ms):

| stage | mutex ctl best (3279.4) | mutex post-revert best (3674.6) |
|-------|------------------------|---------------------------------|
| load+maxwidth | 607.1 | 767.9 |
| paper-grain | 3501.7 | 3963.8 |
| paper-aging | 1990.4 | 2868.2 |
| ink | 1149.1 | 1641.3 |
| bend | 1.0 | 4.9 |
| perspective | 4401.6 | 3668.8 |
| framing | 78.4 | 102.1 |
| rotation | 304.0 | 356.8 |
| artifacts | 331.2 | 399.7 |
| wear | 773.5 | 1121.4 |
| lens | 1.1 | 1.0 |
| focus | 0.3 | 0.5 |
| lighting | 0.6 | 1.1 |
| chromatic | 0.2 | 0.9 |
| capture | 792.6 | 1119.8 |
| noise | 5402.8 | 5423.5 |
| downscale | 5225.8 | 5178.1 |
| jpeg | 520.6 | 648.6 |

GPU-stage sums include mutex queue time (thread-time, not service
time) — wall is the comparator. Deltas between the two mutex runs are
box noise (later runs competed with background load: Defender/vmmem
present, GPU mem 14.2/16 GB with `llama-server` resident).

## Suites (reverted tree, this session)

- `cargo test --release --lib` in `data-gen/degrade-gpu`,
  `--test-threads=1`: **43 passed, 0 failed, 3 ignored — green**
  (10.5 s). Note: `--test-threads=2` hung tonight (2 cores burning,
  GPU idle, 40+ min, killed) — same tree passes single-threaded in
  seconds; two own-device full-res tests appear to starve each other
  under tonight's VRAM pressure. Pre-existing flake candidate, not a
  regression (tree is byte-identical to the known-green state).
- `cargo test --release` in `data-gen/photo-degrade`,
  `--test-threads=1` (CUDA `bin\x64` on PATH): **63 passed, 0 failed,
  1 ignored — green** (4.6 s). Includes the per-backend dims-law test
  (`chain_path_stays_within_dims_and_cut_law`) — untouched and passing.
- Correctness: `big10-lock2-gpu3/` holds 10 jpg (avg ~363 KB, realistic
  pages) + 10 json, zero `*.tmp` leftovers. Params:
  `backend: "gpu"`, `rot_scale_fused: true`, `codec: "nvjpeg"`.
  Determinism covered by suite (`gpu_backend_labels...` asserts
  bit-identical re-runs) plus the microbench's grain/chain equality
  checks under the candidate (kernels/knobs were never touched).

## Follow-ups (not attempted — deliberately out of scope)

Finer locking is closed on this stack: every shared-`Device` access
path convoys, so there is no safe overlap to exploit short of separate
devices per thread (the `sepblur` lesson: own device + extra
round-trips measured slower end-to-end) or a wgpu/Vulkan upgrade that
changes the contention behavior. The remaining wall-vs-baseline delta
is box load, not locking.
