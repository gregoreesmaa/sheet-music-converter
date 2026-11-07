# big10-fused-cpu2: CPU regression fixed (rotation/capture sampling + test law)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from this tree, `photo-degrade 0.1.0`; one pre-existing `tick!`
unused-assignment warning only).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags: `--format jpeg`, defaults (seed 0, strength 0.5, suffix `_degraded`).
Same commands/protocol as `big10-fused.md` (untimed warmup, then one timed
`Measure-Command` run, `PHOTO_DEGRADE_TIMING=1` per-stage sums).

## Result — VERDICT: CPU path fixed, ship the CPU changes

| config | wall (ms) | out dir | timing log |
|--------|-----------|---------|------------|
| cpu, fixed build (this run) | 4926.3 | `runs/big10-fused-cpu2/` | `runs/big10-fused-cpu2-timing.log` |
| cpu, fixed build, repeat runs | 4910.7 / 4983.0 | `runs/big10-cpu2x/`, `runs/big10-cpu2y/` | `runs/big10-cpu2x-timing.log` |
| cpu baseline (pre-builder) | 4803.5 | `runs/big10-cpu/` | `runs/big10-cpu-timing.log` |
| cpu, pre-fix code (fused run) | 5357.9 | `runs/big10-fused/` | `runs/big10-fused-timing.log` |
| cpu, pre-fix code, same-session control | 5657.4 | `runs/big10-ctl/` | `runs/big10-ctl-timing.log` |

Fixed wall is **+2.6% vs the 4803.5 baseline** (was +11.5%), and **-12.9%
vs the same-session pre-fix control** (5657.4 → 4926.3). All four winner
stages are kept (framing restructure, FIR downscale, nvJPEG, ink LUTs —
none reverted). Outputs are **byte-identical** to the pre-fix binary on
all 10 pages (20/20 JPG + params JSON match `runs/cpu2ref/`).

Per-stage thread-time sums over the 10 pages (ms):

| stage | fixed cpu2 | base cpu | pre-fix fused | same-session control |
|-------|------------|----------|---------------|----------------------|
| load+maxwidth | 876.4 | 513.1 | 856.2 | 776.9 |
| paper-grain | 6495.8 | 4823.7 | 6429.8 | 6516.3 |
| paper-aging | 3379.2 | 2327.2 | 3396.5 | 3613.8 |
| ink | 1924.3 | 2952.6 | 1721.8 | 1827.8 |
| bend | 3516.0 | 2698.4 | 3702.1 | 3937.1 |
| perspective | 2725.5 | 2371.2 | 3094.6 | 3299.0 |
| framing | 9.8 | 455.4 | 0.9 | 11.6 |
| rotation | 2561.9 | 2621.3 | 4231.1 | 4550.2 |
| artifacts | 457.0 | 390.2 | 441.9 | 460.4 |
| wear | 1708.6 | 1592.4 | 1702.3 | 1938.9 |
| lens | 1.2 | 1.0 | 1.1 | 10.4 |
| focus | 3859.7 | 2858.4 | 4311.1 | 4409.3 |
| lighting | 1142.3 | 682.1 | 1015.2 | 843.6 |
| chromatic | 4694.0 | 3612.1 | 5481.8 | 4906.9 |
| capture | 1706.4 | 2201.2 | 3636.0 | 3469.4 |
| noise | 7273.5 | 5447.0 | 6879.7 | 7017.7 |
| downscale | 1164.4 | 2844.2 | 1279.7 | 1207.5 |
| jpeg | 595.4 | 1285.3 | 587.7 | 712.7 |

(control = pre-fix code rebuilt by reverting only the perf edits, verified
byte-identical to the pre-fix reference outputs before benching.)

## Root causes (ranked)

1. **Machine-state variance dominates cross-session comparisons.**
   The identical pre-fix binary scored 5357.9 ms (fused run), 8436.3 ms
   (earlier today, transient nvJPEG contention: jpeg tick 587.7 → 16760.7
   → 595.4 across runs at same binary/flags), and 5657.4 ms (control).
   Background load is real (`llama-server`, Defender, vmmemWSL hold the
   box near ~50% CPU). The recorded +11.5% sits inside this band; the
   same code is +17.8% vs baseline in this session's conditions.
2. **Real per-stage overhead, proven by same-session A/B** (control →
   fixed, byte-identical outputs): the F-B rotation loop evaluated the
   remapped-tap closure 12x per output pixel (rotation 4550 → 2562,
   **-44%**); motion blur recomputed per-tap `(dx*k).round()` offsets per
   pixel (capture 3469 → 1706, **-51%**); `sample_bilinear` re-fetched
   every tap per channel (bend -11%, perspective -17%); `resize_rgb_fir`
   cloned the image to hand FIR an owned vec (load-path copy removed).
3. Untouched stages (grain, noise, aging, focus, lighting) move ±10-35%
   between adjacent same-code runs — that is the machine noise floor, not
   code. No global code change explains them; nothing was done to them.

## Fixes (all bit-exact — same flops, same order, fewer redundant fetches)

- `sample_bilinear`: interior fast path fetches 4 taps once via new
  `blend4` helper (bend/perspective/chromatic share it).
- F-B rotation loops (inset + tight): interior fast path with tap
  origin/weights computed exactly as `sample_remapped` does; the
  framed-bounds check plus src-in-bounds covers every tap, so values,
  weights, and order are unchanged. Framing tick stays ~1 ms (win kept).
- `degrade_capture` motion blur: tap offsets hoisted out of the pixel
  loop (same rounded values, same accumulation order).
- `resize_rgb_fir` takes the image by value (`into_raw`, no copy).
- Untouched on purpose: F-A/F-B framing, ink ghost/LUT, FIR downscale,
  nvJPEG (the four wins), grain/noise/focus/lighting loops (their
  variance is environmental; changing them alters pixel streams).

## Failing test — fixed (CPU side owned it; neither backend was wrong)

`tests::chain_path_stays_within_dims_and_cut_law` (`src/main.rs`):
seed 1 gave CPU 69x68 vs GPU 74x74. Hand-verified both dims from the
recorded knobs (CPU inset [1,1,2,1] + rot -1.36° → 69x68; GPU inset
[3,2,2,2] + rot +4.33° → 74x74) — both arithmetically correct. The old
cross-backend exact-dims rule is invalid under the documented
stage-1 knob divergence (CPU ChaCha vs GPU hash streams), so framing
pads and rotations legitimately differ. Replaced with a per-backend
dims law (`expected_test_dims`: framed dims → rotation-gate canvas →
truncating downscale, mirroring both backends exactly); same fix applied
to the sibling `gpu_backend_labels_itself...` test, which carried the
same flawed rule (it passed on seed 4242 by luck). The debug `DBG`
eprintln someone left in the test was removed with the rewrite.

## Suites (same tree, CUDA on PATH, `--test-threads=1/2` per protocol)

- `cargo test --release -p photo-degrade -- --test-threads=1`:
  **63 passed, 0 failed, 1 ignored** (was 62/1/1 — the failure is fixed).
- `cargo test --release -p degrade-gpu --lib -- --test-threads=2`:
  **43 passed, 0 failed, 3 ignored — green** (untouched by this work).

## Correctness / fidelity

- Visual: `big10-fused-cpu2/ds0001-1_degraded.jpg` inspected — crisp
  notation, realistic phone-photo grain/warp/lighting/tape/crease; every
  staff, notehead, and lyric readable. No `*.tmp` leftovers (0 found).
- Params tags: `backend: "cpu"`, `rot_scale_fused: false`, `codec: "nvjpeg"`.
- `load+maxwidth` ticks n=11 for 10 files (also in the fused log): the
  first value is duplicated by the PowerShell `2>` stderr capture, not a
  decode-cache retry — harmless logging artifact, no code change.
- Note: the tree is shared — `gpu_backend.rs` was touched by concurrent
  work at 23:08 during this session. The CPU path never calls it
  (`gpu.is_none()` gates); all CPU numbers above are unaffected, and both
  suites above ran green on the final tree.
