# big10 training-resolution degrade (subtask 2)

Date: 2026-10-25. Machine: Windows 11, Ryzen 7 7800X3D, RTX 4080 SUPER.
Binary: `data-gen/photo-degrade/target/release/photo-degrade.exe`
(rebuilt from the subtask-2 tree: `--train-width` + `px` scale threading +
train frame-bbox fix + 2 new unit tests).
Probe tools: `examples/cmpbin.rs` (same-stream Otsu parity),
converter `ingest-cleanup` / `layout-staff` release binaries (downstream gate).

Inputs: `tmp-train/bench10/biginput/` — 10 pages, 2481x3507 PNG.
Flags (all runs): `--format jpeg`, seed 0, strength 0.5 (same as subtask-1
baseline). Train runs add `--train-width 1024` (canonical training width;
see "size choice" below). Gate runs add `--scale-min 1.0` to hold output
size at ~1024 for the downscaled-full control comparison.

## Size choice (confirmed from the converter training setup)

No exact model-input size exists in-repo: the converter trains at full res
(`trained-big500.toml`: `page_width = 2480, page_height = 3508`; ingest
never downsamples; deskew probe is 400 px max-dim; tuned staff space is
10 px at 2480 wide per `TRAINING_BIG500.md` sec. 4). Pinned 1024: standard
detector input size, staff space there ~4.1 px (still resolvable), and the
scale factor k = 1024/2480 = 0.4129 keeps every absolute-pixel statistic
proportional (see scaling rule). Recorded as `train_width`/`rescale_k` in
every params file; `--train-width 0` (default) is the bit-identical legacy
path.

## Exact commands (from repo root, PowerShell; `$env:PHOTO_DEGRADE_TIMING='1'`)

```powershell
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-full-rerun --format jpeg
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-train1024 --format jpeg --train-width 1024
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-reduced-rerun --format jpeg --reduced
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-train1024r --format jpeg --reduced --train-width 1024
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-train1024k --format jpeg --train-width 1024 --scale-min 1.0
photo-degrade.exe --input tmp-train/bench10/biginput --out-dir runs/big10-traink-custom --format jpeg --train-width 1024 --scale-min 1.0 --skip-chromatic --coarsen-ink --coarsen-aging
```

## Result: walls (the ~4-6x gate PASSES)

| config | wall | out dir | timing log |
|--------|------|---------|------------|
| full legacy rerun | 4887 ms | `runs/big10-full-rerun/` | `runs/big10-full-rerun-timing.log` |
| full + train1024 | 924 ms | `runs/big10-train1024/` | `runs/big10-train1024-timing.log` |
| reduced rerun | 2810 ms | `runs/big10-reduced-rerun/` | `runs/big10-reduced-rerun-timing.log` |
| reduced + train1024 | 584 ms | `runs/big10-train1024r/` | `runs/big10-train1024r-timing.log` |

**Speedup: 4887/924 = 5.29x full, 2810/584 = 4.81x reduced.**
Per-stage CPU sums over the 10 pages (ms) — every stage scales ~5-9x:

| stage | full | train1024 | ratio |
|-------|------|-----------|-------|
| load+maxwidth | 537.4 | 83.8 | 6.4x |
| paper-grain | 4748.1 | 832.4 | 5.7x |
| paper-aging | 2356.0 | 403.1 | 5.8x |
| ink | 3076.2 | 344.1 | 8.9x |
| bend | 2769.7 | 526.3 | 5.3x |
| perspective | 2282.7 | 403.1 | 5.7x |
| framing | 428.2 | 69.6 | 6.2x |
| rotation | 2473.8 | 397.7 | 6.2x |
| artifacts | 393.7 | 73.8 | 5.3x |
| wear | 1740.0 | 248.1 | 7.0x |
| lens | 0.9 | 1.0 | — |
| focus | 2836.9 | 479.1 | 5.9x |
| lighting | 665.8 | 110.5 | 6.0x |
| chromatic | 3572.0 | 487.0 | 7.3x |
| capture | 2280.9 | 441.0 | 5.2x |
| noise | 5510.8 | 931.4 | 5.9x |
| downscale | 2994.8 | 385.4 | 7.8x |
| jpeg | 1453.1 | 217.3 | 6.7x |

(Full column from subtask-1 `runs/big10-reduced.md` for reference.)

## Scaling rule (what "scale-correct" means here)

One early Triangle resample lands directly on the train width (no stacked
blurs), then every absolute-pixel quantity is multiplied by
k = train_width/src_width: blur/tilt/grain/noise/ca sigmas, dropout/ghost
radii, gap lengths, foxing/fiber radii/lengths, laid-line frequency,
banding periods, flake radii, motion radius, banding period, coffee jitter,
ink-grid cell. Relative fractions (curl, perspective, pads/cuts, glare,
stains, tape, rotation) are untouched; degeneracy floors stay in output px
by design; intensity/contrast knobs (tint, fade, amps, exposure) are
resolution-independent and unscaled. k = 1.0 reproduces legacy exactly
(f32 x*1.0 is exact; integer ranges branch to the legacy literals).

## Determinism / legacy contract

- Legacy default path bit-identical: fresh `big10-full-rerun/ds0001-1_degraded.jpg`
  SHA-256 `F71376235D31C550FD39EC82BB6D4037E05B72E0369E5B8B18B8828EB7DAE58A`
  matches the subtask-0/1 baseline. All 35 tests green (see below).
- Train path bit-identical across reruns (unit test + `big10-train1024k` vs
  `big10-traink-rerun` ds0001-1 SHA match). No `*.tmp` leftovers in any new dir.
- Params record `train_width/src_width/src_height/rescale_k` (e.g. 1024 /
  2480 / 3505 / 0.4129) alongside the existing `preset`/`backend` fields.

## Geometry re-derivation (frame_quiet_px / safety buffer)

- The cut+safe<=quiet clamp law is algebraic and holds at any size; the
  3 px floor binds at <=1500 px min-dim. At 1024 it is ~0.7 staff spaces vs
  0.5 at full res — strictly more conservative relative to staff geometry.
- Real hole found by the new test and fixed: Triangle pre-downscaling grays
  thin notation (a 1 px staff line covers ~40% of an output pixel at
  k = 0.41, landing near 150; ink fade can lift solid blacks toward ~180),
  so the legacy-128 frame bbox missed real ink and returned optimistic quiet
  margins. Fix: train path uses threshold 200 (paper ~244 clears it; specks
  it catches only shrink margins = conservative). Legacy 128 untouched.
- Tight-cut invariant tightened in code review: cut <= quiet always (cut = 0
  wherever fewer than `safe` px of quiet exist — no crop, no risk).

## Fidelity gate (honest: parity PASSES, thin-line wash is the ceiling)

Subtask-1-style in-situ parity at train res (same geometry, so pixelwise F1
is valid): `cmpbin dir big10-train1024k big10-traink-custom` (full-train vs
skip-chromatic+coarsen-ink+coarsen-aging):

| page | flip% | ink-F1 | recall |
|------|-------|--------|--------|
| ds0001-1 | 0.539 | 0.9783 | 0.9997 |
| ds0001-2 | 0.663 | 0.9795 | 0.9999 |
| ds0001-3 | 0.436 | 0.9852 | 0.9995 |
| ds0002-1 | 0.832 | 0.9631 | 0.9991 |
| ds0002-2 | 0.474 | 0.9772 | 0.9992 |
| ds0002-3 | 0.225 | 0.9945 | 1.0000 |
| ds0002-4 | 0.382 | 0.9880 | 0.9996 |
| ds0002-5 | 0.175 | 0.9912 | 0.9996 |
| ds0002-6 | 0.451 | 0.9898 | 0.9994 |
| ds0002-7 | 0.567 | 0.9872 | 0.9998 |

Mean F1 0.983, min 0.963, recall ~1.0 everywhere — matches subtask-1's
full-res custom figure (0.9746). The scale-correctness of every scaled knob
holds under the subtask-1 bar.

Downstream converter gate (tuned flags `--blur-threshold 6
--glare-threshold 0.12 --min-fill 0.10`), same 10 pages:

| set | size | ingest | complete/page | staves/page | zero-pages | staff_space |
|-----|------|--------|---------------|-------------|------------|-------------|
| full degraded | ~2450px | 10/10 | 44.0 | 51.5 | 0 | 8.4 |
| full degraded, bicubic to 1024 (control) | 1024px | 10/10 | 21.9 | 25.5 | 0 | 7.7 |
| train1024 keep-scale | ~1066-1134px | 10/10 | 14.2 | 18.9 | 0 | 8.1 |

Zero empty pages in all three; staff spacing detected identically (7.7 vs
8.1 px). Per-page complete-count correlation control-vs-train is r = 0.41,
and crater pages move with seed (seed-7 rerun craters different pages) —
draw luck dominates, but the level shift is systematic: center-crop page-ink
is 3.7% (control) vs 1.9% (train) vs 4.2% (full). Visual check confirms:
thin staff lines wash out at native train res (notes/beams survive; staves
fade), while the full and downscaled-full versions keep dotted-but-present
lines. Mechanism: sub-pixel lines (1.3 px -> 0.53 px) do not survive warp
bilinear resampling + fade at k = 0.41 — grid physics (Nyquist), not a
scaling bug; the relative geometry and every knob magnitude are identical
by construction.

Implication for the panel: native-small degrade matches inference ONLY if
the model consumes native-small captures. The big500 training setup feeds
~2200 px photos (ingest/layout at full res), and a future 1024-input
detector would downsample those at inference — i.e. it sees control-style
data, which preserves ~2x more line ink. Resolution savings and staff-line
fidelity are mutually exclusive for thin-line content: `--train-width` is
shipped (opt-in, correct, 5x) for thick-element training and throughput,
but staff-line label-bearing data should stay full-res + downscale
(`big10-full-to1024/` control recipe in this dir). The 4-6x wall gate is met;
the subtask-1 F1 bar transfers for every scale-correct knob (parity table
above) but does not cover the grid wash, which no knob rescaling can fix.

## Suites (same day, same tree)

- `cargo test --release -p photo-degrade -- --test-threads=1`: **35 passed,
  0 failed** (33 pre-existing incl. subtask-1's 3 + 2 new:
  `train_width_downscales_and_records_rescale`,
  `framing_never_cuts_notation_at_train_res`).
- `cargo test -p degrade-gpu --lib -- --test-threads=1`: 28 passed,
  3 ignored (unchanged; GPU path takes the same scaled knobs).
- Release build has only the one pre-existing `tick!` warning.

## Coordination note (shared files)

Subtask-4 (resident GPU chain) is working the same stage files concurrently
and cooperatively: it added the `px` params' `1.0` placeholders + NOTEs at
the four submodule call sites and renamed paper's `px` local to `area_px`
to avoid colliding with the new param. This change replaces the four
placeholders with `rescale_k` and lands the NOTEs. Overlapping-write risk is
real in this shared tree — both children should re-run their suites after
each pull.
