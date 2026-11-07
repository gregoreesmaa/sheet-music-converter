# Algo research: faster ink + artifacts stages (photo-degrade)

Scope: `data-gen/photo-degrade/src/degrade_ink.rs` (ink stage) and the
physical-artifacts block in `src/main.rs` (~lines 944–1164), with the stamp
precedent in `src/banks.rs`. Read-only research; no source edits proposed
outside this report.

Wall-share basis (parent brief): **ink 9.5% + artifacts 1.9% = 11.4% of wall.**
(A 3-page 800x1100 bench in `BENCH.md` shows the same ordering: ink 64.9 ms,
artifacts 9.3 ms per 3 pages. Absolute numbers below use a canonical full-res
page, 2480 px wide, N ≈ 8.7 M px, and scale linearly with N unless noted.)

## Where the time goes

### Ink (`degrade_ink.rs::apply_with`)

| Sub-cost | Ops/page | Verdict |
|---|---|---|
| Luminance snapshot (`snap`) | 1 full pass, ~6 flop/px | cheap, but see swap 4 (3 redundant copies exist pipeline-wide) |
| Fade/toner/brown loop | guarded by `d > 0.02`: only on ink px (~5–15% of page ⇒ ~0.4–1.3 M px). Per ink px: **3 `exp`** (blotches) + **1 `sin` + 1 `cos`** (toner) + handful of flops | medium: ~2–6.5 M transcendentals/page |
| Ghost bleed-through box blur | runs on **every** px (incl. paper): `(2r+1)^2` taps, r ∈ {1,2} ⇒ **9–25 snap reads + accumulates/px ⇒ ~80–220 M reads/page** | **dominant (~60–70% of the ink stage)** |
| Dropout clusters (≤6000 × ~20 px) + gaps (≤~100 × ≤14 px) | ≤ ~150 K px writes + ≤ ~100 short mean scans | negligible |

Ghost is the stage within the stage: it is the only O(N·k²) work and the only
full-frame loop besides the snapshot.

### Artifacts (`main.rs` stage 3b)

| Sub-cost | Ops/page | Verdict |
|---|---|---|
| `ink_grid` full-frame threshold pass | 8.7 M px, ~4 flop/px | medium; redundant with ink/wear snapshots (swap 4) |
| Coffee ring direct loop | bbox (2r+2)², r ≈ 50–150 px ⇒ 10–90 K px × (`sqrt` + `exp` + 2 blends) | small; bit-exact stamp already proven, just unwired outside `--fast-banks` |
| Satellites / pencil / fold-corner / highlighter | ≤ ~330 K px each, few flops | negligible |
| **Fold creases: 1–2 full-frame passes** | 8.7 M px × up to 2, ~8 flop + 3 branches/px; but valley+ridge hit <0.1% of px, shade band ~5% ⇒ **~95% of visits do nothing** | **dominant (~70–80% of the artifacts stage)** |

Note the documented negative result: wiring the parity-tested full-frame
`CreaseField` (mult+add double buffer + second pass) **regressed** artifacts
419.6 → 662.7 ms on the 10-page bench (`NOTE(subtask-5)` at the crease site).
Any crease speedup must not add full-frame buffers/passes — swap 3 is designed
around that constraint.

## Proposal 1 — Sliding-window ghost blur (ink, the big one)

**Swap:** replace the per-pixel `(2r+1)²` box mean (lines 164–175) with a
separable sliding-window box blur: horizontal running-sum pass into one
row-width `f32` scratch buffer, then vertical running-sum pass, both O(1)
taps/px (~4 flop/px, purely sequential streaming). One row buffer (`w` floats,
~10 KB), no full-frame alloc — sidesteps the CreaseField regression trap.

**Gain arithmetic:** ghost ≈ 60–70% of ink-stage cost (only full-frame O(k²)
loop; fade transcendentals touch only ink px). Sliding window removes ~90% of
ghost memory traffic (9–25 random-ish `snap` reads/px → 2 streaming reads/px).
Ink stage −50–65% ⇒ **wall −4.8 to −6.2%** (0.50–0.65 × 9.5%). Largest single
saving in this report by ~4×.

**Fidelity risk:** low. Box blur via running sums computes the same mean;
only fp association order changes. Precedent: `sepblur.rs` (separable blur,
u8 diff ≤ 1 vs single-pass, accepted). Gate with the same parity test
(max-abs on f32 field + u8 ≤ 1 after rounding); visually a ≤1-LSB ghost shift
under a ≤0.14-alpha veil is unobservable and far below the coarsen_ink
ablation envelope (ink-F1 > 0.995 without any ghost at all).

**Determinism:** stream-preserving. The ghost loop consumes zero RNG draws;
params (`ghost_alpha`, `ghost_radius`) sampled in the untouched header, so
params JSON is bit-identical and same-seed reruns stay bit-identical
(pixelwise up to the ≤1-LSB association order, which is itself deterministic).

## Proposal 2 — Toner LUT + coarse blotch field (ink, medium)

Two independent halves, both exploiting smoothness:

- **(a) Toner trig LUT.** The toner term is separable:
  `sin(TAU*fx*nx + phase) * cos(TAU*fy*ny + 0.7*phase)`. Precompute one `sin`
  column LUT (`w` entries) + one `cos` row LUT (`h` entries) per image; the
  per-ink-px cost drops from `sin`+`cos` to 2 LUT reads + 1 mult.
- **(b) Coarse blotch field.** The 3-Gaussian fade field has sigmas 0.12–0.35
  normalized (hundreds of px — smooth by construction). Evaluate on an 8×
  coarse grid + bilinear upsample (one `w/8 × h/8` scratch, ~136 KB), cutting
  `exp` evals ~64×. This is the field-vs-geometry tradeoff done right: the
  field is band-limited, so coarse eval + interpolation is a bounded-error
  approximation, unlike coarsening the dropout/gap geometry (which would change
  stroke topology that Otsu cannot forgive).

**Gain arithmetic:** fade loop ≈ 25–35% of ink cost. (a) removes ~2/5 of its
transcendentals; (b) removes ~3/5 of the remaining `exp`s. Fade sub-loop −70%
⇒ ink −8–12% ⇒ **wall −0.8 to −1.2%**. With proposal 1 combined: ink −65–75%
⇒ **wall −6 to −7%**.

**Fidelity risk:** low. (a) is formula-identical (fp-assoc only). (b) error is
bounded by the field's Lipschitz constant × grid step; blotch sigma ≥ 0.12 ×
2480 ≈ 300 px vs 8-px grid ⇒ relative error ~1e-4. Gate: max-abs test
fade-vs-direct on a synthetic page + the existing Otsu-ablation argument
(uniform lifts already ablate at F1 > 0.995; a 1e-4 field ripple is two orders
below that).

**Determinism:** stream-preserving (no RNG in either loop; knobs from the
header). Params unchanged. LUT/coarse-grid contents are pure functions of
already-sampled knobs — the `banks.rs` contract pattern (precompute from
knobs, no RNG inside) applies directly.

## Proposal 3 — Bbox-clipped creases + wire the coffee stamp (artifacts)

**Swap:** (a) compute each crease's band bbox (|signed distance from center
line| ≤ `shade_w` + 2 px guard) and run the existing triple-branch loop only
inside it, single-pass, no extra buffers. Band area ≈ 2·`shade_w`·diag with
`shade_w` = 0.015–0.035 × min-dim ⇒ ~5–10% of the frame ⇒ **10–20× fewer
visits**. Outside the bbox all three branches are provably dead
(`av < valley` needs av < ~4 px; ridge needs 0 < d−valley < 1.5; shade needs
`d < 0 && av < shade_w` — the bbox covers all three with margin). (b) Wire the
already parity-tested `precompute_coffee`/`stamp_coffee` (bit-exact per
`coffee_stamp_matches_direct`) out from behind `--fast-banks` into the default
path — same two blends in the same order, saves ~180 K `sqrt`+`exp`/page for
free. (`precompute_notch` is already wired behind the flag; extend the same
treatment.)

**Gain arithmetic:** creases ≈ 70–80% of artifacts cost (only full-frame work
besides `ink_grid`). 10–20× visit cut on that share ⇒ artifacts −60–70% ⇒
**wall −1.1 to −1.3%** (0.60–0.70 × 1.9%). Coffee stamp: unmeasurable alone
(<0.05% wall) but zero-risk; take it while touching the block.

**Fidelity risk:** very low. (a) is bit-exact by construction (skipped px are
provably no-ops; 2-px guard absorbs fp edge effects) — gate with a max-abs-0
test vs the direct loop. (b) is already proven bit-exact (`< 1e-4`).

**Determinism:** stream-preserving; no RNG in the loops; `fold_creases`,
`tear_count`/`stain_count` params unchanged.

## Proposal 4 — One shared luminance snapshot (cross-stage bandwidth)

**Swap:** three full-frame luminance snapshots of the same buffer formula
(`0.299/0.587/0.114`) are computed and discarded independently: ink's `snap`
(`degrade_ink.rs:120`), wear's `snap` (`degrade_wear.rs:93`), and the
artifacts `ink_grid` threshold pass (which re-derives luminance per px to test
`< 128`). Compute one `snap` per image at the ink stage, thread it through
artifacts (as the `ink_grid` input — threshold `snap < 128` ≡ mean-channel
`< 128` up to the weighting, see fidelity note) and wear. Saves 2 full-frame
passes (~17 M px × ~6 flop + two ~35 MB transient allocs) of pure
memory-bandwidth work.

**Gain arithmetic:** bandwidth-bound, machine-dependent; ~2 passes × ~50 MB
traffic at ~20–40 GB/s effective ⇒ ~3–5 ms/page on the dev machine
(Ryzen 7800X3D) ⇒ **wall −0.5 to −1.0%**. Small but almost free.

**Fidelity risk:** medium-low, one subtlety: `ink_grid` uses mean-channel
`< 128` while `snap` uses luma weights. Options: (i) keep `ink_grid`'s exact
test but feed it from a shared mean-luma plane — still one pass instead of
three if ink/wear also accept mean-luma (they only use `snap` for dark/paper
gating at thresholds 0.02/0.05, deep in the flat region — weight choice moves
only near-threshold px); or (ii) share the weighted `snap` and re-gate
`ink_grid` on `snap < 128` (statistically near-identical quiet-cell picks;
`pick_quiet_cell` retries 12× and the 0.06/0.08/0.10 thresholds sit in empty
regions of the bimodal ink/paper histogram). Either needs a parity test
(quiet-cell agreement ≥ 99% + Otsu-F1 gate), not a max-abs test.

**Determinism:** stream-preserving (no RNG involved). Params unchanged.
Invasiveness is the real cost: it touches three function signatures across two
files — moderate seam work (cf. AGENTS.md seams rule: change readers and
writers together; `apply`/`apply_with`/`ink_grid` signatures + all call
sites + tests). Recommend doing this last, or not at all if proposals 1–3
suffice.

## Explicit non-proposals (considered, rejected)

- **Distance-transform dropout.** At ≤6000 clusters the current stamp loop is
  ≤150 K px writes; a full-frame distance transform is O(N) ≈ 8.7 M px — an
  order of magnitude *more* work for identical speckle statistics. The
  geometry is already the cheap part; don't optimize it.
- **Full-frame `CreaseField` double buffer.** Measured regression 419.6 →
  662.7 ms (repo note). Proposal 3 gets the field-vs-geometry win without the
  buffers.
- **GPU offload of ink/artifacts sparse work.** Round-trip + kernel launch
  dominate at ≤90 K–330 K px effect sizes; the dense-stage GPU path already
  skips these for the same reason. CPU algorithmic wins above are larger and
  backend-agnostic.

## Bottom line

| Proposal | Stage | Wall saving | Risk | Priority |
|---|---|---|---|---|
| 1. Sliding-window ghost | ink | **−4.8 to −6.2%** | low (≤1 LSB, sepblur precedent) | do first |
| 2. Toner LUT + coarse blotch | ink | −0.8 to −1.2% | low (bounded 1e-4) | with 1 |
| 3. Clipped creases + coffee stamp | artifacts | −1.1 to −1.3% | very low (bit-exact) | do second |
| 4. Shared luma snapshot | cross-stage | −0.5 to −1.0% | medium-low (needs parity gate) | last/optional |

Combined 1+2+3: ink+artifacts 11.4% → ~3.5–4% of wall, i.e. **~7–8% total wall
saving**. Honest Amdahl note: these two stages are small targets — grain,
noise, and chromatic (≈35% combined, per BENCH.md) remain the bigger fish and
are out of scope here. All four proposals are stream-preserving (no RNG draws
in any touched loop; sampling headers and params JSON untouched), so the
`(seed, stage, key)` determinism contract and all existing determinism tests
hold; each needs only a `banks.rs`-style parity test (max-abs / u8-diff /
quiet-cell agreement) before wiring.
