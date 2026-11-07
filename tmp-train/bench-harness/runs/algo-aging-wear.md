# Algo research: faster paper-aging + wear (9.5% + 6.4% of wall)

Date: 2026-10-25. Scope: `data-gen/photo-degrade/src/degrade_paper.rs`
(`apply_with`, 261 lines) and `src/degrade_wear.rs` (`apply`, 363 lines).
Precedents: `src/banks.rs` (lighting field, coffee/notch stamps) and
`data-gen/degrade-gpu/src/sparse.rs` (dense-half ports). Reference page:
2480×3508 ≈ 8.7M px. All gain arithmetic is single-thread per-page CPU;
wall share scales linearly since both stages are thread-parallel pixel loops.

## Where the time goes (flop census, no profiler needed)

**Aging** (`degrade_paper.rs:109-152`, full-frame loop). Per row: 4 `sin`
already hoisted (`sy1, sy2, syc, laid`). Per pixel: 3 `sin`
(`fx*18.85`, `fx*43.98`, `fx*12.57` terms), ~30 flops, plus — only when
`water_present` (~35% of pages) — 1 `sqrt` per pixel and 1 `exp` (tide rim)
for pixels with `t < 1.25`. So the common case is ~26M `sin`/page and
nothing else transcendental. Foxing spots (`:164-191`): ≤900 spots but each
disc is r ≈ 0.6–2.4 px (~5–20 px), each with `sqrt` + `powi(2)` — small vs
the full-frame loop. Fibers: trivial.

**Wear** (`degrade_wear.rs`). Four distinct costs:
1. Heavy-loss zones (`:100-117`): full-frame pass, per dark pixel
   (`d > 0.02`, ~10–20% of a music page) 3 `exp` → ~3–5M `exp`/page.
2. Toner columns (`:162-178`): **1–2 extra full-frame `w×h` passes**
   (presence P ≈ `s*0.5`), each doing `abs/min` + snapshot read per pixel
   even though the band only covers 6–20% of the width. Pure algorithmic
   waste: ~85% of those passes' work is `m == 1.0` no-ops.
3. Stains (`:258-308`): bbox-local (bb ≈ 1.4r, r ≤ 0.09·min_dim → bbox up
   to ~630² ≈ 400k px), per pixel `atan2` + 2 `sin` + water-rim `exp`.
4. Eraser (`:199-255`): per blob pixel `sin_cos`, plus **up to 5 full-buffer
   `to_vec()` clones** (105 MB each at 8.7M px × 3 × f32: 1 swirl source +
   2×2 box-blur snapshots) — ~0.5 GB memcpy per page with 2 erasers.

## Swap 1 — Coarse-grid low-frequency fields + bilinear upsample (aging tint/mottle/edge/cockle, wear heavy-loss)

All expensive fields are smooth: aging blotch cycles are 2–8 across the
page, edge band transitions over ~6% of width (~150 px), cockling 2 cycles,
wear zones are Gaussians with σ = 0.08–0.25 normalized (200–600 px).
Evaluate `m`, `band2`, cockle multiplier (and wear `field`) on a stride-8
grid (136k evals vs 8.7M, i.e. 1/64th the transcendentals), bilinear-upsample
to full res with clamps. Keep at full res, unchanged: laid lines (5 px
period — but hoist to a row LUT of length `h`, 3508 `sin` instead of 8.7M),
water (tide rim ~20–50 px wide is too sharp for stride 8; hoist it to a
bbox-local pass exactly like the stain code), foxing/fibers (already local).

- Expected gain: aging per-pixel transcendentals 3 `sin` → ~0.05 `sin` +
  ~15 flops of upsample; loop goes from ALU-bound to memory-bound, ~5–8×
  on the stage. 9.5% × ~0.8 recovered ≈ **~7–7.5% wall**. Wear heavy-loss
  3 `exp` → ~0.05 `exp` + upsample, ~8–10× on that pass ≈ **~2–3% wall**.
- Fidelity risk: low. Bilinear error on a 2–8-cycle field at stride 8
  (≤0.3% of page width per cell) is <0.5 gray level analytically; edge band
  spans ~19 cells — no ringing (linear interp of a monotone ramp stays
  monotone). Validate with a max-abs vs direct test (cf. `banks.rs`
  lighting <1e-3 precedent); allow a looser bound (~1.0) only at the band
  knee.
- Determinism: **stream-preserving** — fields derive from already-sampled
  knobs, zero RNG draws added/removed, so every downstream stage is
  bit-identical; only this stage's pixels differ within the proven bound.
  Record `fast_fields: true` in params (fast-banks precedent). Strictly
  better determinism story than banks (which legitimately diverge all
  downstream knobs).

## Swap 2 — Restrict toner-column + misreg passes to ink/band bboxes (wear)

Toner columns affect `x ∈ [cx−hw, cx+hw]` with hw = 3–10% of width; clip
the `x` loop to that interval (clamped to frame) instead of scanning `w`.
Same for misreg echo (offset is ≤1 px — fuse it into the banding pass or
skip fully-paper 8×8 tiles via the snapshot). No math changes at all
inside the kept region: bit-exact where applied, exact no-op elsewhere.

- Expected gain: removes 1–2 full-frame passes (8.7M px × ~10 flops each,
  ~30–60 ms apiece) down to ~0.7–1.7M px. Presence-weighted (P ≈ 0.5·s):
  at s=1 ≈ **~1–1.5% wall**, plus L2-residency improvement for the
  surviving passes.
- Fidelity risk: none (identical arithmetic on identical pixels; pixels
  outside the bbox provably get `m == 1.0` — assert that invariant in a
  test rather than trusting it).
- Determinism: bit-exact. No params change needed; no flag.

## Swap 3 — Radius-quantized disc-stamp library (foxing, toner flakes) + polar-LUT stain edges

Follow the `CoffeeStamp` precedent (`banks.rs:367-380`): precompute disc
weights once per radius quantum (0.25 px steps → ~8 foxing templates,
~13 flake templates covering 1–7 px), stamp `(1−d/r)²·a` blends instead of
per-spot `sqrt`/`powi`. Foxing's per-spot bell offsets and alpha jitter
stay on the main RNG stream (draw order unchanged). For stains, the edge
radius `edge(θ) = r·(1 + a1·sin(3θ+p1) + a2·sin(7θ+p2))` is 1-D: tabulate
at 720 θ-steps per stain (one-time 720×(2 `sin`) vs 400k×(atan2+2 `sin`)),
then per bbox pixel replace `atan2+2 sin` with a θ-bin lookup + lerp; keep
the water-rim `exp` or LUT the rim profile `(d−edge)/rim_w → exp` over
256 bins.

- Expected gain: foxing/flakes transcendentals → ~0 (table reads);
  stain bbox ~3 transcendentals/px → ~0 + lerp. These are smaller absolute
  terms (spots are few-px discs; stains ≤400k px × ~2 stains × P≈0.5) ≈
  **~0.5–1% wall** combined. Small but nearly free and it deletes the only
  remaining `atan2`s in the pipeline.
- Fidelity risk: low–medium. Radius quantization ≤0.125 px shifts disc area
  <5% for the smallest (r=0.6) spots — bias is symmetric, invisible at
  print; bound it with a per-template area test. θ-LUT at 720 steps on a
  3θ/7θ edge function: interpolation error ≪ 1 px.
- Determinism: stream-preserving (templates are knob-dependent but
  RNG-free; draw order untouched). Params flag optional; recommend folding
  into Swap 1's `fast_fields`.

## Swap 4 — Crop-local eraser snapshots + separable smudge blur (wear)

Replace each `buf.to_vec()` (105 MB) with a bbox-only snapshot
(`(2r+4)²`, r ≈ 37–112 px → ≤ ~240² ≈ 60k px, ~2000× smaller), and the two
3×3 box passes with one separable 3-tap (or reuse the `sepblur` precedent:
u8 diff ≤ 1 vs single-pass, already proven in degrade-gpu). Per-pixel
`sin_cos` swirl → coarse angle grid or the same θ-LUT trick; or keep it —
after the memcpy fix the swirl ALU is <10 ms.

- Expected gain: deletes up to ~0.5 GB memcpy/page (≈ 25 ms at 20 GB/s)
  ≈ **~0.5% wall**, and removes the stage's worst cache behavior (full-size
  snapshot reads during the box passes). Mostly a hygiene win; do it with
  Swap 2 (same function, adjacent lines).
- Fidelity risk: none for snapshotting (bit-exact — reads outside the bbox
  are never touched by the writes inside it; assert bbox containment in a
  test). sepblur substitution carries its proven ≤1 LSB bound.
- Determinism: bit-exact (snapshot) / bounded (sepblur). No params change.

## Suggested order and acceptance

1. Swap 2 + Swap 4 (wear locality): easiest, bit-exact, ~1.5–2% wall,
   no params/contract churn. Proves the bbox-containment test pattern.
2. Swap 1 (coarse fields): the big one, ~9–10% wall combined; needs the
   parity-bound tests + `fast_fields` params flag + water-bbox hoist.
3. Swap 3 (stamps/LUTs): ~0.5–1% wall; fold flag into `fast_fields`.
4. Port the same coarse-grid idea to `sparse.rs` `wear_dense` (half-res
   field target in the shader) only after CPU gains are banked — GPU wall
   is currently dispatch-bound, not ALU-bound.

Total expected: **~11–13% wall** (≈ 0.5–0.6 s off a ~5 s 10-page run),
dominated by Swap 1. Acceptance per swap: (a) parity test in the style of
`banks.rs`/`sparse.rs` (max-abs + mean-abs bounds + knob/stream-equality
assertion where claimed); (b) end-to-end determinism rerun bit-identical;
(c) converter ingest-cleanup gate still 10/10 (the downstream gate used in
`big10-banks.md`); (d) timing-log delta on the same 10-page bench.
Explicit non-goal: touching grain/noise/lighting (already banked) or the
untouched-module GPU wiring (chain/sparse/sepblur — separate track).
